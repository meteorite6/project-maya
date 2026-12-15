// src/kernels/cpu/iq1v_rows.cpp - AVX-512 VNNI fused gate/up and down rows for IQ1_S, IQ1_M, and IQ2_XXS.
// Every kernel matches ggml-cpu's vec_dot bit for bit (verified by ds4_iq1_rows_test, ds4_iq512_rows_test,
// ds4_iq_avx1_rows_test, and own_check).  Compiled as a dedicated TU under /arch:AVX512;/fp:strict on MSVC (like
// iq2v_rows_z.cpp) so ds4_iq_cpu.cpp stays baseline x86-64; GCC/Clang use per-function target attributes with
// -ffp-contract=off.
#include "maya/kernels/cpu/iq1v_rows.hpp"

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(MAYA_NO_AVX512VNNI)
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define IQ1V_TARGET(s) __attribute__((target(s)))
#define IQ1V_FI __attribute__((always_inline)) inline
#define IQ1V_NOINLINE __attribute__((noinline))
#else
#define IQ1V_TARGET(s)
#define IQ1V_FI __forceinline
#define IQ1V_NOINLINE __declspec(noinline)
#endif
#define IQ1V_VNNI IQ1V_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,bmi2,avx2,fma,f16c")
#define IQ1V_Z512 IQ1V_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512bitalg,avx512vnni,bmi2,avx2,fma,f16c")

namespace maya::kernels::cpu::iq1v {
namespace {

IQ1V_VNNI IQ1V_FI float h2f(uint16_t h) {   // F16 -> F32, hardware F16C (IEEE-754 exact, matches ggml_fp16_to_fp32)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

IQ1V_FI float mul_exact(float a, float b) {
    // Compiled with /fp:strict (MSVC) or -ffp-contract=off (GCC/Clang): no FMA contraction, zero stack spill.
    return a * b;
}

IQ1V_VNNI IQ1V_FI float hsum_ggml(__m256 x) {   // ggml's hsum_float_8, exact addition order
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

IQ1V_VNNI IQ1V_FI int32_t hsum_i32_8(__m256i v) {
    __m128i r = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
    return _mm_cvtsi128_si32(r);
}

IQ1V_VNNI IQ1V_FI __m256i tab4_u64(const uint64_t* t, size_t a, size_t b, size_t c, size_t d) {
    const __m256i va = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + a)));
    const __m256i vb = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + b)));
    const __m256i vc = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + c)));
    const __m256i vd = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + d)));
    return _mm256_blend_epi32(_mm256_blend_epi32(va, vb, 0x0C), _mm256_blend_epi32(vc, vd, 0xC0), 0xF0);
}

constexpr int kGuTile = 64;

// Balanced token chunking (max 6 per pass): avoids lopsided 6+1 / 6+2 tails
// (7 -> 4+3, 8 -> 4+4, 9 -> 5+4, 10 -> 6+4, 11 -> 6+5, 12 -> 6+6).
inline int next_nt_chunk(int rem) {
    if (rem >= 10 || rem == 6) return 6;
    if (rem == 9 || rem == 5) return 5;
    if (rem >= 7 || rem == 4) return 4;
    return rem;
}

// Baseline-ISA SwiGLU epilogue run outside the noinline AVX-512 row loops so
// expf / fminf / fmaxf calls never clobber caller-saved ZMM registers under
// the System V x86-64 ABI (or Windows x64 ZMM16..31).
template <int NT>
inline void swiglu_epilogue(const float (&gbuf)[NT][kGuTile], const float (&ubuf)[NT][kGuTile],
                            float* const* ff, int rb0, int nr, float limit) {
    if (limit > 0.0f) {
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + rb0;
            for (int rr = 0; rr < nr; ++rr) {
                const float g = std::fmin(gbuf[t][rr], limit);
                const float u = std::fmin(std::fmax(ubuf[t][rr], -limit), limit);
                dst[rr] = (g / (1.0f + std::exp(-g))) * u;
            }
        }
    } else {
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + rb0;
            for (int rr = 0; rr < nr; ++rr) {
                const float g = gbuf[t][rr];
                dst[rr] = (g / (1.0f + std::exp(-g))) * ubuf[t][rr];
            }
        }
    }
}

// ============================================================================
// IQ1_S: AVX-512 VNNI bit-exact fused gate/up and 2-row down
// ============================================================================

struct Iq1sTabs {
    alignas(64) uint8_t shuf[4][64];
    constexpr Iq1sTabs() : shuf() {
        for (int j = 0; j < 4; ++j)
            for (int b = 0; b < 64; ++b) shuf[j][b] = (uint8_t) (4 * j + (b >= 32 ? 2 : 0));
    }
};
static constexpr Iq1sTabs kIq1sTabs{};

template <int NT, int J>
IQ1V_VNNI IQ1V_FI void iq1s_step(const uint8_t* qs, const uint8_t* qh_bytes, __m512i ls8, __m512i zero,
                                 const __m512i* yvs, __m512i* acc) {
    uint32_t q0, q1, h01;
    std::memcpy(&q0, qs + 8 * J, 4);
    std::memcpy(&q1, qs + 8 * J + 4, 4);
    std::memcpy(&h01, qh_bytes + 4 * J, 4);
    const uint64_t p0 = _pdep_u64(q0, 0x00ff00ff00ff00ffull) | _pdep_u64(h01 & 0xffffu, 0x0700070007000700ull);
    const uint64_t p1 = _pdep_u64(q1, 0x00ff00ff00ff00ffull) | _pdep_u64(h01 >> 16,      0x0700070007000700ull);
    const __m256i lo = tab4_u64(iq1s_grid, p0 & 0x7ff, (p0 >> 16) & 0x7ff, (p0 >> 32) & 0x7ff, (p0 >> 48) & 0x7ff);
    const __m256i hi = tab4_u64(iq1s_grid, p1 & 0x7ff, (p1 >> 16) & 0x7ff, (p1 >> 32) & 0x7ff, (p1 >> 48) & 0x7ff);
    const __m512i g = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    const __mmask64 nz = _mm512_test_epi8_mask(g, g);
    const __mmask64 gn = _mm512_movepi8_mask(g);
    const __m512i ag_ls = _mm512_maskz_mov_epi8(nz, ls8);
    for (int t = 0; t < NT; ++t) {
        const __m512i ys = _mm512_mask_sub_epi8(yvs[t], gn, zero, yvs[t]);
        acc[t] = _mm512_dpbusd_epi32(acc[t], ag_ls, ys);
    }
}

template <int NT>
IQ1V_VNNI IQ1V_FI void iq1s_step_load(const uint8_t* qs, const uint8_t* qh_bytes, int j, __m512i ls8, __m512i zero,
                                      const block_q8_K* const* y, int i, __m512i* acc) {
    uint32_t q0, q1, h01;
    std::memcpy(&q0, qs + 8 * j, 4);
    std::memcpy(&q1, qs + 8 * j + 4, 4);
    std::memcpy(&h01, qh_bytes + 4 * j, 4);
    const uint64_t p0 = _pdep_u64(q0, 0x00ff00ff00ff00ffull) | _pdep_u64(h01 & 0xffffu, 0x0700070007000700ull);
    const uint64_t p1 = _pdep_u64(q1, 0x00ff00ff00ff00ffull) | _pdep_u64(h01 >> 16,      0x0700070007000700ull);
    const __m256i lo = tab4_u64(iq1s_grid, p0 & 0x7ff, (p0 >> 16) & 0x7ff, (p0 >> 32) & 0x7ff, (p0 >> 48) & 0x7ff);
    const __m256i hi = tab4_u64(iq1s_grid, p1 & 0x7ff, (p1 >> 16) & 0x7ff, (p1 >> 32) & 0x7ff, (p1 >> 48) & 0x7ff);
    const __m512i g = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    const __mmask64 nz = _mm512_test_epi8_mask(g, g);
    const __mmask64 gn = _mm512_movepi8_mask(g);
    const __m512i ag_ls = _mm512_maskz_mov_epi8(nz, ls8);
    for (int t = 0; t < NT; ++t) {
        const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
        const __m512i ys = _mm512_mask_sub_epi8(yv, gn, zero, yv);
        acc[t] = _mm512_dpbusd_epi32(acc[t], ag_ls, ys);
    }
}

template <int NT, bool FA>
IQ1V_VNNI IQ1V_NOINLINE void iq1s_fused_gu_tile(const uint8_t* gate, const uint8_t* up, size_t rb, int nb,
                                                const block_q8_K* const* y, float* const* gout, float* const* uout,
                                                int nr, bool ff_fma) {
    const __m512i zero = _mm512_setzero_si512();
    const __m128i c_mask7 = _mm_set1_epi16(7), c_one16 = _mm_set1_epi16(1);
    const __m512i c_s0 = _mm512_set_epi64(0x0202020202020202ll,0x0202020202020202ll,0x0202020202020202ll,0x0202020202020202ll,
                                          0x0000000000000000ll,0x0000000000000000ll,0x0000000000000000ll,0x0000000000000000ll);
    const __m512i c_s1 = _mm512_set_epi64(0x0606060606060606ll,0x0606060606060606ll,0x0606060606060606ll,0x0606060606060606ll,
                                          0x0404040404040404ll,0x0404040404040404ll,0x0404040404040404ll,0x0404040404040404ll);
    const __m512i c_s2 = _mm512_set_epi64(0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,
                                          0x0808080808080808ll,0x0808080808080808ll,0x0808080808080808ll,0x0808080808080808ll);
    const __m512i c_s3 = _mm512_set_epi64(0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,
                                          0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll);
    const __m256i c_dup = _mm256_setr_epi16(0,0, 1,1, 2,2, 3,3, 4,4, 5,5, 6,6, 7,7);

    for (int r = 0; r < nr; ++r) {
        const uint8_t* rg = gate + (size_t) r * rb;
        const uint8_t* ru = up + (size_t) r * rb;
        __m256 accfg[NT], accfu[NT];
        float acc1g[NT], acc1u[NT];
        for (int t = 0; t < NT; ++t) {
            accfg[t] = accfu[t] = _mm256_setzero_ps();
            acc1g[t] = acc1u[t] = 0.0f;
        }
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bg = rg + (size_t) i * sizeof(block_iq1_s);
            const uint8_t* bu = ru + (size_t) i * sizeof(block_iq1_s);
            _mm_prefetch((const char*) bg + 2048, _MM_HINT_T0);
            _mm_prefetch((const char*) bu + 2048, _MM_HINT_T0);
            uint16_t dhg, dhu;
            std::memcpy(&dhg, bg, 2);
            std::memcpy(&dhu, bu, 2);
            const __m128i qhg = _mm_loadu_si128((const __m128i*) (bg + 34));
            const __m128i qhu = _mm_loadu_si128((const __m128i*) (bu + 34));
            const __m128i lsg = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhg, 12), c_mask7), 1), c_one16);
            const __m128i lsu = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhu, 12), c_mask7), 1), c_one16);
            const __m256i slg = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsg, _mm_or_si128(qhg, c_one16))));
            const __m256i slu = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsu, _mm_or_si128(qhu, c_one16))));
            const __m512i lsg_b = _mm512_broadcast_i32x4(lsg);
            const __m512i lsu_b = _mm512_broadcast_i32x4(lsu);
            __m512i ag[NT], au[NT];
            for (int t = 0; t < NT; ++t) ag[t] = au[t] = _mm512_setzero_si512();
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                iq1s_step<NT, 0>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsg_b, c_s0), zero, yvs, ag);
                iq1s_step<NT, 0>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsu_b, c_s0), zero, yvs, au);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                iq1s_step<NT, 1>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsg_b, c_s1), zero, yvs, ag);
                iq1s_step<NT, 1>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsu_b, c_s1), zero, yvs, au);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                iq1s_step<NT, 2>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsg_b, c_s2), zero, yvs, ag);
                iq1s_step<NT, 2>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsu_b, c_s2), zero, yvs, au);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                iq1s_step<NT, 3>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsg_b, c_s3), zero, yvs, ag);
                iq1s_step<NT, 3>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsu_b, c_s3), zero, yvs, au);
            }
            const float dxg = h2f(dhg), dxu = h2f(dhu);
            for (int t = 0; t < NT; ++t) {
                const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                const float dg = y[t][i].d * dxg, du = y[t][i].d * dxu;
                const __m256i sg = _mm256_add_epi32(_mm512_castsi512_si256(ag[t]), _mm512_extracti64x4_epi64(ag[t], 1));
                accfg[t] = _mm256_fmadd_ps(_mm256_set1_ps(dg), _mm256_cvtepi32_ps(sg), accfg[t]);
                const float s1g = (float) hsum_i32_8(_mm256_madd_epi16(bs, slg));
                if constexpr (FA) acc1g[t] = std::fma(dg, s1g, acc1g[t]);
                else acc1g[t] = acc1g[t] + mul_exact(dg, s1g);

                const __m256i su = _mm256_add_epi32(_mm512_castsi512_si256(au[t]), _mm512_extracti64x4_epi64(au[t], 1));
                accfu[t] = _mm256_fmadd_ps(_mm256_set1_ps(du), _mm256_cvtepi32_ps(su), accfu[t]);
                const float s1u = (float) hsum_i32_8(_mm256_madd_epi16(bs, slu));
                if constexpr (FA) acc1u[t] = std::fma(du, s1u, acc1u[t]);
                else acc1u[t] = acc1u[t] + mul_exact(du, s1u);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float hfg = hsum_ggml(accfg[t]), hfu = hsum_ggml(accfu[t]);
            gout[t][r] = ff_fma ? std::fma(IQ1S_DELTA, acc1g[t], hfg) : hfg + mul_exact(IQ1S_DELTA, acc1g[t]);
            uout[t][r] = ff_fma ? std::fma(IQ1S_DELTA, acc1u[t], hfu) : hfu + mul_exact(IQ1S_DELTA, acc1u[t]);
        }
    }
}

template <int NT, bool FA>
IQ1V_VNNI IQ1V_NOINLINE void iq1s_rows_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                         float* const* out, int nr, bool ff_fma) {
    const __m512i zero = _mm512_setzero_si512();
    const __m128i c_mask7 = _mm_set1_epi16(7), c_one16 = _mm_set1_epi16(1);
    const __m256i c_dup = _mm256_setr_epi16(0,0, 1,1, 2,2, 3,3, 4,4, 5,5, 6,6, 7,7);

    int r = 0;
    if constexpr (NT == 1) {
        const __m512i c_s0 = _mm512_set_epi64(0x0202020202020202ll,0x0202020202020202ll,0x0202020202020202ll,0x0202020202020202ll,
                                              0x0000000000000000ll,0x0000000000000000ll,0x0000000000000000ll,0x0000000000000000ll);
        const __m512i c_s1 = _mm512_set_epi64(0x0606060606060606ll,0x0606060606060606ll,0x0606060606060606ll,0x0606060606060606ll,
                                              0x0404040404040404ll,0x0404040404040404ll,0x0404040404040404ll,0x0404040404040404ll);
        const __m512i c_s2 = _mm512_set_epi64(0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,
                                              0x0808080808080808ll,0x0808080808080808ll,0x0808080808080808ll,0x0808080808080808ll);
        const __m512i c_s3 = _mm512_set_epi64(0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,
                                              0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll);
        for (; r + 1 < nr; r += 2) {
            const uint8_t* row0 = w + (size_t) r * rb;
            const uint8_t* row1 = row0 + rb;
            __m256 accf0[NT], accf1[NT];
            float acc10[NT], acc11[NT];
            for (int t = 0; t < NT; ++t) {
                accf0[t] = accf1[t] = _mm256_setzero_ps();
                acc10[t] = acc11[t] = 0.0f;
            }
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_s);
                const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq1_s);
                _mm_prefetch((const char*) b0 + 2048, _MM_HINT_T0);
                _mm_prefetch((const char*) b1 + 2048, _MM_HINT_T0);
                uint16_t dh0, dh1;
                std::memcpy(&dh0, b0, 2);
                std::memcpy(&dh1, b1, 2);
                const __m128i qh0 = _mm_loadu_si128((const __m128i*) (b0 + 34));
                const __m128i qh1 = _mm_loadu_si128((const __m128i*) (b1 + 34));
                const __m128i ls0 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 12), c_mask7), 1), c_one16);
                const __m128i ls1 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh1, 12), c_mask7), 1), c_one16);
                const __m256i sl0 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls0, _mm_or_si128(qh0, c_one16))));
                const __m256i sl1 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls1, _mm_or_si128(qh1, c_one16))));
                const __m512i ls0_b = _mm512_broadcast_i32x4(ls0);
                const __m512i ls1_b = _mm512_broadcast_i32x4(ls1);
                __m512i a0[NT], a1[NT];
                for (int t = 0; t < NT; ++t) a0[t] = a1[t] = _mm512_setzero_si512();
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                    iq1s_step<NT, 0>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s0), zero, yvs, a0);
                    iq1s_step<NT, 0>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(ls1_b, c_s0), zero, yvs, a1);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                    iq1s_step<NT, 1>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s1), zero, yvs, a0);
                    iq1s_step<NT, 1>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(ls1_b, c_s1), zero, yvs, a1);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                    iq1s_step<NT, 2>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s2), zero, yvs, a0);
                    iq1s_step<NT, 2>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(ls1_b, c_s2), zero, yvs, a1);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                    iq1s_step<NT, 3>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s3), zero, yvs, a0);
                    iq1s_step<NT, 3>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(ls1_b, c_s3), zero, yvs, a1);
                }
                const float dx0 = h2f(dh0), dx1 = h2f(dh1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                    const float d0 = y[t][i].d * dx0, d1 = y[t][i].d * dx1;
                    const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(a0[t]), _mm512_extracti64x4_epi64(a0[t], 1));
                    accf0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s0), accf0[t]);
                    const float dlt0 = (float) hsum_i32_8(_mm256_madd_epi16(bs, sl0));
                    if constexpr (FA) acc10[t] = std::fma(d0, dlt0, acc10[t]);
                    else acc10[t] = acc10[t] + mul_exact(d0, dlt0);

                    const __m256i s1 = _mm256_add_epi32(_mm512_castsi512_si256(a1[t]), _mm512_extracti64x4_epi64(a1[t], 1));
                    accf1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(s1), accf1[t]);
                    const float dlt1 = (float) hsum_i32_8(_mm256_madd_epi16(bs, sl1));
                    if constexpr (FA) acc11[t] = std::fma(d1, dlt1, acc11[t]);
                    else acc11[t] = acc11[t] + mul_exact(d1, dlt1);
                }
            }
            for (int t = 0; t < NT; ++t) {
                const float hf0 = hsum_ggml(accf0[t]), hf1 = hsum_ggml(accf1[t]);
                out[t][r] = ff_fma ? std::fma(IQ1S_DELTA, acc10[t], hf0) : hf0 + mul_exact(IQ1S_DELTA, acc10[t]);
                out[t][r + 1] = ff_fma ? std::fma(IQ1S_DELTA, acc11[t], hf1) : hf1 + mul_exact(IQ1S_DELTA, acc11[t]);
            }
        }
    }
    for (; r < nr; ++r) {
        const uint8_t* row0 = w + (size_t) r * rb;
        __m256 accf0[NT];
        float acc10[NT];
        for (int t = 0; t < NT; ++t) {
            accf0[t] = _mm256_setzero_ps();
            acc10[t] = 0.0f;
        }
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_s);
            _mm_prefetch((const char*) b0 + 2048, _MM_HINT_T0);
            uint16_t dh0;
            std::memcpy(&dh0, b0, 2);
            // Keep j rolled, load shuf[j] from L1D, load yv per token, and defer sl0 past j=0..3
            // to eliminate MSVC ZMM/YMM spills at NT = 2..6.
            const __m128i qh0_init = _mm_loadu_si128((const __m128i*) (b0 + 34));
            const __m128i ls0_init = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0_init, 12), c_mask7), 1), c_one16);
            const __m512i ls0_b = _mm512_broadcast_i32x4(ls0_init);
            __m512i a0[NT];
            for (int t = 0; t < NT; ++t) a0[t] = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                const __m512i ls8 = _mm512_shuffle_epi8(ls0_b, _mm512_load_si512(kIq1sTabs.shuf[j]));
                iq1s_step_load<NT>(b0 + 2, b0 + 34, j, ls8, zero, y, i, a0);
            }
            const __m128i qh0 = _mm_loadu_si128((const __m128i*) (b0 + 34));
            const __m256i sl0 = _mm256_permutexvar_epi16(
                c_dup, _mm256_castsi128_si256(_mm_sign_epi16(_mm512_castsi512_si128(ls0_b), _mm_or_si128(qh0, c_one16))));
            const float dx0 = h2f(dh0);
            for (int t = 0; t < NT; ++t) {
                const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                const float d0 = y[t][i].d * dx0;
                const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(a0[t]), _mm512_extracti64x4_epi64(a0[t], 1));
                accf0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s0), accf0[t]);
                const float dlt0 = (float) hsum_i32_8(_mm256_madd_epi16(bs, sl0));
                if constexpr (FA) acc10[t] = std::fma(d0, dlt0, acc10[t]);
                else acc10[t] = acc10[t] + mul_exact(d0, dlt0);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float hf0 = hsum_ggml(accf0[t]);
            out[t][r] = ff_fma ? std::fma(IQ1S_DELTA, acc10[t], hf0) : hf0 + mul_exact(IQ1S_DELTA, acc10[t]);
        }
    }
}

template <int NT>
void iq1s_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
               float* const* ff, int r0, int r1, float limit, int fma_mode) {
    const bool fa = (fma_mode & 1) != 0, ff_fma = (fma_mode & 2) != 0;
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) {
        gp[t] = gbuf[t];
        up_p[t] = ubuf[t];
    }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        const uint8_t* gptr = gate + (size_t) rb0 * rb;
        const uint8_t* uptr = up + (size_t) rb0 * rb;
        if constexpr (NT == 1) {
            if (fa) iq1s_fused_gu_tile<NT, true>(gptr, uptr, rb, nb, y, gp, up_p, nr, ff_fma);
            else    iq1s_fused_gu_tile<NT, false>(gptr, uptr, rb, nb, y, gp, up_p, nr, ff_fma);
        } else {
            if (fa) {
                iq1s_rows_n<NT, true>(gptr, rb, nb, y, gp, nr, ff_fma);
                iq1s_rows_n<NT, true>(uptr, rb, nb, y, up_p, nr, ff_fma);
            } else {
                iq1s_rows_n<NT, false>(gptr, rb, nb, y, gp, nr, ff_fma);
                iq1s_rows_n<NT, false>(uptr, rb, nb, y, up_p, nr, ff_fma);
            }
        }
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq1s_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1,
                 int fma_mode) {
    const bool fa = (fma_mode & 1) != 0, ff_fma = (fma_mode & 2) != 0;
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    if (fa) iq1s_rows_n<NT, true>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0, ff_fma);
    else    iq1s_rows_n<NT, false>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0, ff_fma);
}

// ============================================================================
// IQ1_M: AVX-512 VNNI bit-exact fused gate/up and 2-row down (shared ypair)
// ============================================================================

template <int NT>
IQ1V_VNNI IQ1V_FI void iq1m_step(const uint8_t* blk, int j, __m512i scw512, __m512i idx_j, __m512i zero,
                                 const __m512i* yvs, const __m512i* ypair, __m512i* acc, __m512i* acd) {
    uint32_t q0, q1, h;
    std::memcpy(&q0, blk + 8 * j, 4);
    std::memcpy(&q1, blk + 8 * j + 4, 4);
    std::memcpy(&h, blk + 32 + 4 * j, 4);
    const uint64_t p1 = _pdep_u64(q0, 0x00ff00ff00ff00ffull) | _pdep_u64(h & 0x7777u, 0x0f000f000f000f00ull);
    const uint64_t p2 = _pdep_u64(q1, 0x00ff00ff00ff00ffull) | _pdep_u64((h >> 16) & 0x7777u, 0x0f000f000f000f00ull);
    const __m256i lo = tab4_u64(iq1s_grid, p1 & 0x7ff, (p1 >> 16) & 0x7ff, (p1 >> 32) & 0x7ff, (p1 >> 48) & 0x7ff);
    const __m256i hi = tab4_u64(iq1s_grid, p2 & 0x7ff, (p2 >> 16) & 0x7ff, (p2 >> 32) & 0x7ff, (p2 >> 48) & 0x7ff);
    const __m512i g = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    const __m512i ag = _mm512_abs_epi8(g);
    const __mmask64 gn = _mm512_movepi8_mask(g);
    const __m512i sc = _mm512_permutexvar_epi16(idx_j, scw512);
    const __mmask32 dn = (__mmask32) (_pdep_u32(_pext_u32(h, 0x88888888u), 0x11111111u) * 15u);
    const __m512i sd = _mm512_mask_sub_epi16(sc, dn, zero, sc);
    for (int t = 0; t < NT; ++t) {
        const __m512i ys = _mm512_mask_sub_epi8(yvs[t], gn, zero, yvs[t]);
        acc[t] = _mm512_dpwssd_epi32(acc[t], _mm512_maddubs_epi16(ag, ys), sc);
        acd[t] = _mm512_dpwssd_epi32(acd[t], ypair[t], sd);
    }
}

template <int NT>
IQ1V_VNNI IQ1V_NOINLINE void iq1m_fused_gu_tile(const uint8_t* gate, const uint8_t* up, size_t rb, int nb,
                                                const block_q8_K* const* y, float* const* gout, float* const* uout,
                                                int nr, bool fma_final) {
    const __m512i zero = _mm512_setzero_si512(), one = _mm512_set1_epi8(1);
    const __m256i c_shifts = _mm256_setr_epi64x(0, 3, 6, 9);
    const __m256i c_mask7 = _mm256_set1_epi16(7);
    const __m256i c_one16 = _mm256_set1_epi16(1);
    const __m512i c_idx0 = _mm512_set_epi16(
        12,12,12,12,12,12,12,12, 8,8,8,8,8,8,8,8, 4,4,4,4,4,4,4,4, 0,0,0,0,0,0,0,0);
    const __m512i c_idx[4] = {
        c_idx0, _mm512_add_epi16(c_idx0, _mm512_set1_epi16(1)),
        _mm512_add_epi16(c_idx0, _mm512_set1_epi16(2)), _mm512_add_epi16(c_idx0, _mm512_set1_epi16(3))
    };

    for (int r = 0; r < nr; ++r) {
        const uint8_t* rg = gate + (size_t) r * rb;
        const uint8_t* ru = up + (size_t) r * rb;
        __m256 accfg[NT], accdg[NT], accfu[NT], accdu[NT];
        for (int t = 0; t < NT; ++t) accfg[t] = accdg[t] = accfu[t] = accdu[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bg = rg + (size_t) i * sizeof(block_iq1_m);
            const uint8_t* bu = ru + (size_t) i * sizeof(block_iq1_m);
            _mm_prefetch((const char*) bg + 2048, _MM_HINT_T0);
            _mm_prefetch((const char*) bu + 2048, _MM_HINT_T0);
            uint64_t swg, swu;
            std::memcpy(&swg, bg + 48, 8);
            std::memcpy(&swu, bu + 48, 8);
            const uint16_t dhg = (uint16_t) (((swg >> 12) & 0x000f) | ((swg >> 24) & 0x00f0) | ((swg >> 36) & 0x0f00) | ((swg >> 48) & 0xf000));
            const uint16_t dhu = (uint16_t) (((swu >> 12) & 0x000f) | ((swu >> 24) & 0x00f0) | ((swu >> 36) & 0x0f00) | ((swu >> 48) & 0xf000));
            __m256i scg = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) swg), c_shifts), c_mask7);
            scg = _mm256_add_epi16(_mm256_add_epi16(scg, scg), c_one16);
            __m256i scu = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) swu), c_shifts), c_mask7);
            scu = _mm256_add_epi16(_mm256_add_epi16(scu, scu), c_one16);
            const __m512i scg512 = _mm512_castsi256_si512(scg);
            const __m512i scu512 = _mm512_castsi256_si512(scu);

            __m512i ag[NT], adg[NT], au[NT], adu[NT];
            for (int t = 0; t < NT; ++t) ag[t] = adg[t] = au[t] = adu[t] = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                __m512i yvs[NT], ypair[NT];
                for (int t = 0; t < NT; ++t) {
                    yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    ypair[t] = _mm512_maddubs_epi16(one, yvs[t]);
                }
                iq1m_step<NT>(bg, j, scg512, c_idx[j], zero, yvs, ypair, ag, adg);
                iq1m_step<NT>(bu, j, scu512, c_idx[j], zero, yvs, ypair, au, adu);
            }
            const float dxg = h2f(dhg), dxu = h2f(dhu);
            for (int t = 0; t < NT; ++t) {
                const __m256 dg = _mm256_set1_ps(y[t][i].d * dxg);
                const __m256i sg = _mm256_add_epi32(_mm512_castsi512_si256(ag[t]), _mm512_extracti64x4_epi64(ag[t], 1));
                const __m256i sdg = _mm256_add_epi32(_mm512_castsi512_si256(adg[t]), _mm512_extracti64x4_epi64(adg[t], 1));
                accfg[t] = _mm256_fmadd_ps(dg, _mm256_cvtepi32_ps(sg), accfg[t]);
                accdg[t] = _mm256_fmadd_ps(dg, _mm256_cvtepi32_ps(sdg), accdg[t]);

                const __m256 du = _mm256_set1_ps(y[t][i].d * dxu);
                const __m256i su = _mm256_add_epi32(_mm512_castsi512_si256(au[t]), _mm512_extracti64x4_epi64(au[t], 1));
                const __m256i sdu = _mm256_add_epi32(_mm512_castsi512_si256(adu[t]), _mm512_extracti64x4_epi64(adu[t], 1));
                accfu[t] = _mm256_fmadd_ps(du, _mm256_cvtepi32_ps(su), accfu[t]);
                accdu[t] = _mm256_fmadd_ps(du, _mm256_cvtepi32_ps(sdu), accdu[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float hfg = hsum_ggml(accfg[t]), hdg = hsum_ggml(accdg[t]);
            const float hfu = hsum_ggml(accfu[t]), hdu = hsum_ggml(accdu[t]);
            gout[t][r] = fma_final ? std::fma(IQ1M_DELTA, hdg, hfg) : hfg + mul_exact(IQ1M_DELTA, hdg);
            uout[t][r] = fma_final ? std::fma(IQ1M_DELTA, hdu, hfu) : hfu + mul_exact(IQ1M_DELTA, hdu);
        }
    }
}

template <int NT>
IQ1V_VNNI IQ1V_NOINLINE void iq1m_rows_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                         float* const* out, int nr, bool fma_final) {
    const __m512i zero = _mm512_setzero_si512(), one = _mm512_set1_epi8(1);
    const __m256i c_shifts = _mm256_setr_epi64x(0, 3, 6, 9);
    const __m256i c_mask7 = _mm256_set1_epi16(7);
    const __m256i c_one16 = _mm256_set1_epi16(1);
    const __m512i c_idx0 = _mm512_set_epi16(
        12,12,12,12,12,12,12,12, 8,8,8,8,8,8,8,8, 4,4,4,4,4,4,4,4, 0,0,0,0,0,0,0,0);
    const __m512i c_idx[4] = {
        c_idx0, _mm512_add_epi16(c_idx0, _mm512_set1_epi16(1)),
        _mm512_add_epi16(c_idx0, _mm512_set1_epi16(2)), _mm512_add_epi16(c_idx0, _mm512_set1_epi16(3))
    };

    int r = 0;
    if constexpr (NT <= 3) {
        for (; r + 1 < nr; r += 2) {
            const uint8_t* row0 = w + (size_t) r * rb;
            const uint8_t* row1 = row0 + rb;
            __m256 accf0[NT], accd0[NT], accf1[NT], accd1[NT];
            for (int t = 0; t < NT; ++t) accf0[t] = accd0[t] = accf1[t] = accd1[t] = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_m);
                const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq1_m);
                _mm_prefetch((const char*) b0 + 2048, _MM_HINT_T0);
                _mm_prefetch((const char*) b1 + 2048, _MM_HINT_T0);
                uint64_t sw0, sw1;
                std::memcpy(&sw0, b0 + 48, 8);
                std::memcpy(&sw1, b1 + 48, 8);
                const uint16_t dh0 = (uint16_t) (((sw0 >> 12) & 0x000f) | ((sw0 >> 24) & 0x00f0) | ((sw0 >> 36) & 0x0f00) | ((sw0 >> 48) & 0xf000));
                const uint16_t dh1 = (uint16_t) (((sw1 >> 12) & 0x000f) | ((sw1 >> 24) & 0x00f0) | ((sw1 >> 36) & 0x0f00) | ((sw1 >> 48) & 0xf000));
                __m256i sc0 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw0), c_shifts), c_mask7);
                sc0 = _mm256_add_epi16(_mm256_add_epi16(sc0, sc0), c_one16);
                __m256i sc1 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw1), c_shifts), c_mask7);
                sc1 = _mm256_add_epi16(_mm256_add_epi16(sc1, sc1), c_one16);
                const __m512i sc0_512 = _mm512_castsi256_si512(sc0);
                const __m512i sc1_512 = _mm512_castsi256_si512(sc1);

                __m512i a0[NT], ad0[NT], a1[NT], ad1[NT];
                for (int t = 0; t < NT; ++t) a0[t] = ad0[t] = a1[t] = ad1[t] = _mm512_setzero_si512();
                for (int j = 0; j < 4; ++j) {
                    __m512i yvs[NT], ypair[NT];
                    for (int t = 0; t < NT; ++t) {
                        yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                        ypair[t] = _mm512_maddubs_epi16(one, yvs[t]);
                    }
                    iq1m_step<NT>(b0, j, sc0_512, c_idx[j], zero, yvs, ypair, a0, ad0);
                    iq1m_step<NT>(b1, j, sc1_512, c_idx[j], zero, yvs, ypair, a1, ad1);
                }
                const float dx0 = h2f(dh0), dx1 = h2f(dh1);
                for (int t = 0; t < NT; ++t) {
                    const __m256 d0 = _mm256_set1_ps(y[t][i].d * dx0);
                    const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(a0[t]), _mm512_extracti64x4_epi64(a0[t], 1));
                    const __m256i sd0 = _mm256_add_epi32(_mm512_castsi512_si256(ad0[t]), _mm512_extracti64x4_epi64(ad0[t], 1));
                    accf0[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s0), accf0[t]);
                    accd0[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(sd0), accd0[t]);

                    const __m256 d1 = _mm256_set1_ps(y[t][i].d * dx1);
                    const __m256i s1 = _mm256_add_epi32(_mm512_castsi512_si256(a1[t]), _mm512_extracti64x4_epi64(a1[t], 1));
                    const __m256i sd1 = _mm256_add_epi32(_mm512_castsi512_si256(ad1[t]), _mm512_extracti64x4_epi64(ad1[t], 1));
                    accf1[t] = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(s1), accf1[t]);
                    accd1[t] = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(sd1), accd1[t]);
                }
            }
            for (int t = 0; t < NT; ++t) {
                const float hf0 = hsum_ggml(accf0[t]), hd0 = hsum_ggml(accd0[t]);
                const float hf1 = hsum_ggml(accf1[t]), hd1 = hsum_ggml(accd1[t]);
                out[t][r] = fma_final ? std::fma(IQ1M_DELTA, hd0, hf0) : hf0 + mul_exact(IQ1M_DELTA, hd0);
                out[t][r + 1] = fma_final ? std::fma(IQ1M_DELTA, hd1, hf1) : hf1 + mul_exact(IQ1M_DELTA, hd1);
            }
        }
    }
    for (; r < nr; ++r) {
        const uint8_t* row0 = w + (size_t) r * rb;
        __m256 accf0[NT], accd0[NT];
        for (int t = 0; t < NT; ++t) accf0[t] = accd0[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_m);
            _mm_prefetch((const char*) b0 + 2048, _MM_HINT_T0);
            uint64_t sw0;
            std::memcpy(&sw0, b0 + 48, 8);
            const uint16_t dh0 = (uint16_t) (((sw0 >> 12) & 0x000f) | ((sw0 >> 24) & 0x00f0) | ((sw0 >> 36) & 0x0f00) | ((sw0 >> 48) & 0xf000));
            __m256i sc0 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw0), c_shifts), c_mask7);
            sc0 = _mm256_add_epi16(_mm256_add_epi16(sc0, sc0), c_one16);
            const __m512i sc0_512 = _mm512_castsi256_si512(sc0);

            __m512i a0[NT], ad0[NT];
            for (int t = 0; t < NT; ++t) a0[t] = ad0[t] = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                __m512i yvs[NT], ypair[NT];
                for (int t = 0; t < NT; ++t) {
                    yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    ypair[t] = _mm512_maddubs_epi16(one, yvs[t]);
                }
                iq1m_step<NT>(b0, j, sc0_512, c_idx[j], zero, yvs, ypair, a0, ad0);
            }
            const float dx0 = h2f(dh0);
            for (int t = 0; t < NT; ++t) {
                const __m256 d0 = _mm256_set1_ps(y[t][i].d * dx0);
                const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(a0[t]), _mm512_extracti64x4_epi64(a0[t], 1));
                const __m256i sd0 = _mm256_add_epi32(_mm512_castsi512_si256(ad0[t]), _mm512_extracti64x4_epi64(ad0[t], 1));
                accf0[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s0), accf0[t]);
                accd0[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(sd0), accd0[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float hf0 = hsum_ggml(accf0[t]), hd0 = hsum_ggml(accd0[t]);
            out[t][r] = fma_final ? std::fma(IQ1M_DELTA, hd0, hf0) : hf0 + mul_exact(IQ1M_DELTA, hd0);
        }
    }
}

template <int NT>
void iq1m_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
               float* const* ff, int r0, int r1, float limit, bool fma_final) {
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) {
        gp[t] = gbuf[t];
        up_p[t] = ubuf[t];
    }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        const uint8_t* gptr = gate + (size_t) rb0 * rb;
        const uint8_t* uptr = up + (size_t) rb0 * rb;
        if constexpr (NT <= 3) {
            iq1m_fused_gu_tile<NT>(gptr, uptr, rb, nb, y, gp, up_p, nr, fma_final);
        } else {
            iq1m_rows_n<NT>(gptr, rb, nb, y, gp, nr, fma_final);
            iq1m_rows_n<NT>(uptr, rb, nb, y, up_p, nr, fma_final);
        }
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq1m_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1,
                 bool fma_final) {
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    iq1m_rows_n<NT>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0, fma_final);
}

// ============================================================================
// IQ2_XXS / IQ2_XS / IQ2_S: shared 2-bit packed {8, 25, 43} grid tables & vpermi2w lookup
// ============================================================================

struct Iq2Tabs {
    alignas(64) uint8_t bit[64];
    alignas(64) uint8_t sc[4][64];
    alignas(64) uint8_t fld[64];
    alignas(64) uint8_t gidx[64];
    alignas(64) uint64_t perm[4][8];
    constexpr Iq2Tabs() : bit(), sc(), fld(), gidx(), perm() {
        for (int b = 0; b < 64; ++b) {
            bit[b] = (uint8_t) (8 * ((b / 8) % 4) + b % 8);
            fld[b] = (uint8_t) ((b % 8) < 4 ? 32 + 7 * (b % 8) : 0);
        }
        for (int w = 0; w < 32; ++w) gidx[2 * w] = (uint8_t) (8 * (w / 4) + (w % 4));
        for (int p = 0; p < 4; ++p) {
            for (int b = 0; b < 64; ++b) sc[p][b] = (uint8_t) (8 * (2 * p + b / 32) + (b & 1));
            for (int k = 0; k < 4; ++k) perm[p][k] = (uint64_t) (2 * p);
            for (int k = 4; k < 8; ++k) perm[p][k] = (uint64_t) (2 * p + 1);
        }
    }
};
static constexpr Iq2Tabs kIq2Tabs{};

struct Iq2sTabs {
    alignas(64) uint16_t swi[4][32];
    alignas(64) uint16_t expand[4][32];
    alignas(64) uint64_t sperm[4][8];
    alignas(64) uint8_t sbit[64];
    alignas(64) uint8_t msctl[64];
    alignas(64) uint8_t qhb[64];
    alignas(64) int8_t oddnib[32];
    alignas(64) uint16_t qhs[32];
    alignas(64) uint16_t b6[32];
    alignas(64) uint16_t b7[32];
    alignas(64) uint16_t b8[32];
    alignas(64) uint16_t b9[32];
    constexpr Iq2sTabs() : swi(), expand(), sperm(), sbit(), msctl(), qhb(), oddnib(), qhs(), b6(), b7(), b8(), b9() {
        for (int p = 0; p < 4; ++p) {
            for (int w = 0; w < 32; ++w)
                swi[p][w] = (uint16_t) (2 * (2 * p + w / 16) + ((w % 16) >= 8 ? 1 : 0));
            for (int m = 0; m < 8; ++m) expand[p][4 * m] = (uint16_t) (8 * p + m);
            for (int k = 0; k < 8; ++k) sperm[p][k] = (uint64_t) p;
        }
        for (int b = 0; b < 64; ++b) {
            sbit[b] = (uint8_t) b;
            msctl[b] = (uint8_t) (2 * (b & 7));
            qhb[b] = (uint8_t) (b / 8);
        }
        for (int i = 0; i < 16; ++i) {
            const int par = ((i >> 0) ^ (i >> 1) ^ (i >> 2) ^ (i >> 3)) & 1;
            oddnib[i] = oddnib[16 + i] = par ? (int8_t) -128 : (int8_t) 0;
        }
        for (int w = 0; w < 32; ++w) {
            qhs[w] = (uint16_t) (8 - 2 * (w % 4));
            b6[w] = 0x0040u;
            b7[w] = 0x0080u;
            b8[w] = 0x0100u;
            b9[w] = 0x0200u;
        }
    }
};
static constexpr Iq2sTabs kIq2sTabs{};

// Every byte of iq2xxs_grid[256], iq2xs_grid[512], and iq2s_grid[1024] is in {8, 25, 43} -> pack each 8-byte entry
// as eight 2-bit codes in a uint16_t (512 B / 1 KB / 2 KB, L1D-resident), scalar-validated at runtime on first use.
template <int N>
struct Iq2GridCodes {
    alignas(64) uint16_t c[N];
    bool ok = true;
    explicit Iq2GridCodes(const uint64_t* grid) : c() {
        for (int i = 0; i < N; ++i) {
            uint16_t v = 0;
            for (int k = 0; k < 8; ++k) {
                const unsigned b = (unsigned) ((grid[i] >> (8 * k)) & 255u);
                unsigned code = 0u;
                if (b == 8u) code = 0u;
                else if (b == 25u) code = 1u;
                else if (b == 43u) code = 2u;
                else ok = false;
                v = (uint16_t) (v | (code << (2 * k)));
            }
            c[i] = v;
        }
    }
};
const Iq2GridCodes<256>& iq2xxs_codes() {
    static const Iq2GridCodes<256> tab(iq2xxs_grid);
    return tab;
}
const Iq2GridCodes<512>& iq2xs_codes() {
    static const Iq2GridCodes<512> tab(iq2xs_grid);
    return tab;
}
const Iq2GridCodes<1024>& iq2s_codes() {
    static const Iq2GridCodes<1024> tab(iq2s_grid);
    return tab;
}

// In-register L1D table lookups using vpermi2w (bits 0..5 select 1 of 64 words; bits 6..9 select via vptestmw/vpblendmw).
IQ1V_Z512 IQ1V_FI __m512i iq2_lookup256(const uint16_t* ctab, __m512i ix, __mmask32 m6, __mmask32 m7) {
    const __m512i p0 = _mm512_permutex2var_epi16(_mm512_load_si512(ctab + 0), ix, _mm512_load_si512(ctab + 32));
    const __m512i p1 = _mm512_permutex2var_epi16(_mm512_load_si512(ctab + 64), ix, _mm512_load_si512(ctab + 96));
    const __m512i q0 = _mm512_mask_blend_epi16(m6, p0, p1);
    const __m512i p2 = _mm512_permutex2var_epi16(_mm512_load_si512(ctab + 128), ix, _mm512_load_si512(ctab + 160));
    const __m512i p3 = _mm512_permutex2var_epi16(_mm512_load_si512(ctab + 192), ix, _mm512_load_si512(ctab + 224));
    const __m512i q1 = _mm512_mask_blend_epi16(m6, p2, p3);
    return _mm512_mask_blend_epi16(m7, q0, q1);
}
IQ1V_Z512 IQ1V_FI __m512i iq2xxs_lookup(const uint16_t* ctab, __m512i ix) {
    const __mmask32 m6 = _mm512_test_epi16_mask(ix, _mm512_load_si512(kIq2sTabs.b6));
    const __mmask32 m7 = _mm512_test_epi16_mask(ix, _mm512_load_si512(kIq2sTabs.b7));
    return iq2_lookup256(ctab, ix, m6, m7);
}
IQ1V_Z512 IQ1V_FI __m512i iq2_lookup512(const uint16_t* ctab, __m512i ix, __mmask32 m6, __mmask32 m7, __mmask32 m8) {
    const __m512i r0 = iq2_lookup256(ctab, ix, m6, m7);
    const __m512i r1 = iq2_lookup256(ctab + 256, ix, m6, m7);
    return _mm512_mask_blend_epi16(m8, r0, r1);
}
IQ1V_Z512 IQ1V_FI __m512i iq2xs_lookup(const uint16_t* ctab, __m512i qs) {
    const __mmask32 m6 = _mm512_test_epi16_mask(qs, _mm512_load_si512(kIq2sTabs.b6));
    const __mmask32 m7 = _mm512_test_epi16_mask(qs, _mm512_load_si512(kIq2sTabs.b7));
    const __mmask32 m8 = _mm512_test_epi16_mask(qs, _mm512_load_si512(kIq2sTabs.b8));
    return iq2_lookup512(ctab, qs, m6, m7, m8);
}
IQ1V_Z512 IQ1V_FI __m512i iq2s_lookup(const uint16_t* ctab, __m512i ix) {
    const __mmask32 m6 = _mm512_test_epi16_mask(ix, _mm512_load_si512(kIq2sTabs.b6));
    const __mmask32 m7 = _mm512_test_epi16_mask(ix, _mm512_load_si512(kIq2sTabs.b7));
    const __mmask32 m8 = _mm512_test_epi16_mask(ix, _mm512_load_si512(kIq2sTabs.b8));
    const __mmask32 m9 = _mm512_test_epi16_mask(ix, _mm512_load_si512(kIq2sTabs.b9));
    const __m512i lo = iq2_lookup512(ctab, ix, m6, m7, m8);
    const __m512i hi = iq2_lookup512(ctab + 512, ix, m6, m7, m8);
    return _mm512_mask_blend_epi16(m9, lo, hi);
}

template <int NT>
IQ1V_Z512 IQ1V_FI void iq2xxs_pair(__m512i C, int p, __m512i S, __m512i SC, __m512i msctl, __m512i three, __m512i lut,
                                   __m512i ctlb, __m512i zero, const block_q8_K* const* y, int i, __m512i* acc) {
    const __m512i cp = _mm512_permutexvar_epi16(_mm512_load_si512(kIq2sTabs.expand[p]), C);
    const __m512i g = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(msctl, cp), three));
    const __m512i Sp = _mm512_permutexvar_epi64(_mm512_load_si512(kIq2Tabs.perm[p]), S);
    const __mmask64 neg = _mm512_bitshuffle_epi64_mask(Sp, ctlb);
    const __m512i cv = _mm512_maskz_permutexvar_epi8(0x5555555555555555ull, _mm512_load_si512(kIq2Tabs.sc[p]), SC);
    for (int t = 0; t < NT; ++t) {
        const __m512i yv = _mm512_loadu_si512(y[t][i].qs + 64 * p);
        const __m512i d = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, neg, zero, yv));
        acc[t] = _mm512_dpwssd_epi32(acc[t], d, cv);
    }
}

IQ1V_Z512 IQ1V_FI void iq2xxs_prep(const uint8_t* qs, const uint16_t* ctab, __m512i ks0, __m512i ks1, __m512i& C,
                                   __m512i& S, __m512i& SC) {
    const __m512i R = _mm512_loadu_si512(qs);
    const __m512i ix = _mm512_maskz_permutexvar_epi8(0x5555555555555555ull, _mm512_load_si512(kIq2Tabs.gidx), R);
    C = iq2xxs_lookup(ctab, ix);
    S = _mm512_permutex2var_epi8(ks0, _mm512_multishift_epi64_epi8(_mm512_load_si512(kIq2Tabs.fld), R), ks1);
    SC = _mm512_or_si512(_mm512_srli_epi64(R, 59), _mm512_set1_epi64(1));
}

template <int NT>
IQ1V_Z512 IQ1V_NOINLINE void iq2xxs_rows_strided(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                                 float* const* out, int nr, const uint16_t* ctab) {
    const __m512i msctl = _mm512_load_si512(kIq2sTabs.msctl), ctlb = _mm512_load_si512(kIq2Tabs.bit);
    const __m512i three = _mm512_set1_epi8(3), lut = _mm512_set1_epi32(0x002b1908), zero = _mm512_setzero_si512();
    const __m512i ks0 = _mm512_loadu_si512(ksigns_iq2xs);
    const __m512i ks1 = _mm512_loadu_si512(ksigns_iq2xs + 64);
    constexpr size_t BB = sizeof(block_iq2_xxs);
    for (int rr = 0; rr < nr; ++rr) {
        const uint8_t* row = w + (size_t) rr * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* b = row + (size_t) bi * BB;
            __m512i C, S, SC;
            iq2xxs_prep(b + 2, ctab, ks0, ks1, C, S, SC);
            uint16_t dh;
            std::memcpy(&dh, b, 2);
            __m512i a[NT];
            for (int t = 0; t < NT; ++t) a[t] = _mm512_setzero_si512();
            for (int p = 0; p < 4; ++p) iq2xxs_pair<NT>(C, p, S, SC, msctl, three, lut, ctlb, zero, y, bi, a);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t) {
                const __m256i s = _mm256_add_epi32(_mm512_castsi512_si256(a[t]), _mm512_extracti64x4_epi64(a[t], 1));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][bi].d), _mm256_cvtepi32_ps(s), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            __m128 hr = _mm256_extractf128_ps(accf[t], 1);
            hr = _mm_add_ps(hr, _mm256_castps256_ps128(accf[t]));
            hr = _mm_add_ps(hr, _mm_movehl_ps(hr, hr));
            hr = _mm_add_ss(hr, _mm_movehdup_ps(hr));
            out[t][rr] = 0.125f * _mm_cvtss_f32(hr);
        }
    }
}

template <int NT>
IQ1V_Z512 IQ1V_NOINLINE void iq2xxs_rows_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                           float* const* out, int nr, const uint16_t* ctab) {
    const long long nbt = (long long) nr * nb;
    if (nbt <= 0) return;
    constexpr size_t BB = sizeof(block_iq2_xxs);
    if (rb != (size_t) nb * BB) {
        iq2xxs_rows_strided<NT>(w, rb, nb, y, out, nr, ctab);
        return;
    }
    const __m512i msctl = _mm512_load_si512(kIq2sTabs.msctl), ctlb = _mm512_load_si512(kIq2Tabs.bit);
    const __m512i three = _mm512_set1_epi8(3), lut = _mm512_set1_epi32(0x002b1908), zero = _mm512_setzero_si512();
    const __m512i ks0 = _mm512_loadu_si512(ksigns_iq2xs);
    const __m512i ks1 = _mm512_loadu_si512(ksigns_iq2xs + 64);
    const uint8_t* blk = w;
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    int i = 0, r = 0;
    if constexpr (NT <= 4) {
        // Software-pipeline code/sign/scale prep 1 block ahead across the contiguous row stream.
        __m512i nC, nS, nSC;
        iq2xxs_prep(blk + 2, ctab, ks0, ks1, nC, nS, nSC);
        for (long long b = 0; b < nbt; ++b, blk += BB) {
            _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
            _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
            const __m512i C = nC, S = nS, SC = nSC;
            const uint8_t* qs = blk + 2;
            iq2xxs_prep(b + 1 < nbt ? qs + BB : qs, ctab, ks0, ks1, nC, nS, nSC);
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            __m512i a[NT];
            for (int t = 0; t < NT; ++t) a[t] = _mm512_setzero_si512();
            // Keep p rolled so expand[p] / perm[p] / sc[p] stay indexed from L1D instead of spilling on MSVC.
            for (int p = 0; p < 4; ++p) iq2xxs_pair<NT>(C, p, S, SC, msctl, three, lut, ctlb, zero, y, i, a);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t) {
                const __m256i s = _mm256_add_epi32(_mm512_castsi512_si256(a[t]), _mm512_extracti64x4_epi64(a[t], 1));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(s), accf[t]);
            }
            if (++i == nb) {
                for (int t = 0; t < NT; ++t) {
                    __m128 hr = _mm256_extractf128_ps(accf[t], 1);
                    hr = _mm_add_ps(hr, _mm256_castps256_ps128(accf[t]));
                    hr = _mm_add_ps(hr, _mm_movehl_ps(hr, hr));
                    hr = _mm_add_ss(hr, _mm_movehdup_ps(hr));
                    out[t][r] = 0.125f * _mm_cvtss_f32(hr);
                    accf[t] = _mm256_setzero_ps();
                }
                i = 0;
                ++r;
            }
        }
    } else {
        // NT = 5, 6: keep C/S/SC non-pipelined to save 3 ZMMs and avoid ZMM stack spills.
        for (long long b = 0; b < nbt; ++b, blk += BB) {
            _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
            _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
            __m512i C, S, SC;
            iq2xxs_prep(blk + 2, ctab, ks0, ks1, C, S, SC);
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            __m512i a[NT];
            for (int t = 0; t < NT; ++t) a[t] = _mm512_setzero_si512();
            for (int p = 0; p < 4; ++p) iq2xxs_pair<NT>(C, p, S, SC, msctl, three, lut, ctlb, zero, y, i, a);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t) {
                const __m256i s = _mm256_add_epi32(_mm512_castsi512_si256(a[t]), _mm512_extracti64x4_epi64(a[t], 1));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(s), accf[t]);
            }
            if (++i == nb) {
                for (int t = 0; t < NT; ++t) {
                    __m128 hr = _mm256_extractf128_ps(accf[t], 1);
                    hr = _mm_add_ps(hr, _mm256_castps256_ps128(accf[t]));
                    hr = _mm_add_ps(hr, _mm_movehl_ps(hr, hr));
                    hr = _mm_add_ss(hr, _mm_movehdup_ps(hr));
                    out[t][r] = 0.125f * _mm_cvtss_f32(hr);
                    accf[t] = _mm256_setzero_ps();
                }
                i = 0;
                ++r;
            }
        }
    }
}

template <int NT>
void iq2xxs_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
                 float* const* ff, int r0, int r1, float limit, const uint16_t* ctab) {
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) {
        gp[t] = gbuf[t];
        up_p[t] = ubuf[t];
    }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        const uint8_t* gptr = gate + (size_t) rb0 * rb;
        const uint8_t* uptr = up + (size_t) rb0 * rb;
        iq2xxs_rows_n<NT>(gptr, rb, nb, y, gp, nr, ctab);
        iq2xxs_rows_n<NT>(uptr, rb, nb, y, up_p, nr, ctab);
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq2xxs_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                   int r1, const uint16_t* ctab) {
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    iq2xxs_rows_n<NT>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0, ctab);
}

// ============================================================================
// IQ2_XS and IQ2_S: AVX-512 VBMI+BITALG+VNNI bit-exact gate/up and down
// ============================================================================

static_assert(sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82, "ggml IQ2_XS / IQ2_S block sizes");

IQ1V_Z512 IQ1V_FI __m256i iq2_prep_scales(const uint8_t* sc8) {
    const __m128i s8 = _mm_loadl_epi64((const __m128i*) sc8);
    const __m128i k0f = _mm_set1_epi8(0x0F);
    __m128i lh = _mm_unpacklo_epi8(_mm_and_si128(s8, k0f), _mm_and_si128(_mm_srli_epi16(s8, 4), k0f));
    lh = _mm_or_si128(_mm_add_epi8(lh, lh), _mm_set1_epi8(1));
    return _mm256_cvtepu8_epi16(lh);   // word 2*c: lo 2*s+1, word 2*c+1: hi 2*s+1
}

IQ1V_Z512 IQ1V_FI void iq2xs_prep(const uint8_t* blk, const uint16_t* ctab, __m512i& C, __m256i& S, __m256i& Z) {
    const __m512i qs = _mm512_loadu_si512((const void*) (blk + 2));
    C = iq2xs_lookup(ctab, qs);
    // 32 7-bit sign indices -> ksigns_iq2xs via nibble parity lookup (bit 7 = odd parity of bits 0..6).
    const __m256i sidx = _mm512_cvtepi16_epi8(_mm512_srli_epi16(qs, 9));
    const __m256i x = _mm256_and_si256(_mm256_xor_si256(sidx, _mm256_srli_epi16(sidx, 4)), _mm256_set1_epi8(0x0F));
    S = _mm256_or_si256(sidx, _mm256_shuffle_epi8(_mm256_load_si256((const __m256i*) kIq2sTabs.oddnib), x));
    Z = iq2_prep_scales(blk + 66);
}

template <int NT>
IQ1V_Z512 IQ1V_FI void iq2xs_accum_block(const uint8_t* blk, __m512i C, __m256i S, __m256i Z, __m512i msctl,
                                         __m512i three, __m512i lut, __m512i sbit, __m512i zero,
                                         const block_q8_K* const* y, int bi, __m256* accf) {
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    __m512i a[NT];
    for (int t = 0; t < NT; ++t) a[t] = _mm512_setzero_si512();
    for (int p = 0; p < 4; ++p) {
        const __m512i cp = _mm512_permutexvar_epi16(_mm512_load_si512(kIq2sTabs.expand[p]), C);
        const __m512i g = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(msctl, cp), three));
        const __m512i Sp = _mm512_permutexvar_epi64(_mm512_load_si512(kIq2sTabs.sperm[p]), _mm512_castsi256_si512(S));
        const __mmask64 neg = _mm512_bitshuffle_epi64_mask(Sp, sbit);
        const __m512i cv = _mm512_permutexvar_epi16(_mm512_load_si512(kIq2sTabs.swi[p]), _mm512_castsi256_si512(Z));
        for (int t = 0; t < NT; ++t) {
            const __m512i yv = _mm512_loadu_si512((const void*) (y[t][bi].qs + 64 * p));
            const __m512i d = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, neg, zero, yv));
            a[t] = _mm512_dpwssd_epi32(a[t], d, cv);
        }
    }
    const float dx = h2f(dh);
    for (int t = 0; t < NT; ++t) {
        const __m256i s = _mm256_add_epi32(_mm512_castsi512_si256(a[t]), _mm512_extracti64x4_epi64(a[t], 1));
        accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][bi].d), _mm256_cvtepi32_ps(s), accf[t]);
    }
}

template <int NT>
IQ1V_Z512 IQ1V_NOINLINE void iq2xs_rows_strided(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                                float* const* out, int nr, const uint16_t* ctab) {
    const __m512i msctl = _mm512_load_si512(kIq2sTabs.msctl), sbit = _mm512_load_si512(kIq2sTabs.sbit);
    const __m512i three = _mm512_set1_epi8(3), lut = _mm512_set1_epi32(0x002b1908), zero = _mm512_setzero_si512();
    constexpr size_t BB = sizeof(block_iq2_xs);
    for (int rr = 0; rr < nr; ++rr) {
        const uint8_t* row = w + (size_t) rr * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* b = row + (size_t) bi * BB;
            __m512i C;
            __m256i S, Z;
            iq2xs_prep(b, ctab, C, S, Z);
            iq2xs_accum_block<NT>(b, C, S, Z, msctl, three, lut, sbit, zero, y, bi, accf);
        }
        for (int t = 0; t < NT; ++t) out[t][rr] = 0.125f * hsum_ggml(accf[t]);
    }
}

template <int NT>
IQ1V_Z512 IQ1V_NOINLINE void iq2xs_rows_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                          float* const* out, int nr, const uint16_t* ctab) {
    const long long nbt = (long long) nr * nb;
    if (nbt <= 0) return;
    constexpr size_t BB = sizeof(block_iq2_xs);
    if (rb != (size_t) nb * BB) {
        iq2xs_rows_strided<NT>(w, rb, nb, y, out, nr, ctab);
        return;
    }
    const __m512i msctl = _mm512_load_si512(kIq2sTabs.msctl), sbit = _mm512_load_si512(kIq2sTabs.sbit);
    const __m512i three = _mm512_set1_epi8(3), lut = _mm512_set1_epi32(0x002b1908), zero = _mm512_setzero_si512();
    const uint8_t* blk = w;
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    int i = 0, r = 0;
    if constexpr (NT <= 4) {
        __m512i nC;
        __m256i nS, nZ;
        iq2xs_prep(blk, ctab, nC, nS, nZ);
        for (long long b = 0; b < nbt; ++b, blk += BB) {
            _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
            _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
            const __m512i C = nC;
            const __m256i S = nS, Z = nZ;
            iq2xs_prep(b + 1 < nbt ? blk + BB : blk, ctab, nC, nS, nZ);
            iq2xs_accum_block<NT>(blk, C, S, Z, msctl, three, lut, sbit, zero, y, i, accf);
            if (++i == nb) {
                for (int t = 0; t < NT; ++t) {
                    out[t][r] = 0.125f * hsum_ggml(accf[t]);
                    accf[t] = _mm256_setzero_ps();
                }
                i = 0;
                ++r;
            }
        }
    } else {
        for (long long b = 0; b < nbt; ++b, blk += BB) {
            _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
            _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
            __m512i C;
            __m256i S, Z;
            iq2xs_prep(blk, ctab, C, S, Z);
            iq2xs_accum_block<NT>(blk, C, S, Z, msctl, three, lut, sbit, zero, y, i, accf);
            if (++i == nb) {
                for (int t = 0; t < NT; ++t) {
                    out[t][r] = 0.125f * hsum_ggml(accf[t]);
                    accf[t] = _mm256_setzero_ps();
                }
                i = 0;
                ++r;
            }
        }
    }
}

template <int NT>
void iq2xs_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
                float* const* ff, int r0, int r1, float limit, const uint16_t* ctab) {
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) {
        gp[t] = gbuf[t];
        up_p[t] = ubuf[t];
    }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        iq2xs_rows_n<NT>(gate + (size_t) rb0 * rb, rb, nb, y, gp, nr, ctab);
        iq2xs_rows_n<NT>(up + (size_t) rb0 * rb, rb, nb, y, up_p, nr, ctab);
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq2xs_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1,
                  const uint16_t* ctab) {
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    iq2xs_rows_n<NT>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0, ctab);
}

// IQ2_S: build all 32 10-bit indices in AVX-512, look up 2 KB uint16_t[1024] code table via 16 vpermi2w,
// kmovq sign masks straight from blk+34, F16C h2f, vpdpwssd.
IQ1V_Z512 IQ1V_FI void iq2s_prep(const uint8_t* blk, const uint16_t* ctab, __m512i& C, __m256i& Z) {
    const __m512i ql = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (blk + 2)));
    const __m512i qh8 = _mm512_castsi128_si512(_mm_loadl_epi64((const __m128i*) (blk + 66)));
    const __m512i qh_rep =
        _mm512_maskz_permutexvar_epi8(0x5555555555555555ull, _mm512_load_si512(kIq2sTabs.qhb), qh8);
    const __m512i qh_sh = _mm512_sllv_epi16(qh_rep, _mm512_load_si512(kIq2sTabs.qhs));
    const __m512i ix = _mm512_or_si512(ql, _mm512_and_si512(qh_sh, _mm512_set1_epi16(0x0300)));
    C = iq2s_lookup(ctab, ix);
    Z = iq2_prep_scales(blk + 74);
}

template <int NT>
IQ1V_Z512 IQ1V_FI void iq2s_accum_block(const uint8_t* blk, __m512i C, __m256i Z, __m512i msctl, __m512i three,
                                        __m512i lut, __m512i zero, const block_q8_K* const* y, int bi, __m256* accf) {
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    __m512i a[NT];
    for (int t = 0; t < NT; ++t) a[t] = _mm512_setzero_si512();
    const __m512i Z512 = _mm512_castsi256_si512(Z);
    for (int p = 0; p < 4; ++p) {
        const __m512i cp = _mm512_permutexvar_epi16(_mm512_load_si512(kIq2sTabs.expand[p]), C);
        const __m512i g = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(msctl, cp), three));
        uint64_t sb;
        std::memcpy(&sb, blk + 34 + 8 * p, 8);
        const __mmask64 neg = _cvtu64_mask64(sb);
        const __m512i cv = _mm512_permutexvar_epi16(_mm512_load_si512(kIq2sTabs.swi[p]), Z512);
        for (int t = 0; t < NT; ++t) {
            const __m512i yv = _mm512_loadu_si512((const void*) (y[t][bi].qs + 64 * p));
            const __m512i d = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, neg, zero, yv));
            a[t] = _mm512_dpwssd_epi32(a[t], d, cv);
        }
    }
    const float dx = h2f(dh);
    for (int t = 0; t < NT; ++t) {
        const __m256i s = _mm256_add_epi32(_mm512_castsi512_si256(a[t]), _mm512_extracti64x4_epi64(a[t], 1));
        accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][bi].d), _mm256_cvtepi32_ps(s), accf[t]);
    }
}

template <int NT>
IQ1V_Z512 IQ1V_NOINLINE void iq2s_rows_strided(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                               float* const* out, int nr, const uint16_t* ctab) {
    const __m512i msctl = _mm512_load_si512(kIq2sTabs.msctl);
    const __m512i three = _mm512_set1_epi8(3), lut = _mm512_set1_epi32(0x002b1908), zero = _mm512_setzero_si512();
    constexpr size_t BB = sizeof(block_iq2_s);
    for (int rr = 0; rr < nr; ++rr) {
        const uint8_t* row = w + (size_t) rr * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* b = row + (size_t) bi * BB;
            __m512i C;
            __m256i Z;
            iq2s_prep(b, ctab, C, Z);
            iq2s_accum_block<NT>(b, C, Z, msctl, three, lut, zero, y, bi, accf);
        }
        for (int t = 0; t < NT; ++t) out[t][rr] = 0.125f * hsum_ggml(accf[t]);
    }
}

template <int NT>
IQ1V_Z512 IQ1V_NOINLINE void iq2s_rows_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                         float* const* out, int nr, const uint16_t* ctab) {
    const long long nbt = (long long) nr * nb;
    if (nbt <= 0) return;
    constexpr size_t BB = sizeof(block_iq2_s);
    if (rb != (size_t) nb * BB) {
        iq2s_rows_strided<NT>(w, rb, nb, y, out, nr, ctab);
        return;
    }
    const __m512i msctl = _mm512_load_si512(kIq2sTabs.msctl);
    const __m512i three = _mm512_set1_epi8(3), lut = _mm512_set1_epi32(0x002b1908), zero = _mm512_setzero_si512();
    const uint8_t* blk = w;
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    int i = 0, r = 0;
    if constexpr (NT <= 4) {
        __m512i nC;
        __m256i nZ;
        iq2s_prep(blk, ctab, nC, nZ);
        for (long long b = 0; b < nbt; ++b, blk += BB) {
            _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
            _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
            const __m512i C = nC;
            const __m256i Z = nZ;
            iq2s_prep(b + 1 < nbt ? blk + BB : blk, ctab, nC, nZ);
            iq2s_accum_block<NT>(blk, C, Z, msctl, three, lut, zero, y, i, accf);
            if (++i == nb) {
                for (int t = 0; t < NT; ++t) {
                    out[t][r] = 0.125f * hsum_ggml(accf[t]);
                    accf[t] = _mm256_setzero_ps();
                }
                i = 0;
                ++r;
            }
        }
    } else {
        for (long long b = 0; b < nbt; ++b, blk += BB) {
            _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
            _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
            __m512i C;
            __m256i Z;
            iq2s_prep(blk, ctab, C, Z);
            iq2s_accum_block<NT>(blk, C, Z, msctl, three, lut, zero, y, i, accf);
            if (++i == nb) {
                for (int t = 0; t < NT; ++t) {
                    out[t][r] = 0.125f * hsum_ggml(accf[t]);
                    accf[t] = _mm256_setzero_ps();
                }
                i = 0;
                ++r;
            }
        }
    }
}

template <int NT>
void iq2s_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
               float* const* ff, int r0, int r1, float limit, const uint16_t* ctab) {
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) {
        gp[t] = gbuf[t];
        up_p[t] = ubuf[t];
    }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        iq2s_rows_n<NT>(gate + (size_t) rb0 * rb, rb, nb, y, gp, nr, ctab);
        iq2s_rows_n<NT>(up + (size_t) rb0 * rb, rb, nb, y, up_p, nr, ctab);
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq2s_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1,
                 const uint16_t* ctab) {
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    iq2s_rows_n<NT>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0, ctab);
}

}  // namespace

bool vnni_ok() { return true; }
bool z512_ok() { return true; }
bool iq2xxs_ok() { return iq2xxs_codes().ok; }
bool iq2xs_ok() { return iq2xs_codes().ok; }
bool iq2s_ok() { return iq2s_codes().ok; }

void iq1s_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                  float* const* ff, int r0, int r1, float limit, int fma_mode) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq1s_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            case 5: iq1s_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            case 4: iq1s_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            case 3: iq1s_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            case 2: iq1s_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            default: iq1s_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
        }
        t0 += c;
    }
}

void iq1s_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1,
               int fma_mode) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq1s_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            case 5: iq1s_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            case 4: iq1s_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            case 3: iq1s_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            case 2: iq1s_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            default: iq1s_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
        }
        t0 += c;
    }
}

void iq1m_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                  float* const* ff, int r0, int r1, float limit, bool fma_final) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq1m_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            case 5: iq1m_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            case 4: iq1m_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            case 3: iq1m_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            case 2: iq1m_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            default: iq1m_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
        }
        t0 += c;
    }
}

void iq1m_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1,
               bool fma_final) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq1m_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            case 5: iq1m_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            case 4: iq1m_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            case 3: iq1m_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            case 2: iq1m_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            default: iq1m_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
        }
        t0 += c;
    }
}

void iq2xxs_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    const uint16_t* ctab = iq2xxs_codes().c;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq2xxs_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            case 5: iq2xxs_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            case 4: iq2xxs_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            case 3: iq2xxs_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            case 2: iq2xxs_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            default: iq2xxs_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
        }
        t0 += c;
    }
}

void iq2xxs_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0,
                 int r1) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    const uint16_t* ctab = iq2xxs_codes().c;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq2xxs_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            case 5: iq2xxs_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            case 4: iq2xxs_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            case 3: iq2xxs_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            case 2: iq2xxs_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            default: iq2xxs_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
        }
        t0 += c;
    }
}

void iq2xs_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1, float limit) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    const uint16_t* ctab = iq2xs_codes().c;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq2xs_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            case 5: iq2xs_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            case 4: iq2xs_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            case 3: iq2xs_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            case 2: iq2xs_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            default: iq2xs_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
        }
        t0 += c;
    }
}

void iq2xs_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    const uint16_t* ctab = iq2xs_codes().c;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq2xs_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            case 5: iq2xs_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            case 4: iq2xs_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            case 3: iq2xs_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            case 2: iq2xs_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            default: iq2xs_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
        }
        t0 += c;
    }
}

void iq2s_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                  float* const* ff, int r0, int r1, float limit) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    const uint16_t* ctab = iq2s_codes().c;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq2s_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            case 5: iq2s_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            case 4: iq2s_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            case 3: iq2s_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            case 2: iq2s_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
            default: iq2s_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, ctab); break;
        }
        t0 += c;
    }
}

void iq2s_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    const uint16_t* ctab = iq2s_codes().c;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq2s_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            case 5: iq2s_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            case 4: iq2s_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            case 3: iq2s_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            case 2: iq2s_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
            default: iq2s_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1, ctab); break;
        }
        t0 += c;
    }
}

}  // namespace maya::kernels::cpu::iq1v

#else
namespace maya::kernels::cpu::iq1v {
bool vnni_ok() { return false; }
bool z512_ok() { return false; }
bool iq2xxs_ok() { return false; }
bool iq2xs_ok() { return false; }
bool iq2s_ok() { return false; }
void iq1s_gate_up(const uint8_t*, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, float, int) {}
void iq1s_down(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, int) {}
void iq1m_gate_up(const uint8_t*, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, float, bool) {}
void iq1m_down(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, bool) {}
void iq2xxs_gate_up(const uint8_t*, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, float) {}
void iq2xxs_down(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
void iq2xs_gate_up(const uint8_t*, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, float) {}
void iq2xs_down(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
void iq2s_gate_up(const uint8_t*, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, float) {}
void iq2s_down(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
}  // namespace maya::kernels::cpu::iq1v
#endif
