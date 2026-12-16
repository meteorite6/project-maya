// src/ds4/ds4_pcie.cuh - the decode path's PCIe lane on the device (see ds4_pcie.hpp): the GPU pulls the experts the
// host read into pinned memory into its staging slots itself (as GLM's moe_fetch_kernel does) - the host only reads and
// writes flags, never calls the GPU's API while the device waits on it (a thread that enqueues the layers can be
// blocked in the driver until the device moves on, and with it every other thread's call).  Included by ds4_model.cu
// alone (its one translation unit), and the tests.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <cuda_runtime.h>
#if defined(_MSC_VER) && !defined(__CUDA_ARCH__)
#include <intrin.h>
#endif
#if defined(_WIN32) && !defined(__CUDA_ARCH__)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ds4_pdl.cuh"   // (raw_launch / the graphs hook: the lane's pulls journal like every launch)

namespace maya::ds4::pcie {

/// A request's pull (host-mapped, a ring of them by seq): `seq` once src is set; src[i] the device address of pick i's
/// expert in pinned memory (0: not streamed), laid out as its blob (gate, up, down at the layer's offsets);
/// ready[i][r] == seq once its matrix r is read (bad[i]: a read failed - the pick is left out, its weight lost); done ==
/// seq once the device pulled every one (the host times the stream lane by it).
constexpr int kPullEnt = 16 * 8;   // a window's entries (kWin tokens x 8 picks)
constexpr int kSlots = 16;          // a pull's streamed experts at most (a window's; a token's: its picks)
struct Pull {
    unsigned seq;
    unsigned done;
    unsigned pad[2];   // pad[0]: pre_ready bitmask; pad[1]: skip_copy bitmask (dst[i] already holds complete expert in VRAM)
    unsigned long long src[kSlots];
    unsigned ready[kSlots][4];
    unsigned bad[kSlots];
    unsigned long long mat[kSlots][3];   // (0: src + the matrix's offset) pick i's matrix r where it lies - pulled in place
    signed char ent[kPullEnt];      // (a verify window) entry t * 8 + i's slot when its expert streams, else -1
    unsigned long long t_beg, t_end;   // the device's clock (ns) when it saw the pull, when its last block was done
    unsigned long long dst[kSlots];    // (0: its staging slot) where pick i lands - a recent slot it then stays in
};
// the fetch kernel's device flags and cached Pull metadata (all in dflag [kPullFlags]):
//   [0]                         : pull seq published by block 0
//   [1 .. 3*kSlots]             : per-(slot, matrix) ready seq (or ~seq on bad)
//   [kPullCnt]                  : blocks-done counter (the last block resets to 0 and sets Pull::done)
//   [kPullPre]                  : pre_ready bitmask mirrored from Pull::pad[0]
//   [kPullSkip]                 : skip_copy bitmask mirrored from Pull::pad[1] (already-landed VRAM prefetch slots)
//   [kPullDone]                 : GPU-local done seq written right before Pull::done (zero-PCIe gate for prefetch SM)
//   [kPullPost]                 : GPU-local post-expert seq written via stream_flag_set (when DS4_PCIE_AHEAD_GATE=post)
//   [kPullMeta .. kPullFlags-1] : even-aligned 64-bit pointer cache copied once by block 0 from host Pull:
//                                 src[kSlots], mat[kSlots][3], dst[kSlots] (5 * kSlots uint64 = 10 * kSlots uint32)
constexpr int kPullCnt = 1 + kSlots * 3;
constexpr int kPullPre = kPullCnt + 1;
constexpr int kPullSkip = kPullCnt + 2;
constexpr int kPullDone = kPullCnt + 3;
constexpr int kPullPost = kPullCnt + 4;
constexpr int kPullMeta = (kPullPost + 2) & ~1;
constexpr int kPullMetaU64 = kSlots * 5;
constexpr int kPullFlags = kPullMeta + kPullMetaU64 * 2;
static_assert(kPullMeta > kPullPost && (kPullMeta & 1) == 0, "kPullMeta must follow kPullPost and be 8B-aligned");

/// A layer's matrices in its blob: offsets and bytes (each a multiple of 16 when rounded up: the slots' matrices start
/// 256-aligned, the copy may run into the padding after one)
struct Mats {
    size_t off[3], bytes[3];
};

// the device's clock in ns (NVIDIA's globaltimer; HIP's wall clock, 100 MHz on gfx11/gfx12); 0 on other AMD GPUs,
// whose wall clock may tick at another rate - the host then times the pull itself
__device__ __forceinline__ unsigned long long pull_clock() {
#if !defined(MAYA_USE_HIP)
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#elif defined(__GFX11__) || defined(__GFX12__)
    return (unsigned long long) wall_clock64() * 10ull;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void pull_nap_backoff(unsigned& ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(ns);
    if (ns < 500u) ns = ns < 250u ? ns * 2u : 500u;
#else
    (void) ns;
#endif
}

__device__ __forceinline__ uint4 pull_ld_u4(const uint4* __restrict__ p) {
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ void pull_st_u4(uint4* __restrict__ p, uint4 v) {
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    __stcs(p, v);
#else
    *p = v;
#endif
}

// grid: up to one block a multiprocessor.  Block 0 polls the host's flags and caches Pull's pointer metadata once into
// dflag [kPullMeta..] (the other blocks wait on device copies in dflag [kPullFlags] - so the link is not flooded with
// polls or per-block volatile host reads); slots marked in Pull::pad[0] (pre_ready) skip per-matrix ready polls,
// system fences, and cross-SM barriers entirely.  Each streamed pick's matrices, each once read, are copied from pinned
// memory into its slot (vram + i stride; copy 0: the kernels read them where they lie - an integrated GPU); then pick
// i's slot into plan2[i] (the second gate / up's plan: the streamed picks alone) and plan[i] (the down pass and the sum
// take a streamed expert as a VRAM one); the last block to finish sets the pull's done
template <int kNT, bool kStcs>
__global__ void __launch_bounds__(kNT) stream_fetch_kernel(Pull* p, unsigned seq, unsigned* dflag, uint8_t* vram,
                                                           size_t stride, Mats m, int copy, unsigned long long* plan,
                                                           unsigned long long* plan2, int k, unsigned long long* wplan,
                                                           int went) {
    static_assert(kNT >= kSlots && (kNT % 32) == 0, "stream_fetch_kernel kNT must be a warp multiple >= kSlots");
    __shared__ unsigned long long s_src[kSlots], s_mat[kSlots][3], s_dst[kSlots];
    __shared__ unsigned s_bad[kSlots];
    __shared__ unsigned s_pre, s_skip;
    const int tid = threadIdx.x;
    volatile const Pull* vp = (volatile const Pull*) p;
    volatile unsigned* df = dflag;
    if (blockIdx.x == 0) {
        if (tid == 0) {
            unsigned ns = 100u;
            while (vp->seq != seq) pull_nap_backoff(ns);
            __threadfence_system();
            ((volatile Pull*) p)->t_beg = pull_clock();
            const unsigned pre = vp->pad[0];
            const unsigned skip = vp->pad[1];
            s_pre = pre;
            s_skip = skip;
            df[kPullPre] = pre;
            df[kPullSkip] = skip;
        }
        __syncthreads();
        if (tid < kSlots) {
            volatile unsigned long long* dm = (volatile unsigned long long*) (dflag + kPullMeta);
            const unsigned long long src = tid < k ? vp->src[tid] : 0ull;
            s_src[tid] = src;
            dm[tid] = src;
            for (int r = 0; r < 3; ++r) {
                const unsigned long long mt = tid < k ? vp->mat[tid][r] : 0ull;
                s_mat[tid][r] = mt;
                dm[(1 + r) * kSlots + tid] = mt;
            }
            const unsigned long long ds =
                tid < k && vp->dst[tid] != 0ull ? vp->dst[tid] : (unsigned long long) (vram + (size_t) tid * stride);
            s_dst[tid] = ds;
            dm[4 * kSlots + tid] = ds;
            s_bad[tid] = 0u;
            __threadfence();   // publish dm[], df[kPullPre], and df[kPullSkip] to GPU scope before df[0] = seq
        }
        __syncthreads();
        if (tid == 0) {
            df[0] = seq;
            __threadfence();
        }
    } else {
        if (tid == 0) {
            unsigned ns = 100u;
            while (df[0] != seq) pull_nap_backoff(ns);
            __threadfence();
            s_pre = df[kPullPre];
            s_skip = df[kPullSkip];
        }
        __syncthreads();
        if (tid < kSlots) {
            volatile const unsigned long long* dm = (volatile const unsigned long long*) (dflag + kPullMeta);
            s_src[tid] = dm[tid];
            for (int r = 0; r < 3; ++r) s_mat[tid][r] = dm[(1 + r) * kSlots + tid];
            s_dst[tid] = dm[4 * kSlots + tid];
            s_bad[tid] = 0u;
        }
    }
    __syncthreads();
    const unsigned pre_mask = s_pre;
    const unsigned skip_mask = s_skip;
    const size_t step = (size_t) gridDim.x * blockDim.x;
    const size_t j0 = (size_t) blockIdx.x * blockDim.x + tid;
    for (int i = 0; i < k; ++i) {
        if (s_src[i] == 0ull || ((skip_mask >> i) & 1u) != 0u) continue;
        const bool pre_i = ((pre_mask >> i) & 1u) != 0u;
        for (int r = 0; r < 3; ++r) {
            if (!pre_i) {
                const int f = 1 + 3 * i + r;
                if (tid == 0) {
                    unsigned ns = 100u;
                    if (blockIdx.x == 0) {
                        while (vp->ready[i][r] != seq) pull_nap_backoff(ns);
                        __threadfence_system();
                        df[f] = vp->bad[i] != 0u ? ~seq : seq;   // (a failed read: ~seq - no other request's seq soon)
                        __threadfence();
                    } else {
                        while (df[f] != seq && df[f] != ~seq) pull_nap_backoff(ns);
                        __threadfence();
                    }
                    if (df[f] != seq) s_bad[i] = 1u;
                }
                __syncthreads();
            }
            if (s_bad[i] || !copy) continue;
            const uint4* __restrict__ src = (const uint4*) (s_mat[i][r] != 0ull ? s_mat[i][r] : s_src[i] + m.off[r]);
            uint4* __restrict__ dst = (uint4*) (s_dst[i] + m.off[r]);
            const size_t n16 = (m.bytes[r] + 15) / 16;
            size_t j = j0;
#pragma unroll 1
            for (; j + 3 * step < n16; j += 4 * step) {
                const uint4 v0 = pull_ld_u4(src + j);
                const uint4 v1 = pull_ld_u4(src + j + step);
                const uint4 v2 = pull_ld_u4(src + j + 2 * step);
                const uint4 v3 = pull_ld_u4(src + j + 3 * step);
                if constexpr (kStcs) {
                    pull_st_u4(dst + j, v0);
                    pull_st_u4(dst + j + step, v1);
                    pull_st_u4(dst + j + 2 * step, v2);
                    pull_st_u4(dst + j + 3 * step, v3);
                } else {
                    dst[j] = v0;
                    dst[j + step] = v1;
                    dst[j + 2 * step] = v2;
                    dst[j + 3 * step] = v3;
                }
            }
#pragma unroll 1
            for (; j < n16; j += step) {
                const uint4 v = pull_ld_u4(src + j);
                if constexpr (kStcs) pull_st_u4(dst + j, v);
                else dst[j] = v;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&dflag[kPullCnt], 1u) == gridDim.x - 1) {
            dflag[kPullCnt] = 0u;
            ((volatile Pull*) p)->t_end = pull_clock();
            df[kPullDone] = seq;
            __threadfence_system();
            ((volatile Pull*) p)->done = seq;
            __threadfence_system();
        }
    }
    if (blockIdx.x == 0 && tid < k && wplan == nullptr) {
        const bool sk = ((skip_mask >> tid) & 1u) != 0u;
        const unsigned long long d = s_src[tid] == 0ull || s_bad[tid] ? 0ull : (copy || sk) ? s_dst[tid] : s_src[tid];
        plan2[tid] = d;
        if (d != 0ull) plan[tid] = d;
    }
    // (a verify window) each entry whose expert streamed: its slot into the window's plan - the grouping that follows
    // takes it as a VRAM expert (a failed read: the entry stays the CPU lane's, which left it out - the token goes
    // without it, as a token does)
    if (blockIdx.x == 0 && wplan != nullptr)
        for (int e = tid; e < went; e += blockDim.x) {
            const int i = vp->ent[e];
            const unsigned long long d = (i < 0 || i >= k || s_src[i] == 0ull || s_bad[i])
                                             ? 0ull
                                             : ((copy || ((skip_mask >> i) & 1u) != 0u) ? s_dst[i] : s_src[i]);
            if (plan2 != nullptr) plan2[e] = d;
            if (d != 0ull) wplan[e] = d;
        }
}

inline void stream_fetch(Pull* p, unsigned seq, unsigned* dflag, uint8_t* vram, size_t stride, const Mats& m,
                         bool copy, unsigned long long* plan, unsigned long long* plan2, int k, int blocks,
                         cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p - the pull's ring slot - and its seq)
    raw_launch(stream_fetch_kernel<256, false>, blocks, 256, 0, s, p, seq, dflag, vram, stride, m, copy ? 1 : 0, plan,
               plan2, k, (unsigned long long*) nullptr, 0);
}
// (a verify window of T tokens) the streamed experts pulled as above, then their entries' slots into its plan
// (and, when wplan2 is non-null, into wplan2[0 .. T * 8 - 1] with 0 for non-streamed entries).  Defaults match
// stream_fetch_kernel<256, false> with 0 dynamic SMEM; `DS4_WIN_VRAM_FIRST=2` may select 64/128/256 threads,
// `__stcs` stores, and pre-validated `dyn_smem` for exclusive SM isolation.
inline void stream_fetch_win(Pull* p, unsigned seq, unsigned* dflag, uint8_t* vram, size_t stride, const Mats& m,
                             bool copy, unsigned long long* wplan, int T, int blocks, cudaStream_t s,
                             unsigned long long* wplan2 = nullptr, int threads = 256, bool stcs = false,
                             size_t dyn_smem = 0) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p - the pull's ring slot - and its seq)
#define DS4_SFW_LAUNCH(NT, ST)                                                                                     \
    raw_launch(stream_fetch_kernel<(NT), (ST)>, blocks, (NT), dyn_smem, s, p, seq, dflag, vram, stride, m,         \
               copy ? 1 : 0, (unsigned long long*) nullptr, wplan2, kSlots, wplan, T * 8)
    if (threads <= 64) {
        if (stcs) DS4_SFW_LAUNCH(64, true);
        else DS4_SFW_LAUNCH(64, false);
    } else if (threads <= 128) {
        if (stcs) DS4_SFW_LAUNCH(128, true);
        else DS4_SFW_LAUNCH(128, false);
    } else {
        if (stcs) DS4_SFW_LAUNCH(256, true);
        else DS4_SFW_LAUNCH(256, false);
    }
#undef DS4_SFW_LAUNCH
}
inline int stream_fetch_variant_idx(int threads, bool stcs) {
    return (threads <= 64 ? 0 : (threads <= 128 ? 1 : 2)) * 2 + (stcs ? 1 : 0);
}
inline std::atomic<int>& stream_fetch_excl_slot(int vi, int dev) {
    static std::atomic<int> smem[6][64]{};
    return smem[vi][dev];
}
/// Return the pre-validated exclusive-SM dynamic SMEM size (bytes) cached by `stream_fetch_warmup` for
/// `(dev, threads, stcs)`, or 0 if disabled/unavailable/HIP (lock-free, zero CUDA API calls during decode).
inline size_t stream_fetch_excl_smem(int dev, int threads, bool stcs) {
#if !defined(MAYA_USE_HIP)
    if (dev < 0 || dev >= 64) return 0;
    const int v = stream_fetch_excl_slot(stream_fetch_variant_idx(threads, stcs), dev).load(std::memory_order_acquire);
    return v > 0 ? (size_t) v : 0;
#else
    (void) dev;
    (void) threads;
    (void) stcs;
    return 0;
#endif
}
template <int kNT, bool kStcs>
inline size_t stream_fetch_warmup_t(cudaStream_t s, bool want_excl_sm) {
#if !defined(MAYA_USE_HIP)
    static std::atomic<signed char> done[64]{};   // bit 0: warmed+carved, bit 1: excl_sm configured
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    const signed char cur_mask = done[dev].load(std::memory_order_acquire);
    const signed char need_mask = want_excl_sm ? (signed char) 3 : (signed char) 1;
    if ((cur_mask & need_mask) == need_mask) return want_excl_sm ? stream_fetch_excl_smem(dev, kNT, kStcs) : 0;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (s == nullptr || cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return want_excl_sm ? stream_fetch_excl_smem(dev, kNT, kStcs) : 0;
    }
    if ((cur_mask & 1) == 0) {
        if (cudaFuncSetAttribute(stream_fetch_kernel<kNT, kStcs>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                 cudaSharedmemCarveoutMaxShared) != cudaSuccess)
            (void) cudaGetLastError();
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, stream_fetch_kernel<kNT, kStcs>) != cudaSuccess) (void) cudaGetLastError();
    }
    if (want_excl_sm && (cur_mask & 2) == 0) {
        int excl_bytes = 0;
        cudaFuncAttributes attr{};
        int optin = 0, sm_max = 0;
        if (cudaFuncGetAttributes(&attr, stream_fetch_kernel<kNT, kStcs>) == cudaSuccess &&
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sm_max, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess &&
            optin > 0 && sm_max >= 1024) {
            const int stat = (int) attr.sharedSizeBytes;
            // Enforce >= 1 KiB reserved margin below sm_max and stay under optin - stat.  Try 256 B under cap first so
            // < 1 KiB remains on the SM (blocking even 0-user-SMEM kernels like q8_mv_tc_kernel), falling back to a
            // full 1 KiB margin below cap.
            const int cap_b = (optin < sm_max - 1024 ? optin : sm_max - 1024) - stat;
            const int cands[2] = {((cap_b - 256) / 256) * 256, ((cap_b - 1024) / 256) * 256};
            for (int ci = 0; ci < 2; ++ci) {
                const int cand = cands[ci];
                if (cand < 49152 || cand * 2 <= sm_max) continue;
                if (cudaFuncSetAttribute(stream_fetch_kernel<kNT, kStcs>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         cand) != cudaSuccess) {
                    (void) cudaGetLastError();
                    continue;
                }
                int occ = 0;
                cudaFuncAttributes attr2{};
                if (cudaFuncGetAttributes(&attr2, stream_fetch_kernel<kNT, kStcs>) == cudaSuccess &&
                    attr2.maxDynamicSharedSizeBytes >= cand &&
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, stream_fetch_kernel<kNT, kStcs>, kNT,
                                                                  (size_t) cand) == cudaSuccess &&
                    occ == 1) {
                    excl_bytes = cand;
                    break;
                }
                (void) cudaGetLastError();
            }
        } else {
            (void) cudaGetLastError();
        }
        stream_fetch_excl_slot(stream_fetch_variant_idx(kNT, kStcs), dev).store(excl_bytes, std::memory_order_release);
    }
    done[dev].store((signed char) (cur_mask | need_mask), std::memory_order_release);
    return want_excl_sm ? stream_fetch_excl_smem(dev, kNT, kStcs) : 0;
#else
    (void) s;
    (void) want_excl_sm;
    return 0;
#endif
}
/// Eagerly load `stream_fetch_kernel<kNT, kStcs>`, opt into `cudaSharedmemCarveoutMaxShared`, and (when `want_excl_sm`)
/// configure/validate opt-in dynamic SMEM for 1-CTA/SM exclusive isolation once per `(kNT, kStcs, dev)` on an idle,
/// non-capturing stream (for `DS4_WIN_VRAM_FIRST=2`, strictly before `stream_prefetch_kernel` launches).
inline size_t stream_fetch_warmup(cudaStream_t s, int threads = 256, bool stcs = false, bool want_excl_sm = false) {
    if (threads <= 64)
        return stcs ? stream_fetch_warmup_t<64, true>(s, want_excl_sm)
                    : stream_fetch_warmup_t<64, false>(s, want_excl_sm);
    if (threads <= 128)
        return stcs ? stream_fetch_warmup_t<128, true>(s, want_excl_sm)
                    : stream_fetch_warmup_t<128, false>(s, want_excl_sm);
    return stcs ? stream_fetch_warmup_t<256, true>(s, want_excl_sm)
                : stream_fetch_warmup_t<256, false>(s, want_excl_sm);
}

__global__ void stream_flag_set_kernel(unsigned* flag, unsigned val) {
    *((volatile unsigned*) flag) = val;
    __threadfence();
}
/// Write a single GPU-local completion flag on `s` (graph-safe; used when DS4_PCIE_AHEAD_GATE=post).
inline void stream_flag_set(unsigned* flag, unsigned val, cudaStream_t s) {
    if (flag == nullptr || s == nullptr) return;
    graphs::Dyn dyn;
    raw_launch(stream_flag_set_kernel, 1, 1, 0, s, flag, val);
}
/// Eagerly load `stream_flag_set_kernel` on the current device so CUDA lazy loading cannot sync behind `D.cs`.
inline void stream_flag_warmup() {
#if !defined(MAYA_USE_HIP)
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, (const void*) stream_flag_set_kernel) != cudaSuccess)
        (void) cudaGetLastError();
#endif
}

constexpr int kAheadBanks = 2;     // ping-pong VRAM banks: bank = target_layer & 1
constexpr int kAheadMax = 8;       // max prefetched experts per bank
constexpr int kAheadThreads = 128; // default threads/CTA (64 or 128 selectable via stream_prefetch_launch)
constexpr unsigned kAheadGateFetch = 0u;    // gate_mode: all items wait only on VRAM *gate_flag == gate_seq
constexpr unsigned kAheadGateCpu = 0xffu;   // gate_mode: all items also wait on AheadPull::cpu_done_seq (fetch_n = 0)

/// Host-mapped per-bank descriptor for GPU-side `stream_prefetch_kernel` (zero host CUDA calls during decode).
struct AheadPullSlot {
    unsigned gen;                    // monotonic >= 1
    unsigned done_gen;               // GPU writes == gen after all blocks finish/abort this job
    unsigned ready_mask;             // GPU writes ((1u << (q + 1)) - 1u) after expert q barrier + system fence
    unsigned n;                      // 1..kAheadMax
    unsigned gate_seq;               // 0 = no gate (gate_mode ignored); else wait until *gate_flag == gate_seq
    unsigned gate_mode;              // kAheadGateFetch (0): all after *gate_flag; 1..kAheadMax: items 0..gate_mode-1
                                     // after *gate_flag, rest also wait AheadPull::cpu_done_seq; kAheadGateCpu (0xff):
                                     // all wait *gate_flag then cpu_done_seq
    unsigned long long dev_mat[kAheadMax][3];   // store->dev_mat_of(sto, r) or zc_mat (16B-aligned)
    unsigned long long dst_off[kAheadMax][3];   // l.lay.trellis[r] (16B-aligned)
    unsigned long long bytes[kAheadMax][3];     // mx_part_bytes(l, r)
};
/// Host-mapped control & telemetry block for one device's per-window `stream_prefetch_kernel` on `D.cs`.
struct AheadPull {
    unsigned long long latest_cmd;   // host: ((uint64_t) gen << 1) | (bank & 1u), written last w/ release fence
    unsigned abort_gen;              // host: >= sm_slot_gen[l&1] right after probe(l)
    unsigned quit_win;               // host: == win_id at li == g.nl - 1 / end_win / error / drain
    unsigned skipped_to;             // GPU: highest gen skipped/preceded before active job (monotone <= latest_gen - 1)
    unsigned win_started;            // GPU: == win_id on block 0 entry
    unsigned exited_win;             // GPU: == win_id on last-block exit (w/ __threadfence_system())
    unsigned timed_out;              // GPU: 1 if window timeout fired (host must zero adflag[0..7] on next sync)
    unsigned cpu_done_seq;           // host: seq whose CPU-lane experts finished (written w/ release fence; zeroed at win)
    unsigned long long gpu_jobs, gpu_issued, gpu_landed, gpu_aborted;
    unsigned long long gpu_gate_ns, gpu_copy_ns;
    AheadPullSlot slot[kAheadBanks]; // bank = target_layer & 1
};
static_assert(offsetof(AheadPull, latest_cmd) % 8 == 0, "AheadPull::latest_cmd must be 8B-aligned");
static_assert(offsetof(AheadPull, slot) % 8 == 0, "AheadPull::slot must be 8B-aligned");

// Device scratch flags & cached slot metadata for stream_prefetch_kernel (adflag [kAheadFlags], zeroed once at alloc;
// the last exiting block resets [0..7] to 0 on clean exit; if timed_out != 0, host resets [0..7] before reuse):
constexpr int kAheadBarCnt = 0;
constexpr int kAheadBarGen = 1;
constexpr int kAheadJobGen = 2;
constexpr int kAheadCmd = 3;       // 0 = idle, 1 = run job, 2 = quit
constexpr int kAheadStepGen = 4;   // packed (step_gen << 1) | go (1 = copy next expert, 0 = abort job)
constexpr int kAheadStepGo = 5;    // monotone aborted job_gen (0 = none; intra-expert r=1,2 abort latch)
constexpr int kAheadCurN = 6;
constexpr int kAheadCurBank = 7;
constexpr int kAheadMeta = 8;      // even-aligned uint64 cache: dev_mat[24], dst_off[24], bytes[24]
constexpr int kAheadMetaU64 = kAheadMax * 3 * 3;
constexpr int kAheadFlags = 160;
static_assert(kAheadMeta + kAheadMetaU64 * 2 <= kAheadFlags, "kAheadFlags too small");

__device__ __forceinline__ bool ahead_timed_out(unsigned long long deadline) {
    return deadline != 0ull && pull_clock() >= deadline;
}

__device__ __forceinline__ void ahead_copy_mat(const uint4* __restrict__ src, uint4* __restrict__ dst, unsigned n16,
                                               unsigned j0, unsigned step) {
    if (j0 >= n16) return;
    const uint4* __restrict__ s = src + j0;
    uint4* __restrict__ d = dst + j0;
    unsigned rem = n16 - j0;
    const unsigned step4 = step * 4u;
#pragma unroll 1
    while (rem >= step4) {
        const uint4 v0 = pull_ld_u4(s);
        const uint4 v1 = pull_ld_u4(s + step);
        const uint4 v2 = pull_ld_u4(s + step * 2u);
        const uint4 v3 = pull_ld_u4(s + step * 3u);
        pull_st_u4(d, v0);
        pull_st_u4(d + step, v1);
        pull_st_u4(d + step * 2u, v2);
        pull_st_u4(d + step * 3u, v3);
        s += step4;
        d += step4;
        rem -= step4;
    }
#pragma unroll 1
    while (rem > 0u) {
        pull_st_u4(d, pull_ld_u4(s));
        if (rem <= step) break;
        s += step;
        d += step;
        rem -= step;
    }
}

// Monotonic cross-block barrier with deadline guard and intra-expert abort consensus.  When `pub_ptr != nullptr` and
// the current `job_gen` was not aborted (`df[kAheadStepGo] < job_gen`), the last arriving block publishes
// `*pub_ptr = pub_val` with system-scope fences *before* releasing waiting blocks (so block 0 cannot observe completion
// and set `done_gen` before `ready_mask` is visible to the host).  Returns 0 on timeout, -1 if aborted, >0 if clean.
__device__ __forceinline__ int ahead_barrier_pub(volatile unsigned* df, unsigned* raw_df, unsigned bar_gen,
                                                 unsigned job_gen, unsigned long long deadline,
                                                 volatile unsigned* pub_ptr, unsigned pub_val, int& s_res) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (ahead_timed_out(deadline)) {
            s_res = 0;
        } else if (atomicAdd(&raw_df[kAheadBarCnt], 1u) == gridDim.x - 1u) {
            __threadfence();
            df[kAheadBarCnt] = 0u;
            const bool aborted = df[kAheadStepGo] >= job_gen;
            if (!aborted && pub_ptr != nullptr) {
                __threadfence_system();
                *pub_ptr = pub_val;
                __threadfence_system();
            } else {
                __threadfence();
            }
            df[kAheadBarGen] = (bar_gen << 1) | (aborted ? 1u : 0u);
            __threadfence();
            s_res = aborted ? -1 : 2;
        } else {
            unsigned ns = 32u;
            unsigned bv = 0u;
            int r = 1;
            while (((bv = df[kAheadBarGen]) >> 1) != bar_gen) {
                if (ahead_timed_out(deadline)) {
                    r = 0;
                    break;
                }
                pull_nap_backoff(ns);
            }
            if (r != 0) {
                __threadfence();
                if ((bv & 1u) != 0u) r = -1;
            }
            s_res = r;
        }
    }
    __syncthreads();
    return s_res;
}

// Per-window GPU-side prefetcher launched once on high-priority non-blocking `D.cs` (outside graph capture, never
// `pdl_launch`).  Only block 0 thread 0 polls host-mapped `AheadPull` and VRAM `gate_flag` (`kPullDone` or `kPullPost`),
// while all other warps sleep at `__syncthreads()` and blocks 1..B-1 poll `adflag` in L2/GDDR7 only.  `kNT = 64` uses
// `__launch_bounds__(64, 20)` (<= 48 regs/thread, 2 warps = <= 3,072 regs/CTA, 0 stack; `PERSIST` tail-wave avoidance
// on sm_120's 4 sub-partitions is enforced by `gg::iq::set_persist_reserve`); `kNT = 128` uses `(128, 12)` (`1536`
// threads/SM, default).
// Uses `__ldcs` + `__stcs` (L2 evict-first) so prefetched `l+1` weights do not thrash L2 during `win_experts(l)`.
template <int kNT>
__global__ void __launch_bounds__(kNT, kNT <= 64 ? 20 : 12)
stream_prefetch_kernel(AheadPull* ap, unsigned win_id, unsigned* adflag, uint8_t* bank0, uint8_t* bank1, size_t stride,
                       const volatile unsigned* gate_flag, unsigned long long timeout_ns) {
    static_assert(kNT >= kAheadMax * 3, "kNT must cover all AheadPullSlot metadata entries");
    __shared__ unsigned long long s_mat[kAheadMax * 3];
    __shared__ unsigned long long s_off[kAheadMax * 3];
    __shared__ unsigned long long s_bytes[kAheadMax * 3];
    __shared__ unsigned long long s_deadline;
    __shared__ unsigned long long s_t_copy0;
    __shared__ unsigned s_cmd, s_n, s_bank, s_gen, s_gseq, s_gmode, s_go, s_to;
    __shared__ unsigned s_bar_gen, s_job_gen, s_step_gen, s_last_gen, s_prev_skip;
    __shared__ int s_bar_res;

    const int tid = threadIdx.x;
    volatile AheadPull* vp = (volatile AheadPull*) ap;
    volatile unsigned* df = adflag;
    if (tid == 0) {
        const unsigned long long t0 = pull_clock();
        s_deadline = (t0 != 0ull && timeout_ns != 0ull) ? (t0 + timeout_ns) : 0ull;
        s_bar_gen = 0u;
        s_job_gen = 0u;
        s_step_gen = 0u;
        s_last_gen = 0u;
        s_prev_skip = 0u;
        s_gseq = 0u;
        s_gmode = kAheadGateFetch;
        s_to = 0u;
        if (blockIdx.x == 0) {
            vp->win_started = win_id;
            __threadfence_system();
        }
    }
    __syncthreads();

    for (;;) {
        if (blockIdx.x == 0) {
            if (tid == 0) {
                unsigned ns = 64u;
                s_cmd = 0u;
                for (;;) {
                    if (vp->quit_win == win_id) {
                        s_cmd = 2u;
                        break;
                    }
                    if (ahead_timed_out(s_deadline)) {
                        s_to = 1u;
                        break;
                    }
                    const unsigned long long cmd = vp->latest_cmd;
                    const unsigned gen = (unsigned) (cmd >> 1);
                    if (gen == 0u || gen <= s_last_gen) {
                        pull_nap_backoff(ns);
                        continue;
                    }
                    __threadfence_system();
                    const unsigned bank = (unsigned) (cmd & 1ull);
                    s_last_gen = gen;
                    // Acknowledge any skipped generations (< gen) so the host can immediately unpin & reuse their bank.
                    if (gen > 1u && gen - 1u > s_prev_skip) {
                        s_prev_skip = gen - 1u;
                        vp->skipped_to = s_prev_skip;
                        __threadfence_system();
                    }
                    const unsigned n_raw = vp->slot[bank].n;
                    const unsigned n_clamped = n_raw > (unsigned) kAheadMax ? (unsigned) kAheadMax : n_raw;
                    const unsigned gseq = vp->slot[bank].gate_seq;
                    const unsigned gmode = vp->slot[bank].gate_mode;
                    if (n_clamped == 0u || vp->abort_gen >= gen || (unsigned) (vp->latest_cmd >> 1) != gen ||
                        vp->quit_win == win_id) {
                        if (n_clamped > 0u) vp->gpu_aborted = vp->gpu_aborted + 1ull;
                        vp->slot[bank].done_gen = gen;
                        __threadfence_system();
                        ns = 64u;
                        continue;
                    }
                    if (gseq != 0u && gate_flag != nullptr) {
                        const unsigned long long gt0 = pull_clock();
                        const unsigned long long g_dead = gt0 != 0ull ? (gt0 + 20000000ull) : 0ull;   // 20 ms gate cap
                        unsigned gns = 64u;
                        bool g_abort = false;
                        bool f_done = false;
                        for (unsigned git = 0u;; ++git) {
                            if (!f_done && *gate_flag == gseq) {
                                f_done = true;
                                gns = 64u;
                            }
                            if (f_done) {
                                if (gmode != kAheadGateCpu) break;
                                const unsigned cd = vp->cpu_done_seq;
                                if (cd != 0u && (int) (cd - gseq) >= 0) break;
                            }
                            if ((git & 3u) == 0u) {
                                if (vp->quit_win == win_id) {
                                    g_abort = true;
                                    s_cmd = 2u;
                                    break;
                                }
                                if (ahead_timed_out(s_deadline)) {
                                    g_abort = true;
                                    s_to = 1u;
                                    break;
                                }
                                if (vp->abort_gen >= gen || (unsigned) (vp->latest_cmd >> 1) != gen ||
                                    ahead_timed_out(g_dead)) {
                                    g_abort = true;
                                    break;
                                }
                            }
                            pull_nap_backoff(gns);
                        }
                        const unsigned long long gt1 = pull_clock();
                        if (gt1 > gt0) vp->gpu_gate_ns = vp->gpu_gate_ns + (gt1 - gt0);
                        if (!g_abort) {
                            if (vp->quit_win == win_id) { g_abort = true; s_cmd = 2u; }
                            else if (vp->abort_gen >= gen || (unsigned) (vp->latest_cmd >> 1) != gen) g_abort = true;
                        }
                        if (g_abort) {
                            if (s_to != 0u) break;
                            vp->gpu_aborted = vp->gpu_aborted + 1ull;
                            vp->slot[bank].done_gen = gen;
                            __threadfence_system();
                            if (s_cmd == 2u) break;
                            ns = 64u;
                            continue;
                        }
                        __threadfence();
                    }
                    s_gen = gen;
                    s_bank = bank;
                    s_n = n_clamped;
                    s_gseq = gseq;
                    s_gmode = gmode;
                    s_cmd = 1u;
                    vp->gpu_jobs = vp->gpu_jobs + 1ull;
                    s_t_copy0 = pull_clock();
                    break;
                }
            }
            __syncthreads();
            if (s_to != 0u) {
                if (tid == 0) {
                    vp->timed_out = 1u;
                    __threadfence_system();
                }
                return;
            }
            if (s_cmd == 1u) {
                const unsigned b = s_bank;
                const unsigned nm = s_n * 3u;
                if ((unsigned) tid < nm) {
                    const unsigned q = (unsigned) tid / 3u;
                    const unsigned r = (unsigned) tid - q * 3u;
                    volatile unsigned long long* dm = (volatile unsigned long long*) (adflag + kAheadMeta);
                    const unsigned long long mt = vp->slot[b].dev_mat[q][r];
                    const unsigned long long of = vp->slot[b].dst_off[q][r];
                    const unsigned long long by = vp->slot[b].bytes[q][r];
                    s_mat[tid] = mt;
                    s_off[tid] = of;
                    s_bytes[tid] = by;
                    dm[tid] = mt;
                    dm[kAheadMax * 3 + tid] = of;
                    dm[kAheadMax * 3 * 2 + tid] = by;
                    __threadfence();
                }
            }
            __syncthreads();
            if (tid == 0) {
                df[kAheadCmd] = s_cmd;
                if (s_cmd == 1u) {
                    df[kAheadCurN] = s_n;
                    df[kAheadCurBank] = s_bank;
                }
                __threadfence();
                const unsigned jg = s_job_gen + 1u;
                s_job_gen = jg;
                df[kAheadJobGen] = jg;
                __threadfence();
            }
        } else {
            if (tid == 0) {
                const unsigned want_jg = s_job_gen + 1u;
                unsigned ns = 64u;
                while (df[kAheadJobGen] != want_jg) {
                    if (ahead_timed_out(s_deadline)) {
                        s_to = 1u;
                        break;
                    }
                    pull_nap_backoff(ns);
                }
                if (s_to == 0u) {
                    __threadfence();
                    s_job_gen = want_jg;
                    s_cmd = df[kAheadCmd];
                    if (s_cmd == 1u) {
                        s_n = df[kAheadCurN];
                        s_bank = df[kAheadCurBank];
                    }
                }
            }
            __syncthreads();
            if (s_to != 0u) {
                if (tid == 0) {
                    vp->timed_out = 1u;
                    __threadfence_system();
                }
                return;
            }
            if (s_cmd == 1u && (unsigned) tid < s_n * 3u) {
                volatile const unsigned long long* dm = (volatile const unsigned long long*) (adflag + kAheadMeta);
                s_mat[tid] = dm[tid];
                s_off[tid] = dm[kAheadMax * 3 + tid];
                s_bytes[tid] = dm[kAheadMax * 3 * 2 + tid];
            }
        }
        __syncthreads();
        if (s_cmd != 1u) break;

        for (unsigned q = 0u; q < s_n; ++q) {
            if (q > 0u) {
                if (tid == 0) {
                    const unsigned sg = s_step_gen + 1u;
                    s_step_gen = sg;
                    if (blockIdx.x == 0) {
                        unsigned go = (vp->abort_gen >= s_gen || (unsigned) (vp->latest_cmd >> 1) != s_gen ||
                                       vp->quit_win == win_id || ahead_timed_out(s_deadline))
                                          ? 0u
                                          : 1u;
                        if (go != 0u && s_gseq != 0u && gate_flag != nullptr && s_gmode >= 1u &&
                            s_gmode <= (unsigned) kAheadMax && q == s_gmode) {
                            // Hybrid gate: items 0..s_gmode-1 copied after *gate_flag; wait on CPU lane before tail.
                            const unsigned long long ct0 = pull_clock();
                            const unsigned long long c_dead = ct0 != 0ull ? (ct0 + 20000000ull) : 0ull;   // 20 ms cap
                            unsigned cns = 64u;
                            for (unsigned cit = 0u;; ++cit) {
                                const unsigned cd = vp->cpu_done_seq;
                                if (cd != 0u && (int) (cd - s_gseq) >= 0) break;
                                if ((cit & 3u) == 0u &&
                                    (vp->quit_win == win_id || vp->abort_gen >= s_gen ||
                                     (unsigned) (vp->latest_cmd >> 1) != s_gen || ahead_timed_out(s_deadline) ||
                                     ahead_timed_out(c_dead))) {
                                    go = 0u;
                                    break;
                                }
                                pull_nap_backoff(cns);
                            }
                            const unsigned long long ct1 = pull_clock();
                            if (ct1 > ct0) {
                                const unsigned long long cdt = ct1 - ct0;
                                vp->gpu_gate_ns = vp->gpu_gate_ns + cdt;
                                s_t_copy0 = s_t_copy0 + cdt;   // exclude mid-job CPU gate wait from gpu_copy_ns
                            }
                            if (go != 0u &&
                                (vp->quit_win == win_id || vp->abort_gen >= s_gen ||
                                 (unsigned) (vp->latest_cmd >> 1) != s_gen || ahead_timed_out(s_deadline)))
                                go = 0u;
                        }
                        if (go == 0u) vp->gpu_aborted = vp->gpu_aborted + 1ull;
                        s_go = go;
                        df[kAheadStepGen] = (sg << 1) | go;
                        __threadfence();
                    } else {
                        unsigned ns = 32u;
                        unsigned sv = 0u;
                        while ((int) (((sv = df[kAheadStepGen]) >> 1) - sg) < 0) {
                            if (ahead_timed_out(s_deadline)) {
                                s_to = 1u;
                                break;
                            }
                            pull_nap_backoff(ns);
                        }
                        if (s_to == 0u) {
                            __threadfence();
                            s_go = ((sv >> 1) == sg) ? (sv & 1u) : 0u;
                        }
                    }
                }
                __syncthreads();
                if (s_to != 0u) {
                    if (tid == 0) {
                        vp->timed_out = 1u;
                        __threadfence_system();
                    }
                    return;
                }
                if (s_go == 0u) break;
            }

            if (blockIdx.x == 0 && tid == 0) vp->gpu_issued = vp->gpu_issued + 1ull;
            bool q_valid = gridDim.x <= 0x00010000u;
            const unsigned step = (unsigned) gridDim.x * (unsigned) kNT;
            const unsigned j0 = (unsigned) blockIdx.x * (unsigned) kNT + (unsigned) tid;
#pragma unroll 1
            for (unsigned r = 0u; r < 3u && q_valid; ++r) {
                if (r > 0u) {
                    // Abort remaining matrices (up/down) if probe(l+1) already fired; barrier below enforces consensus
                    // so ready_mask is never published for a partial expert.
                    __syncthreads();
                    if (tid == 0) {
                        if (blockIdx.x == 0 && df[kAheadStepGo] < s_job_gen &&
                            (vp->abort_gen >= s_gen || (unsigned) (vp->latest_cmd >> 1) != s_gen ||
                             vp->quit_win == win_id || ahead_timed_out(s_deadline))) {
                            df[kAheadStepGo] = s_job_gen;
                            __threadfence();
                            vp->gpu_aborted = vp->gpu_aborted + 1ull;
                        }
                        s_go = df[kAheadStepGo] < s_job_gen ? 1u : 0u;
                    }
                    __syncthreads();
                    if (s_go == 0u) break;
                }
                const unsigned idx = q * 3u + r;
                const unsigned long long by = s_bytes[idx];
                if (by == 0ull) continue;
                const unsigned long long mt = s_mat[idx];
                const unsigned long long of = s_off[idx];
                if (mt == 0ull || (mt & 15ull) != 0ull || (of & 15ull) != 0ull ||
                    of > (unsigned long long) stride || by > (unsigned long long) stride - of ||
                    ((by + 15ull) >> 4) > 0x3fffffffull) {
                    q_valid = false;
                    break;
                }
                uint8_t* const dst_base = (s_bank == 0u ? bank0 : bank1) + (size_t) q * stride;
                ahead_copy_mat((const uint4*) mt, (uint4*) (dst_base + (size_t) of), (unsigned) ((by + 15ull) >> 4),
                               j0, step);
            }

            if (tid == 0) s_bar_gen = s_bar_gen + 1u;
            __syncthreads();
            volatile unsigned* pub = q_valid ? &vp->slot[s_bank].ready_mask : nullptr;
            const unsigned mask = (1u << (q + 1u)) - 1u;
            const int bres = ahead_barrier_pub(df, adflag, s_bar_gen, s_job_gen, s_deadline, pub, mask, s_bar_res);
            if (bres == 0) {
                if (tid == 0) {
                    vp->timed_out = 1u;
                    __threadfence_system();
                }
                return;
            }
            if (blockIdx.x == 0 && tid == 0 && q_valid && bres > 0) vp->gpu_landed = vp->gpu_landed + 1ull;
            if (!q_valid || bres < 0) break;
        }

        if (blockIdx.x == 0 && tid == 0) {
            const unsigned long long tc1 = pull_clock();
            if (tc1 > s_t_copy0) vp->gpu_copy_ns = vp->gpu_copy_ns + (tc1 - s_t_copy0);
            vp->slot[s_bank].done_gen = s_gen;
            __threadfence_system();
        }
    }

    // One-way exit arrival: no block reads adflag[0..7] again after atomicAdd, so the last arriving block safely resets
    // [0..7] to 0 before publishing exited_win (if any block timed out earlier, atomicAdd < gridDim.x - 1 skips reset).
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&adflag[kAheadBarCnt], 1u) == gridDim.x - 1u) {
            for (int i = 0; i < 8; ++i) df[i] = 0u;
            __threadfence_system();
            vp->exited_win = win_id;
            __threadfence_system();
        }
    }
}

template <int kNT>
inline void stream_prefetch_launch_t(AheadPull* ap_dev, unsigned win_id, unsigned* adflag, uint8_t* bank0,
                                     uint8_t* bank1, size_t stride, const volatile unsigned* gate_flag,
                                     unsigned long long timeout_ns, int blocks, cudaStream_t cs) {
#if !defined(MAYA_USE_HIP)
    static std::atomic<uint64_t> carved{0};
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    int dev = 0;
    if (cudaStreamIsCapturing(cs, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone &&
        cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        const uint64_t bit = 1ull << (unsigned) dev;
        if ((carved.load(std::memory_order_acquire) & bit) == 0ull) {
            if (cudaFuncSetAttribute(stream_prefetch_kernel<kNT>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                     cudaSharedmemCarveoutMaxShared) != cudaSuccess)
                (void) cudaGetLastError();
            carved.fetch_or(bit, std::memory_order_release);
        }
    } else {
        (void) cudaGetLastError();
    }
#endif
    stream_prefetch_kernel<kNT><<<blocks, kNT, 0, cs>>>(ap_dev, win_id, adflag, bank0, bank1, stride, gate_flag,
                                                        timeout_ns);
}

/// Launch `stream_prefetch_kernel` once per decode window on `cs` (never `raw_launch` / `pdl_launch`; outside graph
/// capture).  Opts into `cudaSharedmemCarveoutMaxShared` once per `(variant, device)` so prefetch SMs do not lock out
/// `ST=64`/TC.  `threads <= 64` selects the 2-warp `kNT=64` variant; otherwise `kNT=128`.
inline void stream_prefetch_launch(AheadPull* ap_dev, unsigned win_id, unsigned* adflag, uint8_t* bank0, uint8_t* bank1,
                                   size_t stride, const volatile unsigned* gate_flag, unsigned long long timeout_ns,
                                   int blocks, cudaStream_t cs, int threads = kAheadThreads) {
    if (ap_dev == nullptr || adflag == nullptr || bank0 == nullptr || bank1 == nullptr || stride == 0 || blocks < 1 ||
        cs == nullptr)
        return;
    if (threads <= 64)
        stream_prefetch_launch_t<64>(ap_dev, win_id, adflag, bank0, bank1, stride, gate_flag, timeout_ns, blocks, cs);
    else
        stream_prefetch_launch_t<128>(ap_dev, win_id, adflag, bank0, bank1, stride, gate_flag, timeout_ns, blocks, cs);
}

struct AheadItem {
    int expert = -1;
    int sto = -1;                // ExpertStore slot to unpin once copy completes or is dropped/failed
    const void* host[3] = {};    // pinned host pointers (store->mat_of(sto, r), NOT dev_mat_of!)
    size_t dst_off[3] = {};      // matrix offset inside expert VRAM slot (l.lay.trellis[r])
    size_t bytes[3] = {};        // matrix byte length (mx_part_bytes(l, r))
};
struct AheadJob {
    int layer = -1;              // target layer (e.g. l + 1)
    int bank = 0;                // 0 or 1 (target_layer & 1)
    int n = 0;                   // 0..kAheadMax
    const volatile unsigned* gate_done = nullptr;   // optional: wait until *gate_done == gate_seq before issuing H2D
    unsigned gate_seq = 0;
    AheadItem items[kAheadMax];
};
struct AheadHit {
    int expert = -1;
    unsigned long long dev_ptr = 0ull;
};
struct AheadCfg {
    int flush_mode = 1;   // DS4_PCIE_AHEAD_FLUSH: 1 = cudaStreamQuery after q==0 & end, 2 = end-only, 0 = none
    int prio = 1;         // DS4_PCIE_AHEAD_PRIO (_WIN32): 0 = NORMAL, 1 = ABOVE_NORMAL, 2 = HIGHEST
    int spin_us = 5000;   // DS4_PCIE_AHEAD_SPIN_US: active host_pause() idle spin before cv_.wait (0 = sleep immediately)
};
struct AheadStats {
    uint64_t submitted = 0, issued = 0, landed = 0, dropped = 0, failed = 0;   // expert items
    uint64_t jobs_sub = 0, jobs_pop = 0, jobs_iss = 0;                         // job counts
    uint64_t drop_pend = 0, drop_gate = 0, drop_mid = 0;                       // expert items; sum == dropped
    uint64_t wake_ns = 0, gate_ns = 0, issue_ns = 0, poll_ns = 0, sync_ns = 0; // total ns across worker lifetime
};

/// Dedicated host Copy-Engine prefetcher for cross-layer `l+1` pinned-RAM experts into a ping-pong VRAM staging buffer
/// during the idle-PCIe `win_experts + attn + rt+sh` window.  `serve_lane` calls only `submit()` and `probe()` (neither
/// ever invokes CUDA/WDDM APIs, and `mu_` is never held across any CUDA call or `unpin_fn`).  `submit()` takes ownership
/// of every `sto >= 0` and guarantees `unpin_fn(sto)` once its H2D event completes or on drop/failure/drain/stop.
class AheadPrefetcher {
public:
    AheadPrefetcher() = default;
    AheadPrefetcher(const AheadPrefetcher&) = delete;
    AheadPrefetcher& operator=(const AheadPrefetcher&) = delete;
    ~AheadPrefetcher() { stop(); }

    bool start(int dev_id, cudaStream_t stream, uint8_t* bank_vram[kAheadBanks], size_t stride, int slots,
               std::function<void(int)> unpin_fn, const AheadCfg& cfg = AheadCfg{}) {
        stop();
        if (stream == nullptr || bank_vram == nullptr || bank_vram[0] == nullptr || bank_vram[1] == nullptr ||
            stride == 0 || slots < 1 || slots > kAheadMax)
            return false;
        if (cudaSetDevice(dev_id) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        for (int b = 0; b < kAheadBanks; ++b) {
            for (int q = 0; q < slots; ++q) {
                if (cudaEventCreateWithFlags(&ev_[b][q], cudaEventDisableTiming) != cudaSuccess) {
                    (void) cudaGetLastError();
                    for (int ub = 0; ub <= b; ++ub) {
                        const int uq_end = ub < b ? slots : q;
                        for (int uq = 0; uq < uq_end; ++uq) {
                            (void) cudaEventDestroy(ev_[ub][uq]);
                            ev_[ub][uq] = nullptr;
                        }
                    }
                    (void) cudaGetLastError();
                    return false;
                }
            }
        }
        dev_id_ = dev_id;
        stream_ = stream;
        bank_vram_[0] = bank_vram[0];
        bank_vram_[1] = bank_vram[1];
        stride_ = stride;
        slots_ = slots;
        flush_mode_ = std::max(0, std::min(cfg.flush_mode, 2));
        prio_ = std::max(0, std::min(cfg.prio, 2));
        spin_us_ = std::max(0, std::min(cfg.spin_us, 100000));
        unpin_ = std::move(unpin_fn);
        quit_ = false;
        has_pend_ = false;
        busy_ = false;
        retire_busy_ = false;
        drain_req_ = false;
        sleeping_ = false;
        epoch_ = 0;
        pend_gen_ = 0;
        pend_ts_ns_ = 0;
        seen_pend_seq_ = 0;
        quit_atomic_.store(false, std::memory_order_relaxed);
        drain_atomic_.store(false, std::memory_order_relaxed);
        epoch_atomic_.store(0, std::memory_order_relaxed);
        pend_seq_.store(0, std::memory_order_relaxed);
        for (int b = 0; b < kAheadBanks; ++b) {
            cur_gen_[b].store(0, std::memory_order_relaxed);
            retire_head_[b] = 0;
            retire_cnt_[b] = 0;
            for (int q = 0; q < kAheadMax; ++q) {
                meta_[b][q].layer = -1;
                meta_[b][q].expert = -1;
                meta_[b][q].ready_gen.store(0, std::memory_order_relaxed);
                retire_[b][q] = {};
            }
        }
        submitted_.store(0, std::memory_order_relaxed);
        issued_.store(0, std::memory_order_relaxed);
        landed_.store(0, std::memory_order_relaxed);
        dropped_.store(0, std::memory_order_relaxed);
        failed_.store(0, std::memory_order_relaxed);
        jobs_sub_.store(0, std::memory_order_relaxed);
        jobs_pop_.store(0, std::memory_order_relaxed);
        jobs_iss_.store(0, std::memory_order_relaxed);
        drop_pend_.store(0, std::memory_order_relaxed);
        drop_gate_.store(0, std::memory_order_relaxed);
        drop_mid_.store(0, std::memory_order_relaxed);
        wake_ns_.store(0, std::memory_order_relaxed);
        gate_ns_.store(0, std::memory_order_relaxed);
        issue_ns_.store(0, std::memory_order_relaxed);
        poll_ns_.store(0, std::memory_order_relaxed);
        sync_ns_.store(0, std::memory_order_relaxed);
        active_.store(true, std::memory_order_release);
        th_ = std::thread([this] { worker(); });
        return true;
    }

    void stop() {
        if (!active_.load(std::memory_order_acquire) && !th_.joinable()) return;
        AheadJob old_pend{};
        bool had_pend = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
            quit_atomic_.store(true, std::memory_order_release);
            const uint64_t g = ++epoch_;
            epoch_atomic_.store(g, std::memory_order_release);
            pend_seq_.store(pend_seq_.load(std::memory_order_relaxed) + 1, std::memory_order_release);
            for (int b = 0; b < kAheadBanks; ++b) cur_gen_[b].store(0, std::memory_order_release);
            if (has_pend_) {
                old_pend = pend_;
                has_pend_ = false;
                had_pend = true;
            }
        }
        active_.store(false, std::memory_order_release);
        cv_.notify_all();
        drain_cv_.notify_all();
        if (had_pend) {
            add_drop(drop_pend_, (uint64_t) old_pend.n);
            unpin_job(old_pend, 0);
        }
        if (th_.joinable()) th_.join();
        if (cudaSetDevice(dev_id_) == cudaSuccess) {
            for (int b = 0; b < kAheadBanks; ++b) {
                for (int q = 0; q < kAheadMax; ++q) {
                    if (ev_[b][q] != nullptr) {
                        (void) cudaEventDestroy(ev_[b][q]);
                        ev_[b][q] = nullptr;
                    }
                }
            }
        }
        (void) cudaGetLastError();
        stream_ = nullptr;
        bank_vram_[0] = bank_vram_[1] = nullptr;
        slots_ = 0;
        stride_ = 0;
        unpin_ = nullptr;
    }

    bool active() const { return active_.load(std::memory_order_acquire); }
    int slots() const { return slots_; }
    int flush_mode() const { return flush_mode_; }
    int prio() const { return prio_; }
    int spin_us() const { return spin_us_; }

    /// Enqueue `job` (called from `serve_lane`; zero CUDA calls).  Supersedes any un-issued pending job.
    uint64_t submit(const AheadJob& job) {
        const int lim = std::max(0, std::min(job.n, kAheadMax));
        if (!active() || job.bank < 0 || job.bank >= kAheadBanks || lim == 0) {
            for (int q = 0; q < lim; ++q) unpin_one(job.items[q].sto);
            if (lim > 0) add_drop(drop_pend_, (uint64_t) lim);
            return 0;
        }
        const int keep = std::min(lim, slots_);
        const uint64_t ts = now_ns();
        AheadJob old_pend{};
        bool had_pend = false;
        bool need_notify = false;
        uint64_t gen = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (quit_) {
                for (int q = 0; q < lim; ++q) old_pend.items[q] = job.items[q];
                old_pend.n = lim;
                had_pend = true;
            } else {
                if (has_pend_) {
                    old_pend = pend_;
                    had_pend = true;
                }
                gen = ++epoch_;
                epoch_atomic_.store(gen, std::memory_order_release);
                cur_gen_[job.bank].store(gen, std::memory_order_release);
                pend_ = job;
                pend_.n = keep;
                pend_gen_ = gen;
                pend_ts_ns_ = ts;
                has_pend_ = true;
                pend_seq_.store(pend_seq_.load(std::memory_order_relaxed) + 1, std::memory_order_release);
                need_notify = sleeping_;
                submitted_.fetch_add((uint64_t) keep, std::memory_order_relaxed);
                jobs_sub_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (need_notify) cv_.notify_one();
        if (had_pend) {
            add_drop(drop_pend_, (uint64_t) old_pend.n);
            unpin_job(old_pend, 0);
        }
        if (gen != 0 && lim > keep) {
            for (int q = keep; q < lim; ++q) unpin_one(job.items[q].sto);
            add_drop(drop_pend_, (uint64_t) (lim - keep));
        }
        return gen;
    }

    /// Lock-free query of experts that have already completed H2D copy into `(layer, bank)` for the latest submission.
    int probe(int layer, int bank, AheadHit* out, int max_out) const {
        if (!active() || bank < 0 || bank >= kAheadBanks || out == nullptr || max_out <= 0) return 0;
        const uint64_t cg = cur_gen_[bank].load(std::memory_order_acquire);
        if (cg == 0) return 0;
        int found = 0;
        const int ns = slots_;
        for (int q = 0; q < ns && found < max_out; ++q) {
            const SlotState& st = meta_[bank][q];
            if (st.ready_gen.load(std::memory_order_acquire) == cg && st.layer == layer && st.expert >= 0) {
                out[found].expert = st.expert;
                out[found].dev_ptr = (unsigned long long) (bank_vram_[bank] + (size_t) q * stride_);
                ++found;
            }
        }
        return found;
    }

    /// Cancel any pending job, wait for any in-flight CE copy (including retired tails) to finish and unpin its slots,
    /// and invalidate both banks.
    void drain() {
        if (!active()) return;
        AheadJob old_pend{};
        bool had_pend = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (has_pend_) {
                old_pend = pend_;
                has_pend_ = false;
                had_pend = true;
            }
            const uint64_t g = ++epoch_;
            epoch_atomic_.store(g, std::memory_order_release);
            for (int b = 0; b < kAheadBanks; ++b) cur_gen_[b].store(0, std::memory_order_release);
            drain_req_ = true;
            drain_atomic_.store(true, std::memory_order_release);
            pend_seq_.store(pend_seq_.load(std::memory_order_relaxed) + 1, std::memory_order_release);
        }
        cv_.notify_one();
        if (had_pend) {
            add_drop(drop_pend_, (uint64_t) old_pend.n);
            unpin_job(old_pend, 0);
        }
        std::unique_lock<std::mutex> lk(mu_);
        drain_cv_.wait(lk, [&] { return quit_ || (!busy_ && !has_pend_ && !retire_busy_); });
        drain_req_ = false;
        drain_atomic_.store(false, std::memory_order_release);
    }

    AheadStats stats() const {
        AheadStats s;
        s.submitted = submitted_.load(std::memory_order_relaxed);
        s.issued = issued_.load(std::memory_order_relaxed);
        s.landed = landed_.load(std::memory_order_relaxed);
        s.dropped = dropped_.load(std::memory_order_relaxed);
        s.failed = failed_.load(std::memory_order_relaxed);
        s.jobs_sub = jobs_sub_.load(std::memory_order_relaxed);
        s.jobs_pop = jobs_pop_.load(std::memory_order_relaxed);
        s.jobs_iss = jobs_iss_.load(std::memory_order_relaxed);
        s.drop_pend = drop_pend_.load(std::memory_order_relaxed);
        s.drop_gate = drop_gate_.load(std::memory_order_relaxed);
        s.drop_mid = drop_mid_.load(std::memory_order_relaxed);
        s.wake_ns = wake_ns_.load(std::memory_order_relaxed);
        s.gate_ns = gate_ns_.load(std::memory_order_relaxed);
        s.issue_ns = issue_ns_.load(std::memory_order_relaxed);
        s.poll_ns = poll_ns_.load(std::memory_order_relaxed);
        s.sync_ns = sync_ns_.load(std::memory_order_relaxed);
        return s;
    }

private:
    struct SlotState {
        int layer = -1;
        int expert = -1;
        std::atomic<uint64_t> ready_gen{0};
    };
    struct RetireItem {
        cudaEvent_t ev = nullptr;
        int sto = -1;
    };

    static void host_pause() {
#if !defined(__CUDA_ARCH__)
#if defined(_MSC_VER)
        _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
#endif
    }
    static uint64_t now_ns() {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    void set_worker_prio() const {
#if defined(_WIN32) && !defined(__CUDA_ARCH__)
        if (prio_ == 1) (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
        else if (prio_ >= 2) (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
#endif
    }
    void add_drop(std::atomic<uint64_t>& bucket, uint64_t n) {
        if (n == 0) return;
        bucket.fetch_add(n, std::memory_order_relaxed);
        dropped_.fetch_add(n, std::memory_order_relaxed);
    }
    void flush_stream() const {
        const cudaError_t qs = cudaStreamQuery(stream_);
        if (qs != cudaSuccess && qs != cudaErrorNotReady) (void) cudaGetLastError();
    }
    void unpin_one(int sto) const {
        if (sto >= 0 && unpin_) unpin_(sto);
    }
    void unpin_job(const AheadJob& j, int from) const {
        for (int q = from; q < j.n; ++q) unpin_one(j.items[q].sto);
    }
    bool retire_empty_all() const { return retire_cnt_[0] == 0 && retire_cnt_[1] == 0; }
    void push_retire(int b, cudaEvent_t ev, int sto) {
        const int idx = retire_head_[b] + retire_cnt_[b];
        if (idx < kAheadMax) {
            retire_[b][idx] = {ev, sto};
            ++retire_cnt_[b];
            return;
        }
        // Unreachable while wait_retire_bank_for_job empties bank b before issue; preserve pin-safety if ever hit.
        const uint64_t st0 = now_ns();
        if (ev != nullptr && cudaEventSynchronize(ev) != cudaSuccess) {
            (void) cudaGetLastError();
            failed_.fetch_add(1, std::memory_order_relaxed);
        }
        const uint64_t st1 = now_ns();
        if (st1 > st0) sync_ns_.fetch_add(st1 - st0, std::memory_order_relaxed);
        unpin_one(sto);
    }
    void poll_retire_bank(int b) {
        while (retire_cnt_[b] > 0) {
            const RetireItem& ri = retire_[b][retire_head_[b]];
            if (ri.ev != nullptr) {
                const cudaError_t st = cudaEventQuery(ri.ev);
                if (st == cudaErrorNotReady) break;
                if (st != cudaSuccess) {
                    (void) cudaGetLastError();
                    failed_.fetch_add(1, std::memory_order_relaxed);
                }
            }
            unpin_one(ri.sto);
            retire_[b][retire_head_[b]] = {};
            ++retire_head_[b];
            --retire_cnt_[b];
        }
        if (retire_cnt_[b] == 0) retire_head_[b] = 0;
    }
    void poll_retire_all() {
        for (int b = 0; b < kAheadBanks; ++b)
            if (retire_cnt_[b] > 0) poll_retire_bank(b);
    }
    void sync_retire_bank(int b) {
        if (retire_cnt_[b] == 0) return;
        poll_retire_bank(b);
        if (retire_cnt_[b] == 0) return;
        const int last = retire_head_[b] + retire_cnt_[b] - 1;
        const uint64_t st0 = now_ns();
        if (retire_[b][last].ev != nullptr && cudaEventSynchronize(retire_[b][last].ev) != cudaSuccess) {
            (void) cudaGetLastError();
            failed_.fetch_add(1, std::memory_order_relaxed);
        }
        const uint64_t st1 = now_ns();
        if (st1 > st0) sync_ns_.fetch_add(st1 - st0, std::memory_order_relaxed);
        for (int i = 0; i < retire_cnt_[b]; ++i) {
            unpin_one(retire_[b][retire_head_[b] + i].sto);
            retire_[b][retire_head_[b] + i] = {};
        }
        retire_head_[b] = 0;
        retire_cnt_[b] = 0;
    }
    void sync_retire_all() {
        for (int b = 0; b < kAheadBanks; ++b) sync_retire_bank(b);
    }
    bool wait_retire_bank_for_job(int b, uint64_t my_gen) {
        if (retire_cnt_[b] == 0) return true;
        poll_retire_bank(b);
        if (retire_cnt_[b] == 0) return true;
        const uint64_t st0 = now_ns();
        while (retire_cnt_[b] > 0) {
            if (quit_atomic_.load(std::memory_order_acquire) ||
                drain_atomic_.load(std::memory_order_acquire) ||
                epoch_atomic_.load(std::memory_order_acquire) != my_gen) {
                const uint64_t st1 = now_ns();
                if (st1 > st0) sync_ns_.fetch_add(st1 - st0, std::memory_order_relaxed);
                return false;
            }
            for (int p = 0; p < 16; ++p) host_pause();
            poll_retire_all();
        }
        const uint64_t st1 = now_ns();
        if (st1 > st0) sync_ns_.fetch_add(st1 - st0, std::memory_order_relaxed);
        return true;
    }
    bool finish_job() {
        bool wake = false;
        bool draining = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            busy_ = false;
            retire_busy_ = !retire_empty_all();
            draining = drain_req_;
            wake = drain_req_ && !has_pend_ && !retire_busy_;
        }
        if (wake) drain_cv_.notify_all();
        return draining;
    }

    void worker() {
        set_worker_prio();
        const bool dev_ok = cudaSetDevice(dev_id_) == cudaSuccess;
        if (!dev_ok) (void) cudaGetLastError();
        bool allow_spin = false;
        for (;;) {
            // Bounded host_pause() active spin while decoding is warm (lock-free pend_seq_ avoids contending with
            // submit() on mu_ and eliminates Windows cv_.wait wakeup / OS quantum latency between layers).
            if (allow_spin && spin_us_ > 0 &&
                pend_seq_.load(std::memory_order_acquire) == seen_pend_seq_ &&
                !quit_atomic_.load(std::memory_order_acquire) &&
                !drain_atomic_.load(std::memory_order_acquire)) {
                const uint64_t spin_end = now_ns() + (uint64_t) spin_us_ * 1000ull;
                for (uint32_t it = 0;; ++it) {
                    if (pend_seq_.load(std::memory_order_acquire) != seen_pend_seq_ ||
                        quit_atomic_.load(std::memory_order_acquire) ||
                        drain_atomic_.load(std::memory_order_acquire))
                        break;
                    if (!retire_empty_all() && (it & 0x3fu) == 0u) poll_retire_all();
                    host_pause();
                    if ((it & 0x3ffu) == 0x3ffu && now_ns() >= spin_end) break;
                }
            }
            // Drain any deferred retirements before sleeping or answering drain()/stop() so no ExpertStore pin stays
            // held across an idle gap; when a new job is already waiting, poll non-blockingly instead.
            if (!retire_empty_all()) {
                if (quit_atomic_.load(std::memory_order_acquire) ||
                    drain_atomic_.load(std::memory_order_acquire) ||
                    pend_seq_.load(std::memory_order_acquire) == seen_pend_seq_) {
                    sync_retire_all();
                } else {
                    poll_retire_all();
                }
            }
            AheadJob j{};
            uint64_t my_gen = 0;
            uint64_t sub_ts = 0;
            bool need_sync_retire = false;
            bool wake_drain = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                retire_busy_ = !retire_empty_all();
                if (quit_ && !has_pend_) break;
                if (drain_req_ && !has_pend_) {
                    if (retire_busy_) need_sync_retire = true;
                    else wake_drain = true;
                } else {
                    if (!has_pend_) {
                        sleeping_ = true;
                        cv_.wait(lk, [&] { return quit_ || has_pend_ || (drain_req_ && retire_busy_); });
                        sleeping_ = false;
                    }
                    if (quit_ && !has_pend_) break;
                    if (has_pend_) {
                        j = pend_;
                        my_gen = pend_gen_;
                        sub_ts = pend_ts_ns_;
                        has_pend_ = false;
                        busy_ = true;
                        seen_pend_seq_ = pend_seq_.load(std::memory_order_relaxed);
                    } else if (drain_req_ && retire_busy_) {
                        need_sync_retire = true;
                    }
                }
            }
            if (need_sync_retire || wake_drain) {
                if (need_sync_retire) {
                    sync_retire_all();
                    std::lock_guard<std::mutex> lk(mu_);
                    retire_busy_ = false;
                    wake_drain = drain_req_ && !has_pend_;
                }
                if (wake_drain) drain_cv_.notify_all();
                allow_spin = false;
                std::unique_lock<std::mutex> lk(mu_);
                if (!quit_ && !has_pend_) {
                    sleeping_ = true;
                    cv_.wait(lk, [&] { return quit_ || has_pend_ || (drain_req_ && retire_busy_); });
                    sleeping_ = false;
                }
                continue;
            }
            if (my_gen == 0) continue;
            const uint64_t pop_ts = now_ns();
            jobs_pop_.fetch_add(1, std::memory_order_relaxed);
            if (pop_ts > sub_ts) wake_ns_.fetch_add(pop_ts - sub_ts, std::memory_order_relaxed);
            allow_spin = dev_ok;
            if (!dev_ok || quit_atomic_.load(std::memory_order_acquire) ||
                drain_atomic_.load(std::memory_order_acquire) ||
                epoch_atomic_.load(std::memory_order_acquire) != my_gen) {
                add_drop(drop_pend_, (uint64_t) j.n);
                unpin_job(j, 0);
                if (finish_job()) allow_spin = false;
                continue;
            }
            bool aborted = false;
            if (j.gate_done != nullptr) {
                const uint64_t gt0 = now_ns();
                for (uint32_t it = 0; *j.gate_done != j.gate_seq; ++it) {
                    if (quit_atomic_.load(std::memory_order_acquire) ||
                        drain_atomic_.load(std::memory_order_acquire) ||
                        epoch_atomic_.load(std::memory_order_acquire) != my_gen) {
                        aborted = true;
                        break;
                    }
                    if (!retire_empty_all() && (it & 0x3fu) == 0x3fu) poll_retire_all();
                    if ((it & 0x3ffu) == 0x3ffu) {
                        const uint64_t gtn = now_ns();
                        if (gtn > gt0 && gtn - gt0 > 20000000ull) {
                            aborted = true;
                            break;
                        }
                    }
                    host_pause();
                }
                const uint64_t gt1 = now_ns();
                if (gt1 > gt0) gate_ns_.fetch_add(gt1 - gt0, std::memory_order_relaxed);
            }
            if (aborted) {
                add_drop(drop_gate_, (uint64_t) j.n);
                unpin_job(j, 0);
                if (finish_job()) allow_spin = false;
                continue;
            }
            // Wait only if the *same* bank still has an unretired prior copy (and abort immediately if superseded).
            if (!wait_retire_bank_for_job(j.bank, my_gen)) {
                add_drop(drop_mid_, (uint64_t) j.n);
                unpin_job(j, 0);
                if (finish_job()) allow_spin = false;
                continue;
            }
            int issued = 0;
            bool slot_ok[kAheadMax] = {};
            uint8_t* const bank_base = bank_vram_[j.bank];
            const uint64_t it0 = now_ns();
            uint64_t err_sync_ns = 0;
            for (int q = 0; q < j.n; ++q) {
                if (quit_atomic_.load(std::memory_order_acquire) ||
                    drain_atomic_.load(std::memory_order_acquire) ||
                    epoch_atomic_.load(std::memory_order_acquire) != my_gen) {
                    add_drop(drop_mid_, (uint64_t) (j.n - q));
                    unpin_job(j, q);
                    break;
                }
                const AheadItem& it = j.items[q];
                uint8_t* const dst_base = bank_base + (size_t) q * stride_;
                bool any_ok = false, all_ok = true;
                for (int r = 0; r < 3; ++r) {
                    if (it.bytes[r] == 0) continue;
                    if (it.host[r] == nullptr || it.dst_off[r] > stride_ || it.bytes[r] > stride_ - it.dst_off[r] ||
                        cudaMemcpyAsync(dst_base + it.dst_off[r], it.host[r], it.bytes[r], cudaMemcpyHostToDevice,
                                        stream_) != cudaSuccess) {
                        (void) cudaGetLastError();
                        all_ok = false;
                        break;
                    }
                    any_ok = true;
                }
                if (!any_ok) {
                    if (!all_ok) failed_.fetch_add(1, std::memory_order_relaxed);
                    unpin_one(it.sto);
                    if (q + 1 < j.n) {
                        add_drop(drop_mid_, (uint64_t) (j.n - (q + 1)));
                        unpin_job(j, q + 1);
                    }
                    break;
                }
                if (cudaEventRecord(ev_[j.bank][q], stream_) != cudaSuccess) {
                    (void) cudaGetLastError();
                    const uint64_t es0 = now_ns();
                    (void) cudaStreamSynchronize(stream_);
                    (void) cudaGetLastError();
                    const uint64_t es1 = now_ns();
                    if (es1 > es0) {
                        err_sync_ns += es1 - es0;
                        sync_ns_.fetch_add(es1 - es0, std::memory_order_relaxed);
                    }
                    failed_.fetch_add(1, std::memory_order_relaxed);
                    unpin_one(it.sto);
                    if (q + 1 < j.n) {
                        add_drop(drop_mid_, (uint64_t) (j.n - (q + 1)));
                        unpin_job(j, q + 1);
                    }
                    break;
                }
                if (flush_mode_ == 1 && q == 0) flush_stream();   // kick WDDM flush on first expert immediately
                slot_ok[q] = all_ok;
                issued = q + 1;
                issued_.fetch_add(1, std::memory_order_relaxed);
                if (!all_ok) {
                    failed_.fetch_add(1, std::memory_order_relaxed);
                    if (q + 1 < j.n) {
                        add_drop(drop_mid_, (uint64_t) (j.n - (q + 1)));
                        unpin_job(j, q + 1);
                    }
                    break;
                }
            }
            if ((flush_mode_ == 1 && issued > 1) || (flush_mode_ == 2 && issued > 0)) flush_stream();
            const uint64_t it1 = now_ns();
            if (it1 > it0 && it1 - it0 > err_sync_ns)
                issue_ns_.fetch_add((it1 - it0) - err_sync_ns, std::memory_order_relaxed);
            if (issued > 0) {
                jobs_iss_.fetch_add(1, std::memory_order_relaxed);
                const uint64_t pt0 = now_ns();
                const int other = j.bank ^ 1;
                for (int q = 0; q < issued; ++q) {
                    if (quit_atomic_.load(std::memory_order_acquire) ||
                        drain_atomic_.load(std::memory_order_acquire) ||
                        epoch_atomic_.load(std::memory_order_acquire) != my_gen) {
                        for (int u = q; u < issued; ++u) push_retire(j.bank, ev_[j.bank][u], j.items[u].sto);
                        break;
                    }
                    cudaError_t st = cudaEventQuery(ev_[j.bank][q]);
                    bool deferred_tail = false;
                    for (uint32_t it = 0; st == cudaErrorNotReady; ++it) {
                        if (quit_atomic_.load(std::memory_order_acquire) ||
                            drain_atomic_.load(std::memory_order_acquire) ||
                            epoch_atomic_.load(std::memory_order_acquire) != my_gen) {
                            for (int u = q; u < issued; ++u) push_retire(j.bank, ev_[j.bank][u], j.items[u].sto);
                            deferred_tail = true;
                            break;
                        }
                        for (int p = 0; p < 16; ++p) host_pause();
                        if ((it & 0x3u) == 0x3u && retire_cnt_[other] > 0) poll_retire_bank(other);
                        st = cudaEventQuery(ev_[j.bank][q]);
                    }
                    if (deferred_tail) break;
                    if (st == cudaSuccess && slot_ok[q] && !quit_atomic_.load(std::memory_order_acquire) &&
                        epoch_atomic_.load(std::memory_order_acquire) == my_gen) {
                        SlotState& ms = meta_[j.bank][q];
                        ms.layer = j.layer;
                        ms.expert = j.items[q].expert;
                        ms.ready_gen.store(my_gen, std::memory_order_release);
                        landed_.fetch_add(1, std::memory_order_relaxed);
                    } else if (st != cudaSuccess && st != cudaErrorNotReady) {
                        (void) cudaGetLastError();
                        failed_.fetch_add(1, std::memory_order_relaxed);
                    }
                    unpin_one(j.items[q].sto);
                }
                const uint64_t pt1 = now_ns();
                if (pt1 > pt0) poll_ns_.fetch_add(pt1 - pt0, std::memory_order_relaxed);
            }
            if (!retire_empty_all()) poll_retire_all();
            if (finish_job()) allow_spin = false;
        }
        sync_retire_all();
        {
            std::lock_guard<std::mutex> lk(mu_);
            retire_busy_ = false;
        }
        drain_cv_.notify_all();
    }

    int dev_id_ = 0;
    cudaStream_t stream_ = nullptr;
    uint8_t* bank_vram_[kAheadBanks] = {nullptr, nullptr};
    size_t stride_ = 0;
    int slots_ = 0;
    int flush_mode_ = 1;
    int prio_ = 1;
    int spin_us_ = 5000;
    cudaEvent_t ev_[kAheadBanks][kAheadMax] = {};
    RetireItem retire_[kAheadBanks][kAheadMax] = {};
    int retire_head_[kAheadBanks] = {};
    int retire_cnt_[kAheadBanks] = {};
    std::function<void(int)> unpin_;
    std::atomic<bool> active_{false};
    std::atomic<bool> quit_atomic_{false};
    std::atomic<bool> drain_atomic_{false};
    std::atomic<uint64_t> epoch_atomic_{0};
    std::atomic<uint64_t> pend_seq_{0};
    std::atomic<uint64_t> cur_gen_[kAheadBanks]{};
    SlotState meta_[kAheadBanks][kAheadMax];
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable drain_cv_;
    bool quit_ = false;
    bool has_pend_ = false;
    bool busy_ = false;
    bool retire_busy_ = false;
    bool drain_req_ = false;
    bool sleeping_ = false;
    uint64_t epoch_ = 0;
    uint64_t pend_gen_ = 0;
    uint64_t pend_ts_ns_ = 0;
    uint64_t seen_pend_seq_ = 0;
    AheadJob pend_{};
    std::thread th_;
    std::atomic<uint64_t> submitted_{0}, issued_{0}, landed_{0}, dropped_{0}, failed_{0};
    std::atomic<uint64_t> jobs_sub_{0}, jobs_pop_{0}, jobs_iss_{0};
    std::atomic<uint64_t> drop_pend_{0}, drop_gate_{0}, drop_mid_{0};
    std::atomic<uint64_t> wake_ns_{0}, gate_ns_{0}, issue_ns_{0}, poll_ns_{0}, sync_ns_{0};
};

}  // namespace maya::ds4::pcie
