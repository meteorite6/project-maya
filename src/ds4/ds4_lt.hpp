// src/ds4/ds4_lt.hpp - the prompt path's dense GEMMs on hipBLASLt (AMD): each shape's fastest kernel, measured here.
//
// hipBLASLt's own first pick for these shapes is often a slow kernel (gfx1151, a chunk of 2048 rows: ~5 TFLOP/s, the
// best of its candidates ~25-35): the first product of a shape times the heuristic's candidates once on this GPU and
// keeps the fastest, every later one runs it.
#pragma once
#include <cstdint>

namespace maya::ds4::lt {

/// y[r][c] = x[r] . W[c] for r < t, c < n: W FP16 [n][k] row-major, x FP16 rows of ldx, y FP32 rows of ldy (beta 0).
/// false: not taken (not an AMD build with hipBLASLt, DS4_LT=0, fewer than kMinRows rows, no candidate runs) - the
/// caller's cuBLAS / hipBLAS then.
bool gemm(void* stream, const uint16_t* W, int n, int k, const uint16_t* x, int ldx, int t, float* y, int ldy);

/// The same product for a family of shapes (an attention's scores: a count of keys that changes from one product to
/// the next): the kernel measured once for the bucket of n and k (powers of two), then taken by every shape of the
/// bucket that it runs.
bool gemm_loose(void* stream, const uint16_t* W, int n, int k, const uint16_t* x, int ldx, int t, float* y, int ldy);

/// y[r][c] = sum over j < k of x[r][j] A[j][c], for r < t, c < n: A FP16 [k][la] row-major (its first n columns), x
/// FP16 rows of ldx, y FP32 rows of ldy.  loose: as gemm_loose.
bool gemm_n(void* stream, const uint16_t* A, int la, int n, int k, const uint16_t* x, int ldx, int t, float* y, int ldy,
            bool loose = false);

constexpr int kMinRows = 64;   // (fewer: the BLAS's own GEMV-like kernels)

/// The file the picks are kept in (the pack's lt-picks.txt, or MAYA_DS4_LT_STORE's): each line a GPU kind and hipBLASLt
/// version's kernel for one shape, read at the first product on a device and taken where it still runs the shape; a
/// new pick is added. Unset or empty: measured each start. setting: the engine's setting that names another file - a
/// store that does not open for writing is logged once, with its path and that setting.
void set_store(const char* path, const char* setting = nullptr);

/// Whether this build has hipBLASLt (an AMD build with it; DS4_LT=0 counts as without).
bool available();

/// CUDA sm_89+/sm_120 FP8 E4M3 dense GEMM support via cublasLt (gated by DS4_DENSE_FP8).
/// Bitmask: bit0=gemm(), bit1=shared s1/s3, bit2=wq_b, bit3=wo_a, bit4=eg_wkv (DS4_DENSE_FP8=1 enables all 0x1F).
int fp8_dense_mask();

/// Per-device device-memory scale slot (2 floats: [0]=scale for cublasLt, [1]=amax scratch). slot in [0..31].
float* fp8_scale_slot(int slot);

/// Per-device constant float scale on device (e.g. 0.5f for fused o8 output from sparse_attn_fp8).
float* fp8_const_scale(float val, void* stream);

/// Quantize FP16 [rows][cols] (stride lds) -> FP8 E4M3 [rows][cols] (stride ldd) with per-tensor scale in d_slot[0].
void fp8_quant_f16(const uint16_t* src, int rows, int cols, int lds,
                   uint8_t* dst, int ldd, float* d_slot, void* stream);

/// FP8 E4M3 GEMM via cublasLt: Y[rows][n] (ldy, out_f16 ? FP16 : FP32) = X[rows][k] (ldx) @ W[n][k]^T (ldw).
bool fp8_gemm(void* stream, const uint8_t* W, int ldw, const float* d_w_scale,
              const uint8_t* X, int ldx, const float* d_x_scale,
              void* Y, int ldy, bool out_f16, int n, int rows, int k,
              void* ws, size_t ws_bytes);

/// Strided-batched FP8 E4M3 GEMM via cublasLt (for wo_a: batch=OG slices).
bool fp8_gemm_strided_batched(void* stream,
                              const uint8_t* W, int ldw, long long strideW, const float* d_w_scale,
                              const uint8_t* X, int ldx, long long strideX, const float* d_x_scale,
                              void* Y, int ldy, long long strideY, bool out_f16,
                              int n, int rows, int k, int batch,
                              void* ws, size_t ws_bytes);

}  // namespace maya::ds4::lt
