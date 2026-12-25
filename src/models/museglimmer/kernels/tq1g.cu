// src/models/museglimmer/kernels/tq1g.cu - the graph steps the Loyal Puli 1.5 ternary pack needs beside the block
// dot itself (kernels/cuda/iq_kernels_tq1g.cuh): the per-input-channel scale and the 512-point Hadamard rotation the
// activations take before a TQ1_G product, and the per-row scale the product takes after it.
//
// A TQ1_G matrix W is stored in a rotated basis: W = diag(out_scale) * M * H512 * diag(in_scale), with M the ternary
// matrix the block holds, H512 the normalized 512-point Sylvester-Hadamard transform (9 butterfly stages, 1/sqrt(512)).
// So y = W x is computed as y = out_scale * (M . (H512 (in_scale * x))): the activation is scaled, rotated, then
// multiplied by the blocks, and the rows scaled.  Every value is fp32 here; the rotation is the same arithmetic the
// release's codec.py's `rot` runs (a 512-point transform over the row, scaled by 512^-1/2).
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

constexpr int kHad = 512;
constexpr int kThreads = 128;   // four warps: one row a block, four values a thread

// The 512-point Sylvester-Hadamard transform of one row, in place in shared memory: 9 butterfly stages, each a
// half-exchange of the row's 512 values, times 512^-1/2.  One block of 128 threads: thread t holds values t, t + 128,
// t + 256, t + 384 (four per thread, the strided layout the butterflies run over).
__device__ __forceinline__ void fwht512_row(float* v, float* sm) {
    const int t = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 4; ++i) sm[t + kThreads * i] = v[i];
    __syncthreads();
    // stages over the 9 bits of the index
    for (int stage = 0; stage < 9; ++stage) {
        const int bit = 1 << stage;
        for (int i = 0; i < 4; ++i) {
            const int idx = t + kThreads * i;
            if ((idx & bit) == 0) {
                const int j = idx | bit;
                const float a = sm[idx], b = sm[j];
                sm[idx] = a + b;
                sm[j] = a - b;
            }
        }
        __syncthreads();
    }
    constexpr float kInv = 0.044194173824159216f;   // 512^-1/2
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = sm[t + kThreads * i] * kInv;
    __syncthreads();
}

// x [rows][K] (bf16 rows, `act` of the window GEMM) -> out [rows][K] fp32: out[r][i] = (in_scale * x)[r][i] rotated
// by the 512-point Hadamard over each 512-value block of the row.  K a multiple of 512.
__global__ void __launch_bounds__(kThreads) tq1g_rot_kernel(const uint16_t* __restrict__ x, const float* __restrict__ in_scale,
                                                            float* __restrict__ out, int K, int rows) {
    __shared__ float sm[kHad];
    const int r = blockIdx.x, blk = blockIdx.y;
    const int base = blk * kHad;
    const int t = threadIdx.x;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = base + t + kThreads * i;
        const float xv = __uint_as_float((uint32_t) x[(size_t) r * K + idx] << 16);
        v[i] = xv * in_scale[idx];
    }
    fwht512_row(v, sm);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[(size_t) r * K + base + t + kThreads * i] = v[i];
}

// The same over fp32 rows (the embedding's lookup, which is not bf16): x -> rotated * in_scale.
__global__ void __launch_bounds__(kThreads) tq1g_rot_f32_kernel(const float* __restrict__ x, const float* __restrict__ in_scale,
                                                                float* __restrict__ out, int K, int rows) {
    __shared__ float sm[kHad];
    const int r = blockIdx.x, blk = blockIdx.y;
    const int base = blk * kHad;
    const int t = threadIdx.x;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = base + t + kThreads * i;
        v[i] = x[(size_t) r * K + idx] * in_scale[idx];
    }
    fwht512_row(v, sm);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[(size_t) r * K + base + t + kThreads * i] = v[i];
}

// y[t][r] *= out_scale[r]: the per-row factor after a TQ1_G product.
__global__ void __launch_bounds__(256) tq1g_row_scale_kernel(float* __restrict__ y, const float* __restrict__ out_scale, int rows,
                                                             int ld, int cols) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float s = out_scale[r];
    for (int c = 0; c < cols; ++c) y[(size_t) c * ld + r] *= s;
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer tq1g ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

void tq1g_rot(const void* x, bool x_bf16, const float* in_scale, float* out, int K, int rows, void* stream) {
    if (K % kHad != 0) throw std::runtime_error("museglimmer tq1g: K is not a multiple of 512");
    const dim3 grid((unsigned) rows, (unsigned) (K / kHad));
    if (x_bf16)
        tq1g_rot_kernel<<<grid, kThreads, 0, (cudaStream_t) stream>>>((const uint16_t*) x, in_scale, out, K, rows);
    else
        tq1g_rot_f32_kernel<<<grid, kThreads, 0, (cudaStream_t) stream>>>((const float*) x, in_scale, out, K, rows);
    check("rot");
}

void tq1g_row_scale(float* y, const float* out_scale, int rows, int ld, int cols, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    tq1g_row_scale_kernel<<<(unsigned) ((rows + 255) / 256), 256, 0, (cudaStream_t) stream>>>(y, out_scale, rows, ld, cols);
    check("row_scale");
}

}  // namespace basalt::models::museglimmer
