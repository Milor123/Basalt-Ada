// src/models/museglimmer/kernels/tq1g.cu - the graph steps the Loyal Puli 1.5 ternary pack needs beside the block
// dot itself (kernels/cuda/iq_kernels_tq1g.cuh): the per-input-channel scale and the 512-point Hadamard rotation the
// activations take before a TQ1_G product, the per-row scale the product takes after it, and the form the prompt path's
// int8 tensor-core products read the blocks in (tq1g_to_i8).
//
// A TQ1_G matrix W is stored in a rotated basis: W = diag(out_scale) * M * H512 * diag(in_scale), with M the ternary
// matrix the block holds, H512 the normalized 512-point Sylvester-Hadamard transform (9 butterfly stages, 1/sqrt(512)).
// So y = W x is computed as y = out_scale * (M . (H512 (in_scale * x))): the activation is scaled, rotated, then
// multiplied by the blocks, and the rows scaled.  Every value is fp32 here; the rotation is the same arithmetic the
// release's codec.py's `rot` runs (a 512-point transform over the row, scaled by 512^-1/2).
#include "basalt/models/museglimmer/kernels.hpp"

#include "basalt/prefill/i8_rows.cuh"
#include "../../../kernels/cuda/iq_kernels_tq1g.cuh"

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

namespace {

// A TQ1_G row as int8 rows (prefill/i8_gemm.hpp's form): thread t holds the 16-weight chunks c = t, t + 256, ..., decodes
// them once for the row's largest magnitude and once to write the codes.  A chunk's 16 weights are its trits (trit = -1,
// 0, +1) times one factor a = gain * log scale, and rint(trit * a * inv) = trit * rint(a * inv) exactly (the product
// with +-1 is a sign), so the chunk's 16 codes are one rounded magnitude times its trits.
__global__ void __launch_bounds__(256) tq1g_to_i8_kernel(const block_tq1_g* __restrict__ w, const float* __restrict__ out_scale,
                                                        int64_t K, int8_t* __restrict__ codes, float* __restrict__ scales) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const block_tq1_g* const row = w + (int64_t) r * (K / 256);
    const int nchunk = (int) K / 16;
    const int64_t out = (int64_t) r * K;
    // the chunk's factor times its largest trit magnitude (0 when all 16 trits are zero)
    const auto chunk_amax = [&](int c) {
        int wd[4];
        basalt::kernels::tq1_g_chunk(row + c / 16, c & 15, wd);
        const bool nz = (wd[0] | wd[1] | wd[2] | wd[3]) != 0;
        const block_tq1_g* b = row + c / 16;
        const int g = (b->g[(c & 15) >> 2] >> (2 * (c & 3))) & 3;
        return nz ? basalt::kernels::tq1_g_gain(g) * basalt::kernels::tq1_g_scale(b->s[(c & 15) >> 3]) : 0.0f;
    };
    float m = 0.0f;
    for (int c = threadIdx.x; c < nchunk; c += 256) m = fmaxf(m, chunk_amax(c));
    const float amax = basalt::prefill::i8::block_amax<256>(m, red);
    const float inv = basalt::prefill::i8::row_inv(amax);
    for (int c = threadIdx.x; c < nchunk; c += 256) {
        const block_tq1_g* b = row + c / 16;
        const int ch = c & 15;
        int wd[4];
        basalt::kernels::tq1_g_chunk(b, ch, wd);
        const int g = (b->g[ch >> 2] >> (2 * (ch & 3))) & 3;
        const float a = basalt::kernels::tq1_g_gain(g) * basalt::kernels::tq1_g_scale(b->s[ch >> 3]);
        const int qa = (amax > 0.0f) ? (int) max(-127, min(127, __float2int_rn(a * inv))) : 0;
        uint32_t o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t v = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int trit = (int) (int8_t) (wd[k] >> (8 * j));
                v |= ((uint32_t) (uint8_t) (int8_t) (trit * qa)) << (8 * j);
            }
            o[k] = v;
        }
        *reinterpret_cast<uint4*>(codes + out + (int64_t) c * 16) = make_uint4(o[0], o[1], o[2], o[3]);
    }
    if (threadIdx.x == 0) scales[r] = basalt::prefill::i8::row_scale(amax) * out_scale[r];
}

}  // namespace

void tq1g_to_i8(const void* w, const float* out_scale, int64_t rows, int64_t K, int8_t* codes, float* scales, void* stream) {
    if (K % 256 != 0 || K > (int64_t) 1 << 30) throw std::runtime_error("museglimmer tq1g: int8 rows of K = " + std::to_string(K));
    if (rows <= 0) return;
    tq1g_to_i8_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>((const block_tq1_g*) w, out_scale, K, codes, scales);
    check("to_i8");
}

}  // namespace basalt::models::museglimmer
