// src/kernels/cuda/iq_kernels_tq1g.cuh - the Loyal Puli 1.5 ternary format (ggml type 144, block_tq1_g): the
// per-entry dot (vec_dot_tq1_g_q8_1), the decode-once Split (SplitTq1G) and the flat dequantizer (dq_tq1_g).  The
// format is glimmer-ternary-v1 (LoyalAI/Loyal-Puli-1.5-30B): a 256-value super-block holding 256 trits packed five
// to a byte in TQ1_0's order, one 2-bit gain index per 16 weights (0.62 / 0.86 / 1.12 / 1.48) and one 8-bit log
// scale per 128 weights, 2^((s - 128) / 24).  A weight is trit * gain * scale, trit in {-1, 0, +1}.  The 512-point
// Hadamard rotation and the per-channel / per-row factors are the museglimmer graph's (models/museglimmer/tq1g.hpp),
// not the block's.
#pragma once

#include "iq_kernels_vecdot.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

// The gains of the 2-bit gain index.
__device__ __forceinline__ float tq1_g_gain(int g) { return g == 0 ? 0.62f : g == 1 ? 0.86f : g == 2 ? 1.12f : 1.48f; }
// The 8-bit log scale: 2^((s - 128) / 24).
__device__ __forceinline__ float tq1_g_scale(int s) { return exp2f((float) (s - 128) * (1.0f / 24.0f)); }

// The 16 trits of chunk c (weights 16c .. 16c + 15), each as int8 +1 / 0 / -1 packed four to a word: w[0] is
// weights 0..3, w[1] 4..7, w[2] 8..11, w[3] 12..15.  A base-3 digit d of a byte q is ((q * 3^d) * 3) >> 8 (0, 1 or 2;
// one is subtracted for the trit).  The packing (TQ1_0's): qs[j] (j 0..31) holds the digits of weights 32 n + j for
// n = 0..4; qs[32 + j] (j 0..15) those of weights 160 + 16 n + j; qh[j] (j 0..3) those of weights 240 + 4 n + j.
// So chunks 0..9 are digits 0..4 of qs[16 (c % 2) + j]; chunks 10..14 digits 0..4 of qs[32 + j]; chunk 15 the digits
// of qh[j % 4].
//
// Four digits at one level are one word's worth: the four bytes are split into the two 16-bit lanes of a uint32 (odd
// bytes shifted down), each lane multiplied by the level and by 3 without leaving its 16 bits (255 * 81 * 3 = 61965),
// shifted down and gathered back in order by __byte_perm.  Then +0x7F and flip the top bit maps 0, 1, 2 to -1, 0, +1
// in every byte at once (t + 127 never carries out of its byte).  Same trits, same words, as the per-byte form.
__device__ __forceinline__ int tq1_g_digit_word(uint32_t q, int p) {
    constexpr uint32_t kEven = 0x00FF00FFu;
    const uint32_t lo = (((((q & kEven) * (uint32_t) p) & kEven) * 3u) >> 8) & kEven;
    const uint32_t hi = ((((((q >> 8) & kEven) * (uint32_t) p) & kEven) * 3u) >> 8) & kEven;
    const uint32_t d = (uint32_t) __byte_perm(lo, hi, 0x6240);   // four base-3 digits, one a byte
    return (int) ((d + 0x7F7F7F7Fu) ^ 0x80808080u);
}

// Four consecutive bytes as a word.  The 58-byte blocks are 2-byte aligned (58 is even, and so is every block offset),
// so the 16 bytes of a chunk are read as eight 16-bit loads rather than sixteen byte loads: the same bytes, half the
// load instructions of the byte-wise form.
__device__ __forceinline__ uint32_t tq1_g_word(const uint16_t* q0, const uint16_t* q1) {
    return (uint32_t) *q0 | ((uint32_t) *q1 << 16);
}

// The 16 bytes at `q` as the four words w[0..3] of four trits each.
__device__ __forceinline__ void tq1_g_chunk_words(const uint16_t* __restrict__ q, int p, int (&w)[4]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = tq1_g_digit_word(tq1_g_word(q + 2 * k, q + 2 * k + 1), p);
}

// The chunk's 16 bytes and its per-word level, picked without a branch: the sixteen bytes a chunk reads are the same
// words whichever of the three kinds it is, so the source pointer and the digit level are selects, not a control-flow
// ladder (a warp's 32 lanes take different chunks at once: the ladder cost 1.5x the whole mat-vec).  Chunk 15 reads
// qh with stride 0 (the same four-byte word every time) and level 3^k; chunks 10..14 read qs[32..47] at level
// 3^(c - 10); chunks 0..9 read qs[16 (c & 1)..] at level 3^(c >> 1).  Same bytes, same words, same trits.
__device__ __forceinline__ void tq1_g_chunk(const block_tq1_g* b, int c, int (&w)[4]) {
    static constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
    const bool last = c >= 15;
    const bool hi = c >= 10;
    const uint16_t* q = last ? reinterpret_cast<const uint16_t*>(b->qh)
                             : reinterpret_cast<const uint16_t*>(b->qs + (hi ? 32 : 16 * (c & 1)));
    const int stride = last ? 0 : 2;
    // chunk 15 reads qh and takes kPow3[k] per word instead: the select keeps the lookup in range
    const int level = last ? 1 : kPow3[hi ? (c - 10) : (c >> 1)];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q0 = k * stride;
        w[k] = tq1_g_digit_word(tq1_g_word(q + q0, q + q0 + 1), last ? kPow3[k] : level);
    }
}

// A chunk's dot with its 16 int8 activations: the trits are dp4a operands (0 stays 0, +-1 stays +-1).
__device__ __forceinline__ int tq1_g_chunk_dot(const int (&w)[4], const int8_t* qs) {
    const int* a = (const int*) qs;
    int s = 0;
    s = ggml_cuda_dp4a(w[0], a[0], s);
    s = ggml_cuda_dp4a(w[1], a[1], s);
    s = ggml_cuda_dp4a(w[2], a[2], s);
    s = ggml_cuda_dp4a(w[3], a[3], s);
    return s;
}

// One call of Fmt<144> (ipb = 8 a super-block, step = 1): iqs is the call index 0..7, 32 values = two 16-weight
// chunks = one q8_1 block.  Each chunk carries its own gain and its half's log scale.  The call's two chunks are 2 iqs
// and 2 iqs + 1, whose log-scale byte (c >> 3) is the same one, so the scale is decoded once for both.
__device__ __forceinline__ float vec_dot_tq1_g_q8_1(const void* __restrict__ vbq, const block_q8_1* __restrict__ bq8_1,
                                                     const int& kbx, const int& iqs) {
    const block_tq1_g* b = (const block_tq1_g*) vbq + kbx;
    const block_q8_1* y = bq8_1 + iqs;
    const float s = tq1_g_scale(b->s[iqs >> 2]);
    float sum = 0.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int c = 2 * iqs + h;
        int w[4];
        tq1_g_chunk(b, c, w);
        const int sumi = tq1_g_chunk_dot(w, y->qs + 16 * h);
        const int g = (b->g[c >> 2] >> (2 * (c & 3))) & 3;
        sum += (float) sumi * tq1_g_gain(g) * s;
    }
    return __low2float(y->ds) * sum;
}

// The decode-once Split: a call's trits, gains and scales read once, applied to every column with the arithmetic of
// vec_dot_tq1_g_q8_1.
struct SplitTq1G {
    struct W { int t[8]; float a[2]; };   // t[0..3]: chunk 2 iqs, t[4..7]: chunk 2 iqs + 1; a[h]: gain * scale
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_tq1_g* b = (const block_tq1_g*) vbq + kbx;
        W r;
        // the pair's two chunks share one log-scale byte (c >> 3 is iqs >> 2 for both: c = 2 iqs, 2 iqs + 1)
        const float s = tq1_g_scale(b->s[iqs >> 2]);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = 2 * iqs + h;
            int w[4];
            tq1_g_chunk(b, c, w);
#pragma unroll
            for (int k = 0; k < 4; ++k) r.t[4 * h + k] = w[k];
            r.a[h] = tq1_g_gain((b->g[c >> 2] >> (2 * (c & 3))) & 3) * s;
        }
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const block_q8_1* y = bq8_1 + iqs;
        const int a0[4] = {r.t[0], r.t[1], r.t[2], r.t[3]};
        const int a1[4] = {r.t[4], r.t[5], r.t[6], r.t[7]};
        const int s0 = tq1_g_chunk_dot(a0, y->qs + 0);
        const int s1 = tq1_g_chunk_dot(a1, y->qs + 16);
        return __low2float(y->ds) * ((float) s0 * r.a[0] + (float) s1 * r.a[1]);
    }
};

// The flat dequantizer: superblock `ibs` is 256 values; thread tid (0..31) writes 8 values (half a 16-weight chunk).
template<typename dst_t>
__device__ void dq_tq1_g(const void* vx, int64_t ibs, dst_t* yy, int tid) {
    const block_tq1_g* b = (const block_tq1_g*) vx + ibs;
    const int c = tid >> 1, h = tid & 1;   // chunk 0..15, its half (8 weights)
    int w[4];
    tq1_g_chunk(b, c, w);
    const float a = tq1_g_gain((b->g[c >> 2] >> (2 * (c & 3))) & 3) * tq1_g_scale(b->s[c >> 3]);
    const int w0 = w[2 * h + 0], w1 = w[2 * h + 1];
    dst_t* y = yy + tid * 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y[j] = (dst_t) ((float) (int8_t) (w0 >> (8 * j)) * a);
        y[j + 4] = (dst_t) ((float) (int8_t) (w1 >> (8 * j)) * a);
    }
}

}  // namespace
}  // namespace basalt::kernels
