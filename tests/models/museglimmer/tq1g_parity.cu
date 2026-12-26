// tests/models/museglimmer/tq1g_parity.cu - the Loyal Puli 1.5 ternary graph on the device against host references:
// the TQ1_G block dot (iq_mmvq type 144, the decode-once Split) against the block arithmetic of
// include/basalt/artifact/dequant.hpp, and the 512-point rotation + per-channel/per-row scale of
// models/museglimmer/kernels/tq1g.cu against a host Hadamard transform. Exit 77 without a GPU.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++fails;
}

// The host reference of one TQ1_G block's contribution to y[row] = W[row] . x: the dequantized block times the
// q8_1-rounded activation x.  The dot the kernel computes runs on q8_1 blocks (32 values, fp16 d), so the reference
// multiplies the dequantized weight by the same rounded activations.
double block_dot(const uint8_t* blk, const std::vector<int8_t>& qs, const std::vector<float>& d8, int nblk) {
    float w[256];
    basalt::dequantize_tq1_g(blk, w);
    double s = 0.0;
    for (int b = 0; b < 8; ++b) {
        double part = 0.0;
        for (int j = 0; j < 32; ++j) part += (double) w[32 * b + j] * (double) qs[(size_t) b * 32 + j];
        s += part * (double) d8[b];
    }
    return s;
}

void dot_case(int rows, int K, std::mt19937& g) {
    const int nb = K / 256;
    std::vector<uint8_t> w((size_t) rows * nb * 58);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& v : w) v = (uint8_t) byte(g);
    // keep the log scales in a normal range (the byte is a log2 scale / 24 around 128)
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        w[b * 58 + 56] = (uint8_t) (120 + (g() % 16));
        w[b * 58 + 57] = (uint8_t) (120 + (g() % 16));
    }
    // one activation row, rounded the way the engine's q8_1 path rounds it
    std::vector<float> x((size_t) K);
    std::uniform_int_distribution<int> tok(-64, 64);
    for (int i = 0; i < K; ++i) x[(size_t) i] = (float) tok(g) * 0.01f;
    const int nqb = K / 32;
    std::vector<uint8_t> xq((size_t) nqb * 36);
    std::vector<int8_t> qs((size_t) K);
    std::vector<float> d8((size_t) nqb);
    for (int b = 0; b < nqb; ++b) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[(size_t) b * 32 + j]));
        __half dh = __float2half(amax / 127.f);
        const float d = __half2float(dh);
        float sum = 0.f;
        for (int j = 0; j < 32; ++j) {
            const int8_t q = (int8_t) std::lround(x[(size_t) b * 32 + j] / (d > 0 ? d : 1.f));
            qs[(size_t) b * 32 + j] = q;
            sum += (float) q;
            xq[(size_t) b * 36 + 4 + j] = (uint8_t) q;
        }
        const __half sh = __float2half(d * sum);
        std::memcpy(&xq[(size_t) b * 36], &dh, 2);
        std::memcpy(&xq[(size_t) b * 36 + 2], &sh, 2);
        d8[(size_t) b] = d;
    }
    uint8_t* dw = nullptr;
    uint8_t* dx = nullptr;
    float* dy = nullptr;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&dx, xq.size());
    cudaMalloc(&dy, (size_t) rows * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    basalt::kernels::iq_mmvq(144, dw, dx, dy, K, rows, 1, nullptr);
    std::vector<float> y((size_t) rows);
    cudaMemcpy(y.data(), dy, (size_t) rows * 4, cudaMemcpyDeviceToHost);
    double max_rel = 0.0, max_abs = 0.0, worst_ref = 0.0;
    for (int r = 0; r < rows; ++r) {
        double ref = 0.0;
        for (int b = 0; b < nb; ++b) {
            std::vector<int8_t> qblk(qs.begin() + (size_t) b * 256, qs.begin() + (size_t) (b + 1) * 256);
            std::vector<float> dblk(d8.begin() + (size_t) b * 8, d8.begin() + (size_t) (b + 1) * 8);
            ref += block_dot(w.data() + ((size_t) r * nb + b) * 58, qblk, dblk, 8);
        }
        const double e = std::fabs((double) y[(size_t) r] - ref);
        max_abs = std::max(max_abs, e);
        worst_ref = std::max(worst_ref, std::fabs(ref));
        if (std::fabs(ref) > 1e-6) max_rel = std::max(max_rel, e / std::fabs(ref));
    }
    std::printf("       iq_mmvq TQ1_G %d x %d: max abs %.6g (ref absmax %.6g), max rel %.3g\n", rows, K, max_abs, worst_ref,
                max_rel);
    check(max_rel < 2e-3, "iq_mmvq type 144 against the host block dot");
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
}

// iq_mmvq type 144 at n = 1, 8, 17 and 40 columns: a column's result must be the bits of the single-column call on
// that column (the kernel's column passes and its wider tiles group no partial sums across columns).
void cols_case(int rows, int K, std::mt19937& g) {
    const int nb = K / 256, xb = K / 32;
    std::vector<uint8_t> w((size_t) rows * nb * 58);
    std::uniform_int_distribution<int> byte(0, 255);
    for (auto& v : w) v = (uint8_t) byte(g);
    for (size_t b = 0; b < (size_t) rows * nb; ++b) {
        w[b * 58 + 56] = (uint8_t) (120 + (g() % 16));
        w[b * 58 + 57] = (uint8_t) (120 + (g() % 16));
    }
    const int counts[] = {1, 8, 17, 40};
    const int cmax = 40;    std::vector<uint8_t> xq((size_t) cmax * xb * 36);
    for (int c = 0; c < cmax; ++c) {
        std::uniform_int_distribution<int> q(-127, 127);
        const float d = 0.011f + 0.001f * (float) (c % 7);
        for (int b = 0; b < xb; ++b) {
            __half dh = __float2half(d);
            std::memcpy(&xq[((size_t) c * xb + b) * 36], &dh, 2);
            const __half sh = __float2half(3.5f);
            std::memcpy(&xq[((size_t) c * xb + b) * 36 + 2], &sh, 2);
            for (int j = 0; j < 32; ++j)
                xq[((size_t) c * xb + b) * 36 + 4 + j] = (uint8_t) (int8_t) q(g);
        }
    }
    uint8_t *dw = nullptr, *dx = nullptr;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&dx, xq.size());
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    std::vector<float> y((size_t) cmax * rows);
    bool ok = true;
    for (int nc : counts) {
        cudaMemcpy(dx, xq.data(), xq.size(), cudaMemcpyHostToDevice);
        float* dy = nullptr;
        cudaMalloc(&dy, (size_t) nc * rows * 4);
        cudaMemset(dy, 0, (size_t) nc * rows * 4);
        basalt::kernels::iq_mmvq(144, dw, dx, dy, K, rows, nc, nullptr);
        cudaMemcpy(y.data(), dy, (size_t) nc * rows * 4, cudaMemcpyDeviceToHost);
        // the same call one column at a time, on the same bytes
        for (int c = 0; c < nc; ++c) {
            float* dy1 = nullptr;
            cudaMalloc(&dy1, (size_t) rows * 4);
            cudaMemset(dy1, 0, (size_t) rows * 4);
            basalt::kernels::iq_mmvq(144, dw, dx + (size_t) c * xb * 36, dy1, K, rows, 1, nullptr);
            std::vector<float> y1((size_t) rows);
            cudaMemcpy(y1.data(), dy1, (size_t) rows * 4, cudaMemcpyDeviceToHost);
            for (int r = 0; r < rows && ok; ++r) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &y[(size_t) c * rows + r], 4);
                std::memcpy(&b, &y1[(size_t) r], 4);
                if (a != b) ok = false;
            }
            cudaFree(dy1);
        }
        cudaFree(dy);
    }
    std::printf("       iq_mmvq TQ1_G %d x %d ncols 1, 8, 17, 40: columns bitwise equal to the one-column call\n", rows, K);
    check(ok, "iq_mmvq type 144 column count does not change a column's bits");
    cudaFree(dw);
    cudaFree(dx);
}

void rot_case(int rows, int K) {
    std::mt19937 g(11);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> x((size_t) rows * K), s((size_t) K);
    for (auto& v : x) v = u(g);
    for (auto& v : s) v = 0.5f + (u(g) + 1.f);
    // host reference: (in_scale * x) rotated by H512 / sqrt(512) over each 512-value block
    std::vector<float> ref = x;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < K; ++i) ref[(size_t) r * K + i] *= s[(size_t) i];
    const double inv = 1.0 / std::sqrt(512.0);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < K / 512; ++b) {
            std::vector<double> v(512);
            for (int i = 0; i < 512; ++i) v[i] = ref[(size_t) r * K + b * 512 + i];
            for (int stage = 0; stage < 9; ++stage) {
                const int bit = 1 << stage;
                for (int i = 0; i < 512; ++i)
                    if ((i & bit) == 0) {
                        const double a = v[i], c = v[i | bit];
                        v[i] = a + c;
                        v[i | bit] = a - c;
                    }
            }
            for (int i = 0; i < 512; ++i) ref[(size_t) r * K + b * 512 + i] = (float) (v[i] * inv);
        }
    float *dx = nullptr, *ds = nullptr, *dy = nullptr;
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&ds, s.size() * 4);
    cudaMalloc(&dy, x.size() * 4);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, s.data(), s.size() * 4, cudaMemcpyHostToDevice);
    basalt::models::museglimmer::tq1g_rot(dx, false, ds, dy, K, rows, nullptr);
    std::vector<float> y(x.size());
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    double max_abs = 0.0;
    for (size_t i = 0; i < y.size(); ++i) max_abs = std::max(max_abs, (double) std::fabs(y[i] - ref[i]));
    std::printf("       tq1g_rot %d x %d: max abs %.6g\n", rows, K, max_abs);
    check(max_abs < 1e-3, "tq1g_rot against the host Hadamard-512 reference");
    // the per-row scale after the product
    float* dout = nullptr;
    cudaMalloc(&dout, x.size() * 4);
    std::vector<float> outs((size_t) rows);
    for (int r = 0; r < rows; ++r) outs[(size_t) r] = 0.25f * (float) (r + 1);
    float* dos = nullptr;
    cudaMalloc(&dos, outs.size() * 4);
    cudaMemcpy(dos, outs.data(), outs.size() * 4, cudaMemcpyHostToDevice);
    std::vector<float> yy((size_t) rows * K);
    for (size_t i = 0; i < yy.size(); ++i) yy[i] = 1.0f;
    cudaMemcpy(dout, yy.data(), yy.size() * 4, cudaMemcpyHostToDevice);
    basalt::models::museglimmer::tq1g_row_scale(dout, dos, rows, K, 1, nullptr);
    std::vector<float> got((size_t) rows * K);
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    bool ok = true;
    for (int r = 0; r < rows; ++r) ok = ok && std::fabs(got[(size_t) r] - outs[(size_t) r]) < 1e-6f;
    check(ok, "tq1g_row_scale multiplies each row by its factor");
    cudaFree(dx);
    cudaFree(ds);
    cudaFree(dy);
    cudaFree(dout);
    cudaFree(dos);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    std::mt19937 g(5);
    dot_case(8, 256, g);
    dot_case(16, 512, g);
    dot_case(4, 6656, g);
    cols_case(16, 1024, g);
    cols_case(1536, 1024, g);   // n_out >= 1024: the rows-a-warp kernel takes ncols 5..8 and past 16
    cols_case(1029, 1024, g);   // an odd row count: the last row group's rows past n_out
    rot_case(2, 512);
    rot_case(3, 6656);
    std::printf("tq1g_parity: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
