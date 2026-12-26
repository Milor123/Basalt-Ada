// tests/models/museglimmer/tq1g_bench.cu - the Loyal Puli 1.5 ternary decode path's per-token cost.  One token's
// TQ1_G graph on 52 layers (six projections a layer) plus the head: the activation rotation (in_scale + 512-point
// Hadamard), the q8_1 quantize, the TQ1_G mat-vec (iq_mmvq type 144, one column) and the per-row scale.  The whole
// sequence is captured as one graph and replayed, so each pass pays the graph's launch overhead, not a host call.
//
// The head is the pack's real one: the converter rounds the output head to Q4_0 with the rotation and in_scale baked
// into the weights (tools/convert/checkpoint_loyalpuli.py: matrix_head -> affine), so the head's step is the q8_1
// quantize, the Q4_0 mat-vec (native_mmvq type 2) and the row scale - no rotation.  The six layer projections stay
// TQ1_G.  The summary line reports the bytes and time of that mixed real step, each shape at its own format.
//
//     build/museglimmer_tq1g_bench [iters] [mode]
//       mode 0 (default): the whole step, one line per projection kind
//       mode 1: the step's parts (mat-vec only / rotations only / rotations + quantize / row scale only)
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace K = basalt::kernels;
namespace M = basalt::models::museglimmer;

// The card's read bandwidth: a grid-stride sum of 16-byte loads (the floor the mat-vec is held to).
__global__ void read_kernel(const uint4* __restrict__ p, size_t n, unsigned* __restrict__ out) {
    unsigned a = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldcs(p + i);
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) *out = a;
}

// A failed CUDA call aborts the bench with a non-zero exit (also from inside the double-returning timing lambda: a
// timing is never reported for a failed graph).
struct CudaFailure {
    const char* what;
    cudaError_t err;
};
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) throw CudaFailure{#x, e_}; } while (0)

constexpr int kLayers = 52;
// 0 = rot, 1 = quantize, 2 = mat-vec, 3 = row scale: the four passes of one projection's graph
constexpr int kRot = 1, kQuant = 2, kMv = 4, kScale = 8;

struct Proj {
    const char* name;
    int n_out, n_in, per_layer;
    int type = 144;             // the projection's stored ggml type: 144 (TQ1_G) for the layers, 2 (Q4_0) for the head
    uint8_t* w = nullptr;
    size_t rb = 0;              // one row's bytes
    float* y = nullptr;         // per_layer buffers of n_out floats
    float* in_scale = nullptr;  // n_in (TQ1_G only)
    float* out_scale = nullptr; // n_out (TQ1_G only: the head's factor is baked into its Q4_0 blocks)
    void* q = nullptr;          // the q8_1 blocks of one column
    float* rot = nullptr;       // the rotated activation (one row, n_in; TQ1_G only)
    const void* x = nullptr;    // the input row (one fp32 row of n_in)
};

// One projection's graph step at `layer` (the buffers are the same for every layer: the shape's weights are read
// end to end every layer, so a 52-layer sequence is cold after the first).  A Q4_0 projection (the head) is the pack's
// plain matrix: quantize the activation straight from x, the Q4_0 mat-vec, no rotation and no row scale.
static void step(const Proj& p, int what, cudaStream_t s) {
    for (int j = 0; j < p.per_layer; ++j) {
        float* y = p.y + (size_t) j * p.n_out;
        if (p.type == 144) {
            if (what & kRot) M::tq1g_rot(p.x, false, p.in_scale, p.rot, p.n_in, 1, s);
            if (what & kQuant) K::quantize_q8_1_rows(p.rot, 1, p.n_in, p.q, s);
            if (what & kMv) K::iq_mmvq(144, p.w, p.q, y, p.n_in, p.n_out, 1, s);
            if (what & kScale) M::tq1g_row_scale(y, p.out_scale, p.n_out, p.n_out, 1, s);
        } else {
            if (what & kQuant) K::quantize_q8_1_rows((const float*) p.x, 1, p.n_in, p.q, s);
            if (what & kMv) K::native_mmvq(p.type, p.w, p.q, y, p.n_in, p.n_out, 1, s);
        }
    }
}

static double run(int iters, int mode) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    int sms = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    {
        const size_t bytes = (size_t) 1 << 30;
        uint4* p = nullptr;
        unsigned* o = nullptr;
        CK(cudaMalloc(&p, bytes));
        CK(cudaMalloc(&o, 4));
        CK(cudaMemset(p, 1, bytes));
        read_kernel<<<sms * 8, 256>>>(p, bytes / 16, o);
        cudaEventRecord(a);
        for (int i = 0; i < 10; ++i) read_kernel<<<sms * 8, 256>>>(p, bytes / 16, o);
        cudaEventRecord(b);
        CK(cudaEventSynchronize(b));
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        std::printf("read bandwidth: %.1f GB/s\n", 10.0 * bytes / (ms * 1e-3) / 1e9);
        cudaFree(p);
        cudaFree(o);
    }
    std::mt19937 rng(7);
    Proj ps[] = {{"q / attn_gate", 4096, 6656, 2}, {"o", 6656, 4096, 1}, {"gate / up", 19968, 6656, 2},
                 {"down", 6656, 19968, 1}};
    // the head as the pack stores it: Q4_0, its rotation and in_scale baked into the weights
    Proj head{"head", 202048, 6656, 1};
    head.type = 2;
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    float* dact = nullptr;
    CK(cudaMalloc(&dact, 19968 * 4));   // one fp32 activation row (the prompt path's rows)
    {
        std::vector<float> hx(19968);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (float& v : hx) v = nd(rng);
        CK(cudaMemcpy(dact, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    }
    auto alloc = [&](Proj& p) {
        const int be = p.type == 144 ? 256 : 32;              // TQ1_G 256 per 58 B, Q4_0 32 per 18 B
        p.rb = (size_t) (p.n_in / be) * (p.type == 144 ? 58 : 18);
        const size_t wb = p.rb * (size_t) p.n_out;
        std::vector<uint8_t> hw(wb);
        for (size_t i = 0; i < wb; ++i) hw[i] = (uint8_t) rng();
        if (p.type == 144) {
            for (size_t i = 0; i < wb; i += 58) {
                hw[i + 56] = (uint8_t) (120 + (rng() & 15));
                hw[i + 57] = (uint8_t) (120 + (rng() & 15));
            }
        } else {
            // Q4_0: an fp16 scale (1.0) at the front of each block, normal 4-bit codes behind it
            for (size_t i = 0; i < wb; i += 18) {
                hw[i] = 0x00;
                hw[i + 1] = 0x3c;
            }
        }
        CK(cudaMalloc(&p.w, wb));
        CK(cudaMemcpy(p.w, hw.data(), wb, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&p.y, (size_t) p.per_layer * p.n_out * 4));
        CK(cudaMemset(p.y, 0, (size_t) p.per_layer * p.n_out * 4));
        if (p.type == 144) {
            std::vector<float> hs((size_t) p.n_in), ho((size_t) p.n_out);
            std::normal_distribution<float> nd(0.f, 1.f);
            for (float& v : hs) v = 0.5f + std::fabs(nd(rng));
            for (float& v : ho) v = 0.5f + std::fabs(nd(rng));
            CK(cudaMalloc(&p.in_scale, hs.size() * 4));
            CK(cudaMalloc(&p.out_scale, ho.size() * 4));
            CK(cudaMemcpy(p.in_scale, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(p.out_scale, ho.data(), ho.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&p.rot, (size_t) p.n_in * 4));
        }
        CK(cudaMalloc(&p.q, K::native_q8_1_bytes(p.n_in, 1)));
        p.x = dact;
    };
    for (Proj& p : ps) alloc(p);
    alloc(head);
    auto timed = [&](const char* name, auto body) -> double {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
        body();
        CK(cudaStreamEndCapture(s, &g));
        cudaGraphExec_t ge;
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        cudaEventRecord(a, s);
        for (int i = 0; i < iters; ++i) CK(cudaGraphLaunch(ge, s));
        cudaEventRecord(b, s);
        CK(cudaEventSynchronize(b));
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        const double us = ms * 1e3 / iters;
        std::printf("%-32s %8.3f ms a token\n", name, us / 1e3);
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        return us / 1e3;
    };
    const auto all = [&](int what) {
        return [&, what] {
            for (int l = 0; l < kLayers; ++l)
                for (int i = 0; i < 4; ++i) step(ps[i], what, s);
            step(head, what, s);
        };
    };
    const double full = timed("whole step (TQ1_G layers + Q4_0 head)", all(kRot | kQuant | kMv | kScale));
    if (mode == 1) {
        // the head has no rotation or row scale of its own: it is the layer passes plus its quantize and mat-vec
        const auto layers = [&](int what) {
            return [&, what] {
                for (int l = 0; l < kLayers; ++l)
                    for (int i = 0; i < 4; ++i) step(ps[i], what, s);
            };
        };
        const double mv = timed("  mat-vec only (144 layers + Q4_0 head)",
                                [&] { layers(kMv)(); step(head, kMv, s); });
        const double rot = timed("  rotations only (TQ1_G layers)", layers(kRot));
        const double rq = timed("  rotations + q8_1 quantize",
                                [&] { layers(kRot | kQuant)(); step(head, kQuant, s); });
        const double sc = timed("  row scales only (TQ1_G layers)", layers(kScale));
        std::printf("       mat-vec %.3f ms (%.0f%%)  rotations %.3f  quantize %.3f  row scales %.3f  rest %.3f ms\n", mv,
                    100.0 * mv / full, rot, rq - rot, sc, full - mv - rq - sc);
    } else {
        for (int i = 0; i < 5; ++i) {
            const Proj& p = i < 4 ? ps[i] : head;
            const int reps = p.type == 2 ? 1 : kLayers;   // the head runs once a token, each layer projection 52 times
            const double t = timed(p.name, [&] {
                for (int l = 0; l < reps; ++l) step(p, kRot | kQuant | kMv | kScale, s);
            });
            const double wb = (double) p.rb * p.n_out * p.per_layer * reps;
            std::printf("    %-14s %-4s %6.2f ms for %5.0f MiB, %.0f GB/s of its weights; mat-vec %.2f ms of it\n",
                        p.name, p.type == 2 ? "Q4_0" : "TQ1", t, wb / 1048576.0, wb / (t * 1e-3) / 1e9,
                        timed("    its mat-vec", [&] {
                            for (int l = 0; l < reps; ++l) step(p, kMv, s);
                        }));
        }
    }
    double bytes_token = 0.0;
    for (const Proj& p : ps) bytes_token += (double) p.rb * p.n_out * p.per_layer * kLayers;
    bytes_token += (double) head.rb * head.n_out;
    std::printf("weights read by one token (312 TQ1_G + Q4_0 head): %.2f GB in %.3f ms (%.0f GB/s)\n", bytes_token / 1e9,
                full, bytes_token / (full * 1e-3) / 1e9);
    cudaStreamDestroy(s);
    return full;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int iters = argc > 1 ? std::atoi(argv[1]) : 20;
    const int mode = argc > 2 ? std::atoi(argv[2]) : 0;
    try {
        run(iters, mode);
    } catch (const CudaFailure& f) {
        std::printf("%s: %s\n", f.what, cudaGetErrorString(f.err));
        return 1;
    }
    return 0;
}
