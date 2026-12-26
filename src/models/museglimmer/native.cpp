// Native GGUF projections share the engine's Q8_1 activation and matrix-vector paths.
#include "models/museglimmer/model.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

namespace basalt::models::museglimmer {
namespace bk = basalt::kernels;

void embedding_rows(const Mat& m, const int32_t* ids, int rows, float eps, float* out, cudaStream_t st, bool norm) {
    if (!m.native()) return embed_rows(m.w, m.scale, m.rows, ids, rows, (int) m.K, eps, out, st, norm);
    bk::iq_embed_rows(m.type, m.w, bk::iq_row_bytes(m.type, m.K), ids, rows, m.K, out, st);
    if (norm) bk::rms_norm_weighted(out, nullptr, rows, m.K, eps, st);
}

namespace {
const void* pack(const void* act, int64_t K, int rows, float* tmp, cudaStream_t st) {
    bk::to_f32(static_cast<const uint16_t*>(act), tmp, K * rows, st);
    void* q = tmp + K * rows;
    bk::quantize_q8_1_rows(tmp, rows, K, q, st);
    return q;
}

// A TQ1_G matrix's activation: the bf16 rows scaled by in_scale and rotated by the 512-point Hadamard transform,
// then rounded to q8_1 (the same two buffers as pack, `tmp` K * rows floats then the blocks).
const void* pack_tq1g(const Mat& m, const void* act, int rows, float* tmp, cudaStream_t st) {
    tq1g_rot(act, true, m.in_scale, tmp, (int) m.K, rows, st);
    void* q = tmp + m.K * rows;
    bk::quantize_q8_1_rows(tmp, rows, m.K, q, st);
    return q;
}

void product(const Mat& m, const void* q, float* y, int rows, cudaStream_t st) {
    if (bk::native_mmvq_supported(m.type))
        bk::native_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    else
        bk::iq_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    if (m.tq1g()) tq1g_row_scale(y, m.out_scale, (int) m.rows, (int) m.rows, rows, st);
    if (m.gguf_scale != 1.0f) bk::scale_inplace(y, m.rows * rows, m.gguf_scale, st);
}
}  // namespace

void native_product(const Mat& m, const void* act, float* y, int rows, const bk::wgemm::Workspace& ws, cudaStream_t st) {
    product(m, m.tq1g() ? pack_tq1g(m, act, rows, ws.partial, st) : pack(act, m.K, rows, ws.partial, st), y, rows, st);
}

void native_swiglu(const Mat& gate, const Mat& up, const void* act, void* bf16, float* y, int rows,
                   const bk::wgemm::Workspace& ws, cudaStream_t st) {
    float* g = ws.partial;
    float* u = g + gate.rows * rows;
    // a TQ1_G matrix carries its own per-input-channel scale and rotation, so a TQ1_G gate and a TQ1_G up get two
    // different q8_1 activations and a plain up cannot reuse a TQ1_G gate's (scratch past the two products' sums: the
    // rotation's fp32 rows, then the blocks). Only two plain matrices share one pack.
    float* scratch = u + up.rows * rows;
    const void* qg = gate.tq1g() ? pack_tq1g(gate, act, rows, scratch, st) : pack(act, gate.K, rows, scratch, st);
    product(gate, qg, g, rows, st);
    const void* qu = up.tq1g() ? pack_tq1g(up, act, rows, scratch, st)
                     : gate.tq1g() ? pack(act, up.K, rows, scratch, st)   // its own: the gate's pack is rotated
                                   : qg;
    product(up, qu, u, rows, st);
    if (bf16) bk::swiglu_bf16(g, u, bf16, rows, gate.rows, gate.rows, st);
    else bk::swiglu_scaled(g, u, nullptr, nullptr, y, rows, gate.rows, gate.rows, st);
}
}  // namespace basalt::models::museglimmer
