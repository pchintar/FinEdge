"""Apply opt-in compact GDP and row-fused CPU kernels to pinned llama.cpp."""
import argparse
from pathlib import Path
import subprocess

REV = "c7a2009584dce855eb7dece379010e89f1ceb521"

DECL = """GGML_API struct ggml_tensor * ggml_gated_delta_net_gdp_cpu(
            struct ggml_context * ctx,
            struct ggml_tensor * q,
            struct ggml_tensor * k,
            struct ggml_tensor * v,
            struct ggml_tensor * g,
            struct ggml_tensor * beta,
            struct ggml_tensor * state,
            int32_t steps,
            bool fuse_rows);
"""

IMPL = """// CPU-only GDP: one readout per logical token, grouped (not tiled) Q/K heads.
struct ggml_tensor * ggml_gated_delta_net_gdp_cpu(
        struct ggml_context * ctx, struct ggml_tensor * q, struct ggml_tensor * k,
        struct ggml_tensor * v, struct ggml_tensor * g, struct ggml_tensor * beta,
        struct ggml_tensor * state, int32_t steps, bool fuse_rows) {
    GGML_ASSERT(steps > 0 && q->ne[2] > 0);
    const int64_t sk = q->ne[0], hk = q->ne[1], nt = q->ne[2], ns = q->ne[3];
    const int64_t sv = v->ne[0], h = v->ne[1];
    GGML_ASSERT(hk > 0 && h % hk == 0);
    GGML_ASSERT(k->ne[0] == sk && k->ne[1] == hk && k->ne[2] == nt*steps && k->ne[3] == ns);
    GGML_ASSERT(v->ne[2] == nt*steps && v->ne[3] == ns);
    GGML_ASSERT(g->ne[0] == 1 && g->ne[1] == h && g->ne[2] == nt && g->ne[3] == ns);
    GGML_ASSERT(beta->ne[0] == 1 && beta->ne[1] == h && beta->ne[2] == nt*steps && beta->ne[3] == ns);
    GGML_ASSERT(state->ne[0] == sk && state->ne[1] == sv && state->ne[2] == h && state->ne[3] == ns);
    GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 &&
                g->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 && state->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_rows(q) && ggml_is_contiguous_rows(k) && ggml_is_contiguous_rows(v));
    GGML_ASSERT(ggml_is_contiguous(g) && ggml_is_contiguous(beta) && ggml_is_contiguous(state));
    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sv*h, (nt+sk)*ns);
    result->op = GGML_OP_GATED_DELTA_NET;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = g;
    result->src[4] = beta;
    result->src[5] = state;
    ggml_set_op_params_i32(result, 0, 1);
    ggml_set_op_params_i32(result, 3, steps);
    ggml_set_op_params_i32(result, 4, fuse_rows ? 1 : 0);
    return result;
}

"""

KERNEL = """// GDP specialization: all state updates are retained, only consumed readouts
// are computed. Keep the original vector primitives and per-row reduction order.
static void ggml_compute_forward_gdp_cpu_chunk(
        const ggml_compute_params * params, ggml_tensor * dst, int64_t ir0, int64_t ir1) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
    const ggml_tensor * g = dst->src[3], * b = dst->src[4], * state = dst->src[5];
    const int64_t sk = q->ne[0], hk = q->ne[1], nt = q->ne[2], ns = q->ne[3];
    const int64_t sv = v->ne[0], h = v->ne[1];
    const int64_t steps = ggml_get_op_params_i32(dst, 3);
    const bool fused = ggml_get_op_params_i32(dst, 4) != 0;
    GGML_ASSERT(steps > 0 && h % hk == 0 && !dst->src[6]);
    const float scale = 1.0f / sqrtf((float) sk);
    float * out = (float *) dst->data;
    float * states = out + sv*h*nt*ns;
    float * delta = (float *) params->wdata + params->ith*std::max(sk, sv) + CACHE_LINE_SIZE_F32;
    auto ptr = [](const ggml_tensor * x, int64_t head, int64_t t, int64_t seq) {
        return (const float *) ((const char *) x->data + head*x->nb[1] + t*x->nb[2] + seq*x->nb[3]);
    };
    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t head = ir % h, seq = ir / h, group = head / (h/hk);
        float * s = states + ir*sk*sv;
        const float * input = (const float *) state->data + ir*sk*sv;
        memcpy(s, input, sk*sv*sizeof(float));
        for (int64_t t = 0; t < nt; ++t) {
            const float * qd = ptr(q, group, t, seq);
            const float decay = expf(*ptr(g, head, t, seq));
            float * y = out + ((seq*nt+t)*h+head)*sv;
            for (int64_t sub = 0; sub < steps; ++sub) {
                const int64_t u = t*steps + sub;
                const float * kd = ptr(k, group, u, seq);
                const float * vd = ptr(v, head, u, seq);
                const float beta = *ptr(b, head, u, seq);
                const bool last = sub == steps-1;
                // Keep the identity scale to preserve even FTZ/denormal behavior.
                ggml_vec_scale_f32(sk*sv, s, sub == 0 ? decay : 1.0f);
                if (fused) {
                    for (int64_t j = 0; j < sv; ++j) {
                        float * row = s+j*sk;
                        float dot = 0.0f;
                        ggml_vec_dot_f32(sk, &dot, 0, row, 0, kd, 0, 1);
                        const float d = (vd[j]-dot)*beta;
                        ggml_vec_mad_f32(sk, row, kd, d);
                        if (last) {
                            float sum = 0.0f;
                            ggml_vec_dot_f32(sk, &sum, 0, row, 0, qd, 0, 1);
                            y[j] = sum*scale;
                        }
                    }
                } else {
                    for (int64_t j = 0; j < sv; ++j) {
                        float dot = 0.0f;
                        ggml_vec_dot_f32(sk, &dot, 0, s+j*sk, 0, kd, 0, 1);
                        delta[j] = (vd[j]-dot)*beta;
                    }
                    for (int64_t j = 0; j < sv; ++j) {
                        ggml_vec_mad_f32(sk, s+j*sk, kd, delta[j]);
                    }
                    if (last) {
                        for (int64_t j = 0; j < sv; ++j) {
                            float sum = 0.0f;
                            ggml_vec_dot_f32(sk, &sum, 0, s+j*sk, 0, qd, 0, 1);
                            y[j] = sum*scale;
                        }
                    }
                }
            }
        }
    }
}

"""

REPEAT = """    q = ggml_reshape_4d(ctx0, q, kd, 1, nt, ns);
    q = ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, q, kd, m, nt, ns), sk, hk, m*nt, ns);
    const auto repeat_heads = [&](ggml_tensor * x) {
        x = ggml_reshape_4d(ctx0, x, sk, 1, hk, m*nt*ns);
        return ggml_reshape_4d(ctx0, ggml_repeat_4d(ctx0, x, sk, hv/hk, hk, m*nt*ns), sk, hv, m*nt, ns);
    };
    q = repeat_heads(q);
    k = repeat_heads(k);"""
RESULT = """    auto result = build_delta_net(q, k, v, g, b, state);
    auto * out = result.first;
    state = result.second;
    out = ggml_view_4d(ctx0, out, sv, hv, nt, ns, out->nb[1], m*out->nb[2], out->nb[3], (m - 1)*out->nb[2]);"""
NEW_RESULT = """    ggml_tensor * out = nullptr;
    if (gdp_mode) {
        auto * packed = ggml_gated_delta_net_gdp_cpu(ctx0, q, k, v, g, b, state, m, gdp_mode == 2);
        // The compact layout is CPU-only. Never let a GPU backend consume it.
        GGML_ASSERT(sched && backend_cpu);
        ggml_backend_sched_set_tensor_backend(sched, packed, backend_cpu);
        const size_t elem = ggml_element_size(packed);
        out = ggml_view_4d(ctx0, packed, sv, hv, nt, ns, sv*elem, sv*hv*elem, sv*hv*nt*elem, 0);
        state = ggml_view_4d(ctx0, packed, sk, sv, hv, ns, sk*elem, sk*sv*elem, sk*sv*hv*elem, sv*hv*nt*ns*elem);
    } else {
        auto result = build_delta_net(q, k, v, g, b, state);
        out = result.first;
        state = result.second;
        out = ggml_view_4d(ctx0, out, sv, hv, nt, ns, out->nb[1], m*out->nb[2], out->nb[3], (m - 1)*out->nb[2]);
    }"""
OPS_ANCHOR = """// ggml_compute_forward_gated_delta_net
static void ggml_compute_forward_gated_delta_net_one_chunk("""
OPS_ENTRY = """    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];"""
# Scope dispatch replacement to the gated delta function, not another matching kernel.
OPS_SIGNATURE = """static void ggml_compute_forward_gated_delta_net_one_chunk(
    const ggml_compute_params * params,
    ggml_tensor * dst,
    int64_t ir0,
    int64_t ir1) {

"""
EDITS = {
    "ggml/include/ggml.h": [
        ("    // the output packs the attention scores followed by K state snapshots,", "    // Compact CPU GDP: Q/G per logical token; K/V/beta per substep.\n    " + DECL + "\n    // the output packs the attention scores followed by K state snapshots,"),
    ],
    "ggml/src/ggml.c": [
        ("struct ggml_tensor * ggml_gated_delta_net_ext(\n", IMPL + "struct ggml_tensor * ggml_gated_delta_net_ext(\n"),
    ],
    "ggml/src/ggml-cpu/ops.cpp": [
        (OPS_ANCHOR, KERNEL + OPS_ANCHOR),
        (OPS_SIGNATURE, OPS_SIGNATURE + "    if (ggml_get_op_params_i32(dst, 3) > 0) {\n        ggml_compute_forward_gdp_cpu_chunk(params, dst, ir0, ir1);\n        return;\n    }\n\n"),
    ],
    "src/models/dory2.cpp": [
        ("#include <limits>", "#include <cstdlib>\n#include <limits>"),
        ("    q = ggml_reshape_4d(ctx0, q, kd, 1, nt, ns);\n" + REPEAT.split("\n", 1)[1],
         """    const char * opt = std::getenv("FINEDGE_GDP_CPU");
    const int gdp_mode = opt ? std::atoi(opt) : 0;
    GGML_ASSERT(gdp_mode >= 0 && gdp_mode <= 2);
    if (!gdp_mode) {
""" + "\n".join("    "+line for line in REPEAT.splitlines()) + "\n    }"),
        ("""    g = ggml_reshape_4d(ctx0, g, hv, 1, nt, ns);
    g = ggml_reshape_4d(ctx0, ggml_pad(ctx0, g, 0, m - 1, 0, 0), 1, hv, m*nt, ns);""",
         """    if (gdp_mode) {
        g = ggml_reshape_4d(ctx0, g, 1, hv, nt, ns);
    } else {
        g = ggml_reshape_4d(ctx0, g, hv, 1, nt, ns);
        g = ggml_reshape_4d(ctx0, ggml_pad(ctx0, g, 0, m - 1, 0, 0), 1, hv, m*nt, ns);
    }"""),
        (RESULT, NEW_RESULT),
    ],
}

def transform(root):
    outputs = {}
    for rel, edits in EDITS.items():
        p = root / rel
        s = p.read_text()
        for old, new in edits:
            if s.count(old) != 1:
                raise RuntimeError(f"Unexpected source or already patched: {rel}: {old[:90]!r}")
            s = s.replace(old, new, 1)
        outputs[p] = s
    return outputs

def main():
    p = argparse.ArgumentParser()
    p.add_argument("llama", type=Path)
    a = p.parse_args()
    root = a.llama.resolve()
    if subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() != REV:
        raise SystemExit(f"Patch requires llama.cpp revision {REV}")
    if subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", *EDITS]).returncode:
        raise SystemExit("Touched files are modified; refusing to overwrite them.")
    outputs = transform(root)
    for path, content in outputs.items():
        path.write_text(content)
    print("GDP CPU patch applied. FINEDGE_GDP_CPU=0 baseline, 1 compact, 2 compact + row fusion.")

if __name__ == "__main__":
    main()
