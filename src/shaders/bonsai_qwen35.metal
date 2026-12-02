#include <metal_stdlib>
using namespace metal;

// ===========================================================================
// Ternary-Bonsai-2.5-27B (Qwen3.5 Hybrid + PTQ1_0 + Sylvester FWHT-1024)
// Optimized Native Apple Silicon Metal Kernels
// ===========================================================================

constant uint  BLOCK_PTQ1_0_BYTES = 28; // qs[24] + qh[2] + half d
constant uchar PTQ1_POW3[5]       = {1, 3, 9, 27, 81};
constant float PTQ1_POW3F[4]      = {1.0f, 3.0f, 9.0f, 27.0f};

// Ultra-compact 32-byte pre-gathered FP16 activation layout for 1 sub-lane (it = 0..7):
//   y0 = yb[2*it + {0, 16, 32, 48}]         (first 4 trits of qs[2*it + 0])
//   y1 = yb[2*it+1 + {0, 16, 32, 48}]       (first 4 trits of qs[2*it + 1])
//   y2 = yb[80+it + {0, 8, 16, 24}]         (first 4 trits of qs[16 + it])
//   y3 = (yb[2*it+64], yb[2*it+65], yb[112+it], yb[120+it])  (3 x 5th trits + qh trit)
struct Ptq1LaneAct {
    half4 y0;
    half4 y1;
    half4 y2;
    half4 y3;
};

// Helper: pack 8 PTQ1_0 blocks (1024 post-FWHT elements in `tg[1024]`) into `out_act`
inline void pack_fwht1024_to_ptq1_act(
    threadgroup const float* tg,
    device Ptq1LaneAct*      out_act,
    uint                     blk1k,
    uint                     tid
) {
    if (tid >= 64u) return;

    uint b_loc = tid >> 3u; // 0..7 block within 1024
    uint it    = tid & 7u;  // 0..7 sub-lane within 128
    threadgroup const float* yb = tg + b_loc * 128u;
    float inv32 = 0.03125f;

    uint m = 2u * it;
    Ptq1LaneAct a;
    a.y0 = half4(yb[m] * inv32, yb[m + 16] * inv32, yb[m + 32] * inv32, yb[m + 48] * inv32);
    a.y1 = half4(yb[m + 1] * inv32, yb[m + 17] * inv32, yb[m + 33] * inv32, yb[m + 49] * inv32);
    a.y2 = half4(yb[80u + it] * inv32, yb[88u + it] * inv32, yb[96u + it] * inv32, yb[104u + it] * inv32);
    a.y3 = half4(yb[m + 64] * inv32, yb[m + 65] * inv32, yb[112u + it] * inv32, yb[120u + it] * inv32);

    uint g_blk = blk1k * 8u + b_loc;
    out_act[g_blk * 8u + it] = a;
}

// Populate 2.5 KB pre-converted FP16 threadgroup LUT (ZERO int->half conversions in inner loop!)
inline void init_ptq1_lut(
    threadgroup half4* lut_lo,
    threadgroup half*  lut_hi,
    uint               tid // 0..127
) {
    for (uint k = 0; k < 2; ++k) {
        uint b = tid + k * 128u;
        half t0 = half(int((uint(uchar(b)) * 3u) >> 8u) - 1);
        half t1 = half(int((uint(uchar(b * 3u)) * 3u) >> 8u) - 1);
        half t2 = half(int((uint(uchar(b * 9u)) * 3u) >> 8u) - 1);
        half t3 = half(int((uint(uchar(b * 27u)) * 3u) >> 8u) - 1);
        half t4 = half(int((uint(uchar(b * 81u)) * 3u) >> 8u) - 1);
        lut_lo[b] = half4(t0, t1, t2, t3);
        lut_hi[b] = t4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void fwht_1024_tg(threadgroup float* tg, uint tid) {
    for (uint s = 1; s < 1024; s <<= 1) {
        for (uint p = 0; p < 2; ++p) {
            uint pair_idx = tid + p * 256u;
            uint group = pair_idx / s;
            uint j = pair_idx & (s - 1u);
            uint i0 = group * (s << 1) + j;
            uint i1 = i0 + s;
            float u = tg[i0];
            float v = tg[i1];
            tg[i0] = u + v;
            tg[i1] = u - v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 1) Embedding lookup (PTQ1_0) + Inverse Hadamard: h = D * (H_1024 * z)
//    Grid: (hidden / 1024 = 5) threadgroups of 256 threads
// ---------------------------------------------------------------------------
kernel void embed_ptq1_0_inv_hadamard(
    device const uchar* embd_base [[buffer(0)]],
    device const float* signs     [[buffer(1)]],
    device float*       out_x     [[buffer(2)]],
    constant uint&      token_id  [[buffer(3)]],
    constant uint&      hidden    [[buffer(4)]],
    uint                blk1k     [[threadgroup_position_in_grid]],
    uint                tid       [[thread_position_in_threadgroup]]
) {
    threadgroup float tg[1024];

    uint n_blocks = hidden >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_PTQ1_0_BYTES;
    device const uchar* row_ptr = embd_base + ulong(token_id) * row_bytes;

    uint b_loc = tid >> 5u;
    uint e_base = (tid & 31u) * 4u;
    uint g_blk = blk1k * 8u + b_loc;
    device const uchar* bp = row_ptr + ulong(g_blk) * BLOCK_PTQ1_0_BYTES;
    float d = float(*(device const half*)(bp + 26));

    for (uint k = 0; k < 4; ++k) {
        uint e = e_base + k;
        uchar byte_v;
        uint n;
        if (e < 80u) {
            byte_v = bp[e & 15u];
            n = e >> 4u;
        } else if (e < 120u) {
            uint t = e - 80u;
            byte_v = bp[16u + (t & 7u)];
            n = t >> 3u;
        } else {
            uint t = e - 120u;
            byte_v = bp[24u + (t & 1u)];
            n = t >> 1u;
        }
        uchar q = uchar(byte_v * PTQ1_POW3[n]);
        int xi = int((uint(q) * 3u) >> 8u) - 1;
        tg[b_loc * 128u + e] = float(xi) * d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    fwht_1024_tg(tg, tid);

    float inv32 = 0.03125f;
    uint base = blk1k * 1024u;
    for (uint k = 0; k < 4; ++k) {
        uint idx = tid + k * 256u;
        out_x[base + idx] = tg[idx] * inv32 * signs[base + idx];
    }
}

// ---------------------------------------------------------------------------
// 2) FUSED RMSNorm + Forward Hadamard H_1024(D * x_norm) + PTQ1_0 Prep!
//    Eliminates 129 GPU barriers/token!
//    Grid: (hidden / 1024 = 5) threadgroups of 256 threads (each TG computes
//    inv_rms from 20 KB L1-hot `x`, then runs FWHT-1024 + packs `out_act`!).
//    Optionally writes `x_norm` when `write_norm != 0` (needed for GDN alpha/beta).
// ---------------------------------------------------------------------------
kernel void rmsnorm_hadamard_prep_ptq1(
    device const float4* x4         [[buffer(0)]],
    device const float*  norm_w     [[buffer(1)]],
    device const float*  signs      [[buffer(2)]],
    device float*        x_norm_out [[buffer(3)]],
    device Ptq1LaneAct*  out_act    [[buffer(4)]],
    constant uint&       dim        [[buffer(5)]],
    constant float&      eps        [[buffer(6)]],
    constant uint&       write_norm [[buffer(7)]],
    uint                 blk1k      [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_position_in_threadgroup]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float tg[1024];
    threadgroup float sg_sums[8];

    uint dim4 = dim >> 2;
    float ss = 0.0f;
    for (uint i = tid; i < dim4; i += 256) {
        float4 v = x4[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane_id == 0) sg_sums[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float total = (lane_id < 8) ? sg_sums[lane_id] : 0.0f;
        total = simd_sum(total);
        if (lane_id == 0) sg_sums[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sg_sums[0];
    device const float* x = (device const float*)x4;
    uint base = blk1k * 1024u;
    for (uint k = 0; k < 4; ++k) {
        uint idx = tid + k * 256u;
        uint g = base + idx;
        float xn = x[g] * inv_rms * norm_w[g];
        if (write_norm != 0u) {
            x_norm_out[g] = xn;
        }
        tg[idx] = xn * signs[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    fwht_1024_tg(tg, tid);
    pack_fwht1024_to_ptq1_act(tg, out_act, blk1k, tid);
}

// ---------------------------------------------------------------------------
// 3) Forward Hadamard H_1024(D * x) + PTQ1_0 Prep (for non-normed activations)
//    Grid: (dim / 1024) threadgroups of 256 threads
// ---------------------------------------------------------------------------
kernel void hadamard_prep_ptq1(
    device const float* x       [[buffer(0)]],
    device const float* signs   [[buffer(1)]],
    device Ptq1LaneAct* out_act [[buffer(2)]],
    uint                blk1k   [[threadgroup_position_in_grid]],
    uint                tid     [[thread_position_in_threadgroup]]
) {
    threadgroup float tg[1024];

    uint base = blk1k * 1024u;
    for (uint k = 0; k < 4; ++k) {
        uint idx = tid + k * 256u;
        tg[idx] = x[base + idx] * signs[base + idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    fwht_1024_tg(tg, tid);
    pack_fwht1024_to_ptq1_act(tg, out_act, blk1k, tid);
}

// ---------------------------------------------------------------------------
// 4) Ultra-fast Coalesced 3-Load + FP16 TG LUT PTQ1_0 GEMV (NSG=4, 128 thr/TG!)
//    ZERO floor(), ZERO int->half conversions, coalesced uint(qh+d) load, 4 half4 FMAs!
// ---------------------------------------------------------------------------
inline float ptq1_dot_lane(
    device const uchar*      bp,
    Ptq1LaneAct              a,
    uint                     it,
    uint                     qh_comp,
    threadgroup const half4* lut_lo,
    threadgroup const half*  lut_hi
) {
    ushort qs01 = *(device const ushort*)(bp + 2u * it);
    uint   b0   = qs01 & 0xFFu;
    uint   b1   = qs01 >> 8u;
    uint   b2   = bp[16u + it];
    uint   qhd  = *(device const uint*)(bp + 24u);
    uint   bq   = (qhd >> ((it & 1u) << 3u)) & 0xFFu;
    half   d    = as_type<half>(ushort(qhd >> 16u));

    half4 acc = lut_lo[b0] * a.y0;
    acc = fma(lut_lo[b1], a.y1, acc);
    acc = fma(lut_lo[b2], a.y2, acc);
    half tq = ((threadgroup const half*)lut_lo)[bq * 4u + qh_comp];
    acc = fma(half4(lut_hi[b0], lut_hi[b1], lut_hi[b2], tq), a.y3, acc);

    return float(((acc.x + acc.y) + (acc.z + acc.w)) * d);
}

kernel void gemv_ptq1_0(
    device const uchar*       weights  [[buffer(0)]],
    device const Ptq1LaneAct* act      [[buffer(1)]],
    device float*             out      [[buffer(2)]],
    constant uint&            in_dim   [[buffer(3)]],
    constant uint&            out_dim  [[buffer(4)]],
    constant uint&            add_res  [[buffer(5)]],
    uint                      tgp_id   [[threadgroup_position_in_grid]],
    uint                      tid      [[thread_position_in_threadgroup]],
    uint                      sg_id    [[simdgroup_index_in_threadgroup]],
    uint                      lane_id  [[thread_index_in_simdgroup]]
) {
    threadgroup half4 lut_lo[256];
    threadgroup half  lut_hi[256];
    init_ptq1_lut(lut_lo, lut_hi, tid);

    uint row_base = (tgp_id * 4 + sg_id) * 4;
    if (row_base >= out_dim) return;

    uint n_blocks = in_dim >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_PTQ1_0_BYTES;

    uint r0 = row_base;
    uint r1 = min(row_base + 1, out_dim - 1);
    uint r2 = min(row_base + 2, out_dim - 1);
    uint r3 = min(row_base + 3, out_dim - 1);

    device const uchar* p0 = weights + ulong(r0) * row_bytes;
    device const uchar* p1 = weights + ulong(r1) * row_bytes;
    device const uchar* p2 = weights + ulong(r2) * row_bytes;
    device const uchar* p3 = weights + ulong(r3) * row_bytes;

    uint it = lane_id & 7u;
    uint ix = lane_id >> 3u;
    uint qh_comp = it >> 1u;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    for (uint blk = ix; blk < n_blocks; blk += 4) {
        Ptq1LaneAct a = act[blk * 8u + it];
        ulong bo = ulong(blk) * BLOCK_PTQ1_0_BYTES;
        s0 += ptq1_dot_lane(p0 + bo, a, it, qh_comp, lut_lo, lut_hi);
        s1 += ptq1_dot_lane(p1 + bo, a, it, qh_comp, lut_lo, lut_hi);
        s2 += ptq1_dot_lane(p2 + bo, a, it, qh_comp, lut_lo, lut_hi);
        s3 += ptq1_dot_lane(p3 + bo, a, it, qh_comp, lut_lo, lut_hi);
    }

    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    s3 = simd_sum(s3);

    if (lane_id == 0) {
        if (add_res != 0) {
            out[row_base] += s0;
            if (row_base + 1 < out_dim) out[row_base + 1] += s1;
            if (row_base + 2 < out_dim) out[row_base + 2] += s2;
            if (row_base + 3 < out_dim) out[row_base + 3] += s3;
        } else {
            out[row_base] = s0;
            if (row_base + 1 < out_dim) out[row_base + 1] = s1;
            if (row_base + 2 < out_dim) out[row_base + 2] = s2;
            if (row_base + 3 < out_dim) out[row_base + 3] = s3;
        }
    }
}

// 4b) Fused Gate + Up + SwiGLU PTQ1_0 GEMV (4 simdgroups x 2 output rows = 8 rows/TG)
kernel void gemv_ptq1_0_swiglu(
    device const uchar*       w_gate   [[buffer(0)]],
    device const uchar*       w_up     [[buffer(1)]],
    device const Ptq1LaneAct* act      [[buffer(2)]],
    device float*             out      [[buffer(3)]],
    constant uint&            in_dim   [[buffer(4)]],
    constant uint&            out_dim  [[buffer(5)]],
    uint                      tgp_id   [[threadgroup_position_in_grid]],
    uint                      tid      [[thread_position_in_threadgroup]],
    uint                      sg_id    [[simdgroup_index_in_threadgroup]],
    uint                      lane_id  [[thread_index_in_simdgroup]]
) {
    threadgroup half4 lut_lo[256];
    threadgroup half  lut_hi[256];
    init_ptq1_lut(lut_lo, lut_hi, tid);

    uint row_base = (tgp_id * 4 + sg_id) * 2;
    if (row_base >= out_dim) return;

    uint n_blocks = in_dim >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_PTQ1_0_BYTES;

    device const uchar* pg0 = w_gate + ulong(row_base) * row_bytes;
    device const uchar* pg1 = pg0 + row_bytes;
    device const uchar* pu0 = w_up   + ulong(row_base) * row_bytes;
    device const uchar* pu1 = pu0 + row_bytes;

    uint it = lane_id & 7u;
    uint ix = lane_id >> 3u;
    uint qh_comp = it >> 1u;

    float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;

    for (uint blk = ix; blk < n_blocks; blk += 4) {
        Ptq1LaneAct a = act[blk * 8u + it];
        ulong bo = ulong(blk) * BLOCK_PTQ1_0_BYTES;
        sg0 += ptq1_dot_lane(pg0 + bo, a, it, qh_comp, lut_lo, lut_hi);
        sg1 += ptq1_dot_lane(pg1 + bo, a, it, qh_comp, lut_lo, lut_hi);
        su0 += ptq1_dot_lane(pu0 + bo, a, it, qh_comp, lut_lo, lut_hi);
        su1 += ptq1_dot_lane(pu1 + bo, a, it, qh_comp, lut_lo, lut_hi);
    }

    sg0 = simd_sum(sg0);
    sg1 = simd_sum(sg1);
    su0 = simd_sum(su0);
    su1 = simd_sum(su1);

    if (lane_id == 0) {
        out[row_base + 0] = (sg0 / (1.0f + exp(-sg0))) * su0;
        if (row_base + 1 < out_dim) {
            out[row_base + 1] = (sg1 / (1.0f + exp(-sg1))) * su1;
        }
    }
}

// 4c) FUSED GDN QKV (10240) + Z Gate (6144) + Alpha/Beta F32 (48) in ONE dispatch! (128 thr/TG)
kernel void gemv_ptq1_0_gdn_qkvz_ab(
    device const uchar*       w_qkv     [[buffer(0)]],
    device const uchar*       w_gate    [[buffer(1)]],
    device const Ptq1LaneAct* act       [[buffer(2)]],
    device float*             qkv_out   [[buffer(3)]],
    device float*             z_out     [[buffer(4)]],
    device const float4*      x_norm4   [[buffer(5)]],
    device const float4*      w_alpha4  [[buffer(6)]],
    device const float4*      w_beta4   [[buffer(7)]],
    device const float*       dt_bias   [[buffer(8)]],
    device const float*       ssm_a     [[buffer(9)]],
    device float*             out_decay [[buffer(10)]],
    device float*             out_beta  [[buffer(11)]],
    constant uint&            in_dim    [[buffer(12)]],
    constant uint&            qkv_dim   [[buffer(13)]],
    constant uint&            z_dim     [[buffer(14)]],
    constant uint&            qkvz_tgs  [[buffer(15)]],
    uint                      tgp_id    [[threadgroup_position_in_grid]],
    uint                      tid       [[thread_position_in_threadgroup]],
    uint                      sg_id     [[simdgroup_index_in_threadgroup]],
    uint                      lane_id   [[thread_index_in_simdgroup]]
) {
    if (tgp_id >= qkvz_tgs) {
        threadgroup float sg_a[4], sg_b[4];
        uint h = tgp_id - qkvz_tgs;
        uint hidden4 = in_dim >> 2;
        device const float4* wa = w_alpha4 + ulong(h) * ulong(hidden4);
        device const float4* wb = w_beta4  + ulong(h) * ulong(hidden4);

        float sa = 0.0f, sb = 0.0f;
        for (uint i = tid; i < hidden4; i += 128) {
            float4 xv = x_norm4[i];
            sa += dot(wa[i], xv);
            sb += dot(wb[i], xv);
        }
        sa = simd_sum(sa);
        sb = simd_sum(sb);
        if (lane_id == 0) { sg_a[sg_id] = sa; sg_b[sg_id] = sb; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float av = (sg_a[0] + sg_a[1]) + (sg_a[2] + sg_a[3]);
            float bv = (sg_b[0] + sg_b[1]) + (sg_b[2] + sg_b[3]);
            float ab = av + dt_bias[h];
            float sp = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
            out_decay[h] = exp(sp * ssm_a[h]);
            out_beta[h]  = 1.0f / (1.0f + exp(-bv));
        }
        return;
    }

    threadgroup half4 lut_lo[256];
    threadgroup half  lut_hi[256];
    init_ptq1_lut(lut_lo, lut_hi, tid);

    uint row_base = (tgp_id * 4 + sg_id) * 4;
    if (row_base >= qkv_dim + z_dim) return;

    device const uchar* weights;
    device float* out;
    uint local_row;
    if (row_base < qkv_dim) {
        weights = w_qkv;
        out = qkv_out;
        local_row = row_base;
    } else {
        weights = w_gate;
        out = z_out;
        local_row = row_base - qkv_dim;
    }

    uint n_blocks = in_dim >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_PTQ1_0_BYTES;

    device const uchar* p0 = weights + ulong(local_row) * row_bytes;
    device const uchar* p1 = p0 + row_bytes;
    device const uchar* p2 = p1 + row_bytes;
    device const uchar* p3 = p2 + row_bytes;

    uint it = lane_id & 7u;
    uint ix = lane_id >> 3u;
    uint qh_comp = it >> 1u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    for (uint blk = ix; blk < n_blocks; blk += 4) {
        Ptq1LaneAct a = act[blk * 8u + it];
        ulong bo = ulong(blk) * BLOCK_PTQ1_0_BYTES;
        s0 += ptq1_dot_lane(p0 + bo, a, it, qh_comp, lut_lo, lut_hi);
        s1 += ptq1_dot_lane(p1 + bo, a, it, qh_comp, lut_lo, lut_hi);
        s2 += ptq1_dot_lane(p2 + bo, a, it, qh_comp, lut_lo, lut_hi);
        s3 += ptq1_dot_lane(p3 + bo, a, it, qh_comp, lut_lo, lut_hi);
    }

    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    s3 = simd_sum(s3);

    if (lane_id == 0) {
        out[local_row + 0] = s0;
        out[local_row + 1] = s1;
        out[local_row + 2] = s2;
        out[local_row + 3] = s3;
    }
}

// 4d) Fused Full-Attention Q(interleaved+gate) + K + V PTQ1_0 GEMV in 1 dispatch! (128 thr/TG)
kernel void gemv_ptq1_0_full_qkv(
    device const uchar*       w_q      [[buffer(0)]],
    device const uchar*       w_k      [[buffer(1)]],
    device const uchar*       w_v      [[buffer(2)]],
    device const Ptq1LaneAct* act      [[buffer(3)]],
    device float*             q_out    [[buffer(4)]],
    device float*             k_out    [[buffer(5)]],
    device float*             v_out    [[buffer(6)]],
    constant uint&            in_dim   [[buffer(7)]],
    constant uint&            q_full   [[buffer(8)]], // 12288
    constant uint&            kv_dim   [[buffer(9)]], // 1024
    uint                      tgp_id   [[threadgroup_position_in_grid]],
    uint                      tid      [[thread_position_in_threadgroup]],
    uint                      sg_id    [[simdgroup_index_in_threadgroup]],
    uint                      lane_id  [[thread_index_in_simdgroup]]
) {
    threadgroup half4 lut_lo[256];
    threadgroup half  lut_hi[256];
    init_ptq1_lut(lut_lo, lut_hi, tid);

    uint row_base = (tgp_id * 4 + sg_id) * 4;
    if (row_base >= q_full + 2 * kv_dim) return;

    device const uchar* weights;
    device float* out;
    uint local_row;
    if (row_base < q_full) {
        weights = w_q; out = q_out; local_row = row_base;
    } else if (row_base < q_full + kv_dim) {
        weights = w_k; out = k_out; local_row = row_base - q_full;
    } else {
        weights = w_v; out = v_out; local_row = row_base - (q_full + kv_dim);
    }

    uint n_blocks = in_dim >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_PTQ1_0_BYTES;

    device const uchar* p0 = weights + ulong(local_row) * row_bytes;
    device const uchar* p1 = p0 + row_bytes;
    device const uchar* p2 = p1 + row_bytes;
    device const uchar* p3 = p2 + row_bytes;

    uint it = lane_id & 7u;
    uint ix = lane_id >> 3u;
    uint qh_comp = it >> 1u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    for (uint blk = ix; blk < n_blocks; blk += 4) {
        Ptq1LaneAct a = act[blk * 8u + it];
        ulong bo = ulong(blk) * BLOCK_PTQ1_0_BYTES;
        s0 += ptq1_dot_lane(p0 + bo, a, it, qh_comp, lut_lo, lut_hi);
        s1 += ptq1_dot_lane(p1 + bo, a, it, qh_comp, lut_lo, lut_hi);
        s2 += ptq1_dot_lane(p2 + bo, a, it, qh_comp, lut_lo, lut_hi);
        s3 += ptq1_dot_lane(p3 + bo, a, it, qh_comp, lut_lo, lut_hi);
    }

    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    s3 = simd_sum(s3);

    if (lane_id == 0) {
        out[local_row + 0] = s0;
        out[local_row + 1] = s1;
        out[local_row + 2] = s2;
        out[local_row + 3] = s3;
    }
}

// ---------------------------------------------------------------------------
// 5) FUSED GDN Causal Conv1D (k=4) + SiLU + Q/K L2-Norm!
//    Grid: 80 TGs (16 Q + 16 K + 48 V heads) of 32 threads (1 simdgroup = 32 x float4 = 128!)
// ---------------------------------------------------------------------------
kernel void gdn_conv1d_silu_l2(
    device const float4* qkv_mixed4  [[buffer(0)]], // [conv_ch/4]
    device const float*  conv_w      [[buffer(1)]], // [conv_ch * 4]
    device float4*       conv_state4 [[buffer(2)]], // [3 * conv_ch/4]
    device float4*       out_silu4   [[buffer(3)]], // [conv_ch/4]
    constant uint&       conv_ch4    [[buffer(4)]], // 2560
    constant uint&       qk_heads    [[buffer(5)]], // 32 (16 Q + 16 K)
    constant float&      eps         [[buffer(6)]],
    uint                 head_id     [[threadgroup_position_in_grid]],
    uint                 lane_id     [[thread_index_in_simdgroup]]
) {
    uint idx4 = head_id * 32u + lane_id;
    float4 c0 = conv_state4[idx4];
    float4 c1 = conv_state4[conv_ch4 + idx4];
    float4 c2 = conv_state4[2u * conv_ch4 + idx4];
    float4 cur = qkv_mixed4[idx4];

    conv_state4[idx4]                = c1;
    conv_state4[conv_ch4 + idx4]     = c2;
    conv_state4[2u * conv_ch4 + idx4] = cur;

    uint ch0 = idx4 * 4u;
    device const float* w0 = conv_w + ch0 * 4u;
    float4 y;
    y.x = fma(c0.x, w0[0],  fma(c1.x, w0[1],  fma(c2.x, w0[2],  cur.x * w0[3])));
    y.y = fma(c0.y, w0[4],  fma(c1.y, w0[5],  fma(c2.y, w0[6],  cur.y * w0[7])));
    y.z = fma(c0.z, w0[8],  fma(c1.z, w0[9],  fma(c2.z, w0[10], cur.z * w0[11])));
    y.w = fma(c0.w, w0[12], fma(c1.w, w0[13], fma(c2.w, w0[14], cur.w * w0[15])));

    float4 v = y / (1.0f + exp(-y));

    if (head_id < qk_heads) {
        float ss = simd_sum(dot(v, v));
        float inv = 1.0f / max(sqrt(ss), eps);
        v *= inv;
    }

    out_silu4[idx4] = v;
}

// ---------------------------------------------------------------------------
// 6) FUSED GDN Recurrent State Update + Per-Head Gated RMSNorm + Tiled->Grouped Perm!
//    Grid: 48 TGs (1 per v_head) of 128 threads (4 simdgroups x 32 rows = 128 rows).
//    Loads Q & K ONCE per head into registers, updates 128x128 state, normalizes + gates
//    in threadgroup memory, and writes directly to permuted `norm_gated`!
// ---------------------------------------------------------------------------
kernel void gdn_step_norm_gated(
    device const float4* conv_silu4 [[buffer(0)]], // Q[16*32], K[16*32], V[48*32]
    device const float*  decay_buf  [[buffer(1)]], // [48]
    device const float*  beta_buf   [[buffer(2)]], // [48]
    device half4*        ssm_state4 [[buffer(3)]], // [48 * 128 * 32] half4 (FP16 storage, FP32 math!)
    device const float*  z_buf      [[buffer(4)]], // [48 * 128]
    device const float*  ssm_norm   [[buffer(5)]], // [128]
    device float*        out_perm   [[buffer(6)]], // [48 * 128]
    constant uint&       n_k        [[buffer(7)]], // 16
    constant uint&       rep        [[buffer(8)]], // 3
    constant float&      eps        [[buffer(9)]],
    uint                 h          [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_position_in_threadgroup]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_out[128];
    threadgroup float tg_sg[4];

    uint kh = h % n_k;
    float decay = decay_buf[h];
    float bh    = beta_buf[h];
    float q_scale = 0.088388347648f; // 1 / sqrt(128)

    // Load Q and K ONCE per simdgroup lane (reused across all 32 rows!)
    float4 qv = conv_silu4[kh * 32u + lane_id] * q_scale;
    float4 kv = conv_silu4[(n_k + kh) * 32u + lane_id];
    device const float* vh = ((device const float*)conv_silu4) + (2u * n_k * 128u) + h * 128u;

    ulong head_s_base = ulong(h) * 128ul * 32ul + ulong(lane_id);

    for (uint k = 0; k < 32; ++k) {
        uint r = sg_id * 32u + k;
        ulong s_off = head_s_base + ulong(r) * 32ul;
        float4 sv = float4(ssm_state4[s_off]) * decay;

        float sk = simd_sum(dot(sv, kv));
        float delta = (vh[r] - sk) * bh;
        sv = fma(kv, delta, sv);
        ssm_state4[s_off] = half4(sv);

        float oq = simd_sum(dot(sv, qv));
        if (lane_id == 0) {
            tg_out[r] = oq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads normalize + SiLU-gate + permute directly to out_perm!
    float o = tg_out[tid];
    float ss = simd_sum(o * o);
    if (lane_id == 0) tg_sg[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_ss = (tg_sg[0] + tg_sg[1]) + (tg_sg[2] + tg_sg[3]);
    float inv_rms = rsqrt(total_ss / 128.0f + eps);
    float normed = o * inv_rms * ssm_norm[tid];

    float zv = z_buf[h * 128u + tid];
    float silu_z = zv / (1.0f + exp(-zv));

    uint k_idx = h % n_k;
    uint r_idx = h / n_k;
    uint dst_h = k_idx * rep + r_idx;
    out_perm[dst_h * 128u + tid] = normed * silu_z;
}

// ---------------------------------------------------------------------------
// 7) Full-Attention Fused Q-Split + Q-Norm + K-Norm + Partial NeoX RoPE (0..64)
//    + Q8_0 KV Cache Append (head_dim = 256, 24 Q + 4 KV = 28 TGs x 64 threads)
// ---------------------------------------------------------------------------
kernel void full_qk_norm_rope_kv_q8(
    device const float* q_full     [[buffer(0)]],
    device const float* k_in       [[buffer(1)]],
    device const float* v_in       [[buffer(2)]],
    device const float* q_norm_w   [[buffer(3)]],
    device const float* k_norm_w   [[buffer(4)]],
    device const float* rope_freqs [[buffer(5)]],
    device float*       q_out      [[buffer(6)]],
    device float*       gate_out   [[buffer(7)]],
    device char*        k_cache    [[buffer(8)]],
    device char*        v_cache    [[buffer(9)]],
    device half*        k_scales   [[buffer(10)]],
    device half*        v_scales   [[buffer(11)]],
    constant uint&      pos        [[buffer(12)]],
    constant uint&      n_heads    [[buffer(13)]],
    constant uint&      n_kv_heads [[buffer(14)]],
    constant uint&      kv_dim     [[buffer(15)]],
    constant float&     eps        [[buffer(16)]],
    uint                tgp_id     [[threadgroup_position_in_grid]],
    uint                tid        [[thread_position_in_threadgroup]],
    uint                sg_id      [[simdgroup_index_in_threadgroup]],
    uint                lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_tmp[2];
    threadgroup float sg_tmp2[2];

    uint d0 = (tid < 32u) ? tid : (64u + (tid - 32u) * 2u);
    uint d1 = (tid < 32u) ? (tid + 32u) : (65u + (tid - 32u) * 2u);
    uint d2 = 128u + tid;
    uint d3 = 192u + tid;

    if (tgp_id < n_heads) {
        uint h = tgp_id;
        device const float* q_src = q_full + h * 512u;
        device const float* g_src = q_src + 256u;

        float v0 = q_src[d0], v1 = q_src[d1], v2 = q_src[d2], v3 = q_src[d3];
        float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        if (lane_id == 0) sg_tmp[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_rms = rsqrt((sg_tmp[0] + sg_tmp[1]) / 256.0f + eps);
        float n0 = v0 * inv_rms * q_norm_w[d0];
        float n1 = v1 * inv_rms * q_norm_w[d1];
        float n2 = v2 * inv_rms * q_norm_w[d2];
        float n3 = v3 * inv_rms * q_norm_w[d3];

        if (tid < 32u) {
            float angle = float(pos) * rope_freqs[tid];
            float c = cos(angle);
            float s = sin(angle);
            float r0 = n0 * c - n1 * s;
            float r1 = n0 * s + n1 * c;
            n0 = r0;
            n1 = r1;
        }

        device float* q_dst = q_out + h * 256u;
        device float* g_dst = gate_out + h * 256u;
        q_dst[d0] = n0; q_dst[d1] = n1; q_dst[d2] = n2; q_dst[d3] = n3;
        g_dst[d0] = g_src[d0]; g_dst[d1] = g_src[d1]; g_dst[d2] = g_src[d2]; g_dst[d3] = g_src[d3];
    } else {
        uint kv_h = tgp_id - n_heads;
        uint h_off = kv_h * 256u;

        float k0 = k_in[h_off + d0], k1 = k_in[h_off + d1], k2 = k_in[h_off + d2], k3 = k_in[h_off + d3];
        float ss = simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        if (lane_id == 0) sg_tmp[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_rms = rsqrt((sg_tmp[0] + sg_tmp[1]) / 256.0f + eps);
        float n0 = k0 * inv_rms * k_norm_w[d0];
        float n1 = k1 * inv_rms * k_norm_w[d1];
        float n2 = k2 * inv_rms * k_norm_w[d2];
        float n3 = k3 * inv_rms * k_norm_w[d3];

        if (tid < 32u) {
            float angle = float(pos) * rope_freqs[tid];
            float c = cos(angle);
            float s = sin(angle);
            float r0 = n0 * c - n1 * s;
            float r1 = n0 * s + n1 * c;
            n0 = r0;
            n1 = r1;
        }

        float vv0 = v_in[h_off + d0], vv1 = v_in[h_off + d1], vv2 = v_in[h_off + d2], vv3 = v_in[h_off + d3];

        float amax_k = simd_max(max(max(fabs(n0), fabs(n1)), max(fabs(n2), fabs(n3))));
        float amax_v = simd_max(max(max(fabs(vv0), fabs(vv1)), max(fabs(vv2), fabs(vv3))));
        if (lane_id == 0) {
            sg_tmp[sg_id]  = amax_k;
            sg_tmp2[sg_id] = amax_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mk = max(sg_tmp[0], sg_tmp[1]);
        float mv = max(sg_tmp2[0], sg_tmp2[1]);
        float sk = mk / 127.0f;
        float sv = mv / 127.0f;
        float isk = (mk > 0.0f) ? (127.0f / mk) : 0.0f;
        float isv = (mv > 0.0f) ? (127.0f / mv) : 0.0f;

        ulong cache_off = ulong(pos) * ulong(kv_dim) + ulong(h_off);
        k_cache[cache_off + d0] = char(clamp(int(rint(n0 * isk)), -127, 127));
        k_cache[cache_off + d1] = char(clamp(int(rint(n1 * isk)), -127, 127));
        k_cache[cache_off + d2] = char(clamp(int(rint(n2 * isk)), -127, 127));
        k_cache[cache_off + d3] = char(clamp(int(rint(n3 * isk)), -127, 127));

        v_cache[cache_off + d0] = char(clamp(int(rint(vv0 * isv)), -127, 127));
        v_cache[cache_off + d1] = char(clamp(int(rint(vv1 * isv)), -127, 127));
        v_cache[cache_off + d2] = char(clamp(int(rint(vv2 * isv)), -127, 127));
        v_cache[cache_off + d3] = char(clamp(int(rint(vv3 * isv)), -127, 127));

        if (tid == 0) {
            ulong s_off = ulong(pos) * ulong(n_kv_heads) + ulong(kv_h);
            k_scales[s_off] = half(sk);
            v_scales[s_off] = half(sv);
        }
    }
}

// ---------------------------------------------------------------------------
// 8) Full-Attention GQA Decode (24 Q / 4 KV, head_dim = 256, Q8_0 KV) + Sigmoid Gate!
//    Grid: 24 TGs (1 per Q head) of 128 threads (4 simdgroups).
// ---------------------------------------------------------------------------
kernel void full_attn_gqa_decode_q8(
    device const float4* q4         [[buffer(0)]],
    device const float4* gate4      [[buffer(1)]],
    device const char4*  k_cache4   [[buffer(2)]],
    device const char4*  v_cache4   [[buffer(3)]],
    device const half*   k_scales   [[buffer(4)]],
    device const half*   v_scales   [[buffer(5)]],
    device float4*       out4       [[buffer(6)]],
    constant uint&       seq_len    [[buffer(7)]],
    constant uint&       n_kv_heads [[buffer(8)]],
    constant uint&       kv_dim4    [[buffer(9)]],
    constant uint&       gqa_ratio  [[buffer(10)]],
    uint                 q_head     [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]]
) {
    uint kv_h = q_head / gqa_ratio;
    uint q_idx0 = q_head * 64u + lane_id;
    uint q_idx1 = q_idx0 + 32u;

    float4 qa = q4[q_idx0];
    float4 qb = q4[q_idx1];
    float inv_sqrt_d = 0.0625f;

    float m = -INFINITY;
    float l_sum = 0.0f;
    float4 acc_a = float4(0.0f);
    float4 acc_b = float4(0.0f);

    ulong kv_head_off4 = ulong(kv_h) * 64ul + ulong(lane_id);
    for (uint t = sg_id; t < seq_len; t += 4) {
        ulong off0 = ulong(t) * ulong(kv_dim4) + kv_head_off4;
        ulong off1 = off0 + 32ul;
        ulong s_off = ulong(t) * ulong(n_kv_heads) + ulong(kv_h);
        float ks = float(k_scales[s_off]) * inv_sqrt_d;
        float vs = float(v_scales[s_off]);

        float4 ka = float4(k_cache4[off0]);
        float4 kb = float4(k_cache4[off1]);
        float score = simd_sum(dot(qa, ka) + dot(qb, kb)) * ks;

        float new_m = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - new_m);
        float p = exp(score - new_m);
        float pv = p * vs;
        l_sum = l_sum * alpha + p;
        acc_a = acc_a * alpha + pv * float4(v_cache4[off0]);
        acc_b = acc_b * alpha + pv * float4(v_cache4[off1]);
        m = new_m;
    }

    threadgroup float  tg_m[4], tg_l[4];
    threadgroup float4 tg_a[4][32], tg_b[4][32];

    if (lane_id == 0) { tg_m[sg_id] = m; tg_l[sg_id] = l_sum; }
    tg_a[sg_id][lane_id] = acc_a;
    tg_b[sg_id][lane_id] = acc_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float g_m = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float g_l = 0.0f;
        float4 ga = float4(0.0f), gb = float4(0.0f);
        for (uint s = 0; s < 4; ++s) {
            if (tg_l[s] > 0.0f) {
                float w = exp(tg_m[s] - g_m);
                g_l += tg_l[s] * w;
                ga += tg_a[s][lane_id] * w;
                gb += tg_b[s][lane_id] * w;
            }
        }
        float inv_l = 1.0f / g_l;
        float4 g_gate_a = gate4[q_idx0];
        float4 g_gate_b = gate4[q_idx1];
        out4[q_idx0] = (ga * inv_l) / (1.0f + exp(-g_gate_a));
        out4[q_idx1] = (gb * inv_l) / (1.0f + exp(-g_gate_b));
    }
}

// ===========================================================================
// BATCHED PREFILL KERNELS (B <= 32, PTQ1_0 GEMM + Register-Resident GDN)
// ===========================================================================

// ---------------------------------------------------------------------------
// B1) Batched Embedding lookup (PTQ1_0) + Inverse Hadamard: h = D * (H_1024 * z)
//     Grid: (hidden / 1024 = 5, B) threadgroups of 256 threads
// ---------------------------------------------------------------------------
kernel void embed_ptq1_0_inv_hadamard_batch(
    device const uchar* embd_base [[buffer(0)]],
    device const float* signs     [[buffer(1)]],
    device const uint*  token_ids [[buffer(2)]],
    device float*       out_x     [[buffer(3)]],
    constant uint&      hidden    [[buffer(4)]],
    uint2               tgp_id    [[threadgroup_position_in_grid]],
    uint                tid       [[thread_index_in_threadgroup]]
) {
    threadgroup float tg[1024];

    uint blk1k = tgp_id.x;
    uint t     = tgp_id.y;
    uint token_id = token_ids[t];

    uint n_blocks = hidden >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_PTQ1_0_BYTES;
    device const uchar* row_ptr = embd_base + ulong(token_id) * row_bytes;

    uint b_loc  = tid >> 5u;
    uint e_base = (tid & 31u) * 4u;
    uint g_blk  = blk1k * 8u + b_loc;
    device const uchar* bp = row_ptr + ulong(g_blk) * BLOCK_PTQ1_0_BYTES;
    float d = float(*(device const half*)(bp + 26));

    for (uint k = 0; k < 4; ++k) {
        uint e = e_base + k;
        uchar byte_v;
        uint n;
        if (e < 80u) {
            byte_v = bp[e & 15u];
            n = e >> 4u;
        } else if (e < 120u) {
            uint u = e - 80u;
            byte_v = bp[16u + (u & 7u)];
            n = u >> 3u;
        } else {
            uint u = e - 120u;
            byte_v = bp[24u + (u & 1u)];
            n = u >> 1u;
        }
        uchar q = uchar(byte_v * PTQ1_POW3[n]);
        int xi = int((uint(q) * 3u) >> 8u) - 1;
        tg[b_loc * 128u + e] = float(xi) * d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    fwht_1024_tg(tg, tid);

    float inv32 = 0.03125f;
    uint base = blk1k * 1024u;
    device float* dst = out_x + ulong(t) * ulong(hidden);
    for (uint k = 0; k < 4; ++k) {
        uint idx = tid + k * 256u;
        dst[base + idx] = tg[idx] * inv32 * signs[base + idx];
    }
}

// ---------------------------------------------------------------------------
// B2a) Batched Fused RMSNorm + Forward Hadamard H_1024(D * x_norm) + PTQ1 Prep
//      Grid: (dim / 1024, B) threadgroups of 256 threads
// ---------------------------------------------------------------------------
kernel void rmsnorm_hadamard_prep_ptq1_batch(
    device const float4* x4         [[buffer(0)]],
    device const float*  norm_w     [[buffer(1)]],
    device const float*  signs      [[buffer(2)]],
    device float*        x_norm_out [[buffer(3)]],
    device Ptq1LaneAct*  out_act    [[buffer(4)]],
    constant uint&       dim        [[buffer(5)]],
    constant float&      eps        [[buffer(6)]],
    constant uint&       write_norm [[buffer(7)]],
    uint2                tgp_id     [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_index_in_threadgroup]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float tg[1024];
    threadgroup float sg_sums[8];

    uint blk1k = tgp_id.x;
    uint t     = tgp_id.y;

    uint dim4 = dim >> 2;
    device const float4* xt4 = x4 + ulong(t) * ulong(dim4);

    float ss = 0.0f;
    for (uint i = tid; i < dim4; i += 256) {
        float4 v = xt4[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane_id == 0) sg_sums[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float total = (lane_id < 8) ? sg_sums[lane_id] : 0.0f;
        total = simd_sum(total);
        if (lane_id == 0) sg_sums[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sg_sums[0];
    device const float* xt = (device const float*)xt4;
    device float* xn_t = x_norm_out + ulong(t) * ulong(dim);
    uint base = blk1k * 1024u;
    for (uint k = 0; k < 4; ++k) {
        uint idx = tid + k * 256u;
        uint g = base + idx;
        float xn = xt[g] * inv_rms * norm_w[g];
        if (write_norm != 0u) {
            xn_t[g] = xn;
        }
        tg[idx] = xn * signs[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    fwht_1024_tg(tg, tid);
    uint act_stride = dim >> 4; // (dim / 128) * 8
    pack_fwht1024_to_ptq1_act(tg, out_act + ulong(t) * ulong(act_stride), blk1k, tid);
}

// ---------------------------------------------------------------------------
// B2b) Batched Forward Hadamard H_1024(D * x) + PTQ1 Prep
//      Grid: (dim / 1024, B) threadgroups of 256 threads
// ---------------------------------------------------------------------------
kernel void hadamard_prep_ptq1_batch(
    device const float* x       [[buffer(0)]],
    device const float* signs   [[buffer(1)]],
    device Ptq1LaneAct* out_act [[buffer(2)]],
    constant uint&      dim     [[buffer(3)]],
    uint2               tgp_id  [[threadgroup_position_in_grid]],
    uint                tid     [[thread_index_in_threadgroup]]
) {
    threadgroup float tg[1024];

    uint blk1k = tgp_id.x;
    uint t     = tgp_id.y;

    device const float* xt = x + ulong(t) * ulong(dim);
    uint base = blk1k * 1024u;
    for (uint k = 0; k < 4; ++k) {
        uint idx = tid + k * 256u;
        tg[idx] = xt[base + idx] * signs[base + idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    fwht_1024_tg(tg, tid);
    uint act_stride = dim >> 4;
    pack_fwht1024_to_ptq1_act(tg, out_act + ulong(t) * ulong(act_stride), blk1k, tid);
}

struct Ptq1GemmShared {
    union {
        struct {
            half W[64 * 40]; // 5.0 KB (padded stride 40 avoids TG bank conflicts)
            half X[64 * 40]; // 5.0 KB (total 10.0 KB -> 3 TGs/core!)
        } wx;
        float C[8 * 256];    // 8.0 KB (8 SGs x 8 tokens x 32 rows, 2-pass FP32 store)
    } u;
};

// ---------------------------------------------------------------------------
// B3) High-Throughput Batched PTQ1_0 GEMM (`simdgroup_multiply_accumulate`,
//     BM=64, BN=64, BK=32, 256 thr/TG = 8 simdgroups x (16 tok x 32 row) tiles).
//     - Only 10.0 KB TG memory with padded stride 40 (3 TGs/core, zero bank conflicts!)
//     - Exact FP32 `simdgroup_float8x8` accumulation (100% greedy parity!)
//     - Parallel W-dequant (threads 0..127) + X-load (threads 128..255)
//     - Coalesced 32-bit `uint` weight loads + constant-cache FP16 trit LUT
//     - Grid: (ceil(out_dim / 64), ceil(B / 64)) x 256 threads
// ---------------------------------------------------------------------------
kernel void gemm_ptq1_0_batch(
    device const uchar*       weights [[buffer(0)]],
    device const Ptq1LaneAct* act     [[buffer(1)]],
    device float*             out     [[buffer(2)]],
    constant uint&            in_dim  [[buffer(3)]],
    constant uint&            out_dim [[buffer(4)]],
    constant uint&            batch   [[buffer(5)]],
    constant uint&            add_res [[buffer(6)]],
    constant half4*           lut_lo  [[buffer(7)]],
    constant half*            lut_hi  [[buffer(8)]],
    uint2                     tgp_id  [[threadgroup_position_in_grid]],
    uint                      tid     [[thread_index_in_threadgroup]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]]
) {
    uint row_base = tgp_id.x * 64u;
    uint tok_base = tgp_id.y * 64u;
    if (row_base >= out_dim || tok_base >= batch) return;

    threadgroup Ptq1GemmShared sh;

    // 2x4 simdgroup layout: sg_r in {0, 32} (32 rows/SG), sg_t in {0, 16, 32, 48} (16 tok/SG)
    uint sg_r = (sg_id & 1u) * 32u;
    uint sg_t = (sg_id >> 1u) * 16u;

    simdgroup_float8x8 acc00 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc01 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc02 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc03 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc10 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc11 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc12 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc13 = simdgroup_float8x8(0.0f);

    uint  n_blocks   = in_dim >> 7;
    uint  act_stride = n_blocks * 8u;
    ulong row_bytes  = ulong(n_blocks) * BLOCK_PTQ1_0_BYTES;

    // Split 256 threads: 0..127 decode W (64 rows x 2 sub-lanes), 128..255 load X (64 tok x 2 sub-lanes)
    bool is_w   = (tid < 128u);
    uint ltid   = tid & 127u;
    uint idx64  = ltid >> 1u; // 0..63 (row for W, tok for X)
    uint it_loc = ltid & 1u;  // 0..1

    uint g_row = row_base + idx64;
    uint g_tok = tok_base + idx64;
    bool valid_row = (g_row < out_dim);
    bool valid_tok = (g_tok < batch);

    device const uchar* row_ptr = weights + ulong(g_row) * row_bytes;
    device const Ptq1LaneAct* act_tok_ptr = act + ulong(g_tok) * ulong(act_stride);
    threadgroup half4* w_dst4 = (threadgroup half4*)(sh.u.wx.W + idx64 * 40u + it_loc * 16u);
    threadgroup half4* x_dst4 = (threadgroup half4*)(sh.u.wx.X + idx64 * 40u + it_loc * 16u);

    for (uint blk = 0; blk < n_blocks; ++blk) {
        device const uint* bp32 = (device const uint*)(row_ptr + ulong(blk) * BLOCK_PTQ1_0_BYTES);
        half  d     = half(0.0h);
        half4 tq4   = half4(0.0h);
        uint  b2_lo = 0u;
        uint  b2_hi = 0u;
        if (is_w && valid_row) {
            uint qhd = bp32[6];
            uint bq  = (qhd >> (it_loc << 3u)) & 0xFFu;
            d        = as_type<half>(ushort(qhd >> 16u));
            tq4      = lut_lo[bq];
            b2_lo    = bp32[4];
            b2_hi    = bp32[5];
        }

        #pragma unroll
        for (uint sb = 0; sb < 4u; ++sb) {
            uint it = (sb << 1u) + it_loc; // 0..7

            if (is_w) {
                if (valid_row) {
                    uint qs_pair = bp32[sb];
                    uint qs01    = (qs_pair >> (it_loc << 4u)) & 0xFFFFu;
                    uint b0      = qs01 & 0xFFu;
                    uint b1      = qs01 >> 8u;
                    uint b2_word = (sb < 2u) ? b2_lo : b2_hi;
                    uint b2      = (b2_word >> ((it & 3u) << 3u)) & 0xFFu;
                    half tq      = tq4[sb];

                    w_dst4[0] = lut_lo[b0] * d;
                    w_dst4[1] = lut_lo[b1] * d;
                    w_dst4[2] = lut_lo[b2] * d;
                    w_dst4[3] = half4(lut_hi[b0], lut_hi[b1], lut_hi[b2], tq) * d;
                } else {
                    w_dst4[0] = half4(0.0h);
                    w_dst4[1] = half4(0.0h);
                    w_dst4[2] = half4(0.0h);
                    w_dst4[3] = half4(0.0h);
                }
            } else {
                if (valid_tok) {
                    Ptq1LaneAct a = act_tok_ptr[ulong(blk * 8u + it)];
                    x_dst4[0] = a.y0;
                    x_dst4[1] = a.y1;
                    x_dst4[2] = a.y2;
                    x_dst4[3] = a.y3;
                } else {
                    x_dst4[0] = half4(0.0h);
                    x_dst4[1] = half4(0.0h);
                    x_dst4[2] = half4(0.0h);
                    x_dst4[3] = half4(0.0h);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 4 steps of (16x32x8) hardware simdgroup MMA along BK=32
            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_half8x8 matX0, matX1, matW;
                simdgroup_load(matX0, sh.u.wx.X + (sg_t + 0u) * 40u + kk, 40, ulong2(0, 0), false);
                simdgroup_load(matX1, sh.u.wx.X + (sg_t + 8u) * 40u + kk, 40, ulong2(0, 0), false);

                simdgroup_load(matW, sh.u.wx.W + (sg_r + 0u) * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc00, matX0, matW, acc00);
                simdgroup_multiply_accumulate(acc10, matX1, matW, acc10);

                simdgroup_load(matW, sh.u.wx.W + (sg_r + 8u) * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc01, matX0, matW, acc01);
                simdgroup_multiply_accumulate(acc11, matX1, matW, acc11);

                simdgroup_load(matW, sh.u.wx.W + (sg_r + 16u) * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc02, matX0, matW, acc02);
                simdgroup_multiply_accumulate(acc12, matX1, matW, acc12);

                simdgroup_load(matW, sh.u.wx.W + (sg_r + 24u) * 40u + kk, 40, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc03, matX0, matW, acc03);
                simdgroup_multiply_accumulate(acc13, matX1, matW, acc13);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2-pass FP32 store of [16 tokens x 32 rows] per simdgroup via 8 KB shared C buffer
    threadgroup float* c_sg = sh.u.C + sg_id * 256u;

    simdgroup_store(acc00, c_sg + 0,  32, ulong2(0, 0), false);
    simdgroup_store(acc01, c_sg + 8,  32, ulong2(0, 0), false);
    simdgroup_store(acc02, c_sg + 16, 32, ulong2(0, 0), false);
    simdgroup_store(acc03, c_sg + 24, 32, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane_id; i < 256u; i += 32u) {
        uint lt = i >> 5u; // 0..7
        uint lr = i & 31u; // 0..31
        uint gt = tok_base + sg_t + lt;
        uint gr = row_base + sg_r + lr;
        if (gt < batch && gr < out_dim) {
            ulong idx = ulong(gt) * ulong(out_dim) + ulong(gr);
            if (add_res != 0u) out[idx] += c_sg[i];
            else               out[idx]  = c_sg[i];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_store(acc10, c_sg + 0,  32, ulong2(0, 0), false);
    simdgroup_store(acc11, c_sg + 8,  32, ulong2(0, 0), false);
    simdgroup_store(acc12, c_sg + 16, 32, ulong2(0, 0), false);
    simdgroup_store(acc13, c_sg + 24, 32, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane_id; i < 256u; i += 32u) {
        uint lt = i >> 5u; // 0..7
        uint lr = i & 31u; // 0..31
        uint gt = tok_base + sg_t + 8u + lt;
        uint gr = row_base + sg_r + lr;
        if (gt < batch && gr < out_dim) {
            ulong idx = ulong(gt) * ulong(out_dim) + ulong(gr);
            if (add_res != 0u) out[idx] += c_sg[i];
            else               out[idx]  = c_sg[i];
        }
    }
}

// ---------------------------------------------------------------------------
// B4) Batched In-Place SwiGLU: gate[i] = silu(gate[i]) * up[i]
//     Grid: ceil(B * inter / 256) x 256 threads
// ---------------------------------------------------------------------------
kernel void swiglu_inplace_batch(
    device float*       gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    constant uint&      n    [[buffer(2)]],
    uint                gid  [[thread_position_in_grid]]
) {
    if (gid < n) {
        float g = gate[gid];
        gate[gid] = (g / (1.0f + exp(-g))) * up[gid];
    }
}

// ---------------------------------------------------------------------------
// B5a) Batched GDN Alpha / Beta projection
//      Grid: (n_v = 48, B) threadgroups of 128 threads
// ---------------------------------------------------------------------------
kernel void gdn_alpha_beta_batch(
    device const float4* x_norm4   [[buffer(0)]],
    device const float4* w_alpha4  [[buffer(1)]],
    device const float4* w_beta4   [[buffer(2)]],
    device const float*  dt_bias   [[buffer(3)]],
    device const float*  ssm_a     [[buffer(4)]],
    device float*        out_decay [[buffer(5)]],
    device float*        out_beta  [[buffer(6)]],
    constant uint&       in_dim    [[buffer(7)]],
    constant uint&       n_v       [[buffer(8)]],
    uint2                tgp_id    [[threadgroup_position_in_grid]],
    uint                 tid       [[thread_index_in_threadgroup]],
    uint                 sg_id     [[simdgroup_index_in_threadgroup]],
    uint                 lane_id   [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_a[4], sg_b[4];

    uint h = tgp_id.x;
    uint t = tgp_id.y;
    uint hidden4 = in_dim >> 2;

    device const float4* xt = x_norm4  + ulong(t) * ulong(hidden4);
    device const float4* wa = w_alpha4 + ulong(h) * ulong(hidden4);
    device const float4* wb = w_beta4  + ulong(h) * ulong(hidden4);

    float sa = 0.0f, sb = 0.0f;
    for (uint i = tid; i < hidden4; i += 128u) {
        float4 xv = xt[i];
        sa += dot(wa[i], xv);
        sb += dot(wb[i], xv);
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (lane_id == 0) { sg_a[sg_id] = sa; sg_b[sg_id] = sb; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float av = (sg_a[0] + sg_a[1]) + (sg_a[2] + sg_a[3]);
        float bv = (sg_b[0] + sg_b[1]) + (sg_b[2] + sg_b[3]);
        float ab = av + dt_bias[h];
        float sp = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
        ulong out_idx = ulong(t) * ulong(n_v) + ulong(h);
        out_decay[out_idx] = exp(sp * ssm_a[h]);
        out_beta[out_idx]  = 1.0f / (1.0f + exp(-bv));
    }
}

// ---------------------------------------------------------------------------
// B5b) Batched GDN Causal Conv1D (k=4) + SiLU + Q/K L2-Norm (register-resident state)
//      Grid: 80 TGs (16 Q + 16 K + 48 V heads) x 32 threads
// ---------------------------------------------------------------------------
kernel void gdn_conv1d_silu_l2_batch(
    device const float4* qkv_mixed4  [[buffer(0)]], // [B * conv_ch/4]
    device const float*  conv_w      [[buffer(1)]], // [conv_ch * 4]
    device float4*       conv_state4 [[buffer(2)]], // [3 * conv_ch/4]
    device float4*       out_silu4   [[buffer(3)]], // [B * conv_ch/4]
    constant uint&       conv_ch4    [[buffer(4)]], // 2560
    constant uint&       qk_heads    [[buffer(5)]], // 32
    constant uint&       batch       [[buffer(6)]],
    constant float&      eps         [[buffer(7)]],
    uint                 head_id     [[threadgroup_position_in_grid]],
    uint                 lane_id     [[thread_index_in_simdgroup]]
) {
    uint idx4 = head_id * 32u + lane_id;
    float4 c0 = conv_state4[idx4];
    float4 c1 = conv_state4[conv_ch4 + idx4];
    float4 c2 = conv_state4[2u * conv_ch4 + idx4];

    uint ch0 = idx4 * 4u;
    device const float* w0 = conv_w + ch0 * 4u;
    float4 wc0 = float4(w0[0], w0[4], w0[8],  w0[12]);
    float4 wc1 = float4(w0[1], w0[5], w0[9],  w0[13]);
    float4 wc2 = float4(w0[2], w0[6], w0[10], w0[14]);
    float4 wc3 = float4(w0[3], w0[7], w0[11], w0[15]);

    for (uint t = 0; t < batch; ++t) {
        ulong off4 = ulong(t) * ulong(conv_ch4) + ulong(idx4);
        float4 cur = qkv_mixed4[off4];

        float4 y = fma(c0, wc0, fma(c1, wc1, fma(c2, wc2, cur * wc3)));
        c0 = c1;
        c1 = c2;
        c2 = cur;

        float4 v = y / (1.0f + exp(-y));
        if (head_id < qk_heads) {
            float ss = simd_sum(dot(v, v));
            float inv = 1.0f / max(sqrt(ss), eps);
            v *= inv;
        }
        out_silu4[off4] = v;
    }

    conv_state4[idx4]                 = c0;
    conv_state4[conv_ch4 + idx4]      = c1;
    conv_state4[2u * conv_ch4 + idx4] = c2;
}

// ---------------------------------------------------------------------------
// B5c) Batched GDN Recurrent State Update (register-resident S[h] across all B tokens!)
//      Grid: (48 v_heads, 4 row-tiles) = 192 TGs x 128 threads (4 SGs x 8 rows/SG)
// ---------------------------------------------------------------------------
kernel void gdn_step_batch(
    device const float4* conv_silu4 [[buffer(0)]], // [B * conv_ch/4]
    device const float*  decay_buf  [[buffer(1)]], // [B * 48]
    device const float*  beta_buf   [[buffer(2)]], // [B * 48]
    device half4*        ssm_state4 [[buffer(3)]], // [48 * 128 * 32] half4
    device float*        gdn_out    [[buffer(4)]], // [B * 48 * 128]
    constant uint&       n_k        [[buffer(5)]], // 16
    constant uint&       n_v        [[buffer(6)]], // 48
    constant uint&       conv_ch4   [[buffer(7)]], // 2560
    constant uint&       batch      [[buffer(8)]], // <= 128
    uint2                tgp_id     [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_index_in_threadgroup]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_decay[128];
    threadgroup float tg_beta[128];

    uint h        = tgp_id.x;
    uint row_tile = tgp_id.y; // 0..3 (32 rows per TG)

    if (tid < batch) {
        ulong db_idx = ulong(tid) * ulong(n_v) + ulong(h);
        tg_decay[tid] = decay_buf[db_idx];
        tg_beta[tid]  = beta_buf[db_idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kh = h % n_k;
    uint conv_ch = conv_ch4 * 4u;
    uint d_inner = n_v * 128u;
    float q_scale = 0.088388347648f; // 1 / sqrt(128)

    ulong head_s_base = ulong(h) * 128ul * 32ul + ulong(lane_id);
    uint q_off4 = kh * 32u + lane_id;
    uint k_off4 = (n_k + kh) * 32u + lane_id;
    uint v_head_off = 2u * n_k * 128u + h * 128u;
    device const float* conv_silu_f = (device const float*)conv_silu4;

    uint sg_row_base = row_tile * 32u + sg_id * 8u;
    for (uint k = 0; k < 8u; k += 4u) {
        uint r0 = sg_row_base + k;
        ulong s_off0 = head_s_base + ulong(r0) * 32ul;
        float4 sv0 = float4(ssm_state4[s_off0]);
        float4 sv1 = float4(ssm_state4[s_off0 + 32ul]);
        float4 sv2 = float4(ssm_state4[s_off0 + 64ul]);
        float4 sv3 = float4(ssm_state4[s_off0 + 96ul]);

        for (uint t = 0; t < batch; ++t) {
            float decay = tg_decay[t];
            float bh    = tg_beta[t];

            ulong t_conv4 = ulong(t) * ulong(conv_ch4);
            float4 qv = conv_silu4[t_conv4 + ulong(q_off4)] * q_scale;
            float4 kv = conv_silu4[t_conv4 + ulong(k_off4)];
            device const float* vh = conv_silu_f + ulong(t) * ulong(conv_ch) + ulong(v_head_off);

            sv0 *= decay;
            float sk0 = simd_sum(dot(sv0, kv));
            sv0 = fma(kv, (vh[r0] - sk0) * bh, sv0);
            float oq0 = simd_sum(dot(sv0, qv));

            sv1 *= decay;
            float sk1 = simd_sum(dot(sv1, kv));
            sv1 = fma(kv, (vh[r0 + 1u] - sk1) * bh, sv1);
            float oq1 = simd_sum(dot(sv1, qv));

            sv2 *= decay;
            float sk2 = simd_sum(dot(sv2, kv));
            sv2 = fma(kv, (vh[r0 + 2u] - sk2) * bh, sv2);
            float oq2 = simd_sum(dot(sv2, qv));

            sv3 *= decay;
            float sk3 = simd_sum(dot(sv3, kv));
            sv3 = fma(kv, (vh[r0 + 3u] - sk3) * bh, sv3);
            float oq3 = simd_sum(dot(sv3, qv));

            if (lane_id == 0) {
                ulong o_base = ulong(t) * ulong(d_inner) + ulong(h * 128u + r0);
                gdn_out[o_base]      = oq0;
                gdn_out[o_base + 1u] = oq1;
                gdn_out[o_base + 2u] = oq2;
                gdn_out[o_base + 3u] = oq3;
            }
        }

        ssm_state4[s_off0]        = half4(sv0);
        ssm_state4[s_off0 + 32ul] = half4(sv1);
        ssm_state4[s_off0 + 64ul] = half4(sv2);
        ssm_state4[s_off0 + 96ul] = half4(sv3);
    }
}

// ---------------------------------------------------------------------------
// B5d) Batched GDN Per-Head Gated RMSNorm + Tiled->Grouped Head Permutation
//      Grid: (n_v = 48, B) threadgroups of 32 threads (1 SG = 32 x float4 = 128)
// ---------------------------------------------------------------------------
kernel void gdn_norm_gated_perm_batch(
    device const float4* gdn_out4  [[buffer(0)]], // [B * 48 * 32]
    device const float4* z_buf4    [[buffer(1)]], // [B * 48 * 32]
    device const float4* ssm_norm4 [[buffer(2)]], // [32]
    device float4*       out_perm4 [[buffer(3)]], // [B * 48 * 32]
    constant uint&       n_k       [[buffer(4)]], // 16
    constant uint&       n_v       [[buffer(5)]], // 48
    constant uint&       rep       [[buffer(6)]], // 3
    constant float&      eps       [[buffer(7)]],
    uint2                tgp_id    [[threadgroup_position_in_grid]],
    uint                 lane_id   [[thread_index_in_simdgroup]]
) {
    uint h = tgp_id.x;
    uint t = tgp_id.y;
    uint d_inner4 = n_v * 32u;

    ulong src_off = ulong(t) * ulong(d_inner4) + ulong(h * 32u + lane_id);
    float4 o = gdn_out4[src_off];
    float ss = simd_sum(dot(o, o));
    float inv_rms = rsqrt(ss / 128.0f + eps);
    float4 normed = o * inv_rms * ssm_norm4[lane_id];

    float4 zv = z_buf4[src_off];
    float4 silu_z = zv / (1.0f + exp(-zv));

    uint k_idx = h % n_k;
    uint r_idx = h / n_k;
    uint dst_h = k_idx * rep + r_idx;
    out_perm4[ulong(t) * ulong(d_inner4) + ulong(dst_h * 32u + lane_id)] = normed * silu_z;
}

// ---------------------------------------------------------------------------
// B6a) Batched Full-Attention Q-Split + QK-Norm + Partial NeoX RoPE (0..64)
//      + Q8_0 KV Cache Append (head_dim = 256)
//      Grid: (n_heads + n_kv_heads = 28, B) threadgroups of 64 threads
// ---------------------------------------------------------------------------
kernel void full_qk_norm_rope_kv_q8_batch(
    device const float* q_full     [[buffer(0)]], // [B * n_heads * 512]
    device const float* k_in       [[buffer(1)]], // [B * kv_dim]
    device const float* v_in       [[buffer(2)]], // [B * kv_dim]
    device const float* q_norm_w   [[buffer(3)]],
    device const float* k_norm_w   [[buffer(4)]],
    device const float* rope_freqs [[buffer(5)]],
    device float*       q_out      [[buffer(6)]], // [B * n_heads * 256]
    device float*       gate_out   [[buffer(7)]], // [B * n_heads * 256]
    device char*        k_cache    [[buffer(8)]],
    device char*        v_cache    [[buffer(9)]],
    device half*        k_scales   [[buffer(10)]],
    device half*        v_scales   [[buffer(11)]],
    constant uint&      start_pos  [[buffer(12)]],
    constant uint&      n_heads    [[buffer(13)]],
    constant uint&      n_kv_heads [[buffer(14)]],
    constant uint&      kv_dim     [[buffer(15)]],
    constant float&     eps        [[buffer(16)]],
    uint2               tgp_id     [[threadgroup_position_in_grid]],
    uint                tid        [[thread_index_in_threadgroup]],
    uint                sg_id      [[simdgroup_index_in_threadgroup]],
    uint                lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_tmp[2];
    threadgroup float sg_tmp2[2];

    uint head_tg = tgp_id.x;
    uint t       = tgp_id.y;
    uint pos     = start_pos + t;

    uint d0 = (tid < 32u) ? tid : (64u + (tid - 32u) * 2u);
    uint d1 = (tid < 32u) ? (tid + 32u) : (65u + (tid - 32u) * 2u);
    uint d2 = 128u + tid;
    uint d3 = 192u + tid;

    if (head_tg < n_heads) {
        uint h = head_tg;
        device const float* q_src = q_full + ulong(t) * ulong(n_heads * 512u) + ulong(h * 512u);
        device const float* g_src = q_src + 256u;

        float v0 = q_src[d0], v1 = q_src[d1], v2 = q_src[d2], v3 = q_src[d3];
        float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        if (lane_id == 0) sg_tmp[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_rms = rsqrt((sg_tmp[0] + sg_tmp[1]) / 256.0f + eps);
        float n0 = v0 * inv_rms * q_norm_w[d0];
        float n1 = v1 * inv_rms * q_norm_w[d1];
        float n2 = v2 * inv_rms * q_norm_w[d2];
        float n3 = v3 * inv_rms * q_norm_w[d3];

        if (tid < 32u) {
            float angle = float(pos) * rope_freqs[tid];
            float c = cos(angle);
            float s = sin(angle);
            float r0 = n0 * c - n1 * s;
            float r1 = n0 * s + n1 * c;
            n0 = r0;
            n1 = r1;
        }

        ulong q_tok_off = ulong(t) * ulong(n_heads * 256u) + ulong(h * 256u);
        device float* q_dst = q_out + q_tok_off;
        device float* g_dst = gate_out + q_tok_off;
        q_dst[d0] = n0; q_dst[d1] = n1; q_dst[d2] = n2; q_dst[d3] = n3;
        g_dst[d0] = g_src[d0]; g_dst[d1] = g_src[d1]; g_dst[d2] = g_src[d2]; g_dst[d3] = g_src[d3];
    } else {
        uint kv_h = head_tg - n_heads;
        uint h_off = kv_h * 256u;
        ulong tok_kv_off = ulong(t) * ulong(kv_dim) + ulong(h_off);

        float k0 = k_in[tok_kv_off + d0], k1 = k_in[tok_kv_off + d1],
              k2 = k_in[tok_kv_off + d2], k3 = k_in[tok_kv_off + d3];
        float ss = simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        if (lane_id == 0) sg_tmp[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_rms = rsqrt((sg_tmp[0] + sg_tmp[1]) / 256.0f + eps);
        float n0 = k0 * inv_rms * k_norm_w[d0];
        float n1 = k1 * inv_rms * k_norm_w[d1];
        float n2 = k2 * inv_rms * k_norm_w[d2];
        float n3 = k3 * inv_rms * k_norm_w[d3];

        if (tid < 32u) {
            float angle = float(pos) * rope_freqs[tid];
            float c = cos(angle);
            float s = sin(angle);
            float r0 = n0 * c - n1 * s;
            float r1 = n0 * s + n1 * c;
            n0 = r0;
            n1 = r1;
        }

        float vv0 = v_in[tok_kv_off + d0], vv1 = v_in[tok_kv_off + d1],
              vv2 = v_in[tok_kv_off + d2], vv3 = v_in[tok_kv_off + d3];

        float amax_k = simd_max(max(max(fabs(n0), fabs(n1)), max(fabs(n2), fabs(n3))));
        float amax_v = simd_max(max(max(fabs(vv0), fabs(vv1)), max(fabs(vv2), fabs(vv3))));
        if (lane_id == 0) {
            sg_tmp[sg_id]  = amax_k;
            sg_tmp2[sg_id] = amax_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mk = max(sg_tmp[0], sg_tmp[1]);
        float mv = max(sg_tmp2[0], sg_tmp2[1]);
        float sk = mk / 127.0f;
        float sv = mv / 127.0f;
        float isk = (mk > 0.0f) ? (127.0f / mk) : 0.0f;
        float isv = (mv > 0.0f) ? (127.0f / mv) : 0.0f;

        ulong cache_off = ulong(pos) * ulong(kv_dim) + ulong(h_off);
        k_cache[cache_off + d0] = char(clamp(int(rint(n0 * isk)), -127, 127));
        k_cache[cache_off + d1] = char(clamp(int(rint(n1 * isk)), -127, 127));
        k_cache[cache_off + d2] = char(clamp(int(rint(n2 * isk)), -127, 127));
        k_cache[cache_off + d3] = char(clamp(int(rint(n3 * isk)), -127, 127));

        v_cache[cache_off + d0] = char(clamp(int(rint(vv0 * isv)), -127, 127));
        v_cache[cache_off + d1] = char(clamp(int(rint(vv1 * isv)), -127, 127));
        v_cache[cache_off + d2] = char(clamp(int(rint(vv2 * isv)), -127, 127));
        v_cache[cache_off + d3] = char(clamp(int(rint(vv3 * isv)), -127, 127));

        if (tid == 0) {
            ulong s_off = ulong(pos) * ulong(n_kv_heads) + ulong(kv_h);
            k_scales[s_off] = half(sk);
            v_scales[s_off] = half(sv);
        }
    }
}

// ---------------------------------------------------------------------------
// B6b) Batched Full-Attention Causal GQA Prefill (24 Q / 4 KV, hd = 256, Q8_0 KV)
//      + Sigmoid Gate!
//      Grid: (n_heads = 24, B) threadgroups of 128 threads (4 simdgroups)
// ---------------------------------------------------------------------------
kernel void full_attn_gqa_prefill_q8(
    device const float4* q4         [[buffer(0)]], // [B * n_heads * 64]
    device const float4* gate4      [[buffer(1)]], // [B * n_heads * 64]
    device const char4*  k_cache4   [[buffer(2)]],
    device const char4*  v_cache4   [[buffer(3)]],
    device const half*   k_scales   [[buffer(4)]],
    device const half*   v_scales   [[buffer(5)]],
    device float4*       out4       [[buffer(6)]], // [B * n_heads * 64]
    constant uint&       start_pos  [[buffer(7)]],
    constant uint&       n_heads    [[buffer(8)]],
    constant uint&       n_kv_heads [[buffer(9)]],
    constant uint&       kv_dim4    [[buffer(10)]],
    constant uint&       gqa_ratio  [[buffer(11)]],
    uint2                tgp_id     [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]]
) {
    uint q_head  = tgp_id.x;
    uint b       = tgp_id.y;
    uint seq_len = start_pos + b + 1u;
    uint kv_h    = q_head / gqa_ratio;

    ulong q_tok_off4 = ulong(b) * ulong(n_heads * 64u);
    ulong q_idx0 = q_tok_off4 + ulong(q_head * 64u + lane_id);
    ulong q_idx1 = q_idx0 + 32ul;

    float4 qa = q4[q_idx0];
    float4 qb = q4[q_idx1];
    float inv_sqrt_d = 0.0625f;

    float m = -INFINITY;
    float l_sum = 0.0f;
    float4 acc_a = float4(0.0f);
    float4 acc_b = float4(0.0f);

    ulong kv_head_off4 = ulong(kv_h) * 64ul + ulong(lane_id);
    for (uint t = sg_id; t < seq_len; t += 4u) {
        ulong off0 = ulong(t) * ulong(kv_dim4) + kv_head_off4;
        ulong off1 = off0 + 32ul;
        ulong s_off = ulong(t) * ulong(n_kv_heads) + ulong(kv_h);
        float ks = float(k_scales[s_off]) * inv_sqrt_d;
        float vs = float(v_scales[s_off]);

        float4 ka = float4(k_cache4[off0]);
        float4 kb = float4(k_cache4[off1]);
        float score = simd_sum(dot(qa, ka) + dot(qb, kb)) * ks;

        float new_m = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - new_m);
        float p = exp(score - new_m);
        float pv = p * vs;
        l_sum = l_sum * alpha + p;
        acc_a = acc_a * alpha + pv * float4(v_cache4[off0]);
        acc_b = acc_b * alpha + pv * float4(v_cache4[off1]);
        m = new_m;
    }

    threadgroup float  tg_m[4], tg_l[4];
    threadgroup float4 tg_a[4][32], tg_b[4][32];

    if (lane_id == 0) { tg_m[sg_id] = m; tg_l[sg_id] = l_sum; }
    tg_a[sg_id][lane_id] = acc_a;
    tg_b[sg_id][lane_id] = acc_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float g_m = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        float g_l = 0.0f;
        float4 ga = float4(0.0f), gb = float4(0.0f);
        for (uint s = 0; s < 4; ++s) {
            if (tg_l[s] > 0.0f) {
                float w = exp(tg_m[s] - g_m);
                g_l += tg_l[s] * w;
                ga += tg_a[s][lane_id] * w;
                gb += tg_b[s][lane_id] * w;
            }
        }
        float inv_l = 1.0f / g_l;
        float4 g_gate_a = gate4[q_idx0];
        float4 g_gate_b = gate4[q_idx1];
        out4[q_idx0] = (ga * inv_l) / (1.0f + exp(-g_gate_a));
        out4[q_idx1] = (gb * inv_l) / (1.0f + exp(-g_gate_b));
    }
}

// ===========================================================================
// MTP SPECULATIVE DECODING KERNELS (Small-Batch PTQ1_0 Verify + Q4_0 blk.64)
// ===========================================================================

constant uint BLOCK_Q4_0_BYTES = 18; // half d (2B) + qs[16] (32 x 4-bit weights)
constant uint VERIFY_B [[function_constant(0)]];

// ---------------------------------------------------------------------------
// M1) Ultra-Fast Small-Batch PTQ1_0 Verify GEMV (B = 2..8, NSG=4, NR=4 -> 16 rows/TG)
//     - 2.5 KB threadgroup FP16 trit LUT (parallel 32-way random lookup!)
//     - Cache-line-interleaved act[(blk*8 + it) * batch + t] (1 single 128B L1 line!)
//     - Preloads a0..a{B-1} ONCE per block across all 4 rows, reused half4 c!
//     - Compile-time specialized on VERIFY_B via Metal function_constant(0).
//     Grid: ceil(out_dim / 16) x 128 threads
// ---------------------------------------------------------------------------
inline float2 ptq1_dot_b2(
    device const uchar*      bp,
    Ptq1LaneAct              a0,
    Ptq1LaneAct              a1,
    uint                     it,
    uint                     qh_comp,
    threadgroup const half4* lut_lo,
    threadgroup const half*  lut_hi
) {
    ushort qs01 = *(device const ushort*)(bp + 2u * it);
    uint   b0   = qs01 & 0xFFu;
    uint   b1   = qs01 >> 8u;
    uint   b2   = bp[16u + it];
    uint   qhd  = *(device const uint*)(bp + 24u);
    uint   bq   = (qhd >> ((it & 1u) << 3u)) & 0xFFu;
    half   d    = as_type<half>(ushort(qhd >> 16u));

    half4 w0 = lut_lo[b0];
    half4 w1 = lut_lo[b1];
    half4 w2 = lut_lo[b2];
    half  tq = ((threadgroup const half*)lut_lo)[bq * 4u + qh_comp];
    half4 w3 = half4(lut_hi[b0], lut_hi[b1], lut_hi[b2], tq);

    half4 c = fma(w3, a0.y3, fma(w2, a0.y2, fma(w1, a0.y1, w0 * a0.y0)));
    half r0 = (c.x + c.y) + (c.z + c.w);
    c = fma(w3, a1.y3, fma(w2, a1.y2, fma(w1, a1.y1, w0 * a1.y0)));
    half r1 = (c.x + c.y) + (c.z + c.w);
    return float2(half2(r0, r1) * d);
}

inline float3 ptq1_dot_b3(
    device const uchar*      bp,
    Ptq1LaneAct              a0,
    Ptq1LaneAct              a1,
    Ptq1LaneAct              a2,
    uint                     it,
    uint                     qh_comp,
    threadgroup const half4* lut_lo,
    threadgroup const half*  lut_hi
) {
    ushort qs01 = *(device const ushort*)(bp + 2u * it);
    uint   b0   = qs01 & 0xFFu;
    uint   b1   = qs01 >> 8u;
    uint   b2   = bp[16u + it];
    uint   qhd  = *(device const uint*)(bp + 24u);
    uint   bq   = (qhd >> ((it & 1u) << 3u)) & 0xFFu;
    half   d    = as_type<half>(ushort(qhd >> 16u));

    half4 w0 = lut_lo[b0];
    half4 w1 = lut_lo[b1];
    half4 w2 = lut_lo[b2];
    half  tq = ((threadgroup const half*)lut_lo)[bq * 4u + qh_comp];
    half4 w3 = half4(lut_hi[b0], lut_hi[b1], lut_hi[b2], tq);

    half4 c = fma(w3, a0.y3, fma(w2, a0.y2, fma(w1, a0.y1, w0 * a0.y0)));
    half r0 = (c.x + c.y) + (c.z + c.w);
    c = fma(w3, a1.y3, fma(w2, a1.y2, fma(w1, a1.y1, w0 * a1.y0)));
    half r1 = (c.x + c.y) + (c.z + c.w);
    c = fma(w3, a2.y3, fma(w2, a2.y2, fma(w1, a2.y1, w0 * a2.y0)));
    half r2 = (c.x + c.y) + (c.z + c.w);
    return float3(half3(r0, r1, r2) * d);
}

inline float4 ptq1_dot_b4(
    device const uchar*      bp,
    Ptq1LaneAct              a0,
    Ptq1LaneAct              a1,
    Ptq1LaneAct              a2,
    Ptq1LaneAct              a3,
    uint                     it,
    uint                     qh_comp,
    threadgroup const half4* lut_lo,
    threadgroup const half*  lut_hi
) {
    ushort qs01 = *(device const ushort*)(bp + 2u * it);
    uint   b0   = qs01 & 0xFFu;
    uint   b1   = qs01 >> 8u;
    uint   b2   = bp[16u + it];
    uint   qhd  = *(device const uint*)(bp + 24u);
    uint   bq   = (qhd >> ((it & 1u) << 3u)) & 0xFFu;
    half   d    = as_type<half>(ushort(qhd >> 16u));

    half4 w0 = lut_lo[b0];
    half4 w1 = lut_lo[b1];
    half4 w2 = lut_lo[b2];
    half  tq = ((threadgroup const half*)lut_lo)[bq * 4u + qh_comp];
    half4 w3 = half4(lut_hi[b0], lut_hi[b1], lut_hi[b2], tq);

    half4 c = fma(w3, a0.y3, fma(w2, a0.y2, fma(w1, a0.y1, w0 * a0.y0)));
    half r0 = (c.x + c.y) + (c.z + c.w);
    c = fma(w3, a1.y3, fma(w2, a1.y2, fma(w1, a1.y1, w0 * a1.y0)));
    half r1 = (c.x + c.y) + (c.z + c.w);
    c = fma(w3, a2.y3, fma(w2, a2.y2, fma(w1, a2.y1, w0 * a2.y0)));
    half r2 = (c.x + c.y) + (c.z + c.w);
    c = fma(w3, a3.y3, fma(w2, a3.y2, fma(w1, a3.y1, w0 * a3.y0)));
    half r3 = (c.x + c.y) + (c.z + c.w);
    return float4(half4(r0, r1, r2, r3) * d);
}

inline void ptq1_dot_b5(
    device const uchar*      bp,
    Ptq1LaneAct              a0,
    Ptq1LaneAct              a1,
    Ptq1LaneAct              a2,
    Ptq1LaneAct              a3,
    Ptq1LaneAct              a4,
    uint                     it,
    uint                     qh_comp,
    threadgroup const half4* lut_lo,
    threadgroup const half*  lut_hi,
    thread float4&           acc_lo,
    thread float&            acc_4
) {
    ushort qs01 = *(device const ushort*)(bp + 2u * it);
    uint   b0   = qs01 & 0xFFu;
    uint   b1   = qs01 >> 8u;
    uint   b2   = bp[16u + it];
    uint   qhd  = *(device const uint*)(bp + 24u);
    uint   bq   = (qhd >> ((it & 1u) << 3u)) & 0xFFu;
    half   d    = as_type<half>(ushort(qhd >> 16u));

    half4 w0 = lut_lo[b0];
    half4 w1 = lut_lo[b1];
    half4 w2 = lut_lo[b2];
    half  tq = ((threadgroup const half*)lut_lo)[bq * 4u + qh_comp];
    half4 w3 = half4(lut_hi[b0], lut_hi[b1], lut_hi[b2], tq);

    half4 c = fma(w3, a0.y3, fma(w2, a0.y2, fma(w1, a0.y1, w0 * a0.y0)));
    half r0 = (c.x + c.y) + (c.z + c.w);
    c = fma(w3, a1.y3, fma(w2, a1.y2, fma(w1, a1.y1, w0 * a1.y0)));
    half r1 = (c.x + c.y) + (c.z + c.w);
    c = fma(w3, a2.y3, fma(w2, a2.y2, fma(w1, a2.y1, w0 * a2.y0)));
    half r2 = (c.x + c.y) + (c.z + c.w);
    c = fma(w3, a3.y3, fma(w2, a3.y2, fma(w1, a3.y1, w0 * a3.y0)));
    half r3 = (c.x + c.y) + (c.z + c.w);
    c = fma(w3, a4.y3, fma(w2, a4.y2, fma(w1, a4.y1, w0 * a4.y0)));
    half r4 = (c.x + c.y) + (c.z + c.w);
    acc_lo += float4(half4(r0, r1, r2, r3) * d);
    acc_4  += float(r4 * d);
}

// Helper: execute 4-row PTQ1_0 verify dot for B = 2..8 using coalesced token-major act & TG LUT!
// Uses single base pointer `p0` + `row_bytes` (saves 6 registers vs p0..p3!).
inline void ptq1_verify_4rows(
    device const uchar*       p0,
    ulong                     row_bytes,
    device const Ptq1LaneAct* act,
    device float*             out,
    uint                      n_blocks,
    uint                      out_dim,
    uint                      row_base,
    uint                      batch,
    uint                      add_res,
    uint                      lane_id,
    threadgroup const half4*  lut_lo,
    threadgroup const half*   lut_hi
) {
    uint act_stride = n_blocks * 8u;
    uint it         = lane_id & 7u;
    uint ix         = lane_id >> 3u;
    uint qh_comp    = it >> 1u;

    ulong o1 = (row_base + 1u < out_dim) ? row_bytes        : 0ul;
    ulong o2 = (row_base + 2u < out_dim) ? (2ul * row_bytes) : 0ul;
    ulong o3 = (row_base + 3u < out_dim) ? (3ul * row_bytes) : 0ul;

    if (VERIFY_B == 4u) {
        float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
        for (uint blk = ix; blk < n_blocks; blk += 4u) {
            device const Ptq1LaneAct* ab = act + ulong(blk * 8u + it);
            Ptq1LaneAct a0 = ab[0];
            Ptq1LaneAct a1 = ab[act_stride];
            Ptq1LaneAct a2 = ab[2u * act_stride];
            Ptq1LaneAct a3 = ab[3u * act_stride];
            device const uchar* b0 = p0 + ulong(blk) * BLOCK_PTQ1_0_BYTES;
            s0 += ptq1_dot_b4(b0,      a0, a1, a2, a3, it, qh_comp, lut_lo, lut_hi);
            s1 += ptq1_dot_b4(b0 + o1, a0, a1, a2, a3, it, qh_comp, lut_lo, lut_hi);
            s2 += ptq1_dot_b4(b0 + o2, a0, a1, a2, a3, it, qh_comp, lut_lo, lut_hi);
            s3 += ptq1_dot_b4(b0 + o3, a0, a1, a2, a3, it, qh_comp, lut_lo, lut_hi);
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
        if (lane_id == 0) {
            #pragma unroll
            for (uint t = 0; t < 4u; ++t) {
                ulong o = ulong(t) * ulong(out_dim) + ulong(row_base);
                if (add_res != 0u) {
                    out[o] += s0[t];
                    if (row_base + 1u < out_dim) out[o + 1u] += s1[t];
                    if (row_base + 2u < out_dim) out[o + 2u] += s2[t];
                    if (row_base + 3u < out_dim) out[o + 3u] += s3[t];
                } else {
                    out[o] = s0[t];
                    if (row_base + 1u < out_dim) out[o + 1u] = s1[t];
                    if (row_base + 2u < out_dim) out[o + 2u] = s2[t];
                    if (row_base + 3u < out_dim) out[o + 3u] = s3[t];
                }
            }
        }
    } else if (VERIFY_B == 5u) {
        float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
        float  e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
        for (uint blk = ix; blk < n_blocks; blk += 4u) {
            device const Ptq1LaneAct* ab = act + ulong(blk * 8u + it);
            Ptq1LaneAct a0 = ab[0];
            Ptq1LaneAct a1 = ab[act_stride];
            Ptq1LaneAct a2 = ab[2u * act_stride];
            Ptq1LaneAct a3 = ab[3u * act_stride];
            Ptq1LaneAct a4 = ab[4u * act_stride];
            device const uchar* b0 = p0 + ulong(blk) * BLOCK_PTQ1_0_BYTES;
            ptq1_dot_b5(b0,      a0, a1, a2, a3, a4, it, qh_comp, lut_lo, lut_hi, s0, e0);
            ptq1_dot_b5(b0 + o1, a0, a1, a2, a3, a4, it, qh_comp, lut_lo, lut_hi, s1, e1);
            ptq1_dot_b5(b0 + o2, a0, a1, a2, a3, a4, it, qh_comp, lut_lo, lut_hi, s2, e2);
            ptq1_dot_b5(b0 + o3, a0, a1, a2, a3, a4, it, qh_comp, lut_lo, lut_hi, s3, e3);
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
        e0 = simd_sum(e0); e1 = simd_sum(e1); e2 = simd_sum(e2); e3 = simd_sum(e3);
        if (lane_id == 0) {
            #pragma unroll
            for (uint t = 0; t < 4u; ++t) {
                ulong o = ulong(t) * ulong(out_dim) + ulong(row_base);
                if (add_res != 0u) {
                    out[o] += s0[t];
                    if (row_base + 1u < out_dim) out[o + 1u] += s1[t];
                    if (row_base + 2u < out_dim) out[o + 2u] += s2[t];
                    if (row_base + 3u < out_dim) out[o + 3u] += s3[t];
                } else {
                    out[o] = s0[t];
                    if (row_base + 1u < out_dim) out[o + 1u] = s1[t];
                    if (row_base + 2u < out_dim) out[o + 2u] = s2[t];
                    if (row_base + 3u < out_dim) out[o + 3u] = s3[t];
                }
            }
            ulong o4 = 4ul * ulong(out_dim) + ulong(row_base);
            if (add_res != 0u) {
                out[o4] += e0;
                if (row_base + 1u < out_dim) out[o4 + 1u] += e1;
                if (row_base + 2u < out_dim) out[o4 + 2u] += e2;
                if (row_base + 3u < out_dim) out[o4 + 3u] += e3;
            } else {
                out[o4] = e0;
                if (row_base + 1u < out_dim) out[o4 + 1u] = e1;
                if (row_base + 2u < out_dim) out[o4 + 2u] = e2;
                if (row_base + 3u < out_dim) out[o4 + 3u] = e3;
            }
        }
    } else if (VERIFY_B == 3u) {
        float3 s0 = float3(0.0f), s1 = float3(0.0f), s2 = float3(0.0f), s3 = float3(0.0f);
        for (uint blk = ix; blk < n_blocks; blk += 4u) {
            device const Ptq1LaneAct* ab = act + ulong(blk * 8u + it);
            Ptq1LaneAct a0 = ab[0];
            Ptq1LaneAct a1 = ab[act_stride];
            Ptq1LaneAct a2 = ab[2u * act_stride];
            device const uchar* b0 = p0 + ulong(blk) * BLOCK_PTQ1_0_BYTES;
            s0 += ptq1_dot_b3(b0,      a0, a1, a2, it, qh_comp, lut_lo, lut_hi);
            s1 += ptq1_dot_b3(b0 + o1, a0, a1, a2, it, qh_comp, lut_lo, lut_hi);
            s2 += ptq1_dot_b3(b0 + o2, a0, a1, a2, it, qh_comp, lut_lo, lut_hi);
            s3 += ptq1_dot_b3(b0 + o3, a0, a1, a2, it, qh_comp, lut_lo, lut_hi);
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
        if (lane_id == 0) {
            #pragma unroll
            for (uint t = 0; t < 3u; ++t) {
                ulong o = ulong(t) * ulong(out_dim) + ulong(row_base);
                if (add_res != 0u) {
                    out[o] += s0[t];
                    if (row_base + 1u < out_dim) out[o + 1u] += s1[t];
                    if (row_base + 2u < out_dim) out[o + 2u] += s2[t];
                    if (row_base + 3u < out_dim) out[o + 3u] += s3[t];
                } else {
                    out[o] = s0[t];
                    if (row_base + 1u < out_dim) out[o + 1u] = s1[t];
                    if (row_base + 2u < out_dim) out[o + 2u] = s2[t];
                    if (row_base + 3u < out_dim) out[o + 3u] = s3[t];
                }
            }
        }
    } else if (VERIFY_B == 2u) {
        float2 s0 = float2(0.0f), s1 = float2(0.0f), s2 = float2(0.0f), s3 = float2(0.0f);
        for (uint blk = ix; blk < n_blocks; blk += 4u) {
            device const Ptq1LaneAct* ab = act + ulong(blk * 8u + it);
            Ptq1LaneAct a0 = ab[0];
            Ptq1LaneAct a1 = ab[act_stride];
            device const uchar* b0 = p0 + ulong(blk) * BLOCK_PTQ1_0_BYTES;
            s0 += ptq1_dot_b2(b0,      a0, a1, it, qh_comp, lut_lo, lut_hi);
            s1 += ptq1_dot_b2(b0 + o1, a0, a1, it, qh_comp, lut_lo, lut_hi);
            s2 += ptq1_dot_b2(b0 + o2, a0, a1, it, qh_comp, lut_lo, lut_hi);
            s3 += ptq1_dot_b2(b0 + o3, a0, a1, it, qh_comp, lut_lo, lut_hi);
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
        if (lane_id == 0) {
            #pragma unroll
            for (uint t = 0; t < 2u; ++t) {
                ulong o = ulong(t) * ulong(out_dim) + ulong(row_base);
                if (add_res != 0u) {
                    out[o] += s0[t];
                    if (row_base + 1u < out_dim) out[o + 1u] += s1[t];
                    if (row_base + 2u < out_dim) out[o + 2u] += s2[t];
                    if (row_base + 3u < out_dim) out[o + 3u] += s3[t];
                } else {
                    out[o] = s0[t];
                    if (row_base + 1u < out_dim) out[o + 1u] = s1[t];
                    if (row_base + 2u < out_dim) out[o + 2u] = s2[t];
                    if (row_base + 3u < out_dim) out[o + 3u] = s3[t];
                }
            }
        }
    } else {
        // Generic B = 1..8 (4-token passes for zero stack spilling!)
        for (uint t0 = 0u; t0 < batch; t0 += 4u) {
            uint bt = min(4u, batch - t0);
            float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
            for (uint blk = ix; blk < n_blocks; blk += 4u) {
                device const Ptq1LaneAct* ab = act + ulong(t0) * ulong(act_stride) + ulong(blk * 8u + it);
                Ptq1LaneAct a0 = ab[0];
                Ptq1LaneAct a1 = (bt > 1u) ? ab[act_stride]      : a0;
                Ptq1LaneAct a2 = (bt > 2u) ? ab[2u * act_stride] : a0;
                Ptq1LaneAct a3 = (bt > 3u) ? ab[3u * act_stride] : a0;
                device const uchar* b0 = p0 + ulong(blk) * BLOCK_PTQ1_0_BYTES;
                s0 += ptq1_dot_b4(b0,      a0, a1, a2, a3, it, qh_comp, lut_lo, lut_hi);
                s1 += ptq1_dot_b4(b0 + o1, a0, a1, a2, a3, it, qh_comp, lut_lo, lut_hi);
                s2 += ptq1_dot_b4(b0 + o2, a0, a1, a2, a3, it, qh_comp, lut_lo, lut_hi);
                s3 += ptq1_dot_b4(b0 + o3, a0, a1, a2, a3, it, qh_comp, lut_lo, lut_hi);
            }
            s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
            if (lane_id == 0) {
                for (uint t = 0u; t < bt; ++t) {
                    ulong o = ulong(t0 + t) * ulong(out_dim) + ulong(row_base);
                    if (add_res != 0u) {
                        out[o] += s0[t];
                        if (row_base + 1u < out_dim) out[o + 1u] += s1[t];
                        if (row_base + 2u < out_dim) out[o + 2u] += s2[t];
                        if (row_base + 3u < out_dim) out[o + 3u] += s3[t];
                    } else {
                        out[o] = s0[t];
                        if (row_base + 1u < out_dim) out[o + 1u] = s1[t];
                        if (row_base + 2u < out_dim) out[o + 2u] = s2[t];
                        if (row_base + 3u < out_dim) out[o + 3u] = s3[t];
                    }
                }
            }
        }
    }
}

kernel void gemv_ptq1_0_verify(
    device const uchar*       weights [[buffer(0)]],
    device const Ptq1LaneAct* act     [[buffer(1)]],
    device float*             out     [[buffer(2)]],
    constant uint&            in_dim  [[buffer(3)]],
    constant uint&            out_dim [[buffer(4)]],
    constant uint&            batch   [[buffer(5)]],
    constant uint&            add_res [[buffer(6)]],
    uint                      tgp_id  [[threadgroup_position_in_grid]],
    uint                      tid     [[thread_position_in_threadgroup]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup half4 lut_lo[256];
    threadgroup half  lut_hi[256];
    init_ptq1_lut(lut_lo, lut_hi, tid);

    uint row_base = (tgp_id * 4u + sg_id) * 4u;
    if (row_base >= out_dim) return;

    uint  n_blocks  = in_dim >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_PTQ1_0_BYTES;
    device const uchar* p0 = weights + ulong(row_base) * row_bytes;

    ptq1_verify_4rows(p0, row_bytes, act, out, n_blocks, out_dim, row_base, batch, add_res, lane_id, lut_lo, lut_hi);
}

// M1b) Fused Gate + Up + SwiGLU Small-Batch Verify GEMV (B = 2..5, 8 rows/TG!)
//      TG LUT + coalesced token-major act + 4 weight rows/SG (pg0, pg1, pu0, pu1).
kernel void gemv_ptq1_0_swiglu_verify(
    device const uchar*       w_gate  [[buffer(0)]],
    device const uchar*       w_up    [[buffer(1)]],
    device const Ptq1LaneAct* act     [[buffer(2)]],
    device float*             out     [[buffer(3)]],
    constant uint&            in_dim  [[buffer(4)]],
    constant uint&            out_dim [[buffer(5)]],
    constant uint&            batch   [[buffer(6)]],
    uint                      tgp_id  [[threadgroup_position_in_grid]],
    uint                      tid     [[thread_position_in_threadgroup]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup half4 lut_lo[256];
    threadgroup half  lut_hi[256];
    init_ptq1_lut(lut_lo, lut_hi, tid);

    uint row_base = (tgp_id * 4u + sg_id) * 2u;
    if (row_base >= out_dim) return;

    uint  n_blocks   = in_dim >> 7;
    uint  act_stride = n_blocks * 8u;
    ulong row_bytes  = ulong(n_blocks) * BLOCK_PTQ1_0_BYTES;

    device const uchar* pg0 = w_gate + ulong(row_base) * row_bytes;
    device const uchar* pu0 = w_up   + ulong(row_base) * row_bytes;

    uint it      = lane_id & 7u;
    uint ix      = lane_id >> 3u;
    uint qh_comp = it >> 1u;

    if (VERIFY_B == 4u) {
        float4 sg0 = float4(0.0f), sg1 = float4(0.0f), su0 = float4(0.0f), su1 = float4(0.0f);
        for (uint blk = ix; blk < n_blocks; blk += 4u) {
            device const Ptq1LaneAct* ab = act + ulong(blk * 8u + it);
            Ptq1LaneAct a0 = ab[0];
            Ptq1LaneAct a1 = ab[act_stride];
            Ptq1LaneAct a2 = ab[2u * act_stride];
            Ptq1LaneAct a3 = ab[3u * act_stride];
            ulong bo = ulong(blk) * BLOCK_PTQ1_0_BYTES;
            sg0 += ptq1_dot_b4(pg0 + bo,             a0, a1, a2, a3, it, qh_comp, lut_lo, lut_hi);
            sg1 += ptq1_dot_b4(pg0 + row_bytes + bo, a0, a1, a2, a3, it, qh_comp, lut_lo, lut_hi);
            su0 += ptq1_dot_b4(pu0 + bo,             a0, a1, a2, a3, it, qh_comp, lut_lo, lut_hi);
            su1 += ptq1_dot_b4(pu0 + row_bytes + bo, a0, a1, a2, a3, it, qh_comp, lut_lo, lut_hi);
        }
        sg0 = simd_sum(sg0); sg1 = simd_sum(sg1); su0 = simd_sum(su0); su1 = simd_sum(su1);
        if (lane_id == 0) {
            float4 o0 = (sg0 / (1.0f + exp(-sg0))) * su0;
            float4 o1 = (sg1 / (1.0f + exp(-sg1))) * su1;
            #pragma unroll
            for (uint t = 0; t < 4u; ++t) {
                ulong o = ulong(t) * ulong(out_dim) + ulong(row_base);
                out[o] = o0[t];
                if (row_base + 1u < out_dim) out[o + 1u] = o1[t];
            }
        }
    } else if (VERIFY_B == 5u) {
        float4 sg0 = float4(0.0f), sg1 = float4(0.0f), su0 = float4(0.0f), su1 = float4(0.0f);
        float  eg0 = 0.0f, eg1 = 0.0f, eu0 = 0.0f, eu1 = 0.0f;
        for (uint blk = ix; blk < n_blocks; blk += 4u) {
            device const Ptq1LaneAct* ab = act + ulong(blk * 8u + it);
            Ptq1LaneAct a0 = ab[0];
            Ptq1LaneAct a1 = ab[act_stride];
            Ptq1LaneAct a2 = ab[2u * act_stride];
            Ptq1LaneAct a3 = ab[3u * act_stride];
            Ptq1LaneAct a4 = ab[4u * act_stride];
            ulong bo = ulong(blk) * BLOCK_PTQ1_0_BYTES;
            ptq1_dot_b5(pg0 + bo,             a0, a1, a2, a3, a4, it, qh_comp, lut_lo, lut_hi, sg0, eg0);
            ptq1_dot_b5(pg0 + row_bytes + bo, a0, a1, a2, a3, a4, it, qh_comp, lut_lo, lut_hi, sg1, eg1);
            ptq1_dot_b5(pu0 + bo,             a0, a1, a2, a3, a4, it, qh_comp, lut_lo, lut_hi, su0, eu0);
            ptq1_dot_b5(pu0 + row_bytes + bo, a0, a1, a2, a3, a4, it, qh_comp, lut_lo, lut_hi, su1, eu1);
        }
        sg0 = simd_sum(sg0); sg1 = simd_sum(sg1); su0 = simd_sum(su0); su1 = simd_sum(su1);
        eg0 = simd_sum(eg0); eg1 = simd_sum(eg1); eu0 = simd_sum(eu0); eu1 = simd_sum(eu1);
        if (lane_id == 0) {
            float4 o0 = (sg0 / (1.0f + exp(-sg0))) * su0;
            float4 o1 = (sg1 / (1.0f + exp(-sg1))) * su1;
            #pragma unroll
            for (uint t = 0; t < 4u; ++t) {
                ulong o = ulong(t) * ulong(out_dim) + ulong(row_base);
                out[o] = o0[t];
                if (row_base + 1u < out_dim) out[o + 1u] = o1[t];
            }
            ulong o4 = 4ul * ulong(out_dim) + ulong(row_base);
            out[o4] = (eg0 / (1.0f + exp(-eg0))) * eu0;
            if (row_base + 1u < out_dim) out[o4 + 1u] = (eg1 / (1.0f + exp(-eg1))) * eu1;
        }
    } else if (VERIFY_B == 3u) {
        float3 sg0 = float3(0.0f), sg1 = float3(0.0f), su0 = float3(0.0f), su1 = float3(0.0f);
        for (uint blk = ix; blk < n_blocks; blk += 4u) {
            device const Ptq1LaneAct* ab = act + ulong(blk * 8u + it);
            Ptq1LaneAct a0 = ab[0];
            Ptq1LaneAct a1 = ab[act_stride];
            Ptq1LaneAct a2 = ab[2u * act_stride];
            ulong bo = ulong(blk) * BLOCK_PTQ1_0_BYTES;
            sg0 += ptq1_dot_b3(pg0 + bo,             a0, a1, a2, it, qh_comp, lut_lo, lut_hi);
            sg1 += ptq1_dot_b3(pg0 + row_bytes + bo, a0, a1, a2, it, qh_comp, lut_lo, lut_hi);
            su0 += ptq1_dot_b3(pu0 + bo,             a0, a1, a2, it, qh_comp, lut_lo, lut_hi);
            su1 += ptq1_dot_b3(pu0 + row_bytes + bo, a0, a1, a2, it, qh_comp, lut_lo, lut_hi);
        }
        sg0 = simd_sum(sg0); sg1 = simd_sum(sg1); su0 = simd_sum(su0); su1 = simd_sum(su1);
        if (lane_id == 0) {
            float3 o0 = (sg0 / (1.0f + exp(-sg0))) * su0;
            float3 o1 = (sg1 / (1.0f + exp(-sg1))) * su1;
            #pragma unroll
            for (uint t = 0; t < 3u; ++t) {
                ulong o = ulong(t) * ulong(out_dim) + ulong(row_base);
                out[o] = o0[t];
                if (row_base + 1u < out_dim) out[o + 1u] = o1[t];
            }
        }
    } else if (VERIFY_B == 2u) {
        float2 sg0 = float2(0.0f), sg1 = float2(0.0f), su0 = float2(0.0f), su1 = float2(0.0f);
        for (uint blk = ix; blk < n_blocks; blk += 4u) {
            device const Ptq1LaneAct* ab = act + ulong(blk * 8u + it);
            Ptq1LaneAct a0 = ab[0];
            Ptq1LaneAct a1 = ab[act_stride];
            ulong bo = ulong(blk) * BLOCK_PTQ1_0_BYTES;
            sg0 += ptq1_dot_b2(pg0 + bo,             a0, a1, it, qh_comp, lut_lo, lut_hi);
            sg1 += ptq1_dot_b2(pg0 + row_bytes + bo, a0, a1, it, qh_comp, lut_lo, lut_hi);
            su0 += ptq1_dot_b2(pu0 + bo,             a0, a1, it, qh_comp, lut_lo, lut_hi);
            su1 += ptq1_dot_b2(pu0 + row_bytes + bo, a0, a1, it, qh_comp, lut_lo, lut_hi);
        }
        sg0 = simd_sum(sg0); sg1 = simd_sum(sg1); su0 = simd_sum(su0); su1 = simd_sum(su1);
        if (lane_id == 0) {
            float2 o0 = (sg0 / (1.0f + exp(-sg0))) * su0;
            float2 o1 = (sg1 / (1.0f + exp(-sg1))) * su1;
            #pragma unroll
            for (uint t = 0; t < 2u; ++t) {
                ulong o = ulong(t) * ulong(out_dim) + ulong(row_base);
                out[o] = o0[t];
                if (row_base + 1u < out_dim) out[o + 1u] = o1[t];
            }
        }
    }
}

// M1c) FUSED GDN QKV (10240) + Z Gate (6144) + Alpha/Beta F32 (48) Verify in ONE dispatch!
kernel void gemv_ptq1_0_gdn_qkvz_ab_verify(
    device const uchar*       w_qkv     [[buffer(0)]],
    device const uchar*       w_gate    [[buffer(1)]],
    device const Ptq1LaneAct* act       [[buffer(2)]],
    device float*             qkv_out   [[buffer(3)]],
    device float*             z_out     [[buffer(4)]],
    device const float4*      x_norm4   [[buffer(5)]],
    device const float4*      w_alpha4  [[buffer(6)]],
    device const float4*      w_beta4   [[buffer(7)]],
    device const float*       dt_bias   [[buffer(8)]],
    device const float*       ssm_a     [[buffer(9)]],
    device float*             out_decay [[buffer(10)]],
    device float*             out_beta  [[buffer(11)]],
    constant uint&            in_dim    [[buffer(12)]],
    constant uint&            qkv_dim   [[buffer(13)]],
    constant uint&            z_dim     [[buffer(14)]],
    constant uint&            n_v       [[buffer(15)]],
    constant uint&            qkvz_tgs  [[buffer(16)]],
    constant uint&            batch     [[buffer(17)]],
    uint                      tgp_id    [[threadgroup_position_in_grid]],
    uint                      tid       [[thread_position_in_threadgroup]],
    uint                      sg_id     [[simdgroup_index_in_threadgroup]],
    uint                      lane_id   [[thread_index_in_simdgroup]]
) {
    if (tgp_id >= qkvz_tgs) {
        threadgroup float sg_a[4][8];
        threadgroup float sg_b[4][8];
        uint h = tgp_id - qkvz_tgs;
        uint hidden4 = in_dim >> 2;
        device const float4* wa = w_alpha4 + ulong(h) * ulong(hidden4);
        device const float4* wb = w_beta4  + ulong(h) * ulong(hidden4);

        float sa[8], sb[8];
        #pragma unroll
        for (uint t = 0; t < 8u; ++t) { sa[t] = 0.0f; sb[t] = 0.0f; }

        for (uint i = tid; i < hidden4; i += 128u) {
            float4 wav = wa[i];
            float4 wbv = wb[i];
            for (uint t = 0u; t < batch; ++t) {
                float4 xv = x_norm4[ulong(t) * ulong(hidden4) + ulong(i)];
                sa[t] += dot(wav, xv);
                sb[t] += dot(wbv, xv);
            }
        }
        for (uint t = 0u; t < batch; ++t) {
            float ra = simd_sum(sa[t]);
            float rb = simd_sum(sb[t]);
            if (lane_id == 0) {
                sg_a[sg_id][t] = ra;
                sg_b[sg_id][t] = rb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < batch) {
            uint t = tid;
            float av = (sg_a[0][t] + sg_a[1][t]) + (sg_a[2][t] + sg_a[3][t]);
            float bv = (sg_b[0][t] + sg_b[1][t]) + (sg_b[2][t] + sg_b[3][t]);
            float ab = av + dt_bias[h];
            float sp = (ab > 20.0f) ? ab : log(1.0f + exp(ab));
            ulong out_idx = ulong(t) * ulong(n_v) + ulong(h);
            out_decay[out_idx] = exp(sp * ssm_a[h]);
            out_beta[out_idx]  = 1.0f / (1.0f + exp(-bv));
        }
        return;
    }

    threadgroup half4 lut_lo[256];
    threadgroup half  lut_hi[256];
    init_ptq1_lut(lut_lo, lut_hi, tid);

    uint row_base = (tgp_id * 4u + sg_id) * 4u;
    if (row_base >= qkv_dim + z_dim) return;

    device const uchar* weights;
    device float* out;
    uint out_dim;
    uint local_row;
    if (row_base < qkv_dim) {
        weights   = w_qkv;
        out       = qkv_out;
        out_dim   = qkv_dim;
        local_row = row_base;
    } else {
        weights   = w_gate;
        out       = z_out;
        out_dim   = z_dim;
        local_row = row_base - qkv_dim;
    }

    uint  n_blocks  = in_dim >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_PTQ1_0_BYTES;
    device const uchar* p0 = weights + ulong(local_row) * row_bytes;

    ptq1_verify_4rows(p0, row_bytes, act, out, n_blocks, out_dim, local_row, batch, 0u, lane_id, lut_lo, lut_hi);
}

// M1d) FUSED Full-Attention Q (12288) + K (1024) + V (1024) Verify in ONE dispatch!
kernel void gemv_ptq1_0_full_qkv_verify(
    device const uchar*       w_q     [[buffer(0)]],
    device const uchar*       w_k     [[buffer(1)]],
    device const uchar*       w_v     [[buffer(2)]],
    device const Ptq1LaneAct* act     [[buffer(3)]],
    device float*             q_out   [[buffer(4)]],
    device float*             k_out   [[buffer(5)]],
    device float*             v_out   [[buffer(6)]],
    constant uint&            in_dim  [[buffer(7)]],
    constant uint&            q_full  [[buffer(8)]],
    constant uint&            kv_dim  [[buffer(9)]],
    constant uint&            batch   [[buffer(10)]],
    uint                      tgp_id  [[threadgroup_position_in_grid]],
    uint                      tid     [[thread_position_in_threadgroup]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup half4 lut_lo[256];
    threadgroup half  lut_hi[256];
    init_ptq1_lut(lut_lo, lut_hi, tid);

    uint row_base = (tgp_id * 4u + sg_id) * 4u;
    if (row_base >= q_full + 2u * kv_dim) return;

    device const uchar* weights;
    device float* out;
    uint out_dim;
    uint local_row;
    if (row_base < q_full) {
        weights   = w_q;
        out       = q_out;
        out_dim   = q_full;
        local_row = row_base;
    } else if (row_base < q_full + kv_dim) {
        weights   = w_k;
        out       = k_out;
        out_dim   = kv_dim;
        local_row = row_base - q_full;
    } else {
        weights   = w_v;
        out       = v_out;
        out_dim   = kv_dim;
        local_row = row_base - (q_full + kv_dim);
    }

    uint  n_blocks  = in_dim >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_PTQ1_0_BYTES;
    device const uchar* p0 = weights + ulong(local_row) * row_bytes;

    ptq1_verify_4rows(p0, row_bytes, act, out, n_blocks, out_dim, local_row, batch, 0u, lane_id, lut_lo, lut_hi);
}

// ---------------------------------------------------------------------------
// M2a) Ring-Slot Snapshot GDN Causal Conv1D (k=4) + SiLU + Q/K L2-Norm
//      Reads initial state from `active_slot`, saves post-step state for each
//      t in 0..batch-1 into slot `(active_slot + 1 + t) % num_slots` (0 ms rollback!).
//      Grid: 80 TGs x 32 threads
// ---------------------------------------------------------------------------
kernel void gdn_conv1d_silu_l2_verify(
    device const float4* qkv_mixed4       [[buffer(0)]], // [B * conv_ch/4]
    device const float*  conv_w           [[buffer(1)]], // [conv_ch * 4]
    device float4*       conv_snaps4      [[buffer(2)]], // base at layer offset of slot 0
    device float4*       out_silu4        [[buffer(3)]], // [B * conv_ch/4]
    constant uint&       conv_ch4         [[buffer(4)]], // 2560
    constant uint&       qk_heads         [[buffer(5)]], // 32
    constant uint&       batch            [[buffer(6)]],
    constant float&      eps              [[buffer(7)]],
    constant uint&       conv_snap_stride4 [[buffer(8)]], // n_recr * conv_state_stride_bytes / 16
    constant uint&       active_slot      [[buffer(9)]],
    constant uint&       num_slots        [[buffer(10)]],
    uint                 head_id          [[threadgroup_position_in_grid]],
    uint                 lane_id          [[thread_index_in_simdgroup]]
) {
    uint idx4 = head_id * 32u + lane_id;
    device float4* cs_in = conv_snaps4 + ulong(active_slot) * ulong(conv_snap_stride4);
    float4 c0 = cs_in[idx4];
    float4 c1 = cs_in[conv_ch4 + idx4];
    float4 c2 = cs_in[2u * conv_ch4 + idx4];

    uint ch0 = idx4 * 4u;
    device const float* w0 = conv_w + ch0 * 4u;
    float4 wc0 = float4(w0[0], w0[4], w0[8],  w0[12]);
    float4 wc1 = float4(w0[1], w0[5], w0[9],  w0[13]);
    float4 wc2 = float4(w0[2], w0[6], w0[10], w0[14]);
    float4 wc3 = float4(w0[3], w0[7], w0[11], w0[15]);

    for (uint t = 0; t < batch; ++t) {
        ulong off4 = ulong(t) * ulong(conv_ch4) + ulong(idx4);
        float4 cur = qkv_mixed4[off4];

        float4 y = fma(c0, wc0, fma(c1, wc1, fma(c2, wc2, cur * wc3)));
        c0 = c1;
        c1 = c2;
        c2 = cur;

        uint dst_slot = (active_slot + 1u + t) % num_slots;
        device float4* cs_out = conv_snaps4 + ulong(dst_slot) * ulong(conv_snap_stride4);
        cs_out[idx4]                 = c0;
        cs_out[conv_ch4 + idx4]      = c1;
        cs_out[2u * conv_ch4 + idx4] = c2;

        float4 v = y / (1.0f + exp(-y));
        if (head_id < qk_heads) {
            float ss = simd_sum(dot(v, v));
            float inv = 1.0f / max(sqrt(ss), eps);
            v *= inv;
        }
        out_silu4[off4] = v;
    }
}

// ---------------------------------------------------------------------------
// M2b) Ring-Slot Snapshot GDN Recurrent State Update
//      Reads initial S[h] from `active_slot`, saves post-step half4(S[h]) for each
//      t in 0..batch-1 into slot `(active_slot + 1 + t) % num_slots`.
//      Note: rounds through half4 after each step for bit-exact parity with decode!
//      Grid: (48 v_heads, 4 row-tiles) = 192 TGs x 128 threads
// ---------------------------------------------------------------------------
kernel void gdn_step_verify(
    device const float4* conv_silu4      [[buffer(0)]],
    device const float*  decay_buf       [[buffer(1)]],
    device const float*  beta_buf        [[buffer(2)]],
    device half4*        ssm_snaps4      [[buffer(3)]], // base at layer offset of slot 0
    device float*        gdn_out         [[buffer(4)]],
    constant uint&       n_k             [[buffer(5)]],
    constant uint&       n_v             [[buffer(6)]],
    constant uint&       conv_ch4        [[buffer(7)]],
    constant uint&       batch           [[buffer(8)]],
    constant uint&       ssm_snap_stride4 [[buffer(9)]], // n_recr * ssm_state_stride_bytes / 8
    constant uint&       active_slot     [[buffer(10)]],
    constant uint&       num_slots       [[buffer(11)]],
    uint2                tgp_id          [[threadgroup_position_in_grid]],
    uint                 tid             [[thread_index_in_threadgroup]],
    uint                 sg_id           [[simdgroup_index_in_threadgroup]],
    uint                 lane_id         [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_decay[16];
    threadgroup float tg_beta[16];

    uint h        = tgp_id.x;
    uint row_tile = tgp_id.y;

    if (tid < batch) {
        ulong db_idx = ulong(tid) * ulong(n_v) + ulong(h);
        tg_decay[tid] = decay_buf[db_idx];
        tg_beta[tid]  = beta_buf[db_idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kh      = h % n_k;
    uint conv_ch = conv_ch4 * 4u;
    uint d_inner = n_v * 128u;
    float q_scale = 0.088388347648f;

    ulong head_s_base = ulong(h) * 128ul * 32ul + ulong(lane_id);
    uint  q_off4      = kh * 32u + lane_id;
    uint  k_off4      = (n_k + kh) * 32u + lane_id;
    uint  v_head_off  = 2u * n_k * 128u + h * 128u;
    device const float* conv_silu_f = (device const float*)conv_silu4;
    device const half4* ssm_in = ssm_snaps4 + ulong(active_slot) * ulong(ssm_snap_stride4);

    uint sg_row_base = row_tile * 32u + sg_id * 8u;
    for (uint k = 0; k < 8u; k += 4u) {
        uint  r0     = sg_row_base + k;
        ulong s_off0 = head_s_base + ulong(r0) * 32ul;
        float4 sv0 = float4(ssm_in[s_off0]);
        float4 sv1 = float4(ssm_in[s_off0 + 32ul]);
        float4 sv2 = float4(ssm_in[s_off0 + 64ul]);
        float4 sv3 = float4(ssm_in[s_off0 + 96ul]);

        for (uint t = 0; t < batch; ++t) {
            float decay = tg_decay[t];
            float bh    = tg_beta[t];

            ulong t_conv4 = ulong(t) * ulong(conv_ch4);
            float4 qv = conv_silu4[t_conv4 + ulong(q_off4)] * q_scale;
            float4 kv = conv_silu4[t_conv4 + ulong(k_off4)];
            device const float* vh = conv_silu_f + ulong(t) * ulong(conv_ch) + ulong(v_head_off);

            sv0 *= decay;
            float sk0 = simd_sum(dot(sv0, kv));
            sv0 = fma(kv, (vh[r0] - sk0) * bh, sv0);
            float oq0 = simd_sum(dot(sv0, qv));

            sv1 *= decay;
            float sk1 = simd_sum(dot(sv1, kv));
            sv1 = fma(kv, (vh[r0 + 1u] - sk1) * bh, sv1);
            float oq1 = simd_sum(dot(sv1, qv));

            sv2 *= decay;
            float sk2 = simd_sum(dot(sv2, kv));
            sv2 = fma(kv, (vh[r0 + 2u] - sk2) * bh, sv2);
            float oq2 = simd_sum(dot(sv2, qv));

            sv3 *= decay;
            float sk3 = simd_sum(dot(sv3, kv));
            sv3 = fma(kv, (vh[r0 + 3u] - sk3) * bh, sv3);
            float oq3 = simd_sum(dot(sv3, qv));

            half4 h0 = half4(sv0);
            half4 h1 = half4(sv1);
            half4 h2 = half4(sv2);
            half4 h3 = half4(sv3);

            uint dst_slot = (active_slot + 1u + t) % num_slots;
            device half4* ssm_out = ssm_snaps4 + ulong(dst_slot) * ulong(ssm_snap_stride4);
            ssm_out[s_off0]        = h0;
            ssm_out[s_off0 + 32ul] = h1;
            ssm_out[s_off0 + 64ul] = h2;
            ssm_out[s_off0 + 96ul] = h3;

            // Round through FP16 for exact parity with single-token decode
            sv0 = float4(h0);
            sv1 = float4(h1);
            sv2 = float4(h2);
            sv3 = float4(h3);

            if (lane_id == 0) {
                ulong o_base = ulong(t) * ulong(d_inner) + ulong(h * 128u + r0);
                gdn_out[o_base]      = oq0;
                gdn_out[o_base + 1u] = oq1;
                gdn_out[o_base + 2u] = oq2;
                gdn_out[o_base + 3u] = oq3;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// M3) Indirect Embedding Lookup (PTQ1_0 + Inverse Hadamard) reading token_ids[tok_idx]
//     Enables zero-sync GPU-chained MTP draft steps in a single command buffer!
//     Grid: (hidden / 1024 = 5) x 256 threads
// ---------------------------------------------------------------------------
kernel void embed_ptq1_0_inv_hadamard_indirect(
    device const uchar* embd_base [[buffer(0)]],
    device const float* signs     [[buffer(1)]],
    device const uint*  token_ids [[buffer(2)]],
    device float*       out_x     [[buffer(3)]],
    constant uint&      tok_idx   [[buffer(4)]],
    constant uint&      hidden    [[buffer(5)]],
    uint                blk1k     [[threadgroup_position_in_grid]],
    uint                tid       [[thread_position_in_threadgroup]]
) {
    threadgroup float tg[1024];

    uint token_id = token_ids[tok_idx];
    uint n_blocks = hidden >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_PTQ1_0_BYTES;
    device const uchar* row_ptr = embd_base + ulong(token_id) * row_bytes;

    uint b_loc  = tid >> 5u;
    uint e_base = (tid & 31u) * 4u;
    uint g_blk  = blk1k * 8u + b_loc;
    device const uchar* bp = row_ptr + ulong(g_blk) * BLOCK_PTQ1_0_BYTES;
    float d = float(*(device const half*)(bp + 26));

    for (uint k = 0; k < 4; ++k) {
        uint e = e_base + k;
        uchar byte_v;
        uint n;
        if (e < 80u) {
            byte_v = bp[e & 15u];
            n = e >> 4u;
        } else if (e < 120u) {
            uint u = e - 80u;
            byte_v = bp[16u + (u & 7u)];
            n = u >> 3u;
        } else {
            uint u = e - 120u;
            byte_v = bp[24u + (u & 1u)];
            n = u >> 1u;
        }
        uchar q = uchar(byte_v * PTQ1_POW3[n]);
        int xi = int((uint(q) * 3u) >> 8u) - 1;
        tg[b_loc * 128u + e] = float(xi) * d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    fwht_1024_tg(tg, tid);

    float inv32 = 0.03125f;
    uint base = blk1k * 1024u;
    for (uint k = 0; k < 4; ++k) {
        uint idx = tid + k * 256u;
        out_x[base + idx] = tg[idx] * inv32 * signs[base + idx];
    }
}

// ---------------------------------------------------------------------------
// M4) MTP Fusion Input Prep: concat[t] = [RMSNorm(e[t], enorm), RMSNorm(h_src[t], hnorm)]
//     When shift_h != 0: h_src[0] = pending_h, h_src[t] = h_batch[t - 1] (prefill pairing!)
//     Grid: (2, B) x 256 threads
// ---------------------------------------------------------------------------
kernel void mtp_enorm_hnorm_concat(
    device const float4* e_in4      [[buffer(0)]], // [B * hidden/4]
    device const float4* h_in4      [[buffer(1)]], // [B * hidden/4]
    device const float4* pending_h4 [[buffer(2)]], // [hidden/4]
    device const float4* enorm_w4   [[buffer(3)]], // [hidden/4]
    device const float4* hnorm_w4   [[buffer(4)]], // [hidden/4]
    device float4*       concat4    [[buffer(5)]], // [B * 2*hidden/4]
    constant uint&       hidden     [[buffer(6)]],
    constant float&      eps        [[buffer(7)]],
    constant uint&       shift_h    [[buffer(8)]],
    uint2                tgp_id     [[threadgroup_position_in_grid]],
    uint                 tid        [[thread_index_in_threadgroup]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[8];
    uint part = tgp_id.x; // 0 = e_norm -> first half, 1 = h_norm -> second half
    uint t    = tgp_id.y;
    uint dim4 = hidden >> 2;

    device const float4* src4;
    device const float4* w4;
    if (part == 0u) {
        src4 = e_in4 + ulong(t) * ulong(dim4);
        w4   = enorm_w4;
    } else {
        if (shift_h != 0u) {
            src4 = (t == 0u) ? pending_h4 : (h_in4 + ulong(t - 1u) * ulong(dim4));
        } else {
            src4 = h_in4 + ulong(t) * ulong(dim4);
        }
        w4 = hnorm_w4;
    }

    float ss = 0.0f;
    for (uint i = tid; i < dim4; i += 256u) {
        float4 v = src4[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane_id == 0) sg_sums[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float total = (lane_id < 8u) ? sg_sums[lane_id] : 0.0f;
        total = simd_sum(total);
        if (lane_id == 0) sg_sums[0] = rsqrt(total / float(hidden) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sg_sums[0];
    device float4* dst4 = concat4 + ulong(t) * ulong(dim4 * 2u) + ulong(part * dim4);
    for (uint i = tid; i < dim4; i += 256u) {
        dst4[i] = src4[i] * inv_rms * w4[i];
    }
}

// ---------------------------------------------------------------------------
// M5) Batched RMSNorm (f32 -> f32) for non-Hadamard Q4_0 MTP layer (blk.64)
//     Grid: B TGs x 256 threads
// ---------------------------------------------------------------------------
kernel void rmsnorm_f32_batch_mtp(
    device const float4* x4      [[buffer(0)]],
    device const float4* w4      [[buffer(1)]],
    device float4*       out4    [[buffer(2)]],
    constant uint&       dim     [[buffer(3)]],
    constant float&      eps     [[buffer(4)]],
    uint                 t       [[threadgroup_position_in_grid]],
    uint                 tid     [[thread_position_in_threadgroup]],
    uint                 sg_id   [[simdgroup_index_in_threadgroup]],
    uint                 lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[8];
    uint dim4 = dim >> 2;
    device const float4* xt = x4   + ulong(t) * ulong(dim4);
    device float4*       ot = out4 + ulong(t) * ulong(dim4);

    float ss = 0.0f;
    for (uint i = tid; i < dim4; i += 256u) {
        float4 v = xt[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane_id == 0) sg_sums[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float total = (lane_id < 8u) ? sg_sums[lane_id] : 0.0f;
        total = simd_sum(total);
        if (lane_id == 0) sg_sums[0] = rsqrt(total / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sg_sums[0];
    for (uint i = tid; i < dim4; i += 256u) {
        ot[i] = xt[i] * inv_rms * w4[i];
    }
}

// ---------------------------------------------------------------------------
// M6) Ultra-Fast Coalesced Q4_0 GEMV + Fused SwiGLU + Fused Full-QKV (MTP blk.64)
//     4 lanes/block (8 blocks/iter/SG), coalesced 128-bit float4 loads of x_lo/x_hi,
//     preloaded once per block across 4 weight rows, using -8*x_sum algebraic trick!
//     - gemv_q4_0_batch:
//         batch == 1: NR=4 rows/SG = 16 rows/TG, Grid: (ceil(out_dim / 16), 1)
//         batch >  1: NR=2 rows/SG x BT=4 (register-only float4),
//                     Grid: (ceil(out_dim / 8), ceil(batch / 4))
// ---------------------------------------------------------------------------
inline float q4_0_dot_lane(
    device const uchar* bp,
    float4              x_lo,
    float4              x_hi,
    float               x_sum8,
    uint                it
) {
    float  d   = float(*(device const half*)bp);
    ushort q01 = *(device const ushort*)(bp + 2u + 4u * it);
    ushort q23 = *(device const ushort*)(bp + 4u + 4u * it);

    float4 w_lo = float4(float(q01 & 0xFu),
                         float((q01 >> 8u) & 0xFu),
                         float(q23 & 0xFu),
                         float((q23 >> 8u) & 0xFu));
    float4 w_hi = float4(float((q01 >> 4u) & 0xFu),
                         float(q01 >> 12u),
                         float((q23 >> 4u) & 0xFu),
                         float(q23 >> 12u));
    return d * (dot(w_lo, x_lo) + dot(w_hi, x_hi) - x_sum8);
}

kernel void gemv_q4_0_batch(
    device const uchar* weights [[buffer(0)]],
    device const float* x       [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    constant uint&      in_dim  [[buffer(3)]],
    constant uint&      out_dim [[buffer(4)]],
    constant uint&      batch   [[buffer(5)]],
    constant uint&      add_res [[buffer(6)]],
    uint2               tgp_id  [[threadgroup_position_in_grid]],
    uint                sg_id   [[simdgroup_index_in_threadgroup]],
    uint                lane_id [[thread_index_in_simdgroup]]
) {
    uint  n_blocks  = in_dim >> 5; // in_dim / 32
    ulong row_bytes = ulong(n_blocks) * BLOCK_Q4_0_BYTES;
    uint  it        = lane_id & 3u;
    uint  ix        = lane_id >> 2u;

    if (batch == 1u) {
        uint row_base = (tgp_id.x * 4u + sg_id) * 4u;
        if (row_base >= out_dim) return;

        uint r0 = row_base;
        uint r1 = min(row_base + 1u, out_dim - 1u);
        uint r2 = min(row_base + 2u, out_dim - 1u);
        uint r3 = min(row_base + 3u, out_dim - 1u);

        device const uchar* p0 = weights + ulong(r0) * row_bytes;
        device const uchar* p1 = weights + ulong(r1) * row_bytes;
        device const uchar* p2 = weights + ulong(r2) * row_bytes;
        device const uchar* p3 = weights + ulong(r3) * row_bytes;

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint blk = ix; blk < n_blocks; blk += 8u) {
            device const float* xb = x + blk * 32u + 4u * it;
            float4 x_lo = *(device const float4*)(xb);
            float4 x_hi = *(device const float4*)(xb + 16u);
            float  xs8  = 8.0f * ((x_lo.x + x_lo.y + x_lo.z + x_lo.w) + (x_hi.x + x_hi.y + x_hi.z + x_hi.w));
            ulong  bo   = ulong(blk) * BLOCK_Q4_0_BYTES;
            s0 += q4_0_dot_lane(p0 + bo, x_lo, x_hi, xs8, it);
            s1 += q4_0_dot_lane(p1 + bo, x_lo, x_hi, xs8, it);
            s2 += q4_0_dot_lane(p2 + bo, x_lo, x_hi, xs8, it);
            s3 += q4_0_dot_lane(p3 + bo, x_lo, x_hi, xs8, it);
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
        if (lane_id == 0) {
            if (add_res != 0u) {
                out[row_base] += s0;
                if (row_base + 1u < out_dim) out[row_base + 1u] += s1;
                if (row_base + 2u < out_dim) out[row_base + 2u] += s2;
                if (row_base + 3u < out_dim) out[row_base + 3u] += s3;
            } else {
                out[row_base] = s0;
                if (row_base + 1u < out_dim) out[row_base + 1u] = s1;
                if (row_base + 2u < out_dim) out[row_base + 2u] = s2;
                if (row_base + 3u < out_dim) out[row_base + 3u] = s3;
            }
        }
        return;
    }

    // Batched Q4_0 path: NR=2 rows/SG x BT=4 tokens (register-only float4, zero stack spill!)
    uint r0     = (tgp_id.x * 4u + sg_id) * 2u;
    uint t_base = tgp_id.y * 4u;
    if (r0 >= out_dim || t_base >= batch) return;
    uint r1 = min(r0 + 1u, out_dim - 1u);
    uint bt = min(4u, batch - t_base);

    device const uchar* p0 = weights + ulong(r0) * row_bytes;
    device const uchar* p1 = weights + ulong(r1) * row_bytes;

    float4 s0 = float4(0.0f), s1 = float4(0.0f);
    for (uint blk = ix; blk < n_blocks; blk += 8u) {
        ulong x_off = ulong(blk * 32u + 4u * it);
        device const float* x0p = x + ulong(t_base) * ulong(in_dim) + x_off;
        device const float* x1p = (bt > 1u) ? (x0p + in_dim)      : x0p;
        device const float* x2p = (bt > 2u) ? (x0p + 2u * in_dim) : x0p;
        device const float* x3p = (bt > 3u) ? (x0p + 3u * in_dim) : x0p;

        float4 x0_lo = *(device const float4*)(x0p), x0_hi = *(device const float4*)(x0p + 16u);
        float4 x1_lo = *(device const float4*)(x1p), x1_hi = *(device const float4*)(x1p + 16u);
        float4 x2_lo = *(device const float4*)(x2p), x2_hi = *(device const float4*)(x2p + 16u);
        float4 x3_lo = *(device const float4*)(x3p), x3_hi = *(device const float4*)(x3p + 16u);

        float xs0 = 8.0f * ((x0_lo.x + x0_lo.y + x0_lo.z + x0_lo.w) + (x0_hi.x + x0_hi.y + x0_hi.z + x0_hi.w));
        float xs1 = 8.0f * ((x1_lo.x + x1_lo.y + x1_lo.z + x1_lo.w) + (x1_hi.x + x1_hi.y + x1_hi.z + x1_hi.w));
        float xs2 = 8.0f * ((x2_lo.x + x2_lo.y + x2_lo.z + x2_lo.w) + (x2_hi.x + x2_hi.y + x2_hi.z + x2_hi.w));
        float xs3 = 8.0f * ((x3_lo.x + x3_lo.y + x3_lo.z + x3_lo.w) + (x3_hi.x + x3_hi.y + x3_hi.z + x3_hi.w));

        ulong bo = ulong(blk) * BLOCK_Q4_0_BYTES;
        {
            device const uchar* bp = p0 + bo;
            float  d   = float(*(device const half*)bp);
            ushort q01 = *(device const ushort*)(bp + 2u + 4u * it);
            ushort q23 = *(device const ushort*)(bp + 4u + 4u * it);
            float4 w_lo = float4(float(q01 & 0xFu), float((q01 >> 8u) & 0xFu), float(q23 & 0xFu), float((q23 >> 8u) & 0xFu));
            float4 w_hi = float4(float((q01 >> 4u) & 0xFu), float(q01 >> 12u), float((q23 >> 4u) & 0xFu), float(q23 >> 12u));
            s0 += d * float4(
                dot(w_lo, x0_lo) + dot(w_hi, x0_hi) - xs0,
                dot(w_lo, x1_lo) + dot(w_hi, x1_hi) - xs1,
                dot(w_lo, x2_lo) + dot(w_hi, x2_hi) - xs2,
                dot(w_lo, x3_lo) + dot(w_hi, x3_hi) - xs3
            );
        }
        {
            device const uchar* bp = p1 + bo;
            float  d   = float(*(device const half*)bp);
            ushort q01 = *(device const ushort*)(bp + 2u + 4u * it);
            ushort q23 = *(device const ushort*)(bp + 4u + 4u * it);
            float4 w_lo = float4(float(q01 & 0xFu), float((q01 >> 8u) & 0xFu), float(q23 & 0xFu), float((q23 >> 8u) & 0xFu));
            float4 w_hi = float4(float((q01 >> 4u) & 0xFu), float(q01 >> 12u), float((q23 >> 4u) & 0xFu), float(q23 >> 12u));
            s1 += d * float4(
                dot(w_lo, x0_lo) + dot(w_hi, x0_hi) - xs0,
                dot(w_lo, x1_lo) + dot(w_hi, x1_hi) - xs1,
                dot(w_lo, x2_lo) + dot(w_hi, x2_hi) - xs2,
                dot(w_lo, x3_lo) + dot(w_hi, x3_hi) - xs3
            );
        }
    }
    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    if (lane_id == 0) {
        for (uint t = 0u; t < bt; ++t) {
            ulong out_idx = ulong(t_base + t) * ulong(out_dim) + ulong(r0);
            if (add_res != 0u) {
                out[out_idx] += s0[t];
                if (r0 + 1u < out_dim) out[out_idx + 1u] += s1[t];
            } else {
                out[out_idx] = s0[t];
                if (r0 + 1u < out_dim) out[out_idx + 1u] = s1[t];
            }
        }
    }
}

// M6b) Fused Q4_0 Gate + Up + SwiGLU for MTP blk.64 (batch == 1, 8 rows/TG)
kernel void gemv_q4_0_swiglu(
    device const uchar* w_gate  [[buffer(0)]],
    device const uchar* w_up    [[buffer(1)]],
    device const float* x       [[buffer(2)]],
    device float*       out     [[buffer(3)]],
    constant uint&      in_dim  [[buffer(4)]],
    constant uint&      out_dim [[buffer(5)]],
    uint                tgp_id  [[threadgroup_position_in_grid]],
    uint                sg_id   [[simdgroup_index_in_threadgroup]],
    uint                lane_id [[thread_index_in_simdgroup]]
) {
    uint row_base = (tgp_id * 4u + sg_id) * 2u;
    if (row_base >= out_dim) return;

    uint  n_blocks  = in_dim >> 5;
    ulong row_bytes = ulong(n_blocks) * BLOCK_Q4_0_BYTES;
    uint  it        = lane_id & 3u;
    uint  ix        = lane_id >> 2u;

    device const uchar* pg0 = w_gate + ulong(row_base) * row_bytes;
    device const uchar* pg1 = pg0 + row_bytes;
    device const uchar* pu0 = w_up   + ulong(row_base) * row_bytes;
    device const uchar* pu1 = pu0 + row_bytes;

    float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
    for (uint blk = ix; blk < n_blocks; blk += 8u) {
        device const float* xb = x + blk * 32u + 4u * it;
        float4 x_lo = *(device const float4*)(xb);
        float4 x_hi = *(device const float4*)(xb + 16u);
        float  xs8  = 8.0f * ((x_lo.x + x_lo.y + x_lo.z + x_lo.w) + (x_hi.x + x_hi.y + x_hi.z + x_hi.w));
        ulong  bo   = ulong(blk) * BLOCK_Q4_0_BYTES;
        sg0 += q4_0_dot_lane(pg0 + bo, x_lo, x_hi, xs8, it);
        sg1 += q4_0_dot_lane(pg1 + bo, x_lo, x_hi, xs8, it);
        su0 += q4_0_dot_lane(pu0 + bo, x_lo, x_hi, xs8, it);
        su1 += q4_0_dot_lane(pu1 + bo, x_lo, x_hi, xs8, it);
    }
    sg0 = simd_sum(sg0); sg1 = simd_sum(sg1); su0 = simd_sum(su0); su1 = simd_sum(su1);
    if (lane_id == 0) {
        out[row_base] = (sg0 / (1.0f + exp(-sg0))) * su0;
        if (row_base + 1u < out_dim) {
            out[row_base + 1u] = (sg1 / (1.0f + exp(-sg1))) * su1;
        }
    }
}

// M6c) Fused Q4_0 Full-Attention Q + K + V for MTP blk.64 (batch == 1, 16 rows/TG)
kernel void gemv_q4_0_full_qkv(
    device const uchar* w_q     [[buffer(0)]],
    device const uchar* w_k     [[buffer(1)]],
    device const uchar* w_v     [[buffer(2)]],
    device const float* x       [[buffer(3)]],
    device float*       q_out   [[buffer(4)]],
    device float*       k_out   [[buffer(5)]],
    device float*       v_out   [[buffer(6)]],
    constant uint&      in_dim  [[buffer(7)]],
    constant uint&      q_full  [[buffer(8)]],
    constant uint&      kv_dim  [[buffer(9)]],
    uint                tgp_id  [[threadgroup_position_in_grid]],
    uint                sg_id   [[simdgroup_index_in_threadgroup]],
    uint                lane_id [[thread_index_in_simdgroup]]
) {
    uint row_base = (tgp_id * 4u + sg_id) * 4u;
    if (row_base >= q_full + 2u * kv_dim) return;

    device const uchar* weights;
    device float* out;
    uint local_row;
    if (row_base < q_full) {
        weights = w_q; out = q_out; local_row = row_base;
    } else if (row_base < q_full + kv_dim) {
        weights = w_k; out = k_out; local_row = row_base - q_full;
    } else {
        weights = w_v; out = v_out; local_row = row_base - (q_full + kv_dim);
    }

    uint  n_blocks  = in_dim >> 5;
    ulong row_bytes = ulong(n_blocks) * BLOCK_Q4_0_BYTES;
    uint  it        = lane_id & 3u;
    uint  ix        = lane_id >> 2u;

    device const uchar* p0 = weights + ulong(local_row) * row_bytes;
    device const uchar* p1 = p0 + row_bytes;
    device const uchar* p2 = p1 + row_bytes;
    device const uchar* p3 = p2 + row_bytes;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint blk = ix; blk < n_blocks; blk += 8u) {
        device const float* xb = x + blk * 32u + 4u * it;
        float4 x_lo = *(device const float4*)(xb);
        float4 x_hi = *(device const float4*)(xb + 16u);
        float  xs8  = 8.0f * ((x_lo.x + x_lo.y + x_lo.z + x_lo.w) + (x_hi.x + x_hi.y + x_hi.z + x_hi.w));
        ulong  bo   = ulong(blk) * BLOCK_Q4_0_BYTES;
        s0 += q4_0_dot_lane(p0 + bo, x_lo, x_hi, xs8, it);
        s1 += q4_0_dot_lane(p1 + bo, x_lo, x_hi, xs8, it);
        s2 += q4_0_dot_lane(p2 + bo, x_lo, x_hi, xs8, it);
        s3 += q4_0_dot_lane(p3 + bo, x_lo, x_hi, xs8, it);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane_id == 0) {
        out[local_row + 0u] = s0;
        out[local_row + 1u] = s1;
        out[local_row + 2u] = s2;
        out[local_row + 3u] = s3;
    }
}

// ---------------------------------------------------------------------------
// M7) KV-Only K-Norm + Partial NeoX RoPE (0..64) + Q8_0 KV Cache Append (MTP catch-up)
//     Grid: (n_kv_heads = 4, B) x 64 threads
// ---------------------------------------------------------------------------
kernel void full_kv_norm_rope_q8_batch(
    device const float* k_in       [[buffer(0)]], // [B * kv_dim]
    device const float* v_in       [[buffer(1)]], // [B * kv_dim]
    device const float* k_norm_w   [[buffer(2)]],
    device const float* rope_freqs [[buffer(3)]],
    device char*        k_cache    [[buffer(4)]],
    device char*        v_cache    [[buffer(5)]],
    device half*        k_scales   [[buffer(6)]],
    device half*        v_scales   [[buffer(7)]],
    constant uint&      start_pos  [[buffer(8)]],
    constant uint&      n_kv_heads [[buffer(9)]],
    constant uint&      kv_dim     [[buffer(10)]],
    constant float&     eps        [[buffer(11)]],
    uint2               tgp_id     [[threadgroup_position_in_grid]],
    uint                tid        [[thread_index_in_threadgroup]],
    uint                sg_id      [[simdgroup_index_in_threadgroup]],
    uint                lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_tmp[2];
    threadgroup float sg_tmp2[2];

    uint kv_h  = tgp_id.x;
    uint t     = tgp_id.y;
    uint pos   = start_pos + t;
    uint h_off = kv_h * 256u;

    uint d0 = (tid < 32u) ? tid : (64u + (tid - 32u) * 2u);
    uint d1 = (tid < 32u) ? (tid + 32u) : (65u + (tid - 32u) * 2u);
    uint d2 = 128u + tid;
    uint d3 = 192u + tid;

    ulong tok_kv_off = ulong(t) * ulong(kv_dim) + ulong(h_off);
    float k0 = k_in[tok_kv_off + d0], k1 = k_in[tok_kv_off + d1],
          k2 = k_in[tok_kv_off + d2], k3 = k_in[tok_kv_off + d3];
    float ss = simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
    if (lane_id == 0) sg_tmp[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = rsqrt((sg_tmp[0] + sg_tmp[1]) / 256.0f + eps);
    float n0 = k0 * inv_rms * k_norm_w[d0];
    float n1 = k1 * inv_rms * k_norm_w[d1];
    float n2 = k2 * inv_rms * k_norm_w[d2];
    float n3 = k3 * inv_rms * k_norm_w[d3];

    if (tid < 32u) {
        float angle = float(pos) * rope_freqs[tid];
        float c = cos(angle);
        float s = sin(angle);
        float r0 = n0 * c - n1 * s;
        float r1 = n0 * s + n1 * c;
        n0 = r0;
        n1 = r1;
    }

    float vv0 = v_in[tok_kv_off + d0], vv1 = v_in[tok_kv_off + d1],
          vv2 = v_in[tok_kv_off + d2], vv3 = v_in[tok_kv_off + d3];

    float amax_k = simd_max(max(max(fabs(n0), fabs(n1)), max(fabs(n2), fabs(n3))));
    float amax_v = simd_max(max(max(fabs(vv0), fabs(vv1)), max(fabs(vv2), fabs(vv3))));
    if (lane_id == 0) {
        sg_tmp[sg_id]  = amax_k;
        sg_tmp2[sg_id] = amax_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mk = max(sg_tmp[0], sg_tmp[1]);
    float mv = max(sg_tmp2[0], sg_tmp2[1]);
    float sk = mk / 127.0f;
    float sv = mv / 127.0f;
    float isk = (mk > 0.0f) ? (127.0f / mk) : 0.0f;
    float isv = (mv > 0.0f) ? (127.0f / mv) : 0.0f;

    ulong cache_off = ulong(pos) * ulong(kv_dim) + ulong(h_off);
    k_cache[cache_off + d0] = char(clamp(int(rint(n0 * isk)), -127, 127));
    k_cache[cache_off + d1] = char(clamp(int(rint(n1 * isk)), -127, 127));
    k_cache[cache_off + d2] = char(clamp(int(rint(n2 * isk)), -127, 127));
    k_cache[cache_off + d3] = char(clamp(int(rint(n3 * isk)), -127, 127));

    v_cache[cache_off + d0] = char(clamp(int(rint(vv0 * isv)), -127, 127));
    v_cache[cache_off + d1] = char(clamp(int(rint(vv1 * isv)), -127, 127));
    v_cache[cache_off + d2] = char(clamp(int(rint(vv2 * isv)), -127, 127));
    v_cache[cache_off + d3] = char(clamp(int(rint(vv3 * isv)), -127, 127));

    if (tid == 0) {
        ulong s_off = ulong(pos) * ulong(n_kv_heads) + ulong(kv_h);
        k_scales[s_off] = half(sk);
        v_scales[s_off] = half(sv);
    }
}

// ---------------------------------------------------------------------------
// M8) Two-Stage Deterministic GPU Argmax (for zero-sync chained MTP drafting!)
//     Stage 1: 256 TGs x 256 threads -> tmp_vals[256], tmp_ids[256]
//     Stage 2:   1 TG  x 256 threads -> out_tokens[out_idx]
// ---------------------------------------------------------------------------
kernel void argmax_f32_stage1(
    device const float* logits   [[buffer(0)]],
    device float*       tmp_vals [[buffer(1)]],
    device uint*        tmp_ids  [[buffer(2)]],
    constant uint&      n        [[buffer(3)]],
    uint                tgp_id   [[threadgroup_position_in_grid]],
    uint                tid      [[thread_position_in_threadgroup]],
    uint                sg_id    [[simdgroup_index_in_threadgroup]],
    uint                lane_id  [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    float best_v = -INFINITY;
    uint  best_i = 0u;
    for (uint i = tgp_id * 256u + tid; i < n; i += 65536u) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane_id == 0) {
        sg_v[sg_id] = best_v;
        sg_i[sg_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float bv = (lane_id < 8u) ? sg_v[lane_id] : -INFINITY;
        uint  bi = (lane_id < 8u) ? sg_i[lane_id] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(bv, off);
            uint  oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane_id == 0) {
            tmp_vals[tgp_id] = bv;
            tmp_ids[tgp_id]  = bi;
        }
    }
}

kernel void argmax_f32_stage2(
    device const float* tmp_vals   [[buffer(0)]],
    device const uint*  tmp_ids    [[buffer(1)]],
    device uint*        out_tokens [[buffer(2)]],
    constant uint&      out_idx    [[buffer(3)]],
    uint                tid        [[thread_position_in_threadgroup]],
    uint                sg_id      [[simdgroup_index_in_threadgroup]],
    uint                lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    float best_v = tmp_vals[tid];
    uint  best_i = tmp_ids[tid];

    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(best_v, off);
        uint  oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane_id == 0) {
        sg_v[sg_id] = best_v;
        sg_i[sg_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float bv = (lane_id < 8u) ? sg_v[lane_id] : -INFINITY;
        uint  bi = (lane_id < 8u) ? sg_i[lane_id] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(bv, off);
            uint  oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane_id == 0) {
            out_tokens[out_idx] = bi;
        }
    }
}
