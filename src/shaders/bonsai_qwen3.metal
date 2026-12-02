#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---------------------------------------------------------------------------
// Q2_0 (g128) block layout: 34 bytes per 128 weights
//   bytes [0..2]:  half d (scale)
//   bytes [2..34]: uchar qs[32] == ushort qs16[16], 4 weights per byte, LSB-first:
//                  q = (qs[j] >> (2*k)) & 3, weight = (q - 1) * d
// ---------------------------------------------------------------------------

constant uint BLOCK_Q2_0_BYTES = 34;

inline half dot_q2_8_fast(ushort w16, half4 ha, half4 hb, half h_sum) {
    ushort lo = w16 & 0xFFu;
    ushort hi = w16 >> 8u;
    half4 q0 = half4(
        half(lo & 0x03u),
        half(lo & 0x0Cu),
        half(lo & 0x30u),
        half(lo & 0xC0u)
    );
    half4 q1 = half4(
        half(hi & 0x03u),
        half(hi & 0x0Cu),
        half(hi & 0x30u),
        half(hi & 0xC0u)
    );
    return (dot(q0, ha) + dot(q1, hb)) - h_sum;
}

inline half dot_q2_16_fast(
    ushort2 w32,
    half4 h0, half4 h1, half4 h2, half4 h3,
    half2 hs
) {
    return dot_q2_8_fast(w32.x, h0, h1, hs.x)
         + dot_q2_8_fast(w32.y, h2, h3, hs.y);
}

inline half4 prescale_q2(half4 h) {
    return h * half4(1.0h, 0.25h, 0.0625h, 0.015625h);
}

// 1) Embedding lookup: dequantize a single Q2_0 row into f32 x[hidden_size]
kernel void embed_q2_0(
    device const uchar* embd_base   [[buffer(0)]],
    device float*       out_x       [[buffer(1)]],
    constant uint&      token_id    [[buffer(2)]],
    constant uint&      n_blocks    [[buffer(3)]],
    uint                tgp_id      [[threadgroup_position_in_grid]],
    uint                tid         [[thread_position_in_threadgroup]]
) {
    if (tgp_id >= n_blocks || tid >= 32) return;
    ulong row_bytes = ulong(n_blocks) * BLOCK_Q2_0_BYTES;
    device const uchar* blk = embd_base + ulong(token_id) * row_bytes + ulong(tgp_id) * BLOCK_Q2_0_BYTES;

    float d = float(*(device const half*)blk);
    uchar b = blk[2 + tid];

    uint out_idx = tgp_id * 128 + tid * 4;
    out_x[out_idx + 0] = float(int( b       & 3u) - 1) * d;
    out_x[out_idx + 1] = float(int((b >> 2) & 3u) - 1) * d;
    out_x[out_idx + 2] = float(int((b >> 4) & 3u) - 1) * d;
    out_x[out_idx + 3] = float(int((b >> 6) & 3u) - 1) * d;
}

// 2) Vectorized RMSNorm: f32 x -> prescaled half4 out_h4 + per-8-element half sum out_sum
kernel void rmsnorm_f32_to_f16(
    device const float4* x4       [[buffer(0)]],
    device const float4* w4       [[buffer(1)]],
    device half4*        out4     [[buffer(2)]],
    device half*         out_sum  [[buffer(3)]],
    constant uint&       dim      [[buffer(4)]],
    constant float&      eps      [[buffer(5)]],
    uint                 tid      [[thread_position_in_threadgroup]],
    uint                 sg_id    [[simdgroup_index_in_threadgroup]],
    uint                 lane_id  [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[8];
    uint dim8 = dim >> 3;

    float ss = 0.0f;
    for (uint i = tid; i < dim8; i += 256) {
        float4 v0 = x4[i * 2];
        float4 v1 = x4[i * 2 + 1];
        ss += dot(v0, v0) + dot(v1, v1);
    }
    ss = simd_sum(ss);
    if (lane_id == 0) sg_sums[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float total = (lane_id < 8) ? sg_sums[lane_id] : 0.0f;
        total = simd_sum(total);
        if (lane_id == 0) {
            sg_sums[0] = rsqrt(total / float(dim) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sg_sums[0];
    for (uint i = tid; i < dim8; i += 256) {
        half4 h0 = half4(x4[i * 2]     * inv_rms * w4[i * 2]);
        half4 h1 = half4(x4[i * 2 + 1] * inv_rms * w4[i * 2 + 1]);
        out_sum[i] = ((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w));
        out4[i * 2]     = prescale_q2(h0);
        out4[i * 2 + 1] = prescale_q2(h1);
    }
}

// 3) High-throughput Q2_0_g128 GEMV (pre-prescaled half4 xh4 + half2 x_sum2, NR=4, 128 threads/TG)
kernel void gemv_q2_0_g128_h(
    device const uchar*  weights  [[buffer(0)]],
    device const half4*  xh4      [[buffer(1)]],
    device const half2*  x_sum2   [[buffer(2)]],
    device float*        out      [[buffer(3)]],
    constant uint&       in_dim   [[buffer(4)]],
    constant uint&       out_dim  [[buffer(5)]],
    constant uint&       add_res  [[buffer(6)]],
    uint                 tgp_id   [[threadgroup_position_in_grid]],
    uint                 sg_id    [[simdgroup_index_in_threadgroup]],
    uint                 lane_id  [[thread_index_in_simdgroup]]
) {
    uint row_base = (tgp_id * 4 + sg_id) * 4;
    if (row_base >= out_dim) return;

    uint n_blocks = in_dim >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_Q2_0_BYTES;

    uint r0 = row_base;
    uint r1 = min(row_base + 1, out_dim - 1);
    uint r2 = min(row_base + 2, out_dim - 1);
    uint r3 = min(row_base + 3, out_dim - 1);

    device const uchar* p0 = weights + ulong(r0) * row_bytes;
    device const uchar* p1 = weights + ulong(r1) * row_bytes;
    device const uchar* p2 = weights + ulong(r2) * row_bytes;
    device const uchar* p3 = weights + ulong(r3) * row_bytes;

    uint sub_lane = lane_id & 7u;
    uint blk_start = lane_id >> 3u;
    uint qs_byte_off = 2 + sub_lane * 4;

    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;

    for (uint blk = blk_start; blk < n_blocks; blk += 4) {
        uint x_idx = blk * 32 + sub_lane * 4;
        half4 h0 = xh4[x_idx];
        half4 h1 = xh4[x_idx + 1];
        half4 h2 = xh4[x_idx + 2];
        half4 h3 = xh4[x_idx + 3];
        half2 hs = x_sum2[blk * 8 + sub_lane];

        ulong bo = ulong(blk) * BLOCK_Q2_0_BYTES;

        {
            half d = *(device const half*)(p0 + bo);
            ushort2 w = *(device const ushort2*)(p0 + bo + qs_byte_off);
            s0 += float(d * dot_q2_16_fast(w, h0, h1, h2, h3, hs));
        }
        {
            half d = *(device const half*)(p1 + bo);
            ushort2 w = *(device const ushort2*)(p1 + bo + qs_byte_off);
            s1 += float(d * dot_q2_16_fast(w, h0, h1, h2, h3, hs));
        }
        {
            half d = *(device const half*)(p2 + bo);
            ushort2 w = *(device const ushort2*)(p2 + bo + qs_byte_off);
            s2 += float(d * dot_q2_16_fast(w, h0, h1, h2, h3, hs));
        }
        {
            half d = *(device const half*)(p3 + bo);
            ushort2 w = *(device const ushort2*)(p3 + bo + qs_byte_off);
            s3 += float(d * dot_q2_16_fast(w, h0, h1, h2, h3, hs));
        }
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

// 3b) Fused Q + K + V GEMV (4 simdgroups x 4 rows = 16 rows/TG)
kernel void gemv_q2_0_qkv_h(
    device const uchar* w_q      [[buffer(0)]],
    device const uchar* w_k      [[buffer(1)]],
    device const uchar* w_v      [[buffer(2)]],
    device const half4* xh4      [[buffer(3)]],
    device const half2* x_sum2   [[buffer(4)]],
    device float*       q_out    [[buffer(5)]],
    device float*       k_out    [[buffer(6)]],
    device float*       v_out    [[buffer(7)]],
    constant uint&      in_dim   [[buffer(8)]],
    constant uint&      q_dim    [[buffer(9)]],
    constant uint&      kv_dim   [[buffer(10)]],
    uint                tgp_id   [[threadgroup_position_in_grid]],
    uint                sg_id    [[simdgroup_index_in_threadgroup]],
    uint                lane_id  [[thread_index_in_simdgroup]]
) {
    uint total_dim = q_dim + 2 * kv_dim;
    uint row_base = (tgp_id * 4 + sg_id) * 4;
    if (row_base >= total_dim) return;

    device const uchar* weights;
    device float* out;
    uint local_row;
    if (row_base < q_dim) {
        weights = w_q;
        out = q_out;
        local_row = row_base;
    } else if (row_base < q_dim + kv_dim) {
        weights = w_k;
        out = k_out;
        local_row = row_base - q_dim;
    } else {
        weights = w_v;
        out = v_out;
        local_row = row_base - (q_dim + kv_dim);
    }

    uint n_blocks = in_dim >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_Q2_0_BYTES;

    device const uchar* p0 = weights + ulong(local_row) * row_bytes;
    device const uchar* p1 = p0 + row_bytes;
    device const uchar* p2 = p1 + row_bytes;
    device const uchar* p3 = p2 + row_bytes;

    uint sub_lane = lane_id & 7u;
    uint blk_start = lane_id >> 3u;
    uint qs_byte_off = 2 + sub_lane * 4;

    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;

    for (uint blk = blk_start; blk < n_blocks; blk += 4) {
        uint x_idx = blk * 32 + sub_lane * 4;
        half4 h0 = xh4[x_idx];
        half4 h1 = xh4[x_idx + 1];
        half4 h2 = xh4[x_idx + 2];
        half4 h3 = xh4[x_idx + 3];
        half2 hs = x_sum2[blk * 8 + sub_lane];

        ulong bo = ulong(blk) * BLOCK_Q2_0_BYTES;

        {
            half d = *(device const half*)(p0 + bo);
            ushort2 w = *(device const ushort2*)(p0 + bo + qs_byte_off);
            s0 += float(d * dot_q2_16_fast(w, h0, h1, h2, h3, hs));
        }
        {
            half d = *(device const half*)(p1 + bo);
            ushort2 w = *(device const ushort2*)(p1 + bo + qs_byte_off);
            s1 += float(d * dot_q2_16_fast(w, h0, h1, h2, h3, hs));
        }
        {
            half d = *(device const half*)(p2 + bo);
            ushort2 w = *(device const ushort2*)(p2 + bo + qs_byte_off);
            s2 += float(d * dot_q2_16_fast(w, h0, h1, h2, h3, hs));
        }
        {
            half d = *(device const half*)(p3 + bo);
            ushort2 w = *(device const ushort2*)(p3 + bo + qs_byte_off);
            s3 += float(d * dot_q2_16_fast(w, h0, h1, h2, h3, hs));
        }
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

// 3c) Fused Gate + Up + SwiGLU GEMV -> pre-prescaled half4 + per-8-element half sum
kernel void gemv_q2_0_swiglu_h(
    device const uchar* w_gate    [[buffer(0)]],
    device const uchar* w_up      [[buffer(1)]],
    device const half4* xh4       [[buffer(2)]],
    device const half2* x_sum2    [[buffer(3)]],
    device half*        out_h     [[buffer(4)]],
    device half*        out_sum   [[buffer(5)]],
    constant uint&      in_dim    [[buffer(6)]],
    constant uint&      out_dim   [[buffer(7)]],
    uint                tgp_id    [[threadgroup_position_in_grid]],
    uint                sg_id     [[simdgroup_index_in_threadgroup]],
    uint                lane_id   [[thread_index_in_simdgroup]]
) {
    uint row_base = tgp_id * 8 + sg_id * 2;
    if (row_base >= out_dim) return;

    uint n_blocks = in_dim >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_Q2_0_BYTES;

    device const uchar* pg0 = w_gate + ulong(row_base) * row_bytes;
    device const uchar* pg1 = pg0 + row_bytes;
    device const uchar* pu0 = w_up   + ulong(row_base) * row_bytes;
    device const uchar* pu1 = pu0 + row_bytes;

    uint sub_lane = lane_id & 7u;
    uint blk_start = lane_id >> 3u;
    uint qs_byte_off = 2 + sub_lane * 4;

    float sg0 = 0.0f, sg1 = 0.0f;
    float su0 = 0.0f, su1 = 0.0f;

    for (uint blk = blk_start; blk < n_blocks; blk += 4) {
        uint x_idx = blk * 32 + sub_lane * 4;
        half4 h0 = xh4[x_idx];
        half4 h1 = xh4[x_idx + 1];
        half4 h2 = xh4[x_idx + 2];
        half4 h3 = xh4[x_idx + 3];
        half2 hs = x_sum2[blk * 8 + sub_lane];

        ulong bo = ulong(blk) * BLOCK_Q2_0_BYTES;

        {
            half d = *(device const half*)(pg0 + bo);
            ushort2 w = *(device const ushort2*)(pg0 + bo + qs_byte_off);
            sg0 += float(d * dot_q2_16_fast(w, h0, h1, h2, h3, hs));
        }
        {
            half d = *(device const half*)(pg1 + bo);
            ushort2 w = *(device const ushort2*)(pg1 + bo + qs_byte_off);
            sg1 += float(d * dot_q2_16_fast(w, h0, h1, h2, h3, hs));
        }
        {
            half d = *(device const half*)(pu0 + bo);
            ushort2 w = *(device const ushort2*)(pu0 + bo + qs_byte_off);
            su0 += float(d * dot_q2_16_fast(w, h0, h1, h2, h3, hs));
        }
        {
            half d = *(device const half*)(pu1 + bo);
            ushort2 w = *(device const ushort2*)(pu1 + bo + qs_byte_off);
            su1 += float(d * dot_q2_16_fast(w, h0, h1, h2, h3, hs));
        }
    }

    sg0 = simd_sum(sg0);
    sg1 = simd_sum(sg1);
    su0 = simd_sum(su0);
    su1 = simd_sum(su1);

    threadgroup half tg_vals[8];
    if (lane_id == 0) {
        half v0 = half((sg0 / (1.0f + exp(-sg0))) * su0);
        half v1 = half((sg1 / (1.0f + exp(-sg1))) * su1);
        tg_vals[sg_id * 2 + 0] = v0;
        tg_vals[sg_id * 2 + 1] = v1;

        half sc0 = ((sg_id & 1u) == 0u) ? 1.0h    : 0.0625h;
        half sc1 = ((sg_id & 1u) == 0u) ? 0.25h   : 0.015625h;
        out_h[row_base + 0] = v0 * sc0;
        out_h[row_base + 1] = v1 * sc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0 && lane_id == 0) {
        out_sum[tgp_id] = ((tg_vals[0] + tg_vals[1]) + (tg_vals[2] + tg_vals[3]))
                        + ((tg_vals[4] + tg_vals[5]) + (tg_vals[6] + tg_vals[7]));
    }
}

// 4) Fused Q-Norm + K-Norm + NeoX YaRN RoPE + Q8_0 KV Cache Append (int8 + per-head half scale!)
//    Cuts KV-cache RAM and memory bandwidth in HALF vs FP16!
//    Grid: (n_heads + n_kv_heads) = 40 threadgroups of 64 threads (2 simdgroups).
kernel void qk_norm_rope_kv_q8(
    device float*       q          [[buffer(0)]],
    device const float* k          [[buffer(1)]],
    device const float* v          [[buffer(2)]],
    device const float* q_norm_w   [[buffer(3)]],
    device const float* k_norm_w   [[buffer(4)]],
    device const float* rope_freqs [[buffer(5)]],
    device char*        k_cache    [[buffer(6)]],
    device char*        v_cache    [[buffer(7)]],
    device half*        k_scales   [[buffer(8)]],
    device half*        v_scales   [[buffer(9)]],
    constant uint&      pos        [[buffer(10)]],
    constant uint&      n_heads    [[buffer(11)]],
    constant uint&      n_kv_heads [[buffer(12)]],
    constant uint&      kv_dim     [[buffer(13)]],
    constant float&     mscale     [[buffer(14)]],
    constant float&     eps        [[buffer(15)]],
    uint                tgp_id     [[threadgroup_position_in_grid]],
    uint                tid        [[thread_position_in_threadgroup]],
    uint                sg_id      [[simdgroup_index_in_threadgroup]],
    uint                lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_tmp[2];
    threadgroup float sg_tmp2[2];

    float angle = float(pos) * rope_freqs[tid];
    float c = cos(angle) * mscale;
    float s = sin(angle) * mscale;

    if (tgp_id < n_heads) {
        device float* qh = q + tgp_id * 128;
        float v0 = qh[tid];
        float v1 = qh[tid + 64];
        float ss = simd_sum(v0 * v0 + v1 * v1);
        if (lane_id == 0) sg_tmp[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_rms = rsqrt((sg_tmp[0] + sg_tmp[1]) / 128.0f + eps);
        float n0 = v0 * inv_rms * q_norm_w[tid];
        float n1 = v1 * inv_rms * q_norm_w[tid + 64];

        qh[tid]      = n0 * c - n1 * s;
        qh[tid + 64] = n0 * s + n1 * c;
    } else {
        uint kv_h = tgp_id - n_heads;
        uint h_off = kv_h * 128;
        float k0 = k[h_off + tid];
        float k1 = k[h_off + tid + 64];
        float ss = simd_sum(k0 * k0 + k1 * k1);
        if (lane_id == 0) sg_tmp[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_rms = rsqrt((sg_tmp[0] + sg_tmp[1]) / 128.0f + eps);
        float n0 = k0 * inv_rms * k_norm_w[tid];
        float n1 = k1 * inv_rms * k_norm_w[tid + 64];

        float kr0 = n0 * c - n1 * s;
        float kr1 = n0 * s + n1 * c;
        float vv0 = v[h_off + tid];
        float vv1 = v[h_off + tid + 64];

        // Per-head absmax for Q8_0 quantization (128 elements per head)
        float amax_k = simd_max(max(fabs(kr0), fabs(kr1)));
        float amax_v = simd_max(max(fabs(vv0), fabs(vv1)));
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
        k_cache[cache_off + tid]      = char(clamp(int(rint(kr0 * isk)), -127, 127));
        k_cache[cache_off + tid + 64] = char(clamp(int(rint(kr1 * isk)), -127, 127));
        v_cache[cache_off + tid]      = char(clamp(int(rint(vv0 * isv)), -127, 127));
        v_cache[cache_off + tid + 64] = char(clamp(int(rint(vv1 * isv)), -127, 127));

        if (tid == 0) {
            ulong s_off = ulong(pos) * ulong(n_kv_heads) + ulong(kv_h);
            k_scales[s_off] = half(sk);
            v_scales[s_off] = half(sv);
        }
    }
}

// 5) Flash-Decode GQA Attention with Q8_0 KV Cache (2 Q heads/TG, 8 simdgroups -> 16 TGs)
//    Reads char4 (4 bytes vs 8 bytes for half4 -> 2x less KV bandwidth on top of 2x Q-head reuse!)
kernel void attention_gqa_decode_q8(
    device const float4* q4        [[buffer(0)]],
    device const char4*  k_cache4  [[buffer(1)]],
    device const char4*  v_cache4  [[buffer(2)]],
    device const half*   k_scales  [[buffer(3)]],
    device const half*   v_scales  [[buffer(4)]],
    device half4*        out_h4    [[buffer(5)]],
    device half*         out_sum   [[buffer(6)]],
    constant uint&       seq_len   [[buffer(7)]],
    constant uint&       n_kv_heads [[buffer(8)]],
    constant uint&       kv_dim4   [[buffer(9)]],
    constant uint&       gqa_ratio [[buffer(10)]],
    uint                 tg_idx    [[threadgroup_position_in_grid]],
    uint                 sg_id     [[simdgroup_index_in_threadgroup]],
    uint                 lane_id   [[thread_index_in_simdgroup]]
) {
    uint q_head0 = tg_idx * 2;
    uint q_head1 = q_head0 + 1;
    uint kv_h = q_head0 / gqa_ratio;

    float4 qv0 = q4[q_head0 * 32 + lane_id];
    float4 qv1 = q4[q_head1 * 32 + lane_id];
    float inv_sqrt_d = 0.088388347648f;

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    ulong kv_head_off4 = ulong(kv_h) * 32 + ulong(lane_id);
    for (uint t = sg_id; t < seq_len; t += 8) {
        ulong off = ulong(t) * ulong(kv_dim4) + kv_head_off4;
        ulong s_off = ulong(t) * ulong(n_kv_heads) + ulong(kv_h);
        float ks = float(k_scales[s_off]) * inv_sqrt_d;
        float vs = float(v_scales[s_off]);

        float4 kv = float4(k_cache4[off]);
        float4 vv = float4(v_cache4[off]);

        float sc0 = simd_sum(dot(qv0, kv)) * ks;
        float sc1 = simd_sum(dot(qv1, kv)) * ks;

        float nm0 = max(m0, sc0);
        float a0 = (m0 == -INFINITY) ? 0.0f : exp(m0 - nm0);
        float p0 = exp(sc0 - nm0);
        l0 = l0 * a0 + p0;
        acc0 = acc0 * a0 + (p0 * vs) * vv;
        m0 = nm0;

        float nm1 = max(m1, sc1);
        float a1 = (m1 == -INFINITY) ? 0.0f : exp(m1 - nm1);
        float p1 = exp(sc1 - nm1);
        l1 = l1 * a1 + p1;
        acc1 = acc1 * a1 + (p1 * vs) * vv;
        m1 = nm1;
    }

    threadgroup float  tg_m0[8], tg_l0[8];
    threadgroup float  tg_m1[8], tg_l1[8];
    threadgroup float4 tg_acc0[8][32];
    threadgroup float4 tg_acc1[8][32];

    if (lane_id == 0) {
        tg_m0[sg_id] = m0; tg_l0[sg_id] = l0;
        tg_m1[sg_id] = m1; tg_l1[sg_id] = l1;
    }
    tg_acc0[sg_id][lane_id] = acc0;
    tg_acc1[sg_id][lane_id] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0 || sg_id == 1) {
        bool is_h1 = (sg_id == 1);
        uint qh = is_h1 ? q_head1 : q_head0;

        float g_m = -INFINITY;
        for (uint s = 0; s < 8; ++s) {
            g_m = max(g_m, is_h1 ? tg_m1[s] : tg_m0[s]);
        }
        float g_l = 0.0f;
        float4 g_acc = float4(0.0f);
        for (uint s = 0; s < 8; ++s) {
            float ls = is_h1 ? tg_l1[s] : tg_l0[s];
            if (ls > 0.0f) {
                float w = exp((is_h1 ? tg_m1[s] : tg_m0[s]) - g_m);
                g_l += ls * w;
                g_acc += (is_h1 ? tg_acc1[s][lane_id] : tg_acc0[s][lane_id]) * w;
            }
        }
        half4 raw = half4(g_acc / g_l);
        out_h4[qh * 32 + lane_id] = prescale_q2(raw);

        half s4 = (raw.x + raw.y) + (raw.z + raw.w);
        half partner = simd_shuffle_xor(s4, 1u);
        if ((lane_id & 1u) == 0u) {
            out_sum[qh * 16 + (lane_id >> 1u)] = s4 + partner;
        }
    }
}

// ===========================================================================
// BATCHED PREFILL KERNELS (BN=64 simdgroup_matrix GEMM + Tiled Q8 FlashAttn)
// ===========================================================================

// B1) Batched embedding lookup
kernel void embed_q2_0_batch(
    device const uchar* embd_base   [[buffer(0)]],
    device const uint*  token_ids   [[buffer(1)]],
    device float*       out_x       [[buffer(2)]],
    constant uint&      n_blocks    [[buffer(3)]],
    uint2               tgp_id      [[threadgroup_position_in_grid]],
    uint                tid         [[thread_index_in_threadgroup]]
) {
    uint blk_id = tgp_id.x;
    uint b = tgp_id.y;
    if (blk_id >= n_blocks || tid >= 32) return;

    uint token_id = token_ids[b];
    ulong row_bytes = ulong(n_blocks) * BLOCK_Q2_0_BYTES;
    device const uchar* blk = embd_base + ulong(token_id) * row_bytes + ulong(blk_id) * BLOCK_Q2_0_BYTES;

    float d = float(*(device const half*)blk);
    uchar byte_val = blk[2 + tid];

    ulong out_idx = ulong(b) * ulong(n_blocks * 128) + ulong(blk_id * 128 + tid * 4);
    out_x[out_idx + 0] = float(int( byte_val       & 3u) - 1) * d;
    out_x[out_idx + 1] = float(int((byte_val >> 2) & 3u) - 1) * d;
    out_x[out_idx + 2] = float(int((byte_val >> 4) & 3u) - 1) * d;
    out_x[out_idx + 3] = float(int((byte_val >> 6) & 3u) - 1) * d;
}

// B2) Batched vectorized RMSNorm (f32 -> f32)
kernel void rmsnorm_f32_batch(
    device const float4* x4      [[buffer(0)]],
    device const float4* w4      [[buffer(1)]],
    device float4*       out4    [[buffer(2)]],
    constant uint&       dim     [[buffer(3)]],
    constant float&      eps     [[buffer(4)]],
    uint                 b       [[threadgroup_position_in_grid]],
    uint                 tid     [[thread_position_in_threadgroup]],
    uint                 sg_id   [[simdgroup_index_in_threadgroup]],
    uint                 lane_id [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[8];
    uint dim4 = dim >> 2;
    device const float4* xb = x4 + ulong(b) * ulong(dim4);
    device float4*       ob = out4 + ulong(b) * ulong(dim4);

    float ss = 0.0f;
    for (uint i = tid; i < dim4; i += 256) {
        float4 v = xb[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane_id == 0) sg_sums[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float total = (lane_id < 8) ? sg_sums[lane_id] : 0.0f;
        total = simd_sum(total);
        if (lane_id == 0) {
            sg_sums[0] = rsqrt(total / float(dim) + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = sg_sums[0];
    for (uint i = tid; i < dim4; i += 256) {
        ob[i] = xb[i] * inv_rms * w4[i];
    }
}

// B3) High-throughput Batched Q2_0_g128 GEMM (`simdgroup_multiply_accumulate`, BM=32, BN=64, BK=32)
//     Reuses each dequantized Q2_0 weight tile across 64 tokens (2x less weight traffic vs BN=32)!
//     256 threads (8 simdgroups = 2 rows x 4 token-blocks, each simdgroup owns 16x16 output tile).
//     Grid: ((out_dim + 31) / 32, (batch + 63) / 64, 1) x (256, 1, 1)
kernel void gemm_q2_0_g128(
    device const uchar*  weights  [[buffer(0)]],
    device const float4* x4       [[buffer(1)]],
    device float*        out      [[buffer(2)]],
    constant uint&       in_dim   [[buffer(3)]],
    constant uint&       out_dim  [[buffer(4)]],
    constant uint&       batch    [[buffer(5)]],
    constant uint&       add_res  [[buffer(6)]],
    uint2                tgp_id   [[threadgroup_position_in_grid]],
    uint                 tid      [[thread_index_in_threadgroup]],
    uint                 sg_id    [[simdgroup_index_in_threadgroup]],
    uint                 lane_id  [[thread_index_in_simdgroup]]
) {
    uint row_base = tgp_id.x * 32;
    uint tok_base = tgp_id.y * 64;
    if (row_base >= out_dim || tok_base >= batch) return;

    threadgroup half  tg_W[32 * 32]; // [32 rows][32 K]   = 2 KB
    threadgroup half  tg_X[64 * 32]; // [64 tokens][32 K] = 4 KB
    threadgroup float tg_C[8 * 256]; // 8 simdgroups * (16 tokens * 16 rows) = 8 KB (total 14 KB)

    // 2x4 simdgroup layout: sg_r in {0, 16}, sg_t in {0, 16, 32, 48}
    uint sg_r = (sg_id & 1u) * 16;
    uint sg_t = (sg_id >> 1u) * 16;

    simdgroup_float8x8 acc00 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc01 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc10 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 acc11 = simdgroup_float8x8(0.0f);

    uint n_blocks = in_dim >> 7;
    ulong row_bytes = ulong(n_blocks) * BLOCK_Q2_0_BYTES;
    uint in_dim4 = in_dim >> 2;

    // For W: 256 threads = 32 rows x 8 groups of 4 weights (1 byte of qs each!) -> 1:1 exact match!
    uint r_loc = tid >> 3u; // 0..31
    uint k_b   = tid & 7u;  // 0..7 (1 byte = 4 weights)
    uint g_row = row_base + r_loc;

    // For X: 256 threads = 32 tokens x 8 float4s -> 2 passes cover all 64 tokens!
    uint t_loc0 = tid >> 3u; // 0..31
    uint k4     = tid & 7u;  // 0..7

    for (uint k_base = 0; k_base < in_dim; k_base += 32) {
        // 1) Dequantize 32x32 tile of W into tg_W (all 256 threads active, 1 byte/thread)
        uint w_dst = r_loc * 32 + k_b * 4;
        if (g_row < out_dim) {
            uint blk = k_base >> 7;
            uint sub = (k_base >> 5) & 3u;
            device const uchar* blk_ptr = weights + ulong(g_row) * row_bytes + ulong(blk) * BLOCK_Q2_0_BYTES;
            half d = *(device const half*)blk_ptr;
            uchar b = blk_ptr[2 + sub * 8 + k_b];

            tg_W[w_dst + 0] = half(int( b       & 3u) - 1) * d;
            tg_W[w_dst + 1] = half(int((b >> 2) & 3u) - 1) * d;
            tg_W[w_dst + 2] = half(int((b >> 4) & 3u) - 1) * d;
            tg_W[w_dst + 3] = half(int((b >> 6) & 3u) - 1) * d;
        } else {
            tg_W[w_dst + 0] = half(0.0h);
            tg_W[w_dst + 1] = half(0.0h);
            tg_W[w_dst + 2] = half(0.0h);
            tg_W[w_dst + 3] = half(0.0h);
        }

        // 2) Load 64x32 tile of X into tg_X (2 passes of 32 tokens x 8 float4)
        for (uint pass = 0; pass < 2; ++pass) {
            uint tl = t_loc0 + pass * 32;
            uint gt = tok_base + tl;
            uint x_dst = tl * 32 + k4 * 4;
            if (gt < batch) {
                half4 hv = half4(x4[ulong(gt) * ulong(in_dim4) + ulong((k_base >> 2) + k4)]);
                tg_X[x_dst + 0] = hv.x;
                tg_X[x_dst + 1] = hv.y;
                tg_X[x_dst + 2] = hv.z;
                tg_X[x_dst + 3] = hv.w;
            } else {
                tg_X[x_dst + 0] = half(0.0h);
                tg_X[x_dst + 1] = half(0.0h);
                tg_X[x_dst + 2] = half(0.0h);
                tg_X[x_dst + 3] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) 4 steps of 16x16x8 simdgroup MMA along BK=32
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 matW0, matW1;
            simdgroup_half8x8 matX0, matX1;

            simdgroup_load(matW0, tg_W + (sg_r + 0) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_load(matW1, tg_W + (sg_r + 8) * 32 + kk, 32, ulong2(0, 0), true);
            simdgroup_load(matX0, tg_X + (sg_t + 0) * 32 + kk, 32, ulong2(0, 0), false);
            simdgroup_load(matX1, tg_X + (sg_t + 8) * 32 + kk, 32, ulong2(0, 0), false);

            simdgroup_multiply_accumulate(acc00, matX0, matW0, acc00);
            simdgroup_multiply_accumulate(acc01, matX0, matW1, acc01);
            simdgroup_multiply_accumulate(acc10, matX1, matW0, acc10);
            simdgroup_multiply_accumulate(acc11, matX1, matW1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4) Store [16 tokens x 16 rows] per simdgroup via tg_C
    threadgroup float* c_sg = tg_C + sg_id * 256;
    simdgroup_store(acc00, c_sg + 0,          16, ulong2(0, 0), false);
    simdgroup_store(acc01, c_sg + 8,          16, ulong2(0, 0), false);
    simdgroup_store(acc10, c_sg + 8 * 16,     16, ulong2(0, 0), false);
    simdgroup_store(acc11, c_sg + 8 * 16 + 8, 16, ulong2(0, 0), false);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane_id; i < 256; i += 32) {
        uint lt = i >> 4u;
        uint lr = i & 15u;
        uint gt = tok_base + sg_t + lt;
        uint gr = row_base + sg_r + lr;
        if (gt < batch && gr < out_dim) {
            ulong idx = ulong(gt) * ulong(out_dim) + ulong(gr);
            if (add_res != 0) {
                out[idx] += c_sg[i];
            } else {
                out[idx] = c_sg[i];
            }
        }
    }
}

// B4) Batched Q-Norm + NeoX YaRN RoPE
kernel void q_norm_rope_batch(
    device float*       q          [[buffer(0)]],
    device const float* q_norm_w   [[buffer(1)]],
    device const float* rope_freqs [[buffer(2)]],
    constant uint&      start_pos  [[buffer(3)]],
    constant uint&      q_dim      [[buffer(4)]],
    constant float&     mscale     [[buffer(5)]],
    constant float&     eps        [[buffer(6)]],
    uint2               tgp_id     [[threadgroup_position_in_grid]],
    uint                tid        [[thread_index_in_threadgroup]],
    uint                sg_id      [[simdgroup_index_in_threadgroup]],
    uint                lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[2];
    uint head_id = tgp_id.x;
    uint b = tgp_id.y;
    device float* qh = q + ulong(b) * ulong(q_dim) + ulong(head_id) * 128;

    float v0 = qh[tid];
    float v1 = qh[tid + 64];
    float ss = simd_sum(v0 * v0 + v1 * v1);
    if (lane_id == 0) sg_sums[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = rsqrt((sg_sums[0] + sg_sums[1]) / 128.0f + eps);
    float n0 = v0 * inv_rms * q_norm_w[tid];
    float n1 = v1 * inv_rms * q_norm_w[tid + 64];

    float angle = float(start_pos + b) * rope_freqs[tid];
    float c = cos(angle) * mscale;
    float s = sin(angle) * mscale;

    qh[tid]      = n0 * c - n1 * s;
    qh[tid + 64] = n0 * s + n1 * c;
}

// B5) Batched K-Norm + NeoX YaRN RoPE + write Q8_0 K,V to KV cache
kernel void k_norm_rope_and_kv_cache_batch_q8(
    device const float* k          [[buffer(0)]],
    device const float* v          [[buffer(1)]],
    device const float* k_norm_w   [[buffer(2)]],
    device const float* rope_freqs [[buffer(3)]],
    device char*        k_cache    [[buffer(4)]],
    device char*        v_cache    [[buffer(5)]],
    device half*        k_scales   [[buffer(6)]],
    device half*        v_scales   [[buffer(7)]],
    constant uint&      start_pos  [[buffer(8)]],
    constant uint&      n_kv_heads [[buffer(9)]],
    constant uint&      kv_dim     [[buffer(10)]],
    constant float&     mscale     [[buffer(11)]],
    constant float&     eps        [[buffer(12)]],
    uint2               tgp_id     [[threadgroup_position_in_grid]],
    uint                tid        [[thread_index_in_threadgroup]],
    uint                sg_id      [[simdgroup_index_in_threadgroup]],
    uint                lane_id    [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_tmp[2];
    threadgroup float sg_tmp2[2];
    uint kv_h = tgp_id.x;
    uint b = tgp_id.y;
    ulong in_off = ulong(b) * ulong(kv_dim) + ulong(kv_h) * 128;

    float k0 = k[in_off + tid];
    float k1 = k[in_off + tid + 64];
    float ss = simd_sum(k0 * k0 + k1 * k1);
    if (lane_id == 0) sg_tmp[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = rsqrt((sg_tmp[0] + sg_tmp[1]) / 128.0f + eps);
    float n0 = k0 * inv_rms * k_norm_w[tid];
    float n1 = k1 * inv_rms * k_norm_w[tid + 64];

    float angle = float(start_pos + b) * rope_freqs[tid];
    float c = cos(angle) * mscale;
    float s = sin(angle) * mscale;

    float kr0 = n0 * c - n1 * s;
    float kr1 = n0 * s + n1 * c;
    float vv0 = v[in_off + tid];
    float vv1 = v[in_off + tid + 64];

    float amax_k = simd_max(max(fabs(kr0), fabs(kr1)));
    float amax_v = simd_max(max(fabs(vv0), fabs(vv1)));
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

    ulong cache_off = ulong(start_pos + b) * ulong(kv_dim) + ulong(kv_h) * 128;
    k_cache[cache_off + tid]      = char(clamp(int(rint(kr0 * isk)), -127, 127));
    k_cache[cache_off + tid + 64] = char(clamp(int(rint(kr1 * isk)), -127, 127));
    v_cache[cache_off + tid]      = char(clamp(int(rint(vv0 * isv)), -127, 127));
    v_cache[cache_off + tid + 64] = char(clamp(int(rint(vv1 * isv)), -127, 127));

    if (tid == 0) {
        ulong s_off = ulong(start_pos + b) * ulong(n_kv_heads) + ulong(kv_h);
        k_scales[s_off] = half(sk);
        v_scales[s_off] = half(sv);
    }
}

// B6) Tiled 16x-Reuse Causal FlashAttention Prefill (Q8_0 KV Cache)
//     Each TG has 8 simdgroups (256 threads) processing 8 consecutive query tokens x 2 Q heads
//     (sharing the SAME KV head = 16 queries per TG!).
//     All 8 simdgroups cooperatively load tiles of BKV=16 Q8_0 K/V vectors into 4 KB threadgroup
//     memory (only 2 KB K + 2 KB V!) -> 16x less KV-cache DRAM traffic during long prefill!
//     Grid: (n_heads / 2 = 16, (batch + 7) / 8, 1) x (256, 1, 1)
kernel void attention_gqa_prefill_q8(
    device const float4* q4         [[buffer(0)]],
    device const char4*  k_cache4   [[buffer(1)]],
    device const char4*  v_cache4   [[buffer(2)]],
    device const half*   k_scales   [[buffer(3)]],
    device const half*   v_scales   [[buffer(4)]],
    device float4*       out4       [[buffer(5)]],
    constant uint&       start_pos  [[buffer(6)]],
    constant uint&       batch      [[buffer(7)]],
    constant uint&       n_kv_heads [[buffer(8)]],
    constant uint&       q_dim4     [[buffer(9)]],
    constant uint&       kv_dim4    [[buffer(10)]],
    constant uint&       gqa_ratio  [[buffer(11)]],
    uint2                tgp_id     [[threadgroup_position_in_grid]],
    uint                 sg_id      [[simdgroup_index_in_threadgroup]],
    uint                 lane_id    [[thread_index_in_simdgroup]]
) {
    uint q_head0 = tgp_id.x * 2;
    uint q_head1 = q_head0 + 1;
    uint kv_h = q_head0 / gqa_ratio;

    uint b_base = tgp_id.y * 8;
    uint b = b_base + sg_id;
    bool valid_q = (b < batch);
    uint q_pos = start_pos + b;

    // Max KV position needed by any of the 8 query tokens in this TG (strictly causal!)
    uint max_b_in_tg = min(b_base + 7, batch - 1);
    uint max_seq_len = start_pos + max_b_in_tg + 1;

    float4 qv0 = float4(0.0f);
    float4 qv1 = float4(0.0f);
    ulong q_off0 = 0;
    ulong q_off1 = 0;
    if (valid_q) {
        q_off0 = ulong(b) * ulong(q_dim4) + ulong(q_head0) * 32 + ulong(lane_id);
        q_off1 = ulong(b) * ulong(q_dim4) + ulong(q_head1) * 32 + ulong(lane_id);
        qv0 = q4[q_off0];
        qv1 = q4[q_off1];
    }

    float inv_sqrt_d = 0.088388347648f;
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    // 16 KV tokens * 32 char4s = 2 KB for K + 2 KB for V = 4 KB total!
    threadgroup char4 tg_K[16][32];
    threadgroup char4 tg_V[16][32];
    threadgroup float tg_ks[16];
    threadgroup float tg_vs[16];

    ulong kv_head_off4 = ulong(kv_h) * 32 + ulong(lane_id);

    for (uint t_base = 0; t_base < max_seq_len; t_base += 16) {
        // Cooperatively load 16 KV tokens (8 simdgroups * 2 passes = 16 tokens, 32 lanes = 128 dims!)
        for (uint pass = 0; pass < 2; ++pass) {
            uint lt = sg_id + pass * 8;
            uint gt = t_base + lt;
            if (gt < max_seq_len) {
                ulong off = ulong(gt) * ulong(kv_dim4) + kv_head_off4;
                tg_K[lt][lane_id] = k_cache4[off];
                tg_V[lt][lane_id] = v_cache4[off];
                if (lane_id == 0) {
                    ulong s_off = ulong(gt) * ulong(n_kv_heads) + ulong(kv_h);
                    tg_ks[lt] = float(k_scales[s_off]) * inv_sqrt_d;
                    tg_vs[lt] = float(v_scales[s_off]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_q) {
            uint t_end = min(16u, (q_pos + 1 > t_base) ? (q_pos + 1 - t_base) : 0u);
            for (uint lt = 0; lt < t_end; ++lt) {
                float4 kv = float4(tg_K[lt][lane_id]);
                float4 vv = float4(tg_V[lt][lane_id]);
                float ks = tg_ks[lt];
                float vs = tg_vs[lt];

                float sc0 = simd_sum(dot(qv0, kv)) * ks;
                float sc1 = simd_sum(dot(qv1, kv)) * ks;

                float nm0 = max(m0, sc0);
                float a0 = (m0 == -INFINITY) ? 0.0f : exp(m0 - nm0);
                float p0 = exp(sc0 - nm0);
                l0 = l0 * a0 + p0;
                acc0 = acc0 * a0 + (p0 * vs) * vv;
                m0 = nm0;

                float nm1 = max(m1, sc1);
                float a1 = (m1 == -INFINITY) ? 0.0f : exp(m1 - nm1);
                float p1 = exp(sc1 - nm1);
                l1 = l1 * a1 + p1;
                acc1 = acc1 * a1 + (p1 * vs) * vv;
                m1 = nm1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_q) {
        out4[q_off0] = acc0 / l0;
        out4[q_off1] = acc1 / l1;
    }
}

// B7) Batched SwiGLU
kernel void swiglu_inplace(
    device float*       gate [[buffer(0)]],
    device const float* up   [[buffer(1)]],
    constant uint&      n    [[buffer(2)]],
    uint                gid  [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = gate[gid];
    gate[gid] = (g / (1.0f + exp(-g))) * up[gid];
}
