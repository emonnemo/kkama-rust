#include <cuda_fp16.h>
#include <stdint.h>

// ============================================================================
// Device Helpers
// ============================================================================

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits) {
    __half h = __ushort_as_half(bits);
    return __half2float(h);
}

__device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    uint16_t bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return f16_bits_to_f32(bits);
}

__device__ __forceinline__ float load_bf16_le(const uint8_t* p) {
    uint32_t bits = ((uint32_t)p[0] | ((uint32_t)p[1] << 8)) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j] >> 6) << 4);
    }
}

__device__ __constant__ int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// ============================================================================
// On-the-fly Q8_1 Activation Quantization (32 elems -> 32x int8 + half2(d, s))
// Grid: (cols / 32, 1, 1), Block: (32, 1, 1)
// ============================================================================

struct __align__(4) BlockQ8_1 {
    __half2 ds;      // x = d (scale), y = s = d * sum(qs)
    int8_t  qs[32];
};

extern "C" __global__ void quantize_f32_to_q8_1(
    const float* __restrict__ x,
    BlockQ8_1* __restrict__ out,
    int cols
) {
    int b    = blockIdx.x;
    int lane = threadIdx.x;
    int idx  = (b << 5) + lane;
    float v  = (idx < cols) ? x[idx] : 0.0f;

    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xffffffffu, amax, 0);

    float d     = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q       = __float2int_rn(v * inv_d);
    q           = max(-127, min(127, q));

    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_down_sync(0xffffffffu, sum_q, off);
    }

    out[b].qs[lane] = (int8_t)q;
    if (lane == 0) {
        out[b].ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// ============================================================================
// Quantized GEMV Kernels: 4 warps (128 threads) per block, 1 warp per row
// Grid: ((rows + 3) / 4, 1, 1), Block: (128, 1, 1)
// ============================================================================

extern "C" __global__ void gemv_f32(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols,
    int rows,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    const float4* wrow4 = (const float4*)(W + (size_t)row * cols);
    const float4* x4    = (const float4*)x;
    int cols4           = cols >> 2;

    float sum = 0.0f;
    for (int c = lane; c < cols4; c += 32) {
        float4 wv = wrow4[c];
        float4 xv = x4[c];
        sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (add_res) y[row] += sum; else y[row] = sum;
    }
}

extern "C" __global__ void gemv_f16(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols,
    int rows,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    const uint16_t* wrow = W + (size_t)row * cols;
    float sum = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        sum += f16_bits_to_f32(wrow[c]) * x[c];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (add_res) y[row] += sum; else y[row] = sum;
    }
}

extern "C" __global__ void gemv_bf16(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols,
    int rows,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    const uint16_t* wrow = W + (size_t)row * cols;
    float sum = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        float wv = __uint_as_float(((uint32_t)wrow[c]) << 16);
        sum += wv * x[c];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (add_res) y[row] += sum; else y[row] = sum;
    }
}

// Fast dp4a Q8_0 x Q8_1 GEMV: 8 lanes per 32-elem block (4x int8 per lane via __dp4a),
// 4 blocks processed per warp iteration!
extern "C" __global__ void gemv_q8_0_q8_1(
    const uint8_t* __restrict__ W,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ y,
    int cols,
    int rows,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks     = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 34;
    const uint8_t* wrow = W + (size_t)row * row_bytes;

    int blk_lane = lane >> 3;      // 0..3 (4 blocks concurrently per warp)
    int sub      = (lane & 7) * 4; // 0, 4, 8, ..., 28

    float sum = 0.0f;
    for (int b = blk_lane; b < n_blocks; b += 4) {
        const uint8_t* blk = wrow + (size_t)b * 34;
        float dw = load_f16_le(blk);
        float dx = __half2float(x_q8[b].ds.x);

        // Load 4 int8 weights (handles 2-byte aligned offset blk + 2 + sub cleanly)
        const uint16_t* w16 = (const uint16_t*)(blk + 2 + sub);
        int w4 = (int)((uint32_t)w16[0] | ((uint32_t)w16[1] << 16));
        int x4 = *(const int*)(x_q8[b].qs + sub);
        int dot = __dp4a(w4, x4, 0);
        sum += (dw * dx) * (float)dot;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (add_res) y[row] += sum; else y[row] = sum;
    }
}

extern "C" __global__ void gemv_q8_0(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols,
    int rows,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 34;
    const uint8_t* wrow = W + (size_t)row * row_bytes;

    float sum = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 34;
        float d = load_f16_le(blk);
        int8_t q = (int8_t)blk[2 + lane];
        sum += d * (float)q * x[(b << 5) + lane];
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (add_res) y[row] += sum; else y[row] = sum;
    }
}

extern "C" __global__ void gemv_q4_0(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols,
    int rows,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 18;
    const uint8_t* wrow = W + (size_t)row * row_bytes;

    float sum = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const uint8_t* blk = wrow + (size_t)b * 18;
        float d = load_f16_le(blk);
        const uint8_t* qs = blk + 2;
        const float* xb = x + (b << 5);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = qs[j];
            int q0 = (int)(byte & 0x0F) - 8;
            int q1 = (int)(byte >> 4) - 8;
            acc += (float)q0 * xb[j] + (float)q1 * xb[j + 16];
        }
        sum += d * acc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (add_res) y[row] += sum; else y[row] = sum;
    }
}

extern "C" __global__ void gemv_q4_k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols,
    int rows,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 8; // / 256
    size_t row_bytes = (size_t)n_blocks * 144;
    const uint8_t* wrow = W + (size_t)row * row_bytes;

    // Every lane processes its position `lane` across all 4 chunks of each 256-elem block
    float sum = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk    = wrow + (size_t)b * 144;
        float d               = load_f16_le(blk);
        float dmin            = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs     = blk + 16;
        const float* xb       = x + (b << 8);

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(chunk * 2, scales, sc1, m1);
            get_scale_min_k4(chunk * 2 + 1, scales, sc2, m2);
            uint8_t qbyte = qs[chunk * 32 + lane];
            float x0 = xb[chunk * 64 + lane];
            float x1 = xb[chunk * 64 + 32 + lane];
            float w0 = d * (float)sc1 * (float)(qbyte & 0x0F) - dmin * (float)m1;
            float w1 = d * (float)sc2 * (float)(qbyte >> 4)   - dmin * (float)m2;
            sum += w0 * x0 + w1 * x1;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (add_res) y[row] += sum; else y[row] = sum;
    }
}

extern "C" __global__ void gemv_q5_k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols,
    int rows,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 176;
    const uint8_t* wrow = W + (size_t)row * row_bytes;

    float sum = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk    = wrow + (size_t)b * 176;
        float d               = load_f16_le(blk);
        float dmin            = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        uint8_t qh_byte       = blk[16 + lane];
        const uint8_t* qs     = blk + 48;
        const float* xb       = x + (b << 8);

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(chunk * 2, scales, sc1, m1);
            get_scale_min_k4(chunk * 2 + 1, scales, sc2, m2);
            uint8_t qbyte = qs[chunk * 32 + lane];
            uint8_t u1 = (uint8_t)(1u << (2 * chunk));
            uint8_t u2 = (uint8_t)(1u << (2 * chunk + 1));
            int q0 = (qbyte & 0x0F) + ((qh_byte & u1) ? 16 : 0);
            int q1 = (qbyte >> 4)   + ((qh_byte & u2) ? 16 : 0);
            float w0 = d * (float)sc1 * (float)q0 - dmin * (float)m1;
            float w1 = d * (float)sc2 * (float)q1 - dmin * (float)m2;
            sum += w0 * xb[chunk * 64 + lane] + w1 * xb[chunk * 64 + 32 + lane];
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (add_res) y[row] += sum; else y[row] = sum;
    }
}

extern "C" __global__ void gemv_q6_k(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols,
    int rows,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 210;
    const uint8_t* wrow = W + (size_t)row * row_bytes;

    float sum = 0.0f;
    int is = lane >> 4; // 0 or 1
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk    = wrow + (size_t)b * 210;
        const uint8_t* ql     = blk;
        const uint8_t* qh     = blk + 128;
        const int8_t* scales  = (const int8_t*)(blk + 192);
        float d               = load_f16_le(blk + 208);
        const float* xb       = x + (b << 8);

        float blk_acc = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql_h = ql + half * 64;
            const uint8_t* qh_h = qh + half * 32;
            const int8_t* sc_h  = scales + half * 8;
            const float* xh     = xb + half * 128;
            uint8_t ql0 = ql_h[lane];
            uint8_t ql1 = ql_h[lane + 32];
            uint8_t qhb = qh_h[lane];

            int q1 = (int)((ql0 & 0x0F) | (((qhb >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0F) | (((qhb >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql0 >> 4)   | (((qhb >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql1 >> 4)   | (((qhb >> 6) & 3) << 4)) - 32;

            blk_acc += (float)sc_h[is + 0] * (float)q1 * xh[lane]
                     + (float)sc_h[is + 2] * (float)q2 * xh[lane + 32]
                     + (float)sc_h[is + 4] * (float)q3 * xh[lane + 64]
                     + (float)sc_h[is + 6] * (float)q4 * xh[lane + 96];
        }
        sum += d * blk_acc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (add_res) y[row] += sum; else y[row] = sum;
    }
}

extern "C" __global__ void gemv_iq4_nl(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols,
    int rows,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 18;
    const uint8_t* wrow = W + (size_t)row * row_bytes;

    float sum = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
        const uint8_t* blk = wrow + (size_t)b * 18;
        float d = load_f16_le(blk);
        const uint8_t* qs = blk + 2;
        const float* xb = x + (b << 5);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = qs[j];
            acc += (float)KVALUES_IQ4NL[byte & 0x0F] * xb[j]
                 + (float)KVALUES_IQ4NL[byte >> 4]   * xb[j + 16];
        }
        sum += d * acc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (add_res) y[row] += sum; else y[row] = sum;
    }
}

extern "C" __global__ void gemv_iq4_xs(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols,
    int rows,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 136;
    const uint8_t* wrow = W + (size_t)row * row_bytes;

    // lane 0..15 handles j=0..15 of ib=0,2,4,6; lane 16..31 handles j=0..15 of ib=1,3,5,7
    int half_lane = lane & 15;
    int ib_parity = lane >> 4;
    float sum = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 136;
        float d = load_f16_le(blk);
        uint16_t scales_h = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8;
        const float* xb = x + (b << 8);

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int ib = g * 2 + ib_parity;
            int ls_lo = (scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
            int ls_hi = (scales_h >> (2 * ib)) & 3;
            float dl = d * (float)((ls_lo | (ls_hi << 4)) - 32);
            uint8_t byte = qs[ib * 16 + half_lane];
            const float* xc = xb + ib * 32;
            sum += dl * ((float)KVALUES_IQ4NL[byte & 0x0F] * xc[half_lane]
                       + (float)KVALUES_IQ4NL[byte >> 4]   * xc[half_lane + 16]);
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (add_res) y[row] += sum; else y[row] = sum;
    }
}

// ============================================================================
// Fused GPU Cached-Expert Kernels (2 launches per cached expert instead of 5!)
//   1. fused_q4_k_gate_up_swiglu: act[r] = silu(dot(W_gate[r], x)) * dot(W_up[r], x)
//   2. gemv_q4_k_weighted_add / gemv_q5_k_weighted_add / gemv_q6_k_weighted_add:
//        x_buf[r] += weight * dot(W_down[r], act)
// ============================================================================

__device__ __forceinline__ float dot_q4_k_row_warp(
    const uint8_t* __restrict__ wrow,
    const BlockQ8_1* __restrict__ x_q8,
    int n_blocks,
    int lane
) {
    // 8 lanes per 256-elem block (each lane handles 1 chunk of 32 bytes = 64 weights via 8x __dp4a!)
    // Actually: 4 chunks per block, 8 lanes per chunk (each lane = 4 bytes = 4 lo + 4 hi weights!)
    int chunk = lane >> 3;        // 0..3
    int l4    = (lane & 7) * 4;   // 0, 4, 8, ..., 28
    int is    = chunk * 2;

    float sum = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk    = wrow + (size_t)b * 144;
        float d               = load_f16_le(blk);
        float dmin            = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs     = blk + 16;

        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(is,     scales, sc1, m1);
        get_scale_min_k4(is + 1, scales, sc2, m2);

        // Load 4 packed bytes at once -> split into 4 lo nibbles & 4 hi nibbles (int32 packed u8x4)
        uint32_t q4b = *(const uint32_t*)(qs + chunk * 32 + l4);
        int q_lo = (int)(q4b & 0x0F0F0F0Fu);
        int q_hi = (int)((q4b >> 4) & 0x0F0F0F0Fu);

        const BlockQ8_1* xb0 = x_q8 + b * 8 + chunk * 2;
        const BlockQ8_1* xb1 = xb0 + 1;
        int x0 = *(const int*)(xb0->qs + l4);
        int x1 = *(const int*)(xb1->qs + l4);

        int dot0 = __dp4a(q_lo, x0, 0);
        int dot1 = __dp4a(q_hi, x1, 0);

        float2 ds0 = __half22float2(xb0->ds);
        float2 ds1 = __half22float2(xb1->ds);

        float val = d * ((float)sc1 * ds0.x * (float)dot0 + (float)sc2 * ds1.x * (float)dot1);
        if ((lane & 7) == 0) {
            val -= dmin * ((float)m1 * ds0.y + (float)m2 * ds1.y);
        }
        sum += val;
    }
    return warp_reduce_sum(sum);
}

__device__ __forceinline__ float dot_q5_k_row_warp(
    const uint8_t* __restrict__ wrow,
    const BlockQ8_1* __restrict__ x_q8,
    int n_blocks,
    int lane
) {
    int chunk = lane >> 3;        // 0..3
    int l4    = (lane & 7) * 4;   // 0, 4, ..., 28
    int is    = chunk * 2;
    int sh1   = 2 * chunk;
    int sh2   = 2 * chunk + 1;

    float sum = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk    = wrow + (size_t)b * 176;
        float d               = load_f16_le(blk);
        float dmin            = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        uint32_t qh4          = *(const uint32_t*)(blk + 16 + l4);
        uint32_t q4b          = *(const uint32_t*)(blk + 48 + chunk * 32 + l4);

        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(is,     scales, sc1, m1);
        get_scale_min_k4(is + 1, scales, sc2, m2);

        uint32_t h1 = ((qh4 >> sh1) & 0x01010101u) << 4;
        uint32_t h2 = ((qh4 >> sh2) & 0x01010101u) << 4;
        int q_lo = (int)((q4b & 0x0F0F0F0Fu) | h1);
        int q_hi = (int)(((q4b >> 4) & 0x0F0F0F0Fu) | h2);

        const BlockQ8_1* xb0 = x_q8 + b * 8 + chunk * 2;
        const BlockQ8_1* xb1 = xb0 + 1;
        int x0 = *(const int*)(xb0->qs + l4);
        int x1 = *(const int*)(xb1->qs + l4);

        int dot0 = __dp4a(q_lo, x0, 0);
        int dot1 = __dp4a(q_hi, x1, 0);

        float2 ds0 = __half22float2(xb0->ds);
        float2 ds1 = __half22float2(xb1->ds);

        float val = d * ((float)sc1 * ds0.x * (float)dot0 + (float)sc2 * ds1.x * (float)dot1);
        if ((lane & 7) == 0) {
            val -= dmin * ((float)m1 * ds0.y + (float)m2 * ds1.y);
        }
        sum += val;
    }
    return warp_reduce_sum(sum);
}

extern "C" __global__ void fused_q4_k_gate_up_swiglu(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ act_out,
    int cols,
    int rows
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 144;
    float gv = dot_q4_k_row_warp(W_gate + (size_t)row * row_bytes, x_q8, n_blocks, lane);
    float uv = dot_q4_k_row_warp(W_up   + (size_t)row * row_bytes, x_q8, n_blocks, lane);
    if (lane == 0) {
        act_out[row] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

extern "C" __global__ void gemv_q4_k_weighted_add(
    const uint8_t* __restrict__ W,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ y,
    int cols,
    int rows,
    float weight
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 144;
    float sum = dot_q4_k_row_warp(W + (size_t)row * row_bytes, x_q8, n_blocks, lane);
    if (lane == 0) {
        y[row] += weight * sum;
    }
}

extern "C" __global__ void gemv_q5_k_weighted_add(
    const uint8_t* __restrict__ W,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ y,
    int cols,
    int rows,
    float weight
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 176;
    float sum = dot_q5_k_row_warp(W + (size_t)row * row_bytes, x_q8, n_blocks, lane);
    if (lane == 0) {
        y[row] += weight * sum;
    }
}

extern "C" __global__ void gemv_q6_k_weighted_add(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int cols,
    int rows,
    float weight
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 210;
    const uint8_t* wrow = W + (size_t)row * row_bytes;

    float sum = 0.0f;
    int is = lane >> 4;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk   = wrow + (size_t)b * 210;
        const uint8_t* ql    = blk;
        const uint8_t* qh    = blk + 128;
        const int8_t* scales = (const int8_t*)(blk + 192);
        float d              = load_f16_le(blk + 208);
        const float* xb      = x + (b << 8);

        float blk_acc = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql_h = ql + half * 64;
            const uint8_t* qh_h = qh + half * 32;
            const int8_t* sc_h  = scales + half * 8;
            const float* xh     = xb + half * 128;
            uint8_t ql0 = ql_h[lane];
            uint8_t ql1 = ql_h[lane + 32];
            uint8_t qhb = qh_h[lane];

            int q1 = (int)((ql0 & 0x0F) | (((qhb >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0F) | (((qhb >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql0 >> 4)   | (((qhb >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql1 >> 4)   | (((qhb >> 6) & 3) << 4)) - 32;

            blk_acc += (float)sc_h[is + 0] * (float)q1 * xh[lane]
                     + (float)sc_h[is + 2] * (float)q2 * xh[lane + 32]
                     + (float)sc_h[is + 4] * (float)q3 * xh[lane + 64]
                     + (float)sc_h[is + 6] * (float)q4 * xh[lane + 96];
        }
        sum += d * blk_acc;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[row] += weight * sum;
    }
}

extern "C" __global__ void fused_q8_0_gate_up_swiglu(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ act_out,
    int cols,
    int rows
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 34;
    const uint8_t* wg = W_gate + (size_t)row * row_bytes;
    const uint8_t* wu = W_up   + (size_t)row * row_bytes;

    int blk_lane = lane >> 3;
    int sub      = (lane & 7) * 4;
    float sg = 0.0f;
    float su = 0.0f;
    for (int b = blk_lane; b < n_blocks; b += 4) {
        const uint8_t* bg = wg + (size_t)b * 34;
        const uint8_t* bu = wu + (size_t)b * 34;
        float dx = __half2float(x_q8[b].ds.x);
        int x4 = *(const int*)(x_q8[b].qs + sub);

        const uint16_t* wg16 = (const uint16_t*)(bg + 2 + sub);
        int wg4 = (int)((uint32_t)wg16[0] | ((uint32_t)wg16[1] << 16));
        sg += (load_f16_le(bg) * dx) * (float)__dp4a(wg4, x4, 0);

        const uint16_t* wu16 = (const uint16_t*)(bu + 2 + sub);
        int wu4 = (int)((uint32_t)wu16[0] | ((uint32_t)wu16[1] << 16));
        su += (load_f16_le(bu) * dx) * (float)__dp4a(wu4, x4, 0);
    }
    sg = warp_reduce_sum(sg);
    su = warp_reduce_sum(su);
    if (lane == 0) {
        act_out[row] = (sg / (1.0f + expf(-sg))) * su;
    }
}

// ============================================================================
// Embedding Lookup (supports F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS)
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================

extern "C" __global__ void embed_lookup_row(
    const uint8_t* __restrict__ embd_table,
    int token_id,
    int hidden,
    int ggml_type,
    int row_bytes,
    float* __restrict__ out
) {
    const uint8_t* row = embd_table + (size_t)token_id * (size_t)row_bytes;
    int tid = threadIdx.x;

    if (ggml_type == 0) { // F32
        const float* p = (const float*)row;
        for (int i = tid; i < hidden; i += blockDim.x) out[i] = p[i];
    } else if (ggml_type == 1) { // F16
        const uint16_t* p = (const uint16_t*)row;
        for (int i = tid; i < hidden; i += blockDim.x) out[i] = f16_bits_to_f32(p[i]);
    } else if (ggml_type == 30) { // BF16
        const uint16_t* p = (const uint16_t*)row;
        for (int i = tid; i < hidden; i += blockDim.x) out[i] = __uint_as_float(((uint32_t)p[i]) << 16);
    } else if (ggml_type == 8) { // Q8_0
        for (int i = tid; i < hidden; i += blockDim.x) {
            int b = i >> 5;
            int j = i & 31;
            const uint8_t* blk = row + (size_t)b * 34;
            out[i] = load_f16_le(blk) * (float)(int8_t)blk[2 + j];
        }
    } else if (ggml_type == 12) { // Q4_K
        int n_blocks = hidden >> 8;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 144;
            float d = load_f16_le(blk);
            float dmin = load_f16_le(blk + 2);
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            int chunk = tid >> 6;      // 0..3
            int sub   = (tid >> 5) & 1; // 0 = lo nibble, 1 = hi nibble
            int l     = tid & 31;
            uint8_t sc, m;
            get_scale_min_k4(chunk * 2 + sub, scales, sc, m);
            uint8_t qb = qs[chunk * 32 + l];
            int qv = sub ? (qb >> 4) : (qb & 0x0F);
            out[(b << 8) + tid] = d * (float)sc * (float)qv - dmin * (float)m;
        }
    } else if (ggml_type == 13) { // Q5_K
        int n_blocks = hidden >> 8;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            float d = load_f16_le(blk);
            float dmin = load_f16_le(blk + 2);
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            int chunk = tid >> 6;
            int sub   = (tid >> 5) & 1;
            int l     = tid & 31;
            uint8_t sc, m;
            get_scale_min_k4(chunk * 2 + sub, scales, sc, m);
            uint8_t qb = qs[chunk * 32 + l];
            uint8_t umask = (uint8_t)(1u << (2 * chunk + sub));
            int qv = (sub ? (qb >> 4) : (qb & 0x0F)) + ((qh[l] & umask) ? 16 : 0);
            out[(b << 8) + tid] = d * (float)sc * (float)qv - dmin * (float)m;
        }
    } else if (ggml_type == 14) { // Q6_K
        int n_blocks = hidden >> 8;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* scales = (const int8_t*)(blk + 192);
            float d = load_f16_le(blk + 208);
            int half = tid >> 7;        // 0 or 1
            int rem  = tid & 127;
            int qgrp = rem >> 5;        // 0, 1, 2, 3
            int l    = rem & 31;
            int is   = l >> 4;
            const uint8_t* ql_h = ql + half * 64;
            const uint8_t* qh_h = qh + half * 32;
            const int8_t* sc_h  = scales + half * 8;
            uint8_t qlb = ql_h[l + ((qgrp & 1) ? 32 : 0)];
            int lo4 = (qgrp >= 2) ? (qlb >> 4) : (qlb & 0x0F);
            int hi2 = (qh_h[l] >> (2 * qgrp)) & 3;
            int qv = (lo4 | (hi2 << 4)) - 32;
            out[(b << 8) + tid] = d * (float)sc_h[is + 2 * qgrp] * (float)qv;
        }
    } else if (ggml_type == 23) { // IQ4_XS
        int n_blocks = hidden >> 8;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 136;
            float d = load_f16_le(blk);
            uint16_t scales_h = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
            const uint8_t* scales_l = blk + 4;
            const uint8_t* qs = blk + 8;
            int ib  = tid >> 5;        // 0..7
            int sub = (tid >> 4) & 1;  // 0 or 1
            int j   = tid & 15;
            int ls_lo = (scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
            int ls_hi = (scales_h >> (2 * ib)) & 3;
            float dl = d * (float)((ls_lo | (ls_hi << 4)) - 32);
            uint8_t qb = qs[ib * 16 + j];
            int idx = sub ? (qb >> 4) : (qb & 0x0F);
            out[(b << 8) + tid] = dl * (float)KVALUES_IQ4NL[idx];
        }
    }
}

// ============================================================================
// Norms, Elementwise, & Shared Expert Gating
// ============================================================================

extern "C" __global__ void rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps
) {
    __shared__ float s_sum[8];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float val = (tid < (blockDim.x >> 5)) ? s_sum[tid] : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) s_sum[0] = rsqrtf(val / (float)n + eps);
    }
    __syncthreads();
    float scale = s_sum[0];
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * scale * w[i];
    }
}

extern "C" __global__ void swiglu_mul_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

extern "C" __global__ void dot_sigmoid_scalar(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out_scalar,
    int n
) {
    __shared__ float s_sum[8];
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        acc += a[i] * b[i];
    }
    acc = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_sum[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float val = (tid < (blockDim.x >> 5)) ? s_sum[tid] : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) out_scalar[0] = 1.0f / (1.0f + expf(-val));
    }
}

extern "C" __global__ void add_residual_moe_shexp(
    float* __restrict__ x,
    const float* __restrict__ moe_out,
    const float* __restrict__ shexp_out,
    const float* __restrict__ shexp_scale,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float sc = shexp_scale ? shexp_scale[0] : 1.0f;
        x[i] += moe_out[i] + sc * shexp_out[i];
    }
}

extern "C" __global__ void add_residual_f32(
    float* __restrict__ x,
    const float* __restrict__ delta,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += delta[i];
    }
}

extern "C" __global__ void add_weighted_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float weight,
    int n,
    int overwrite
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        if (overwrite) dst[i] = weight * src[i];
        else dst[i] += weight * src[i];
    }
}

// ============================================================================
// Gated DeltaNet (GDN) Kernels — 30 layers
// ============================================================================

extern "C" __global__ void gdn_alpha_beta_prep(
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    int n_v
) {
    int h = threadIdx.x;
    if (h >= n_v) return;
    beta_out[h] = 1.0f / (1.0f + expf(-beta_raw[h]));
    float ab = alpha_raw[h] + dt_bias[h];
    float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
    decay_out[h] = expf(sp * ssm_a[h]);
}

extern "C" __global__ void gdn_alpha_beta_prep_fused(
    const float* __restrict__ ba_raw,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    int n_k,
    int n_v
) {
    int h = threadIdx.x;
    if (h >= n_v) return;
    int ratio = n_v / n_k;
    int g = h / ratio;
    int r = h % ratio;
    float bv = ba_raw[g * 2 * ratio + r];
    float av = ba_raw[g * 2 * ratio + ratio + r];
    beta_out[h] = 1.0f / (1.0f + expf(-bv));
    float ab = av + dt_bias[h];
    float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
    decay_out[h] = expf(sp * ssm_a[h]);
}

// Grid: (2 * n_k + n_v, 1, 1) blocks (1 per s_dim=128 head), Block: (128, 1, 1)
extern "C" __global__ void gdn_conv1d_silu_l2(
    const float* __restrict__ qkv_mixed,
    const float* __restrict__ conv_weight, // [conv_ch, k_sz]
    float* __restrict__ conv_state,        // [k_sz - 1, conv_ch]
    float* __restrict__ conv_out,          // [conv_ch]
    int conv_ch,
    int n_k,
    int s_dim,
    int k_sz,
    float eps
) {
    __shared__ float s_buf[128];
    __shared__ float s_red[4];

    int head = blockIdx.x;
    int d    = threadIdx.x;
    int ch   = head * s_dim + d;
    if (ch >= conv_ch) return;

    int hist = k_sz - 1;
    const float* w = conv_weight + (size_t)ch * k_sz;
    float y = 0.0f;
    for (int j = 0; j < hist; ++j) {
        y += conv_state[(size_t)j * conv_ch + ch] * w[j];
    }
    float cur = qkv_mixed[ch];
    y += cur * w[hist];
    for (int j = 0; j < hist - 1; ++j) {
        conv_state[(size_t)j * conv_ch + ch] = conv_state[(size_t)(j + 1) * conv_ch + ch];
    }
    conv_state[(size_t)(hist - 1) * conv_ch + ch] = cur;

    float v = y / (1.0f + expf(-y));

    if (head < 2 * n_k) {
        // L2-normalize Q and K per head
        s_buf[d] = v;
        float sq = warp_reduce_sum(v * v);
        if ((d & 31) == 0) s_red[d >> 5] = sq;
        __syncthreads();
        if (d < 32) {
            float tot = (d < 4) ? s_red[d] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (d == 0) s_red[0] = 1.0f / fmaxf(sqrtf(tot), eps);
        }
        __syncthreads();
        v = s_buf[d] * s_red[0];
    }
    conv_out[ch] = v;
}

// Coalesced GDN recurrent update + per-head gated RMSNorm.
// ssm_state is stored column-major per head: [n_v, s_dim (col c), s_dim (row r)] in FP16
// so thread `r` (`0..128`) has 100% coalesced unit-stride reads & writes!
// Grid: (n_v, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void gdn_step_norm_gated(
    const float* __restrict__ conv_out,
    const float* __restrict__ z,
    const float* __restrict__ decay_arr,
    const float* __restrict__ beta_arr,
    const float* __restrict__ ssm_norm,
    __half* __restrict__ ssm_state,
    float* __restrict__ norm_gated_out,
    int n_k,
    int s_dim,
    float eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    int h = blockIdx.x;
    int r = threadIdx.x; // 0..127
    int qk_dim = n_k * s_dim;
    int kh_idx = h % n_k;

    float q_scale = rsqrtf((float)s_dim);
    s_q[r] = conv_out[kh_idx * s_dim + r] * q_scale;
    s_k[r] = conv_out[qk_dim + kh_idx * s_dim + r];
    __syncthreads();

    float vh    = conv_out[2 * qk_dim + h * s_dim + r];
    float decay = decay_arr[h];
    float bh    = beta_arr[h];

    __half* S_h = ssm_state + (size_t)h * (size_t)(s_dim * s_dim);

    // Pass 1: decay S and compute sk = sum_c (S[c][r] * decay * k[c])
    float sk = 0.0f;
    for (int c = 0; c < s_dim; ++c) {
        float val = __half2float(S_h[c * s_dim + r]) * decay;
        sk += val * s_k[c];
    }

    float delta = (vh - sk) * bh;

    // Pass 2: update S[c][r] = val + k[c] * delta and compute oq = sum_c S_new[c][r] * q[c]
    float oq = 0.0f;
    for (int c = 0; c < s_dim; ++c) {
        float val = __half2float(S_h[c * s_dim + r]) * decay + s_k[c] * delta;
        S_h[c * s_dim + r] = __float2half(val);
        oq += val * s_q[c];
    }

    // Per-head RMSNorm across 128 threads + silu(z) gate
    float ss = warp_reduce_sum(oq * oq);
    if ((r & 31) == 0) s_red[r >> 5] = ss;
    __syncthreads();
    if (r < 32) {
        float tot = (r < 4) ? s_red[r] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (r == 0) s_red[0] = rsqrtf(tot / (float)s_dim + eps);
    }
    __syncthreads();

    float normed = oq * s_red[0] * ssm_norm[r];
    float zv = z[h * s_dim + r];
    norm_gated_out[h * s_dim + r] = (zv / (1.0f + expf(-zv))) * normed;
}

// ============================================================================
// Full Gated Attention (10 layers, Q8_0 KV cache)
// ============================================================================

// Grid: (n_heads + n_kv_heads, 1, 1), Block: (256, 1, 1) (head_dim = 256)
extern "C" __global__ void full_qk_norm_rope_kv_q8(
    const float* __restrict__ q_full,   // [n_heads * 2 * head_dim]
    const float* __restrict__ k_cur,    // [n_kv_heads * head_dim]
    const float* __restrict__ v_cur,    // [n_kv_heads * head_dim]
    const float* __restrict__ q_norm,   // [head_dim]
    const float* __restrict__ k_norm,   // [head_dim]
    const float* __restrict__ rope_freqs,
    float* __restrict__ q_out,          // [n_heads * head_dim]
    float* __restrict__ q_gate_out,     // [n_heads * head_dim]
    int8_t* __restrict__ k_cache_q8,    // [max_ctx * n_kv_heads * head_dim]
    int8_t* __restrict__ v_cache_q8,    // [max_ctx * n_kv_heads * head_dim]
    __half* __restrict__ k_scales,      // [max_ctx * n_kv_heads]
    __half* __restrict__ v_scales,      // [max_ctx * n_kv_heads]
    int pos,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dim,
    float eps
) {
    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    int bid = blockIdx.x;
    int d   = threadIdx.x;
    if (d >= head_dim) return;

    int half_rot = rope_dim >> 1;

    if (bid < n_heads) {
        int h = bid;
        float qv = q_full[h * (2 * head_dim) + d];
        float gv = q_full[h * (2 * head_dim) + head_dim + d];
        q_gate_out[h * head_dim + d] = gv;

        float ss = warp_reduce_sum(qv * qv);
        if ((d & 31) == 0) s_red[d >> 5] = ss;
        __syncthreads();
        if (d < 32) {
            float tot = (d < (head_dim >> 5)) ? s_red[d] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (d == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[d] = qv * s_red[0] * q_norm[d];
        __syncthreads();

        float out_v = s_vec[d];
        if (d < half_rot) {
            float angle = (float)pos * rope_freqs[d];
            float c, s;
            __sincosf(angle, &s, &c);
            out_v = s_vec[d] * c - s_vec[d + half_rot] * s;
        } else if (d < rope_dim) {
            int i = d - half_rot;
            float angle = (float)pos * rope_freqs[i];
            float c, s;
            __sincosf(angle, &s, &c);
            out_v = s_vec[i] * s + s_vec[d] * c;
        }
        q_out[h * head_dim + d] = out_v;
    } else {
        int kv_h = bid - n_heads;
        int kv_dim = n_kv_heads * head_dim;

        // K: RMSNorm + partial RoPE + per-head Q8_0 quantization
        float kv = k_cur[kv_h * head_dim + d];
        float ss = warp_reduce_sum(kv * kv);
        if ((d & 31) == 0) s_red[d >> 5] = ss;
        __syncthreads();
        if (d < 32) {
            float tot = (d < (head_dim >> 5)) ? s_red[d] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (d == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[d] = kv * s_red[0] * k_norm[d];
        __syncthreads();

        float k_rot = s_vec[d];
        if (d < half_rot) {
            float angle = (float)pos * rope_freqs[d];
            float c, s;
            __sincosf(angle, &s, &c);
            k_rot = s_vec[d] * c - s_vec[d + half_rot] * s;
        } else if (d < rope_dim) {
            int i = d - half_rot;
            float angle = (float)pos * rope_freqs[i];
            float c, s;
            __sincosf(angle, &s, &c);
            k_rot = s_vec[i] * s + s_vec[d] * c;
        }

        // Quantize K to Q8_0 (per-head scale)
        float kmax = warp_reduce_max(fabsf(k_rot));
        if ((d & 31) == 0) s_red[d >> 5] = kmax;
        __syncthreads();
        if (d < 32) {
            float m = (d < (head_dim >> 5)) ? s_red[d] : 0.0f;
            m = warp_reduce_max(m);
            if (d == 0) s_red[0] = m / 127.0f;
        }
        __syncthreads();
        float ks = s_red[0];
        // Ensure every warp has read `ks` before Warp 0 reuses `s_red` for V quantization.
        __syncthreads();
        float k_inv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        int qk = __float2int_rn(k_rot * k_inv);
        qk = max(-127, min(127, qk));
        k_cache_q8[(size_t)pos * kv_dim + kv_h * head_dim + d] = (int8_t)qk;
        if (d == 0) k_scales[(size_t)pos * n_kv_heads + kv_h] = __float2half(ks);

        // Quantize V to Q8_0 (per-head scale)
        float vv = v_cur[kv_h * head_dim + d];
        float vmax = warp_reduce_max(fabsf(vv));
        if ((d & 31) == 0) s_red[d >> 5] = vmax;
        __syncthreads();
        if (d < 32) {
            float m = (d < (head_dim >> 5)) ? s_red[d] : 0.0f;
            m = warp_reduce_max(m);
            if (d == 0) s_red[0] = m / 127.0f;
        }
        __syncthreads();
        float vs = s_red[0];
        float v_inv = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
        int qv_i = __float2int_rn(vv * v_inv);
        qv_i = max(-127, min(127, qv_i));
        v_cache_q8[(size_t)pos * kv_dim + kv_h * head_dim + d] = (int8_t)qv_i;
        if (d == 0) v_scales[(size_t)pos * n_kv_heads + kv_h] = __float2half(vs);
    }
}

// Online-softmax GQA decode over Q8_0 KV cache + sigmoid gate (legacy single-block fallback).
// Grid: (n_heads, 1, 1), Block: (256, 1, 1) (head_dim = 256)
extern "C" __global__ void full_attn_gqa_decode_q8(
    const float* __restrict__ q_cur,
    const float* __restrict__ q_gate,
    const int8_t* __restrict__ k_cache_q8,
    const int8_t* __restrict__ v_cache_q8,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    float* __restrict__ attn_out,
    int seq_len,
    int n_heads,
    int n_kv_heads,
    int head_dim
) {
    __shared__ float s_red[8];
    __shared__ float s_score;

    int h = blockIdx.x;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int gqa_ratio = n_heads / n_kv_heads;
    int kv_h      = h / gqa_ratio;
    int kv_dim    = n_kv_heads * head_dim;
    float inv_sqrt_d = rsqrtf((float)head_dim);

    float qd = q_cur[h * head_dim + d];
    float running_max = -1e30f;
    float running_sum = 0.0f;
    float acc_v       = 0.0f;

    for (int t = 0; t < seq_len; ++t) {
        size_t off = (size_t)t * kv_dim + kv_h * head_dim + d;
        float kd = (float)k_cache_q8[off];
        float dot = warp_reduce_sum(qd * kd);
        if ((d & 31) == 0) s_red[d >> 5] = dot;
        __syncthreads();
        if (d < 32) {
            float tot = (d < (head_dim >> 5)) ? s_red[d] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (d == 0) {
                float ks = __half2float(k_scales[(size_t)t * n_kv_heads + kv_h]);
                s_score = tot * ks * inv_sqrt_d;
            }
        }
        __syncthreads();

        float s = s_score;
        float new_max = fmaxf(running_max, s);
        float alpha = expf(running_max - new_max);
        float p     = expf(s - new_max);
        float vs    = __half2float(v_scales[(size_t)t * n_kv_heads + kv_h]);
        float vd    = (float)v_cache_q8[off] * vs;

        acc_v       = acc_v * alpha + p * vd;
        running_sum = running_sum * alpha + p;
        running_max = new_max;
    }

    float out_v = acc_v / fmaxf(running_sum, 1e-12f);
    float gv = q_gate[h * head_dim + d];
    attn_out[h * head_dim + d] = out_v / (1.0f + expf(-gv));
}

// ============================================================================
// FlashDecoding Split-KV GQA Decode (head_dim = 256, Q8_0 KV cache)
// Zero __syncthreads() inside token loop; 64-bit coalesced int8x8 KV loads!
// Stage 1 Grid: (n_heads=16, n_splits<=16, 1), Block: (128, 1, 1) (4 warps)
// Stage 2 Grid: (n_heads=16, 1, 1), Block: (256, 1, 1)
// ============================================================================

extern "C" __global__ void full_attn_split_q8(
    const float* __restrict__ q_cur,
    const int8_t* __restrict__ k_cache_q8,
    const int8_t* __restrict__ v_cache_q8,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    float* __restrict__ split_out,   // [n_heads, n_splits, 256]
    float* __restrict__ split_max,   // [n_heads, n_splits]
    float* __restrict__ split_sum,   // [n_heads, n_splits]
    int seq_len,
    int n_splits,
    int n_heads,
    int n_kv_heads
) {
    // 4 warps per block, each warp handles 1 token at a time (32 lanes x 8 dims = 256!)
    __shared__ float s_wmax[4];
    __shared__ float s_wsum[4];
    __shared__ float s_wout[4 * 256];

    int h       = blockIdx.x;
    int sp      = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int d_base  = lane * 8;

    int gqa_ratio  = n_heads / n_kv_heads;
    int kv_h       = h / gqa_ratio;
    int kv_dim     = n_kv_heads * 256;
    float inv_sqrt = rsqrtf(256.0f);

    // Load 8 query elements into registers once
    const float* qh = q_cur + h * 256 + d_base;
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qh[i];

    int chunk   = (seq_len + n_splits - 1) / n_splits;
    int t_start = sp * chunk;
    int t_end   = min(seq_len, t_start + chunk);

    float w_max = -1e30f;
    float w_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int t = t_start + warp_id; t < t_end; t += 4) {
        size_t off = (size_t)t * kv_dim + kv_h * 256 + d_base;
        uint2 kpack = *(const uint2*)(k_cache_q8 + off);
        const int8_t* kp = (const int8_t*)&kpack;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot += qv[i] * (float)kp[i];
        dot = warp_reduce_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0);

        float ks = __half2float(k_scales[(size_t)t * n_kv_heads + kv_h]);
        float s  = dot * ks * inv_sqrt;

        float new_max = fmaxf(w_max, s);
        float alpha   = expf(w_max - new_max);
        float p       = expf(s - new_max);
        float vs      = __half2float(v_scales[(size_t)t * n_kv_heads + kv_h]);
        float p_vs    = p * vs;

        uint2 vpack = *(const uint2*)(v_cache_q8 + off);
        const int8_t* vp = (const int8_t*)&vpack;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + p_vs * (float)vp[i];
        }
        w_sum = w_sum * alpha + p;
        w_max = new_max;
    }

    // Store warp partial results to shared memory (1 single __syncthreads() per block!)
    if (lane == 0) {
        s_wmax[warp_id] = w_max;
        s_wsum[warp_id] = w_sum;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_wout[warp_id * 256 + d_base + i] = acc[i];
    }
    __syncthreads();

    // Merge 4 warps -> write split result
    int meta_idx = h * n_splits + sp;
    float b_max = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    float f0 = (s_wsum[0] > 0.0f) ? expf(s_wmax[0] - b_max) : 0.0f;
    float f1 = (s_wsum[1] > 0.0f) ? expf(s_wmax[1] - b_max) : 0.0f;
    float f2 = (s_wsum[2] > 0.0f) ? expf(s_wmax[2] - b_max) : 0.0f;
    float f3 = (s_wsum[3] > 0.0f) ? expf(s_wmax[3] - b_max) : 0.0f;
    float b_sum = s_wsum[0] * f0 + s_wsum[1] * f1 + s_wsum[2] * f2 + s_wsum[3] * f3;

    if (threadIdx.x == 0) {
        split_max[meta_idx] = b_max;
        split_sum[meta_idx] = b_sum;
    }
    float* out_sp = split_out + (size_t)meta_idx * 256;
    for (int d = threadIdx.x; d < 256; d += 128) {
        out_sp[d] = s_wout[0 * 256 + d] * f0
                  + s_wout[1 * 256 + d] * f1
                  + s_wout[2 * 256 + d] * f2
                  + s_wout[3 * 256 + d] * f3;
    }
}

extern "C" __global__ void full_attn_merge_q8(
    const float* __restrict__ split_out,
    const float* __restrict__ split_max,
    const float* __restrict__ split_sum,
    const float* __restrict__ q_gate,
    float* __restrict__ attn_out,
    int n_splits
) {
    int h = blockIdx.x;
    int d = threadIdx.x; // 0..255
    int base = h * n_splits;

    float g_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        if (split_sum[base + sp] > 0.0f) {
            g_max = fmaxf(g_max, split_max[base + sp]);
        }
    }

    float g_sum = 0.0f;
    float g_out = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float ss = split_sum[base + sp];
        if (ss > 0.0f) {
            float factor = expf(split_max[base + sp] - g_max);
            g_sum += ss * factor;
            g_out += split_out[(size_t)(base + sp) * 256 + d] * factor;
        }
    }

    float out_v = g_out / fmaxf(g_sum, 1e-12f);
    float gv    = q_gate[h * 256 + d];
    attn_out[h * 256 + d] = out_v / (1.0f + expf(-gv));
}

// ============================================================================
// Batched Prefill Kernels (B <= PREFILL_CHUNK = 128)
// ============================================================================

extern "C" __global__ void embed_lookup_batch(
    const uint8_t* __restrict__ embd_table,
    const uint32_t* __restrict__ token_ids,
    int hidden,
    int ggml_type,
    int row_bytes,
    float* __restrict__ out_batch
) {
    int t   = blockIdx.y;
    int tid = threadIdx.x;
    const uint8_t* row = embd_table + (size_t)token_ids[t] * (size_t)row_bytes;
    float* out = out_batch + (size_t)t * hidden;

    if (ggml_type == 0) {
        const float* p = (const float*)row;
        for (int i = tid; i < hidden; i += blockDim.x) out[i] = p[i];
    } else if (ggml_type == 1) {
        const uint16_t* p = (const uint16_t*)row;
        for (int i = tid; i < hidden; i += blockDim.x) out[i] = f16_bits_to_f32(p[i]);
    } else if (ggml_type == 30) {
        const uint16_t* p = (const uint16_t*)row;
        for (int i = tid; i < hidden; i += blockDim.x) out[i] = __uint_as_float(((uint32_t)p[i]) << 16);
    } else if (ggml_type == 8) {
        for (int i = tid; i < hidden; i += blockDim.x) {
            int b = i >> 5;
            int j = i & 31;
            const uint8_t* blk = row + (size_t)b * 34;
            out[i] = load_f16_le(blk) * (float)(int8_t)blk[2 + j];
        }
    } else if (ggml_type == 12) {
        int n_blocks = hidden >> 8;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 144;
            float d = load_f16_le(blk);
            float dmin = load_f16_le(blk + 2);
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            int chunk = tid >> 6;
            int sub   = (tid >> 5) & 1;
            int l     = tid & 31;
            uint8_t sc, m;
            get_scale_min_k4(chunk * 2 + sub, scales, sc, m);
            uint8_t qb = qs[chunk * 32 + l];
            int qv = sub ? (qb >> 4) : (qb & 0x0F);
            out[(b << 8) + tid] = d * (float)sc * (float)qv - dmin * (float)m;
        }
    } else if (ggml_type == 13) { // Q5_K
        int n_blocks = hidden >> 8;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            float d = load_f16_le(blk);
            float dmin = load_f16_le(blk + 2);
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            int chunk = tid >> 6;
            int sub   = (tid >> 5) & 1;
            int l     = tid & 31;
            uint8_t sc, m;
            get_scale_min_k4(chunk * 2 + sub, scales, sc, m);
            uint8_t qb = qs[chunk * 32 + l];
            uint8_t umask = (uint8_t)(1u << (2 * chunk + sub));
            int qv = (sub ? (qb >> 4) : (qb & 0x0F)) + ((qh[l] & umask) ? 16 : 0);
            out[(b << 8) + tid] = d * (float)sc * (float)qv - dmin * (float)m;
        }
    } else if (ggml_type == 14) {
        int n_blocks = hidden >> 8;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* scales = (const int8_t*)(blk + 192);
            float d = load_f16_le(blk + 208);
            int half = tid >> 7;
            int rem  = tid & 127;
            int qgrp = rem >> 5;
            int l    = rem & 31;
            int is   = l >> 4;
            const uint8_t* ql_h = ql + half * 64;
            const uint8_t* qh_h = qh + half * 32;
            const int8_t* sc_h  = scales + half * 8;
            uint8_t qlb = ql_h[l + ((qgrp & 1) ? 32 : 0)];
            int lo4 = (qgrp >= 2) ? (qlb >> 4) : (qlb & 0x0F);
            int hi2 = (qh_h[l] >> (2 * qgrp)) & 3;
            int qv = (lo4 | (hi2 << 4)) - 32;
            out[(b << 8) + tid] = d * (float)sc_h[is + 2 * qgrp] * (float)qv;
        }
    } else if (ggml_type == 23) { // IQ4_XS
        int n_blocks = hidden >> 8;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 136;
            float d = load_f16_le(blk);
            uint16_t scales_h = (uint16_t)blk[2] | ((uint16_t)blk[3] << 8);
            const uint8_t* scales_l = blk + 4;
            const uint8_t* qs = blk + 8;
            int ib  = tid >> 5;
            int sub = (tid >> 4) & 1;
            int j   = tid & 15;
            int ls_lo = (scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
            int ls_hi = (scales_h >> (2 * ib)) & 3;
            float dl = d * (float)((ls_lo | (ls_hi << 4)) - 32);
            uint8_t qb = qs[ib * 16 + j];
            int idx = sub ? (qb >> 4) : (qb & 0x0F);
            out[(b << 8) + tid] = dl * (float)KVALUES_IQ4NL[idx];
        }
    }
}

extern "C" __global__ void rms_norm_batch(
    const float* __restrict__ x_batch,
    const float* __restrict__ w,
    float* __restrict__ out_batch,
    int n,
    float eps
) {
    __shared__ float s_sum[8];
    int t   = blockIdx.y;
    int tid = threadIdx.x;
    const float* x = x_batch + (size_t)t * n;
    float* out     = out_batch + (size_t)t * n;

    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        float val = (tid < (blockDim.x >> 5)) ? s_sum[tid] : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) s_sum[0] = rsqrtf(val / (float)n + eps);
    }
    __syncthreads();
    float scale = s_sum[0];
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * scale * w[i];
    }
}

extern "C" __global__ void quantize_f32_to_q8_1_batch(
    const float* __restrict__ x_batch,
    BlockQ8_1* __restrict__ out_batch,
    int cols
) {
    int b    = blockIdx.x;
    int t    = blockIdx.y;
    int lane = threadIdx.x;
    int n_blk = cols >> 5;
    int idx   = (b << 5) + lane;
    float v   = (idx < cols) ? x_batch[(size_t)t * cols + idx] : 0.0f;

    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xffffffffu, amax, 0);

    float d     = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q       = __float2int_rn(v * inv_d);
    q           = max(-127, min(127, q));

    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_down_sync(0xffffffffu, sum_q, off);
    }

    BlockQ8_1* dst = out_batch + (size_t)t * n_blk + b;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// Batched Q8_0 x Q8_1 GEMM: each warp computes 1 row x BT=8 tokens simultaneously
// (8x weight reuse in registers!).
// Grid: ((rows + 3) / 4, (B + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ void gemm_q8_0_q8_1_batch(
    const uint8_t* __restrict__ W,
    const BlockQ8_1* __restrict__ x_q8_batch,
    float* __restrict__ y_batch,
    int cols,
    int rows,
    int B,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    int t_base  = blockIdx.y * 8;
    if (row >= rows) return;

    int bt = min(8, B - t_base);
    int n_blocks = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 34;
    const uint8_t* wrow = W + (size_t)row * row_bytes;

    int blk_lane = lane >> 3;
    int sub      = (lane & 7) * 4;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = blk_lane; b < n_blocks; b += 4) {
        const uint8_t* blk = wrow + (size_t)b * 34;
        float dw = load_f16_le(blk);
        const uint16_t* w16 = (const uint16_t*)(blk + 2 + sub);
        int w4 = (int)((uint32_t)w16[0] | ((uint32_t)w16[1] << 16));

        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            if (ti < bt) {
                const BlockQ8_1* xb = x_q8_batch + (size_t)(t_base + ti) * n_blocks + b;
                float dx = __half2float(xb->ds.x);
                int x4   = *(const int*)(xb->qs + sub);
                acc[ti] += (dw * dx) * (float)__dp4a(w4, x4, 0);
            }
        }
    }
    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < bt) {
            float s = warp_reduce_sum(acc[ti]);
            if (lane == 0) {
                float* dst = &y_batch[(size_t)(t_base + ti) * rows + row];
                if (add_res) *dst += s; else *dst = s;
            }
        }
    }
}

// Batched F32 GEMM (float4 vectorized, BT=8 weight reuse): for router, ssm_alpha, ssm_beta
// Grid: ((rows + 3) / 4, (B + 7) / 8, 1), Block: (128, 1, 1)
extern "C" __global__ void gemm_f32_batch(
    const float* __restrict__ W,
    const float* __restrict__ x_batch,
    float* __restrict__ y_batch,
    int cols,
    int rows,
    int B,
    int add_res
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    int t_base  = blockIdx.y * 8;
    if (row >= rows) return;

    int bt = min(8, B - t_base);
    int cols4 = cols >> 2;
    const float4* wrow4 = (const float4*)(W + (size_t)row * cols);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int c = lane; c < cols4; c += 32) {
        float4 wv = wrow4[c];
        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            if (ti < bt) {
                const float4* x4 = (const float4*)(x_batch + (size_t)(t_base + ti) * cols);
                float4 xv = x4[c];
                acc[ti] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
            }
        }
    }
    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < bt) {
            float s = warp_reduce_sum(acc[ti]);
            if (lane == 0) {
                float* dst = &y_batch[(size_t)(t_base + ti) * rows + row];
                if (add_res) *dst += s; else *dst = s;
            }
        }
    }
}

extern "C" __global__ void fused_q8_0_gate_up_swiglu_batch(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const BlockQ8_1* __restrict__ x_q8_batch,
    float* __restrict__ act_batch,
    int cols,
    int rows,
    int B
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    int t_base  = blockIdx.y * 8;
    if (row >= rows) return;

    int bt = min(8, B - t_base);
    int n_blocks = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 34;
    const uint8_t* wg = W_gate + (size_t)row * row_bytes;
    const uint8_t* wu = W_up   + (size_t)row * row_bytes;

    int blk_lane = lane >> 3;
    int sub      = (lane & 7) * 4;
    float sg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float su[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = blk_lane; b < n_blocks; b += 4) {
        const uint8_t* bg = wg + (size_t)b * 34;
        const uint8_t* bu = wu + (size_t)b * 34;
        float dwg = load_f16_le(bg);
        float dwu = load_f16_le(bu);
        const uint16_t* wg16 = (const uint16_t*)(bg + 2 + sub);
        const uint16_t* wu16 = (const uint16_t*)(bu + 2 + sub);
        int wg4 = (int)((uint32_t)wg16[0] | ((uint32_t)wg16[1] << 16));
        int wu4 = (int)((uint32_t)wu16[0] | ((uint32_t)wu16[1] << 16));

        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            if (ti < bt) {
                const BlockQ8_1* xb = x_q8_batch + (size_t)(t_base + ti) * n_blocks + b;
                float dx = __half2float(xb->ds.x);
                int x4   = *(const int*)(xb->qs + sub);
                sg[ti] += (dwg * dx) * (float)__dp4a(wg4, x4, 0);
                su[ti] += (dwu * dx) * (float)__dp4a(wu4, x4, 0);
            }
        }
    }
    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < bt) {
            float g = warp_reduce_sum(sg[ti]);
            float u = warp_reduce_sum(su[ti]);
            if (lane == 0) {
                act_batch[(size_t)(t_base + ti) * rows + row] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
}

extern "C" __global__ void dot_sigmoid_scalar_batch(
    const float* __restrict__ a,
    const float* __restrict__ b_batch,
    float* __restrict__ out_batch,
    int n
) {
    __shared__ float s_sum[8];
    int t   = blockIdx.y;
    int tid = threadIdx.x;
    const float* b = b_batch + (size_t)t * n;
    float acc = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        acc += a[i] * b[i];
    }
    acc = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_sum[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float val = (tid < (blockDim.x >> 5)) ? s_sum[tid] : 0.0f;
        val = warp_reduce_sum(val);
        if (tid == 0) out_batch[t] = 1.0f / (1.0f + expf(-val));
    }
}

extern "C" __global__ void add_residual_moe_shexp_batch(
    float* __restrict__ x_batch,
    const float* __restrict__ moe_batch,
    const float* __restrict__ shexp_batch,
    const float* __restrict__ shexp_scales,
    int n
) {
    int t = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        size_t idx = (size_t)t * n + i;
        float sc = shexp_scales ? shexp_scales[t] : 1.0f;
        x_batch[idx] += moe_batch[idx] + sc * shexp_batch[idx];
    }
}

extern "C" __global__ void gdn_alpha_beta_batch(
    const float* __restrict__ alpha_batch,
    const float* __restrict__ beta_batch,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ decay_batch,
    float* __restrict__ beta_out_batch,
    int n_v
) {
    int t = blockIdx.y;
    int h = threadIdx.x;
    if (h >= n_v) return;
    size_t idx = (size_t)t * n_v + h;
    beta_out_batch[idx] = 1.0f / (1.0f + expf(-beta_batch[idx]));
    float ab = alpha_batch[idx] + dt_bias[h];
    float sp = (ab > 20.0f) ? ab : log1pf(expf(ab));
    decay_batch[idx] = expf(sp * ssm_a[h]);
}

extern "C" __global__ void gdn_conv1d_silu_l2_batch(
    const float* __restrict__ qkv_batch,
    const float* __restrict__ conv_weight,
    float* __restrict__ conv_state,
    float* __restrict__ conv_out_batch,
    int conv_ch,
    int n_k,
    int s_dim,
    int k_sz,
    int B,
    float eps
) {
    __shared__ float s_buf[128];
    __shared__ float s_red[4];

    int head = blockIdx.x;
    int d    = threadIdx.x;
    int ch   = head * s_dim + d;
    if (ch >= conv_ch) return;

    const float* w = conv_weight + (size_t)ch * k_sz;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float c0 = conv_state[0 * conv_ch + ch];
    float c1 = conv_state[1 * conv_ch + ch];
    float c2 = conv_state[2 * conv_ch + ch];

    for (int t = 0; t < B; ++t) {
        float cur = qkv_batch[(size_t)t * conv_ch + ch];
        float y   = c0 * w0 + c1 * w1 + c2 * w2 + cur * w3;
        c0 = c1; c1 = c2; c2 = cur;
        float v = y / (1.0f + expf(-y));

        if (head < 2 * n_k) {
            s_buf[d] = v;
            float sq = warp_reduce_sum(v * v);
            if ((d & 31) == 0) s_red[d >> 5] = sq;
            __syncthreads();
            if (d < 32) {
                float tot = (d < 4) ? s_red[d] : 0.0f;
                tot = warp_reduce_sum(tot);
                if (d == 0) s_red[0] = 1.0f / fmaxf(sqrtf(tot), eps);
            }
            __syncthreads();
            v = s_buf[d] * s_red[0];
            // Prevent Warp 0 from overwriting `s_red[0]` on iteration `t + 1` before Warps 1..3 read it!
            __syncthreads();
        }
        conv_out_batch[(size_t)t * conv_ch + ch] = v;
    }

    conv_state[0 * conv_ch + ch] = c0;
    conv_state[1 * conv_ch + ch] = c1;
    conv_state[2 * conv_ch + ch] = c2;
}

// Register-resident batched GDN step: holds all 128 FP16 state elements (64 half2 regs)
// per thread across the ENTIRE B-token chunk -> B x less DRAM traffic!
// Grid: (n_v=32, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void gdn_step_norm_gated_batch(
    const float* __restrict__ conv_out_batch,
    const float* __restrict__ z_batch,
    const float* __restrict__ decay_batch,
    const float* __restrict__ beta_batch,
    const float* __restrict__ ssm_norm,
    __half* __restrict__ ssm_state,
    float* __restrict__ norm_gated_batch,
    int n_k,
    int n_v,
    int s_dim,
    int conv_ch,
    int d_inner,
    int B,
    float eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    int h = blockIdx.x;
    int r = threadIdx.x;
    int qk_dim = n_k * s_dim;
    int kh_idx = h % n_k;
    float q_scale = rsqrtf((float)s_dim);
    float norm_w  = ssm_norm[r];

    __half* S_h = ssm_state + (size_t)h * (size_t)(s_dim * s_dim);

    // Load 128 state values into 64 half2 registers ONCE!
    __half2 s_reg[64];
    #pragma unroll
    for (int c2 = 0; c2 < 64; ++c2) {
        s_reg[c2] = __halves2half2(S_h[(2 * c2) * s_dim + r], S_h[(2 * c2 + 1) * s_dim + r]);
    }

    for (int t = 0; t < B; ++t) {
        const float* co = conv_out_batch + (size_t)t * conv_ch;
        s_q[r] = co[kh_idx * s_dim + r] * q_scale;
        s_k[r] = co[qk_dim + kh_idx * s_dim + r];
        __syncthreads();

        float vh    = co[2 * qk_dim + h * s_dim + r];
        float decay = decay_batch[(size_t)t * n_v + h];
        float bh    = beta_batch[(size_t)t * n_v + h];

        float sk = 0.0f;
        #pragma unroll
        for (int c2 = 0; c2 < 64; ++c2) {
            float2 sv = __half22float2(s_reg[c2]);
            sk += (sv.x * decay) * s_k[2 * c2] + (sv.y * decay) * s_k[2 * c2 + 1];
        }

        float delta = (vh - sk) * bh;
        float oq = 0.0f;
        #pragma unroll
        for (int c2 = 0; c2 < 64; ++c2) {
            float2 sv = __half22float2(s_reg[c2]);
            float v0 = sv.x * decay + s_k[2 * c2]     * delta;
            float v1 = sv.y * decay + s_k[2 * c2 + 1] * delta;
            s_reg[c2] = __floats2half2_rn(v0, v1);
            oq += v0 * s_q[2 * c2] + v1 * s_q[2 * c2 + 1];
        }

        float ss = warp_reduce_sum(oq * oq);
        if ((r & 31) == 0) s_red[r >> 5] = ss;
        __syncthreads();
        if (r < 32) {
            float tot = (r < 4) ? s_red[r] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (r == 0) s_red[0] = rsqrtf(tot / (float)s_dim + eps);
        }
        __syncthreads();

        float normed = oq * s_red[0] * norm_w;
        float zv = z_batch[(size_t)t * d_inner + h * s_dim + r];
        norm_gated_batch[(size_t)t * d_inner + h * s_dim + r] = (zv / (1.0f + expf(-zv))) * normed;
    }

    // Write final state back ONCE!
    #pragma unroll
    for (int c2 = 0; c2 < 64; ++c2) {
        S_h[(2 * c2)     * s_dim + r] = __low2half(s_reg[c2]);
        S_h[(2 * c2 + 1) * s_dim + r] = __high2half(s_reg[c2]);
    }
}

// Grid: (n_heads + n_kv_heads, B, 1), Block: (256, 1, 1)
extern "C" __global__ void full_qk_norm_rope_kv_q8_batch(
    const float* __restrict__ q_full_batch,
    const float* __restrict__ k_batch,
    const float* __restrict__ v_batch,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ rope_freqs,
    float* __restrict__ q_out_batch,
    float* __restrict__ q_gate_batch,
    int8_t* __restrict__ k_cache_q8,
    int8_t* __restrict__ v_cache_q8,
    __half* __restrict__ k_scales,
    __half* __restrict__ v_scales,
    int start_pos,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dim,
    float eps
) {
    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    int bid = blockIdx.x;
    int t   = blockIdx.y;
    int pos = start_pos + t;
    int d   = threadIdx.x;
    if (d >= head_dim) return;

    int q_dim    = n_heads * head_dim;
    int kv_dim   = n_kv_heads * head_dim;
    int half_rot = rope_dim >> 1;

    if (bid < n_heads) {
        int h = bid;
        const float* q_full = q_full_batch + (size_t)t * (q_dim * 2);
        float qv = q_full[h * (2 * head_dim) + d];
        float gv = q_full[h * (2 * head_dim) + head_dim + d];
        q_gate_batch[(size_t)t * q_dim + h * head_dim + d] = gv;

        float ss = warp_reduce_sum(qv * qv);
        if ((d & 31) == 0) s_red[d >> 5] = ss;
        __syncthreads();
        if (d < 32) {
            float tot = (d < (head_dim >> 5)) ? s_red[d] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (d == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[d] = qv * s_red[0] * q_norm[d];
        __syncthreads();

        float out_v = s_vec[d];
        if (d < half_rot) {
            float angle = (float)pos * rope_freqs[d];
            float c, s; __sincosf(angle, &s, &c);
            out_v = s_vec[d] * c - s_vec[d + half_rot] * s;
        } else if (d < rope_dim) {
            int i = d - half_rot;
            float angle = (float)pos * rope_freqs[i];
            float c, s; __sincosf(angle, &s, &c);
            out_v = s_vec[i] * s + s_vec[d] * c;
        }
        q_out_batch[(size_t)t * q_dim + h * head_dim + d] = out_v;
    } else {
        int kv_h = bid - n_heads;
        float kv = k_batch[(size_t)t * kv_dim + kv_h * head_dim + d];
        float ss = warp_reduce_sum(kv * kv);
        if ((d & 31) == 0) s_red[d >> 5] = ss;
        __syncthreads();
        if (d < 32) {
            float tot = (d < (head_dim >> 5)) ? s_red[d] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (d == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        s_vec[d] = kv * s_red[0] * k_norm[d];
        __syncthreads();

        float k_rot = s_vec[d];
        if (d < half_rot) {
            float angle = (float)pos * rope_freqs[d];
            float c, s; __sincosf(angle, &s, &c);
            k_rot = s_vec[d] * c - s_vec[d + half_rot] * s;
        } else if (d < rope_dim) {
            int i = d - half_rot;
            float angle = (float)pos * rope_freqs[i];
            float c, s; __sincosf(angle, &s, &c);
            k_rot = s_vec[i] * s + s_vec[d] * c;
        }

        float kmax = warp_reduce_max(fabsf(k_rot));
        if ((d & 31) == 0) s_red[d >> 5] = kmax;
        __syncthreads();
        if (d < 32) {
            float m = (d < (head_dim >> 5)) ? s_red[d] : 0.0f;
            m = warp_reduce_max(m);
            if (d == 0) s_red[0] = m / 127.0f;
        }
        __syncthreads();
        float ks = s_red[0];
        // Ensure every warp has read `ks` before Warp 0 reuses `s_red` for V quantization.
        __syncthreads();
        float k_inv = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        int qk = max(-127, min(127, __float2int_rn(k_rot * k_inv)));
        k_cache_q8[(size_t)pos * kv_dim + kv_h * head_dim + d] = (int8_t)qk;
        if (d == 0) k_scales[(size_t)pos * n_kv_heads + kv_h] = __float2half(ks);

        float vv = v_batch[(size_t)t * kv_dim + kv_h * head_dim + d];
        float vmax = warp_reduce_max(fabsf(vv));
        if ((d & 31) == 0) s_red[d >> 5] = vmax;
        __syncthreads();
        if (d < 32) {
            float m = (d < (head_dim >> 5)) ? s_red[d] : 0.0f;
            m = warp_reduce_max(m);
            if (d == 0) s_red[0] = m / 127.0f;
        }
        __syncthreads();
        float vs = s_red[0];
        float v_inv = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
        int qv_i = max(-127, min(127, __float2int_rn(vv * v_inv)));
        v_cache_q8[(size_t)pos * kv_dim + kv_h * head_dim + d] = (int8_t)qv_i;
        if (d == 0) v_scales[(size_t)pos * n_kv_heads + kv_h] = __float2half(vs);
    }
}

// Fast Causal Prefill FlashAttention (head_dim = 256, 4 warps/block, zero inner __syncthreads!)
// Grid: (n_heads=16, B, 1), Block: (128, 1, 1)
extern "C" __global__ void full_attn_gqa_prefill_q8(
    const float* __restrict__ q_batch,
    const float* __restrict__ q_gate_batch,
    const int8_t* __restrict__ k_cache_q8,
    const int8_t* __restrict__ v_cache_q8,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    float* __restrict__ attn_out_batch,
    int start_pos,
    int n_heads,
    int n_kv_heads
) {
    __shared__ float s_wmax[4];
    __shared__ float s_wsum[4];
    __shared__ float s_wout[4 * 256];

    int h       = blockIdx.x;
    int bt      = blockIdx.y;
    int seq_len = start_pos + bt + 1;
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int d_base  = lane * 8;

    int q_dim      = n_heads * 256;
    int kv_dim     = n_kv_heads * 256;
    int kv_h       = h / (n_heads / n_kv_heads);
    float inv_sqrt = rsqrtf(256.0f);

    const float* qh = q_batch + (size_t)bt * q_dim + h * 256 + d_base;
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qh[i];

    float w_max = -1e30f;
    float w_sum = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int t = warp_id; t < seq_len; t += 4) {
        size_t off = (size_t)t * kv_dim + kv_h * 256 + d_base;
        uint2 kpack = *(const uint2*)(k_cache_q8 + off);
        const int8_t* kp = (const int8_t*)&kpack;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dot += qv[i] * (float)kp[i];
        dot = warp_reduce_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0);

        float ks = __half2float(k_scales[(size_t)t * n_kv_heads + kv_h]);
        float s  = dot * ks * inv_sqrt;

        float new_max = fmaxf(w_max, s);
        float alpha   = expf(w_max - new_max);
        float p       = expf(s - new_max);
        float vs      = __half2float(v_scales[(size_t)t * n_kv_heads + kv_h]);
        float p_vs    = p * vs;

        uint2 vpack = *(const uint2*)(v_cache_q8 + off);
        const int8_t* vp = (const int8_t*)&vpack;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + p_vs * (float)vp[i];
        }
        w_sum = w_sum * alpha + p;
        w_max = new_max;
    }

    if (lane == 0) {
        s_wmax[warp_id] = w_max;
        s_wsum[warp_id] = w_sum;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_wout[warp_id * 256 + d_base + i] = acc[i];
    }
    __syncthreads();

    float b_max = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    float f0 = (s_wsum[0] > 0.0f) ? expf(s_wmax[0] - b_max) : 0.0f;
    float f1 = (s_wsum[1] > 0.0f) ? expf(s_wmax[1] - b_max) : 0.0f;
    float f2 = (s_wsum[2] > 0.0f) ? expf(s_wmax[2] - b_max) : 0.0f;
    float f3 = (s_wsum[3] > 0.0f) ? expf(s_wmax[3] - b_max) : 0.0f;
    float inv_sum = 1.0f / fmaxf(s_wsum[0] * f0 + s_wsum[1] * f1 + s_wsum[2] * f2 + s_wsum[3] * f3, 1e-12f);

    const float* gh = q_gate_batch + (size_t)bt * q_dim + h * 256;
    float* oh       = attn_out_batch + (size_t)bt * q_dim + h * 256;
    for (int d = threadIdx.x; d < 256; d += 128) {
        float ov = (s_wout[0 * 256 + d] * f0
                  + s_wout[1 * 256 + d] * f1
                  + s_wout[2 * 256 + d] * f2
                  + s_wout[3 * 256 + d] * f3) * inv_sum;
        float gv = gh[d];
        oh[d] = ov / (1.0f + expf(-gv));
    }
}

extern "C" __global__ void router_topk_softmax_batch(
    const float* __restrict__ logits_batch,
    uint32_t* __restrict__ top_ids_batch,
    float* __restrict__ top_weights_batch,
    int n_experts,
    int k
) {
    __shared__ float s_probs[256];
    __shared__ float s_red[8];

    int t   = blockIdx.y;
    int tid = threadIdx.x;
    const float* logits = logits_batch + (size_t)t * n_experts;
    float v = (tid < n_experts) ? logits[tid] : -1e30f;

    float mx = warp_reduce_max(v);
    if ((tid & 31) == 0) s_red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < 8) ? s_red[tid] : -1e30f;
        m = warp_reduce_max(m);
        if (tid == 0) s_red[0] = m;
    }
    __syncthreads();
    float max_v = s_red[0];
    // Prevent Warp 0 from overwriting `s_red[0]` with `sm` before Warps 1..7 read `max_v`!
    __syncthreads();

    float e  = (tid < n_experts) ? expf(v - max_v) : 0.0f;
    float sm = warp_reduce_sum(e);
    if ((tid & 31) == 0) s_red[tid >> 5] = sm;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 8) ? s_red[tid] : 0.0f;
        s = warp_reduce_sum(s);
        if (tid == 0) s_red[0] = 1.0f / fmaxf(s, 1e-12f);
    }
    __syncthreads();

    if (tid < n_experts) s_probs[tid] = e * s_red[0];
    __syncthreads();

    if (tid == 0) {
        uint32_t* ids = top_ids_batch + (size_t)t * k;
        float* wts    = top_weights_batch + (size_t)t * k;
        float top_sum = 0.0f;
        for (int s = 0; s < k; ++s) {
            int best_i = 0;
            float best_p = -1.0f;
            for (int i = 0; i < n_experts; ++i) {
                float p = s_probs[i];
                if (p > best_p) {
                    best_p = p;
                    best_i = i;
                }
            }
            ids[s] = (uint32_t)best_i;
            wts[s] = best_p;
            top_sum += best_p;
            s_probs[best_i] = -2.0f;
        }
        float inv = 1.0f / fmaxf(top_sum, 1e-12f);
        for (int s = 0; s < k; ++s) wts[s] *= inv;
    }
}

// ============================================================================
// Hybrid GPU-Cached Expert Prefill Kernels (indexed token scatter/gather!)
//   1. fused_q4_k_gate_up_swiglu_indexed: loads W_gate & W_up ONCE per BT=8 tokens
//   2. gemm_{q4_k,q5_k,q6_k}_weighted_scatter_add: loads W_down ONCE per BT=8 tokens
//      and scatters `weight * y` directly into `x_batch[tok_idx[ti] * hidden + row]`
// ============================================================================

extern "C" __global__ void fused_q4_k_gate_up_swiglu_indexed(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const BlockQ8_1* __restrict__ x_q8_batch,
    const uint32_t* __restrict__ tok_indices,
    float* __restrict__ act_out, // [m, rows]
    int cols,
    int rows,
    int m
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    int t_base  = blockIdx.y * 8;
    if (row >= rows) return;

    int bt = min(8, m - t_base);
    int n_blocks = cols >> 8;
    int q8_stride = cols >> 5; // blocks of 32 per token
    size_t row_bytes = (size_t)n_blocks * 144;
    const uint8_t* wg_row = W_gate + (size_t)row * row_bytes;
    const uint8_t* wu_row = W_up   + (size_t)row * row_bytes;

    int chunk = lane >> 3;      // 0..3
    int l4    = (lane & 7) * 4; // 0,4..28
    int is    = chunk * 2;
    bool is_l0 = ((lane & 7) == 0);

    uint32_t tids[8];
    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        tids[ti] = (ti < bt) ? tok_indices[t_base + ti] : 0u;
    }

    float sg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float su[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* bg = wg_row + (size_t)b * 144;
        const uint8_t* bu = wu_row + (size_t)b * 144;
        float dg = load_f16_le(bg), dming = load_f16_le(bg + 2);
        float du = load_f16_le(bu), dminu = load_f16_le(bu + 2);
        uint8_t scg1, mg1, scg2, mg2, scu1, mu1, scu2, mu2;
        get_scale_min_k4(is,     bg + 4, scg1, mg1);
        get_scale_min_k4(is + 1, bg + 4, scg2, mg2);
        get_scale_min_k4(is,     bu + 4, scu1, mu1);
        get_scale_min_k4(is + 1, bu + 4, scu2, mu2);

        uint32_t qgb = *(const uint32_t*)(bg + 16 + chunk * 32 + l4);
        uint32_t qub = *(const uint32_t*)(bu + 16 + chunk * 32 + l4);
        int qg_lo = (int)(qgb & 0x0F0F0F0Fu), qg_hi = (int)((qgb >> 4) & 0x0F0F0F0Fu);
        int qu_lo = (int)(qub & 0x0F0F0F0Fu), qu_hi = (int)((qub >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            if (ti < bt) {
                const BlockQ8_1* xb0 = x_q8_batch + (size_t)tids[ti] * q8_stride + b * 8 + chunk * 2;
                const BlockQ8_1* xb1 = xb0 + 1;
                int x0 = *(const int*)(xb0->qs + l4);
                int x1 = *(const int*)(xb1->qs + l4);
                float2 ds0 = __half22float2(xb0->ds);
                float2 ds1 = __half22float2(xb1->ds);

                float vg = dg * ((float)scg1 * ds0.x * (float)__dp4a(qg_lo, x0, 0)
                               + (float)scg2 * ds1.x * (float)__dp4a(qg_hi, x1, 0));
                float vu = du * ((float)scu1 * ds0.x * (float)__dp4a(qu_lo, x0, 0)
                               + (float)scu2 * ds1.x * (float)__dp4a(qu_hi, x1, 0));
                if (is_l0) {
                    vg -= dming * ((float)mg1 * ds0.y + (float)mg2 * ds1.y);
                    vu -= dminu * ((float)mu1 * ds0.y + (float)mu2 * ds1.y);
                }
                sg[ti] += vg;
                su[ti] += vu;
            }
        }
    }

    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < bt) {
            float g = warp_reduce_sum(sg[ti]);
            float u = warp_reduce_sum(su[ti]);
            if (lane == 0) {
                act_out[(size_t)(t_base + ti) * rows + row] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
}

extern "C" __global__ void gemm_q5_k_weighted_scatter_add(
    const uint8_t* __restrict__ W,
    const BlockQ8_1* __restrict__ act_q8, // [m, cols/32]
    const uint32_t* __restrict__ tok_indices,
    const float* __restrict__ tok_weights,
    float* __restrict__ x_batch,          // [B, rows]
    int cols,
    int rows,
    int m
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    int t_base  = blockIdx.y * 8;
    if (row >= rows) return;

    int bt = min(8, m - t_base);
    int n_blocks  = cols >> 8;
    int q8_stride = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 176;
    const uint8_t* wrow = W + (size_t)row * row_bytes;

    int chunk = lane >> 3;
    int l4    = (lane & 7) * 4;
    int is    = chunk * 2;
    int sh1   = 2 * chunk;
    int sh2   = 2 * chunk + 1;
    bool is_l0 = ((lane & 7) == 0);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 176;
        float d = load_f16_le(blk), dmin = load_f16_le(blk + 2);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(is,     blk + 4, sc1, m1);
        get_scale_min_k4(is + 1, blk + 4, sc2, m2);

        uint32_t qh4 = *(const uint32_t*)(blk + 16 + l4);
        uint32_t q4b = *(const uint32_t*)(blk + 48 + chunk * 32 + l4);
        uint32_t h1 = ((qh4 >> sh1) & 0x01010101u) << 4;
        uint32_t h2 = ((qh4 >> sh2) & 0x01010101u) << 4;
        int q_lo = (int)((q4b & 0x0F0F0F0Fu) | h1);
        int q_hi = (int)(((q4b >> 4) & 0x0F0F0F0Fu) | h2);

        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            if (ti < bt) {
                const BlockQ8_1* xb0 = act_q8 + (size_t)(t_base + ti) * q8_stride + b * 8 + chunk * 2;
                const BlockQ8_1* xb1 = xb0 + 1;
                int x0 = *(const int*)(xb0->qs + l4);
                int x1 = *(const int*)(xb1->qs + l4);
                float2 ds0 = __half22float2(xb0->ds);
                float2 ds1 = __half22float2(xb1->ds);
                float val = d * ((float)sc1 * ds0.x * (float)__dp4a(q_lo, x0, 0)
                               + (float)sc2 * ds1.x * (float)__dp4a(q_hi, x1, 0));
                if (is_l0) {
                    val -= dmin * ((float)m1 * ds0.y + (float)m2 * ds1.y);
                }
                acc[ti] += val;
            }
        }
    }

    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < bt) {
            float s = warp_reduce_sum(acc[ti]);
            if (lane == 0) {
                uint32_t tid = tok_indices[t_base + ti];
                float wt     = tok_weights[t_base + ti];
                x_batch[(size_t)tid * rows + row] += wt * s;
            }
        }
    }
}

extern "C" __global__ void gemm_q4_k_weighted_scatter_add(
    const uint8_t* __restrict__ W,
    const BlockQ8_1* __restrict__ act_q8,
    const uint32_t* __restrict__ tok_indices,
    const float* __restrict__ tok_weights,
    float* __restrict__ x_batch,
    int cols,
    int rows,
    int m
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    int t_base  = blockIdx.y * 8;
    if (row >= rows) return;

    int bt = min(8, m - t_base);
    int n_blocks  = cols >> 8;
    int q8_stride = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 144;
    const uint8_t* wrow = W + (size_t)row * row_bytes;

    int chunk = lane >> 3;
    int l4    = (lane & 7) * 4;
    int is    = chunk * 2;
    bool is_l0 = ((lane & 7) == 0);

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = wrow + (size_t)b * 144;
        float d = load_f16_le(blk), dmin = load_f16_le(blk + 2);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(is,     blk + 4, sc1, m1);
        get_scale_min_k4(is + 1, blk + 4, sc2, m2);

        uint32_t q4b = *(const uint32_t*)(blk + 16 + chunk * 32 + l4);
        int q_lo = (int)(q4b & 0x0F0F0F0Fu);
        int q_hi = (int)((q4b >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            if (ti < bt) {
                const BlockQ8_1* xb0 = act_q8 + (size_t)(t_base + ti) * q8_stride + b * 8 + chunk * 2;
                const BlockQ8_1* xb1 = xb0 + 1;
                int x0 = *(const int*)(xb0->qs + l4);
                int x1 = *(const int*)(xb1->qs + l4);
                float2 ds0 = __half22float2(xb0->ds);
                float2 ds1 = __half22float2(xb1->ds);
                float val = d * ((float)sc1 * ds0.x * (float)__dp4a(q_lo, x0, 0)
                               + (float)sc2 * ds1.x * (float)__dp4a(q_hi, x1, 0));
                if (is_l0) {
                    val -= dmin * ((float)m1 * ds0.y + (float)m2 * ds1.y);
                }
                acc[ti] += val;
            }
        }
    }

    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < bt) {
            float s = warp_reduce_sum(acc[ti]);
            if (lane == 0) {
                uint32_t tid = tok_indices[t_base + ti];
                float wt     = tok_weights[t_base + ti];
                x_batch[(size_t)tid * rows + row] += wt * s;
            }
        }
    }
}

extern "C" __global__ void gemm_q6_k_weighted_scatter_add(
    const uint8_t* __restrict__ W,
    const float* __restrict__ act_f32, // [m, cols]
    const uint32_t* __restrict__ tok_indices,
    const float* __restrict__ tok_weights,
    float* __restrict__ x_batch,
    int cols,
    int rows,
    int m
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    int t_base  = blockIdx.y * 8;
    if (row >= rows) return;

    int bt = min(8, m - t_base);
    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 210;
    const uint8_t* wrow = W + (size_t)row * row_bytes;
    int is = lane >> 4;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk   = wrow + (size_t)b * 210;
        const uint8_t* ql    = blk;
        const uint8_t* qh    = blk + 128;
        const int8_t* scales = (const int8_t*)(blk + 192);
        float d              = load_f16_le(blk + 208);

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql_h = ql + half * 64;
            const uint8_t* qh_h = qh + half * 32;
            const int8_t* sc_h  = scales + half * 8;
            uint8_t ql0 = ql_h[lane], ql1 = ql_h[lane + 32], qhb = qh_h[lane];
            float w1 = d * (float)sc_h[is + 0] * (float)((int)((ql0 & 0x0F) | (((qhb >> 0) & 3) << 4)) - 32);
            float w2 = d * (float)sc_h[is + 2] * (float)((int)((ql1 & 0x0F) | (((qhb >> 2) & 3) << 4)) - 32);
            float w3 = d * (float)sc_h[is + 4] * (float)((int)((ql0 >> 4)   | (((qhb >> 4) & 3) << 4)) - 32);
            float w4 = d * (float)sc_h[is + 6] * (float)((int)((ql1 >> 4)   | (((qhb >> 6) & 3) << 4)) - 32);

            #pragma unroll
            for (int ti = 0; ti < 8; ++ti) {
                if (ti < bt) {
                    const float* xh = act_f32 + (size_t)(t_base + ti) * cols + (b << 8) + half * 128;
                    acc[ti] += w1 * xh[lane] + w2 * xh[lane + 32] + w3 * xh[lane + 64] + w4 * xh[lane + 96];
                }
            }
        }
    }

    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < bt) {
            float s = warp_reduce_sum(acc[ti]);
            if (lane == 0) {
                uint32_t tid = tok_indices[t_base + ti];
                float wt     = tok_weights[t_base + ti];
                x_batch[(size_t)tid * rows + row] += wt * s;
            }
        }
    }
}

// ============================================================================
// Batched Q6_K LM Head GEMM (reads 416 MiB Q6_K ONCE for B <= 8 verify tokens!)
// Grid: ((rows + 3) / 4, 1, 1), Block: (128, 1, 1)
// ============================================================================

extern "C" __global__ void gemm_q6_k_batch(
    const uint8_t* __restrict__ W,
    const float* __restrict__ x_batch, // [B, cols] (B <= 8)
    float* __restrict__ y_batch,       // [B, rows]
    int cols,
    int rows,
    int B
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= rows) return;

    int n_blocks = cols >> 8;
    size_t row_bytes = (size_t)n_blocks * 210;
    const uint8_t* wrow = W + (size_t)row * row_bytes;
    int is = lane >> 4;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk   = wrow + (size_t)b * 210;
        const uint8_t* ql    = blk;
        const uint8_t* qh    = blk + 128;
        const int8_t* scales = (const int8_t*)(blk + 192);
        float d              = load_f16_le(blk + 208);

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql_h = ql + half * 64;
            const uint8_t* qh_h = qh + half * 32;
            const int8_t* sc_h  = scales + half * 8;
            uint8_t ql0 = ql_h[lane], ql1 = ql_h[lane + 32], qhb = qh_h[lane];
            float w1 = d * (float)sc_h[is + 0] * (float)((int)((ql0 & 0x0F) | (((qhb >> 0) & 3) << 4)) - 32);
            float w2 = d * (float)sc_h[is + 2] * (float)((int)((ql1 & 0x0F) | (((qhb >> 2) & 3) << 4)) - 32);
            float w3 = d * (float)sc_h[is + 4] * (float)((int)((ql0 >> 4)   | (((qhb >> 4) & 3) << 4)) - 32);
            float w4 = d * (float)sc_h[is + 6] * (float)((int)((ql1 >> 4)   | (((qhb >> 6) & 3) << 4)) - 32);

            #pragma unroll
            for (int ti = 0; ti < 8; ++ti) {
                if (ti < B) {
                    const float* xh = x_batch + (size_t)ti * cols + (b << 8) + half * 128;
                    acc[ti] += w1 * xh[lane] + w2 * xh[lane + 32] + w3 * xh[lane + 64] + w4 * xh[lane + 96];
                }
            }
        }
    }

    #pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        if (ti < B) {
            float s = warp_reduce_sum(acc[ti]);
            if (lane == 0) {
                y_batch[(size_t)ti * rows + row] = s;
            }
        }
    }
}

// ============================================================================
// GDN Speculative Verify Kernels (write per-step snapshots into snap_slot[t]
// for instant 0.1ms rollback on draft rejection!)
// ============================================================================

extern "C" __global__ void gdn_conv1d_silu_l2_verify(
    const float* __restrict__ qkv_batch,
    const float* __restrict__ conv_weight,
    float* __restrict__ conv_state,       // live state [3, conv_ch]
    float* __restrict__ conv_snaps,       // [B, 3, conv_ch]
    float* __restrict__ conv_out_batch,
    int conv_ch,
    int n_k,
    int s_dim,
    int k_sz,
    int B,
    float eps
) {
    __shared__ float s_buf[128];
    __shared__ float s_red[4];

    int head = blockIdx.x;
    int d    = threadIdx.x;
    int ch   = head * s_dim + d;
    if (ch >= conv_ch) return;

    const float* w = conv_weight + (size_t)ch * k_sz;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float c0 = conv_state[0 * conv_ch + ch];
    float c1 = conv_state[1 * conv_ch + ch];
    float c2 = conv_state[2 * conv_ch + ch];
    size_t snap_stride = (size_t)3 * conv_ch;

    for (int t = 0; t < B; ++t) {
        float cur = qkv_batch[(size_t)t * conv_ch + ch];
        float y   = c0 * w0 + c1 * w1 + c2 * w2 + cur * w3;
        c0 = c1; c1 = c2; c2 = cur;

        float* sn = conv_snaps + (size_t)t * snap_stride;
        sn[0 * conv_ch + ch] = c0;
        sn[1 * conv_ch + ch] = c1;
        sn[2 * conv_ch + ch] = c2;

        float v = y / (1.0f + expf(-y));
        if (head < 2 * n_k) {
            s_buf[d] = v;
            float sq = warp_reduce_sum(v * v);
            if ((d & 31) == 0) s_red[d >> 5] = sq;
            __syncthreads();
            if (d < 32) {
                float tot = (d < 4) ? s_red[d] : 0.0f;
                tot = warp_reduce_sum(tot);
                if (d == 0) s_red[0] = 1.0f / fmaxf(sqrtf(tot), eps);
            }
            __syncthreads();
            v = s_buf[d] * s_red[0];
            // Prevent Warp 0 from overwriting `s_red[0]` on iteration `t + 1` before Warps 1..3 read it!
            __syncthreads();
        }
        conv_out_batch[(size_t)t * conv_ch + ch] = v;
    }

    conv_state[0 * conv_ch + ch] = c0;
    conv_state[1 * conv_ch + ch] = c1;
    conv_state[2 * conv_ch + ch] = c2;
}

extern "C" __global__ void gdn_step_norm_gated_verify(
    const float* __restrict__ conv_out_batch,
    const float* __restrict__ z_batch,
    const float* __restrict__ decay_batch,
    const float* __restrict__ beta_batch,
    const float* __restrict__ ssm_norm,
    __half* __restrict__ ssm_state,       // live state [n_v, 128, 128]
    __half* __restrict__ ssm_snaps,       // [B, n_v, 128, 128]
    float* __restrict__ norm_gated_batch,
    int n_k,
    int n_v,
    int s_dim,
    int conv_ch,
    int d_inner,
    int B,
    float eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    int h = blockIdx.x;
    int r = threadIdx.x;
    int qk_dim = n_k * s_dim;
    int kh_idx = h % n_k;
    float q_scale = rsqrtf((float)s_dim);
    float norm_w  = ssm_norm[r];

    size_t head_elems = (size_t)s_dim * s_dim;
    size_t snap_elems = (size_t)n_v * head_elems;
    __half* S_h = ssm_state + (size_t)h * head_elems;

    __half2 s_reg[64];
    #pragma unroll
    for (int c2 = 0; c2 < 64; ++c2) {
        s_reg[c2] = __halves2half2(S_h[(2 * c2) * s_dim + r], S_h[(2 * c2 + 1) * s_dim + r]);
    }

    for (int t = 0; t < B; ++t) {
        const float* co = conv_out_batch + (size_t)t * conv_ch;
        s_q[r] = co[kh_idx * s_dim + r] * q_scale;
        s_k[r] = co[qk_dim + kh_idx * s_dim + r];
        __syncthreads();

        float vh    = co[2 * qk_dim + h * s_dim + r];
        float decay = decay_batch[(size_t)t * n_v + h];
        float bh    = beta_batch[(size_t)t * n_v + h];

        float sk = 0.0f;
        #pragma unroll
        for (int c2 = 0; c2 < 64; ++c2) {
            float2 sv = __half22float2(s_reg[c2]);
            sk += (sv.x * decay) * s_k[2 * c2] + (sv.y * decay) * s_k[2 * c2 + 1];
        }

        float delta = (vh - sk) * bh;
        float oq = 0.0f;
        __half* S_snap = ssm_snaps + (size_t)t * snap_elems + (size_t)h * head_elems;
        #pragma unroll
        for (int c2 = 0; c2 < 64; ++c2) {
            float2 sv = __half22float2(s_reg[c2]);
            float v0 = sv.x * decay + s_k[2 * c2]     * delta;
            float v1 = sv.y * decay + s_k[2 * c2 + 1] * delta;
            __half2 hv = __floats2half2_rn(v0, v1);
            s_reg[c2] = hv;
            S_snap[(2 * c2)     * s_dim + r] = __low2half(hv);
            S_snap[(2 * c2 + 1) * s_dim + r] = __high2half(hv);
            oq += v0 * s_q[2 * c2] + v1 * s_q[2 * c2 + 1];
        }

        float ss = warp_reduce_sum(oq * oq);
        if ((r & 31) == 0) s_red[r >> 5] = ss;
        __syncthreads();
        if (r < 32) {
            float tot = (r < 4) ? s_red[r] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (r == 0) s_red[0] = rsqrtf(tot / (float)s_dim + eps);
        }
        __syncthreads();

        float normed = oq * s_red[0] * norm_w;
        float zv = z_batch[(size_t)t * d_inner + h * s_dim + r];
        norm_gated_batch[(size_t)t * d_inner + h * s_dim + r] = (zv / (1.0f + expf(-zv))) * normed;
    }

    #pragma unroll
    for (int c2 = 0; c2 < 64; ++c2) {
        S_h[(2 * c2)     * s_dim + r] = __low2half(s_reg[c2]);
        S_h[(2 * c2 + 1) * s_dim + r] = __high2half(s_reg[c2]);
    }
}

// Fast device-to-device restore of snapshot `snap_idx` back to live state
extern "C" __global__ void copy_bytes_d2d(
    const uint32_t* __restrict__ src,
    uint32_t* __restrict__ dst,
    int n_u32
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_u32) dst[i] = src[i];
}

// ============================================================================
// MoE Router: Softmax over 256 experts -> Top-K selection -> Renormalize
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ============================================================================

extern "C" __global__ void router_topk_softmax(
    const float* __restrict__ logits,
    uint32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    int n_experts,
    int k
) {
    __shared__ float s_probs[256];
    __shared__ float s_red[8];

    int tid = threadIdx.x;
    float v = (tid < n_experts) ? logits[tid] : -1e30f;

    // Max across block
    float mx = warp_reduce_max(v);
    if ((tid & 31) == 0) s_red[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < 8) ? s_red[tid] : -1e30f;
        m = warp_reduce_max(m);
        if (tid == 0) s_red[0] = m;
    }
    __syncthreads();
    float max_v = s_red[0];
    // Prevent Warp 0 from overwriting `s_red[0]` with `sm` before Warps 1..7 read `max_v`!
    __syncthreads();

    float e = (tid < n_experts) ? expf(v - max_v) : 0.0f;
    float sm = warp_reduce_sum(e);
    if ((tid & 31) == 0) s_red[tid >> 5] = sm;
    __syncthreads();
    if (tid < 32) {
        float s = (tid < 8) ? s_red[tid] : 0.0f;
        s = warp_reduce_sum(s);
        if (tid == 0) s_red[0] = 1.0f / fmaxf(s, 1e-12f);
    }
    __syncthreads();

    if (tid < n_experts) {
        s_probs[tid] = e * s_red[0];
    }
    __syncthreads();

    // Thread 0 selects top-k cleanly (256 * 8 = 2048 comparisons in shared mem = <1 us)
    if (tid == 0) {
        float top_sum = 0.0f;
        for (int s = 0; s < k; ++s) {
            int best_i = 0;
            float best_p = -1.0f;
            for (int i = 0; i < n_experts; ++i) {
                float p = s_probs[i];
                if (p > best_p) {
                    best_p = p;
                    best_i = i;
                }
            }
            top_ids[s] = (uint32_t)best_i;
            top_weights[s] = best_p;
            top_sum += best_p;
            s_probs[best_i] = -2.0f;
        }
        float inv = 1.0f / fmaxf(top_sum, 1e-12f);
        for (int s = 0; s < k; ++s) {
            top_weights[s] *= inv;
        }
    }
}
