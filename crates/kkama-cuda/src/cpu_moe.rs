#![allow(dead_code)]

use half::f16;
use kkama_core::quant::{
    BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, QK_K, dot_row_f32,
};
use rayon::prelude::*;

/// Quantized `Q8_K` activation block (256 elements) for fast integer VNNI/AVX2 matvecs.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; QK_K],
    pub bsums: [i16; 16], // 16-element partial sums for O(1) Q4_K min-term
}

impl Default for BlockQ8K {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0i8; QK_K],
            bsums: [0i16; 16],
        }
    }
}

/// Quantize an `f32` activation slice (length divisible by 256) into `Q8_K` blocks.
pub fn quantize_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    debug_assert_eq!(x.len() % QK_K, 0);
    debug_assert_eq!(out.len(), x.len() / QK_K);

    for (blk, xb) in out.iter_mut().zip(x.chunks_exact(QK_K)) {
        let mut amax = 0.0f32;
        for &v in xb {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if amax == 0.0 {
            blk.d = 0.0;
            blk.qs.fill(0);
            blk.bsums.fill(0);
            continue;
        }
        let d = amax / 127.0;
        let inv_d = 127.0 / amax;
        blk.d = d;
        for g in 0..16 {
            let mut bs = 0i32;
            let base = g * 16;
            for j in 0..16 {
                let q = (xb[base + j] * inv_d).round().clamp(-127.0, 127.0) as i8;
                blk.qs[base + j] = q;
                bs += q as i32;
            }
            blk.bsums[g] = bs as i16;
        }
    }
}

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Fast scalar fallback `Q4_K x Q8_K` dot product.
#[inline]
pub fn dot_q4_k_q8_k_scalar(row_bytes: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, yb) in row_bytes.chunks_exact(BLOCK_Q4_K_BYTES).zip(y.iter()) {
        let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin_w = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];

        let mut sum_min = 0i32;
        let mut sum_q = 0i32;
        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let bs1 = (yb.bsums[is * 2] as i32) + (yb.bsums[is * 2 + 1] as i32);
            let bs2 = (yb.bsums[(is + 1) * 2] as i32) + (yb.bsums[(is + 1) * 2 + 1] as i32);
            sum_min += (m1 as i32) * bs1 + (m2 as i32) * bs2;

            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let xq = &yb.qs[chunk * 64..(chunk + 1) * 64];
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                s1 += ((q[l] & 0x0F) as i32) * (xq[l] as i32);
                s2 += ((q[l] >> 4) as i32) * (xq[l + 32] as i32);
            }
            sum_q += (sc1 as i32) * s1 + (sc2 as i32) * s2;
        }
        sumf += yb.d * (d_w * (sum_q as f32) - dmin_w * (sum_min as f32));
    }
    sumf
}

/// Fast scalar fallback `Q5_K x Q8_K` dot product.
#[inline]
pub fn dot_q5_k_q8_k_scalar(row_bytes: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, yb) in row_bytes.chunks_exact(BLOCK_Q5_K_BYTES).zip(y.iter()) {
        let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin_w = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let mut sum_min = 0i32;
        let mut sum_q = 0i32;
        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let bs1 = (yb.bsums[is * 2] as i32) + (yb.bsums[is * 2 + 1] as i32);
            let bs2 = (yb.bsums[(is + 1) * 2] as i32) + (yb.bsums[(is + 1) * 2 + 1] as i32);
            sum_min += (m1 as i32) * bs1 + (m2 as i32) * bs2;

            let u1 = 1u8 << (2 * chunk);
            let u2 = 1u8 << (2 * chunk + 1);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let xq = &yb.qs[chunk * 64..(chunk + 1) * 64];
            let mut s1 = 0i32;
            let mut s2 = 0i32;
            for l in 0..32 {
                let q0 = (q[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let q1 = (q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                s1 += (q0 as i32) * (xq[l] as i32);
                s2 += (q1 as i32) * (xq[l + 32] as i32);
            }
            sum_q += (sc1 as i32) * s1 + (sc2 as i32) * s2;
        }
        sumf += yb.d * (d_w * (sum_q as f32) - dmin_w * (sum_min as f32));
    }
    sumf
}

/// Fast scalar fallback `Q6_K x Q8_K` dot product.
#[inline]
pub fn dot_q6_k_q8_k_scalar(row_bytes: &[u8], y: &[BlockQ8K]) -> f32 {
    let mut sumf = 0.0f32;
    for (blk, yb) in row_bytes.chunks_exact(BLOCK_Q6_K_BYTES).zip(y.iter()) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d_w = f16::from_le_bytes([blk[208], blk[209]]).to_f32();

        let mut isum = 0i32;
        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let yh = &yb.qs[half * 128..(half + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_h[l] & 0x0F) | (((qh_h[l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32;
                isum += (sc_h[is] as i8 as i32) * q1 * (yh[l] as i32)
                    + (sc_h[is + 2] as i8 as i32) * q2 * (yh[l + 32] as i32)
                    + (sc_h[is + 4] as i8 as i32) * q3 * (yh[l + 64] as i32)
                    + (sc_h[is + 6] as i8 as i32) * q4 * (yh[l + 96] as i32);
            }
        }
        sumf += yb.d * d_w * (isum as f32);
    }
    sumf
}

/// Zen 4 AVX-512 VNNI `Q4_K x Q8_K` dot product: 4 VNNI instructions per 256 weights!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q4_k_q8_k_avx512vnni(row_bytes: &[u8], y: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    unsafe {
        let mask_lo256 = _mm256_set1_epi8(0x0F);
        let mut sumf = 0.0f32;

        for (blk, yb) in row_bytes.chunks_exact(BLOCK_Q4_K_BYTES).zip(y.iter()) {
            let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin_w = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let xq_ptr = yb.qs.as_ptr();

            let mut sum_min = 0i32;
            let mut sum_q = 0i32;

            for chunk in 0..4 {
                let is = chunk * 2;
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let bs1 = (yb.bsums[is * 2] as i32) + (yb.bsums[is * 2 + 1] as i32);
                let bs2 = (yb.bsums[(is + 1) * 2] as i32) + (yb.bsums[(is + 1) * 2 + 1] as i32);
                sum_min += (m1 as i32) * bs1 + (m2 as i32) * bs2;

                let q256 = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q256, mask_lo256);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask_lo256);
                let q512 = _mm512_inserti64x4(_mm512_castsi256_si512(q_lo), q_hi, 1);

                let x512 = _mm512_loadu_si512(xq_ptr.add(chunk * 64) as *const __m512i);
                let prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, x512);

                let lo_v = _mm512_castsi512_si256(prod);
                let hi_v = _mm512_extracti64x4_epi64(prod, 1);
                let s1 = hsum_i32_256(lo_v);
                let s2 = hsum_i32_256(hi_v);
                sum_q += (sc1 as i32) * s1 + (sc2 as i32) * s2;
            }
            sumf += yb.d * (d_w * (sum_q as f32) - dmin_w * (sum_min as f32));
        }
        sumf
    }
}

/// AVX2 fallback `Q4_K x Q8_K` dot product using `_mm256_maddubs_epi16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4_k_q8_k_avx2(row_bytes: &[u8], y: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    unsafe {
        let mask_lo = _mm256_set1_epi8(0x0F);
        let ones16 = _mm256_set1_epi16(1);
        let mut sumf = 0.0f32;

        for (blk, yb) in row_bytes.chunks_exact(BLOCK_Q4_K_BYTES).zip(y.iter()) {
            let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin_w = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);
            let xq_ptr = yb.qs.as_ptr();

            let mut sum_min = 0i32;
            let mut sum_q = 0i32;

            for chunk in 0..4 {
                let is = chunk * 2;
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let bs1 = (yb.bsums[is * 2] as i32) + (yb.bsums[is * 2 + 1] as i32);
                let bs2 = (yb.bsums[(is + 1) * 2] as i32) + (yb.bsums[(is + 1) * 2 + 1] as i32);
                sum_min += (m1 as i32) * bs1 + (m2 as i32) * bs2;

                let q256 = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q256, mask_lo);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask_lo);

                let x_lo = _mm256_loadu_si256(xq_ptr.add(chunk * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(xq_ptr.add(chunk * 64 + 32) as *const __m256i);

                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones16);
                let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones16);
                sum_q += (sc1 as i32) * hsum_i32_256(p1) + (sc2 as i32) * hsum_i32_256(p2);
            }
            sumf += yb.d * (d_w * (sum_q as f32) - dmin_w * (sum_min as f32));
        }
        sumf
    }
}

/// Zen 4 AVX-512 VNNI `Q5_K x Q8_K` dot product: 4 VNNI instructions per 256 weights!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q5_k_q8_k_avx512vnni(row_bytes: &[u8], y: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    unsafe {
        let mask_lo256 = _mm256_set1_epi8(0x0F);
        let mask_bit0 = _mm256_set1_epi8(0x01);
        let mut sumf = 0.0f32;

        for (blk, yb) in row_bytes.chunks_exact(BLOCK_Q5_K_BYTES).zip(y.iter()) {
            let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin_w = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            let scales = &blk[4..16];
            let qh256 = _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i);
            let qs_ptr = blk.as_ptr().add(48);
            let xq_ptr = yb.qs.as_ptr();

            let mut sum_min = 0i32;
            let mut sum_q = 0i32;

            // Unroll 4 chunks of 64 elements with compile-time shift immediates
            macro_rules! do_chunk {
                ($chunk:expr, $sh1:expr, $sh2:expr) => {{
                    let is = $chunk * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let bs1 = (yb.bsums[is * 2] as i32) + (yb.bsums[is * 2 + 1] as i32);
                    let bs2 = (yb.bsums[(is + 1) * 2] as i32) + (yb.bsums[(is + 1) * 2 + 1] as i32);
                    sum_min += (m1 as i32) * bs1 + (m2 as i32) * bs2;

                    let q256 = _mm256_loadu_si256(qs_ptr.add($chunk * 32) as *const __m256i);
                    let h1 = _mm256_slli_epi16(
                        _mm256_and_si256(_mm256_srli_epi16(qh256, $sh1), mask_bit0),
                        4,
                    );
                    let h2 = _mm256_slli_epi16(
                        _mm256_and_si256(_mm256_srli_epi16(qh256, $sh2), mask_bit0),
                        4,
                    );
                    let q_lo = _mm256_or_si256(_mm256_and_si256(q256, mask_lo256), h1);
                    let q_hi = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask_lo256),
                        h2,
                    );
                    let q512 = _mm512_inserti64x4(_mm512_castsi256_si512(q_lo), q_hi, 1);
                    let x512 = _mm512_loadu_si512(xq_ptr.add($chunk * 64) as *const __m512i);
                    let prod = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, x512);

                    let lo_v = _mm512_castsi512_si256(prod);
                    let hi_v = _mm512_extracti64x4_epi64(prod, 1);
                    sum_q += (sc1 as i32) * hsum_i32_256(lo_v)
                        + (sc2 as i32) * hsum_i32_256(hi_v);
                }};
            }

            do_chunk!(0, 0, 1);
            do_chunk!(1, 2, 3);
            do_chunk!(2, 4, 5);
            do_chunk!(3, 6, 7);

            sumf += yb.d * (d_w * (sum_q as f32) - dmin_w * (sum_min as f32));
        }
        sumf
    }
}

/// AVX2 fallback `Q5_K x Q8_K` dot product.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q5_k_q8_k_avx2(row_bytes: &[u8], y: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    unsafe {
        let mask_lo = _mm256_set1_epi8(0x0F);
        let mask_bit0 = _mm256_set1_epi8(0x01);
        let ones16 = _mm256_set1_epi16(1);
        let mut sumf = 0.0f32;

        for (blk, yb) in row_bytes.chunks_exact(BLOCK_Q5_K_BYTES).zip(y.iter()) {
            let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin_w = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            let scales = &blk[4..16];
            let qh256 = _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i);
            let qs_ptr = blk.as_ptr().add(48);
            let xq_ptr = yb.qs.as_ptr();

            let mut sum_min = 0i32;
            let mut sum_q = 0i32;

            macro_rules! do_chunk {
                ($chunk:expr, $sh1:expr, $sh2:expr) => {{
                    let is = $chunk * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let bs1 = (yb.bsums[is * 2] as i32) + (yb.bsums[is * 2 + 1] as i32);
                    let bs2 = (yb.bsums[(is + 1) * 2] as i32) + (yb.bsums[(is + 1) * 2 + 1] as i32);
                    sum_min += (m1 as i32) * bs1 + (m2 as i32) * bs2;

                    let q256 = _mm256_loadu_si256(qs_ptr.add($chunk * 32) as *const __m256i);
                    let h1 = _mm256_slli_epi16(
                        _mm256_and_si256(_mm256_srli_epi16(qh256, $sh1), mask_bit0),
                        4,
                    );
                    let h2 = _mm256_slli_epi16(
                        _mm256_and_si256(_mm256_srli_epi16(qh256, $sh2), mask_bit0),
                        4,
                    );
                    let q_lo = _mm256_or_si256(_mm256_and_si256(q256, mask_lo), h1);
                    let q_hi = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask_lo),
                        h2,
                    );
                    let x_lo = _mm256_loadu_si256(xq_ptr.add($chunk * 64) as *const __m256i);
                    let x_hi = _mm256_loadu_si256(xq_ptr.add($chunk * 64 + 32) as *const __m256i);
                    let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones16);
                    let p2 = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones16);
                    sum_q += (sc1 as i32) * hsum_i32_256(p1) + (sc2 as i32) * hsum_i32_256(p2);
                }};
            }

            do_chunk!(0, 0, 1);
            do_chunk!(1, 2, 3);
            do_chunk!(2, 4, 5);
            do_chunk!(3, 6, 7);

            sumf += yb.d * (d_w * (sum_q as f32) - dmin_w * (sum_min as f32));
        }
        sumf
    }
}

/// 4-token unrolled Zen 4 AVX-512 VNNI `Q4_K x Q8_K` micro-GEMM:
/// Unpacks each 256-weight Q4_K block ONCE and computes 4 token dot products simultaneously!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q4_k_q8_k_4x_avx512vnni(
    row_bytes: &[u8],
    y0: &[BlockQ8K],
    y1: &[BlockQ8K],
    y2: &[BlockQ8K],
    y3: &[BlockQ8K],
) -> [f32; 4] {
    use std::arch::x86_64::*;

    unsafe {
        let mask_lo256 = _mm256_set1_epi8(0x0F);
        let zero = _mm512_setzero_si512();
        let mut sumf = [0.0f32; 4];

        for (bi, blk) in row_bytes.chunks_exact(BLOCK_Q4_K_BYTES).enumerate() {
            let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin_w = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            let scales = &blk[4..16];
            let qs_ptr = blk.as_ptr().add(16);

            let yb = [&y0[bi], &y1[bi], &y2[bi], &y3[bi]];
            let mut sum_min = [0i32; 4];
            let mut sum_q = [0i32; 4];

            for chunk in 0..4 {
                let is = chunk * 2;
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let sc1i = sc1 as i32;
                let sc2i = sc2 as i32;
                let m1i = m1 as i32;
                let m2i = m2 as i32;

                // Unpack Q4_K weight chunk ONCE into q512!
                let q256 = _mm256_loadu_si256(qs_ptr.add(chunk * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(q256, mask_lo256);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask_lo256);
                let q512 = _mm512_inserti64x4(_mm512_castsi256_si512(q_lo), q_hi, 1);

                for t in 0..4 {
                    let yt = yb[t];
                    let bs1 = (yt.bsums[is * 2] as i32) + (yt.bsums[is * 2 + 1] as i32);
                    let bs2 = (yt.bsums[(is + 1) * 2] as i32) + (yt.bsums[(is + 1) * 2 + 1] as i32);
                    sum_min[t] += m1i * bs1 + m2i * bs2;

                    let x512 = _mm512_loadu_si512(yt.qs.as_ptr().add(chunk * 64) as *const __m512i);
                    let prod = _mm512_dpbusd_epi32(zero, q512, x512);
                    let lo_v = _mm512_castsi512_si256(prod);
                    let hi_v = _mm512_extracti64x4_epi64(prod, 1);
                    sum_q[t] += sc1i * hsum_i32_256(lo_v) + sc2i * hsum_i32_256(hi_v);
                }
            }

            for t in 0..4 {
                sumf[t] += yb[t].d * (d_w * (sum_q[t] as f32) - dmin_w * (sum_min[t] as f32));
            }
        }
        sumf
    }
}

/// 4-token unrolled Zen 4 AVX-512 VNNI `Q5_K x Q8_K` micro-GEMM.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q5_k_q8_k_4x_avx512vnni(
    row_bytes: &[u8],
    y0: &[BlockQ8K],
    y1: &[BlockQ8K],
    y2: &[BlockQ8K],
    y3: &[BlockQ8K],
) -> [f32; 4] {
    use std::arch::x86_64::*;

    unsafe {
        let mask_lo256 = _mm256_set1_epi8(0x0F);
        let mask_bit0 = _mm256_set1_epi8(0x01);
        let zero = _mm512_setzero_si512();
        let mut sumf = [0.0f32; 4];

        for (bi, blk) in row_bytes.chunks_exact(BLOCK_Q5_K_BYTES).enumerate() {
            let d_w = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let dmin_w = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
            let scales = &blk[4..16];
            let qh256 = _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i);
            let qs_ptr = blk.as_ptr().add(48);

            let yb = [&y0[bi], &y1[bi], &y2[bi], &y3[bi]];
            let mut sum_min = [0i32; 4];
            let mut sum_q = [0i32; 4];

            macro_rules! do_chunk_4x {
                ($chunk:expr, $sh1:expr, $sh2:expr) => {{
                    let is = $chunk * 2;
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let sc1i = sc1 as i32;
                    let sc2i = sc2 as i32;
                    let m1i = m1 as i32;
                    let m2i = m2 as i32;

                    let q256 = _mm256_loadu_si256(qs_ptr.add($chunk * 32) as *const __m256i);
                    let h1 = _mm256_slli_epi16(
                        _mm256_and_si256(_mm256_srli_epi16(qh256, $sh1), mask_bit0),
                        4,
                    );
                    let h2 = _mm256_slli_epi16(
                        _mm256_and_si256(_mm256_srli_epi16(qh256, $sh2), mask_bit0),
                        4,
                    );
                    let q_lo = _mm256_or_si256(_mm256_and_si256(q256, mask_lo256), h1);
                    let q_hi = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(q256, 4), mask_lo256),
                        h2,
                    );
                    let q512 = _mm512_inserti64x4(_mm512_castsi256_si512(q_lo), q_hi, 1);

                    for t in 0..4 {
                        let yt = yb[t];
                        let bs1 = (yt.bsums[is * 2] as i32) + (yt.bsums[is * 2 + 1] as i32);
                        let bs2 =
                            (yt.bsums[(is + 1) * 2] as i32) + (yt.bsums[(is + 1) * 2 + 1] as i32);
                        sum_min[t] += m1i * bs1 + m2i * bs2;

                        let x512 =
                            _mm512_loadu_si512(yt.qs.as_ptr().add($chunk * 64) as *const __m512i);
                        let prod = _mm512_dpbusd_epi32(zero, q512, x512);
                        let lo_v = _mm512_castsi512_si256(prod);
                        let hi_v = _mm512_extracti64x4_epi64(prod, 1);
                        sum_q[t] += sc1i * hsum_i32_256(lo_v) + sc2i * hsum_i32_256(hi_v);
                    }
                }};
            }

            do_chunk_4x!(0, 0, 1);
            do_chunk_4x!(1, 2, 3);
            do_chunk_4x!(2, 4, 5);
            do_chunk_4x!(3, 6, 7);

            for t in 0..4 {
                sumf[t] += yb[t].d * (d_w * (sum_q[t] as f32) - dmin_w * (sum_min[t] as f32));
            }
        }
        sumf
    }
}

/// Zen 4 AVX-512 VNNI `Q6_K x Q8_K` dot product.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn dot_q6_k_q8_k_avx512vnni(row_bytes: &[u8], y: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    unsafe {
        let mask_lo4 = _mm256_set1_epi8(0x0F);
        let mask_hi2 = _mm256_set1_epi8(0x03);
        let mut sumf = 0.0f32;

        for (blk, yb) in row_bytes.chunks_exact(BLOCK_Q6_K_BYTES).zip(y.iter()) {
            let ql = blk.as_ptr();
            let qh = blk.as_ptr().add(128);
            let scales = &blk[192..208];
            let d_w = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
            let yq = yb.qs.as_ptr();

            let mut isum = 0i32;
            for half in 0..2 {
                let ql_h = ql.add(half * 64);
                let qh_h = qh.add(half * 32);
                let sc_h = &scales[half * 8..(half + 1) * 8];
                let yh = yq.add(half * 128);
                let bs_off = half * 8;

                let ql0 = _mm256_loadu_si256(ql_h as *const __m256i);
                let ql1 = _mm256_loadu_si256(ql_h.add(32) as *const __m256i);
                let qhb = _mm256_loadu_si256(qh_h as *const __m256i);

                let q1 = _mm256_or_si256(
                    _mm256_and_si256(ql0, mask_lo4),
                    _mm256_slli_epi16(_mm256_and_si256(qhb, mask_hi2), 4),
                );
                let q2 = _mm256_or_si256(
                    _mm256_and_si256(ql1, mask_lo4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 2), mask_hi2), 4),
                );
                let q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 4), mask_hi2), 4),
                );
                let q4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhb, 6), mask_hi2), 4),
                );

                let q12 = _mm512_inserti64x4(_mm512_castsi256_si512(q1), q2, 1);
                let q34 = _mm512_inserti64x4(_mm512_castsi256_si512(q3), q4, 1);
                let x12 = _mm512_loadu_si512(yh as *const __m512i);
                let x34 = _mm512_loadu_si512(yh.add(64) as *const __m512i);

                let p12 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q12, x12);
                let p34 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q34, x34);

                let mut lanes12 = [0i32; 16];
                let mut lanes34 = [0i32; 16];
                _mm512_storeu_si512(lanes12.as_mut_ptr() as *mut __m512i, p12);
                _mm512_storeu_si512(lanes34.as_mut_ptr() as *mut __m512i, p34);

                for g in 0..4 {
                    let d_a = lanes12[g * 4]
                        + lanes12[g * 4 + 1]
                        + lanes12[g * 4 + 2]
                        + lanes12[g * 4 + 3]
                        - 32 * (yb.bsums[bs_off + g] as i32);
                    let sc_a = sc_h[g] as i8 as i32;
                    isum += sc_a * d_a;

                    let d_b = lanes34[g * 4]
                        + lanes34[g * 4 + 1]
                        + lanes34[g * 4 + 2]
                        + lanes34[g * 4 + 3]
                        - 32 * (yb.bsums[bs_off + 4 + g] as i32);
                    let sc_b = sc_h[4 + g] as i8 as i32;
                    isum += sc_b * d_b;
                }
            }
            sumf += yb.d * d_w * (isum as f32);
        }
        sumf
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_i32_256(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let hi32 = _mm_shuffle_epi32(sum64, 0x01);
    let sum32 = _mm_add_epi32(sum64, hi32);
    _mm_cvtsi128_si32(sum32)
}

#[derive(Clone, Copy, Debug)]
pub enum SimdLevel {
    Avx512Vnni,
    Avx2,
    Scalar,
}

impl SimdLevel {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
                && is_x86_feature_detected!("avx512vnni")
            {
                return SimdLevel::Avx512Vnni;
            }
            if is_x86_feature_detected!("avx2") {
                return SimdLevel::Avx2;
            }
        }
        SimdLevel::Scalar
    }

    pub fn label(self) -> &'static str {
        match self {
            SimdLevel::Avx512Vnni => "AVX-512 VNNI",
            SimdLevel::Avx2 => "AVX2",
            SimdLevel::Scalar => "Scalar",
        }
    }
}

#[inline]
pub fn dot_quant_simd(
    ggml_type: u32,
    row_bytes: &[u8],
    x_f32: &[f32],
    x_q8k: &[BlockQ8K],
    simd: SimdLevel,
) -> f32 {
    match ggml_type {
        GGML_TYPE_Q4_K => match simd {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512Vnni => unsafe { dot_q4_k_q8_k_avx512vnni(row_bytes, x_q8k) },
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => unsafe { dot_q4_k_q8_k_avx2(row_bytes, x_q8k) },
            _ => dot_q4_k_q8_k_scalar(row_bytes, x_q8k),
        },
        GGML_TYPE_Q5_K => match simd {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512Vnni => unsafe { dot_q5_k_q8_k_avx512vnni(row_bytes, x_q8k) },
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => unsafe { dot_q5_k_q8_k_avx2(row_bytes, x_q8k) },
            _ => dot_q5_k_q8_k_scalar(row_bytes, x_q8k),
        },
        GGML_TYPE_Q6_K => match simd {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512Vnni => unsafe { dot_q6_k_q8_k_avx512vnni(row_bytes, x_q8k) },
            _ => dot_q6_k_q8_k_scalar(row_bytes, x_q8k),
        },
        _ => dot_row_f32(ggml_type, row_bytes, x_f32).expect("unsupported quant in cpu_moe"),
    }
}

/// Metadata for a 3D stacked routed-expert tensor living in host DDR5 mmap.
#[derive(Clone, Copy)]
pub struct HostExperts<'a> {
    pub bytes: &'a [u8],
    pub ggml_type: u32,
    pub cols: usize,
    pub rows: usize,
    pub row_bytes: usize,
    pub expert_bytes: usize,
}

impl<'a> HostExperts<'a> {
    #[inline]
    pub fn expert_bytes_slice(&self, exp_id: usize) -> &'a [u8] {
        let off = exp_id * self.expert_bytes;
        &self.bytes[off..off + self.expert_bytes]
    }
}

/// Reusable scratch buffers for zero-allocation DDR5 MoE execution across 40 layers.
pub struct CpuMoEWorkspace {
    pub simd: SimdLevel,
    x_q8k: Vec<BlockQ8K>,
    act_flat: Vec<f32>,               // [max_k * expert_ffn] flat contiguous for single-level par_chunks!
    act_q8k_bufs: Vec<Vec<BlockQ8K>>, // [max_k][expert_ffn / 256]
    // Reusable batch/verify scratch (eliminates per-layer heap allocs!)
    x_q8k_batch: Vec<BlockQ8K>,
    verify_tile_acts: Vec<f32>,
    verify_act_flat: Vec<f32>,
    verify_act_q8k: Vec<BlockQ8K>,
    verify_out_t: Vec<f32>,
}

impl CpuMoEWorkspace {
    pub fn new(hidden: usize, expert_ffn: usize, max_k: usize) -> Self {
        let n_blk_h = hidden / QK_K;
        let n_blk_f = expert_ffn / QK_K;
        Self {
            simd: SimdLevel::detect(),
            x_q8k: vec![BlockQ8K::default(); n_blk_h],
            act_flat: vec![0.0f32; max_k * expert_ffn],
            act_q8k_bufs: vec![vec![BlockQ8K::default(); n_blk_f]; max_k],
            x_q8k_batch: vec![BlockQ8K::default(); 128 * n_blk_h],
            verify_tile_acts: vec![0.0f32; 64 * expert_ffn],
            verify_act_flat: vec![0.0f32; 64 * expert_ffn],
            verify_act_q8k: vec![BlockQ8K::default(); 64 * n_blk_f],
            verify_out_t: vec![0.0f32; hidden * 8],
        }
    }

    /// Compute `out[hidden] = sum_{(exp_id, weight) in misses} weight * down(silu(gate(x)) * up(x))`
    /// using a flat single-barrier rayon dispatch across all physical CPU cores.
    pub fn run_experts_accum(
        &mut self,
        x_norm: &[f32],
        misses: &[(usize, f32)],
        gate_exps: HostExperts<'_>,
        up_exps: HostExperts<'_>,
        down_exps: HostExperts<'_>,
        out: &mut [f32],
    ) {
        out.fill(0.0);
        if misses.is_empty() {
            return;
        }

        let simd = self.simd;
        let hidden = x_norm.len();
        let exp_ffn = gate_exps.rows;
        let n_miss = misses.len();

        // 1. Quantize x_norm once into Q8_K (8 KB -> L1 cache)
        quantize_q8_k(x_norm, &mut self.x_q8k);
        let x_q8k = &self.x_q8k;

        // 2. Stage 1: Single flat par_chunks_mut across ALL `n_miss * exp_ffn` rows (1 rayon barrier!)
        const TILE: usize = 64;
        let tiles_per_exp = exp_ffn / TILE;
        debug_assert_eq!(exp_ffn % TILE, 0);
        let g_rb = gate_exps.row_bytes;
        let u_rb = up_exps.row_bytes;
        let g_ty = gate_exps.ggml_type;
        let u_ty = up_exps.ggml_type;

        self.act_flat[..n_miss * exp_ffn]
            .par_chunks_mut(TILE)
            .enumerate()
            .for_each(|(global_ti, chunk)| {
                let mi = global_ti / tiles_per_exp;
                let r0 = (global_ti % tiles_per_exp) * TILE;
                let exp_id = misses[mi].0;
                let g_exp = gate_exps.expert_bytes_slice(exp_id);
                let u_exp = up_exps.expert_bytes_slice(exp_id);
                for (j, slot) in chunk.iter_mut().enumerate() {
                    let r = r0 + j;
                    let gv = dot_quant_simd(
                        g_ty,
                        &g_exp[r * g_rb..(r + 1) * g_rb],
                        x_norm,
                        x_q8k,
                        simd,
                    );
                    let uv = dot_quant_simd(
                        u_ty,
                        &u_exp[r * u_rb..(r + 1) * u_rb],
                        x_norm,
                        x_q8k,
                        simd,
                    );
                    *slot = (gv / (1.0 + (-gv).exp())) * uv;
                }
            });

        // Quantize each miss expert's SwiGLU activation (`512` floats = 2 Q8_K blocks)
        for mi in 0..n_miss {
            let act_e = &self.act_flat[mi * exp_ffn..(mi + 1) * exp_ffn];
            quantize_q8_k(act_e, &mut self.act_q8k_bufs[mi]);
        }

        // 3. Stage 2: Down projection fused directly into `out[hidden]` (1 rayon barrier, zero alloc!)
        let act_flat_ref = &self.act_flat[..n_miss * exp_ffn];
        let act_q8k_ref = &self.act_q8k_bufs[..n_miss];
        let d_rb = down_exps.row_bytes;
        let d_ty = down_exps.ggml_type;

        // Stack-allocated array of up to 8 miss slices (0 heap allocations!)
        let mut exp_slices: [(&[u8], f32); 16] = [(&[], 0.0); 16];
        for (mi, &(eid, w)) in misses.iter().enumerate() {
            exp_slices[mi] = (down_exps.expert_bytes_slice(eid), w);
        }
        let active_slices = &exp_slices[..n_miss];

        out.par_chunks_mut(64)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let r0 = chunk_idx * 64;
                for (j, o) in out_chunk.iter_mut().enumerate() {
                    let r = r0 + j;
                    if r >= hidden {
                        break;
                    }
                    let mut acc = 0.0f32;
                    for (mi, &(d_exp, weight)) in active_slices.iter().enumerate() {
                        let act_e = &act_flat_ref[mi * exp_ffn..(mi + 1) * exp_ffn];
                        let v = dot_quant_simd(
                            d_ty,
                            &d_exp[r * d_rb..(r + 1) * d_rb],
                            act_e,
                            &act_q8k_ref[mi],
                            simd,
                        );
                        acc += weight * v;
                    }
                    *o = acc;
                }
            });
    }

    /// Expert-grouped batched MoE prefill for pre-partitioned cold DDR5 expert buckets.
    /// Uses 4-token unrolled AVX-512 VNNI micro-GEMM so each weight row is unpacked ONCE per 4 tokens!
    pub fn run_experts_buckets(
        &mut self,
        x_norm_batch: &[f32], // [B * hidden]
        buckets: &[(usize, Vec<(usize, f32)>)],
        b_len: usize,
        gate_exps: HostExperts<'_>,
        up_exps: HostExperts<'_>,
        down_exps: HostExperts<'_>,
        out_batch: &mut [f32], // [B * hidden]
    ) {
        let hidden = gate_exps.cols;
        let exp_ffn = gate_exps.rows;
        let total_out = b_len * hidden;
        if buckets.is_empty() {
            out_batch[..total_out].fill(0.0);
            return;
        }

        let simd = self.simd;
        let n_blk_h = hidden / QK_K;
        let n_blk_f = exp_ffn / QK_K;
        let need_xq = b_len * n_blk_h;
        if self.x_q8k_batch.len() < need_xq {
            self.x_q8k_batch.resize(need_xq, BlockQ8K::default());
        }

        // Fast row-parallel zero-alloc path for small batches (speculative verify, b_len <= 8).
        // Avoids thread starvation when only 4-10 cold experts exist across 12 CPU threads!
        if b_len <= 8 && exp_ffn % 64 == 0 {
            self.run_experts_buckets_small(
                x_norm_batch,
                buckets,
                b_len,
                gate_exps,
                up_exps,
                down_exps,
                out_batch,
            );
            return;
        }

        // 1. Quantize all B activation rows into Q8_K in parallel (reusing self.x_q8k_batch)
        let x_q8k_batch = &mut self.x_q8k_batch[..need_xq];
        x_q8k_batch
            .par_chunks_mut(n_blk_h)
            .enumerate()
            .for_each(|(t, q_row)| {
                quantize_q8_k(&x_norm_batch[t * hidden..(t + 1) * hidden], q_row);
            });
        let x_q8k_batch: &[BlockQ8K] = &self.x_q8k_batch[..need_xq];

        let g_rb = gate_exps.row_bytes;
        let u_rb = up_exps.row_bytes;
        let d_rb = down_exps.row_bytes;
        let g_ty = gate_exps.ggml_type;
        let u_ty = up_exps.ggml_type;
        let d_ty = down_exps.ggml_type;

        // 2. Parallelize over independent cold DDR5 experts (zero locks, 4x VNNI weight reuse!)
        let merged = buckets
            .par_iter()
            .fold(
                || vec![0.0f32; total_out],
                |mut local_out, (exp_id, tok_list)| {
                    let m = tok_list.len();
                    let g_exp = gate_exps.expert_bytes_slice(*exp_id);
                    let u_exp = up_exps.expert_bytes_slice(*exp_id);
                    let d_exp = down_exps.expert_bytes_slice(*exp_id);

                    // Stage 1: Gate + Up + SwiGLU (4-token unrolled AVX-512 VNNI when m >= 4)
                    let mut acts = vec![0.0f32; m * exp_ffn];
                    #[cfg(target_arch = "x86_64")]
                    let m4 = (m / 4) * 4;
                    for r in 0..exp_ffn {
                        let g_row = &g_exp[r * g_rb..(r + 1) * g_rb];
                        let u_row = &u_exp[r * u_rb..(r + 1) * u_rb];

                        #[cfg(target_arch = "x86_64")]
                        let mut ti = 0usize;
                        #[cfg(not(target_arch = "x86_64"))]
                        let ti = 0usize;

                        #[cfg(target_arch = "x86_64")]
                        if matches!(simd, SimdLevel::Avx512Vnni)
                            && g_ty == GGML_TYPE_Q4_K
                            && u_ty == GGML_TYPE_Q4_K
                        {
                            while ti < m4 {
                                let t0 = tok_list[ti].0;
                                let t1 = tok_list[ti + 1].0;
                                let t2 = tok_list[ti + 2].0;
                                let t3 = tok_list[ti + 3].0;
                                let xq0 = &x_q8k_batch[t0 * n_blk_h..(t0 + 1) * n_blk_h];
                                let xq1 = &x_q8k_batch[t1 * n_blk_h..(t1 + 1) * n_blk_h];
                                let xq2 = &x_q8k_batch[t2 * n_blk_h..(t2 + 1) * n_blk_h];
                                let xq3 = &x_q8k_batch[t3 * n_blk_h..(t3 + 1) * n_blk_h];
                                let gv = unsafe {
                                    dot_q4_k_q8_k_4x_avx512vnni(g_row, xq0, xq1, xq2, xq3)
                                };
                                let uv = unsafe {
                                    dot_q4_k_q8_k_4x_avx512vnni(u_row, xq0, xq1, xq2, xq3)
                                };
                                for k4 in 0..4 {
                                    let g = gv[k4];
                                    acts[(ti + k4) * exp_ffn + r] = (g / (1.0 + (-g).exp())) * uv[k4];
                                }
                                ti += 4;
                            }
                        }

                        for j in ti..m {
                            let t = tok_list[j].0;
                            let x_f = &x_norm_batch[t * hidden..(t + 1) * hidden];
                            let x_q = &x_q8k_batch[t * n_blk_h..(t + 1) * n_blk_h];
                            let gv = dot_quant_simd(g_ty, g_row, x_f, x_q, simd);
                            let uv = dot_quant_simd(u_ty, u_row, x_f, x_q, simd);
                            acts[j * exp_ffn + r] = (gv / (1.0 + (-gv).exp())) * uv;
                        }
                    }

                    // Quantize SwiGLU activations
                    let mut acts_q8k = vec![BlockQ8K::default(); m * n_blk_f];
                    for ti in 0..m {
                        quantize_q8_k(
                            &acts[ti * exp_ffn..(ti + 1) * exp_ffn],
                            &mut acts_q8k[ti * n_blk_f..(ti + 1) * n_blk_f],
                        );
                    }

                    // Stage 2: Down projection (4-token unrolled AVX-512 VNNI for Q5_K & Q4_K!)
                    for r in 0..hidden {
                        let d_row = &d_exp[r * d_rb..(r + 1) * d_rb];

                        #[cfg(target_arch = "x86_64")]
                        let mut ti = 0usize;
                        #[cfg(not(target_arch = "x86_64"))]
                        let ti = 0usize;

                        #[cfg(target_arch = "x86_64")]
                        if matches!(simd, SimdLevel::Avx512Vnni)
                            && (d_ty == GGML_TYPE_Q5_K || d_ty == GGML_TYPE_Q4_K)
                        {
                            while ti < m4 {
                                let aq0 = &acts_q8k[ti * n_blk_f..(ti + 1) * n_blk_f];
                                let aq1 = &acts_q8k[(ti + 1) * n_blk_f..(ti + 2) * n_blk_f];
                                let aq2 = &acts_q8k[(ti + 2) * n_blk_f..(ti + 3) * n_blk_f];
                                let aq3 = &acts_q8k[(ti + 3) * n_blk_f..(ti + 4) * n_blk_f];
                                let vals = if d_ty == GGML_TYPE_Q5_K {
                                    unsafe {
                                        dot_q5_k_q8_k_4x_avx512vnni(d_row, aq0, aq1, aq2, aq3)
                                    }
                                } else {
                                    unsafe {
                                        dot_q4_k_q8_k_4x_avx512vnni(d_row, aq0, aq1, aq2, aq3)
                                    }
                                };
                                for k4 in 0..4 {
                                    let (t, wt) = tok_list[ti + k4];
                                    local_out[t * hidden + r] += wt * vals[k4];
                                }
                                ti += 4;
                            }
                        }

                        for j in ti..m {
                            let (t, wt) = tok_list[j];
                            let a_f = &acts[j * exp_ffn..(j + 1) * exp_ffn];
                            let a_q = &acts_q8k[j * n_blk_f..(j + 1) * n_blk_f];
                            let v = dot_quant_simd(d_ty, d_row, a_f, a_q, simd);
                            local_out[t * hidden + r] += wt * v;
                        }
                    }

                    local_out
                },
            )
            .reduce(
                || vec![0.0f32; total_out],
                |mut a, b| {
                    for (dst, &src) in a.iter_mut().zip(b.iter()) {
                        *dst += src;
                    }
                    a
                },
            );

        out_batch[..total_out].copy_from_slice(&merged);
    }

    /// Zero-alloc, row-parallel small-batch DDR5 MoE path for speculative verification (`b_len <= 8`).
    /// Splits each cold expert into 64-row tiles in Stage 1 and 64-row chunks in Stage 2 so all 12
    /// CPU threads stay 100% utilized even with only 4–8 cold experts, while still reading each
    /// cold DDR5 weight row ONCE across all `m` tokens in its bucket.
    #[allow(clippy::too_many_arguments)]
    fn run_experts_buckets_small(
        &mut self,
        x_norm_batch: &[f32],
        buckets: &[(usize, Vec<(usize, f32)>)],
        b_len: usize,
        gate_exps: HostExperts<'_>,
        up_exps: HostExperts<'_>,
        down_exps: HostExperts<'_>,
        out_batch: &mut [f32],
    ) {
        const TILE: usize = 64;
        let simd = self.simd;
        let hidden = gate_exps.cols;
        let exp_ffn = gate_exps.rows;
        let n_blk_h = hidden / QK_K;
        let n_blk_f = exp_ffn / QK_K;
        let tiles_per_exp = exp_ffn / TILE;

        // 1. Quantize b_len <= 8 rows inline (zero rayon barrier overhead for <= 64 KB!)
        let x_q8k_slice = &mut self.x_q8k_batch[..b_len * n_blk_h];
        for t in 0..b_len {
            quantize_q8_k(
                &x_norm_batch[t * hidden..(t + 1) * hidden],
                &mut x_q8k_slice[t * n_blk_h..(t + 1) * n_blk_h],
            );
        }
        let x_q8k_batch: &[BlockQ8K] = &self.x_q8k_batch[..b_len * n_blk_h];

        // Prefix sum of token-expert pairs across cold buckets
        let mut pair_base = Vec::with_capacity(buckets.len());
        let mut total_pairs = 0usize;
        for (_, tok_list) in buckets {
            pair_base.push(total_pairs);
            total_pairs += tok_list.len();
        }
        if total_pairs == 0 {
            out_batch[..b_len * hidden].fill(0.0);
            return;
        }

        if self.verify_tile_acts.len() < total_pairs * exp_ffn {
            self.verify_tile_acts.resize(total_pairs * exp_ffn, 0.0);
        }
        if self.verify_act_flat.len() < total_pairs * exp_ffn {
            self.verify_act_flat.resize(total_pairs * exp_ffn, 0.0);
        }
        if self.verify_act_q8k.len() < total_pairs * n_blk_f {
            self.verify_act_q8k
                .resize(total_pairs * n_blk_f, BlockQ8K::default());
        }
        if self.verify_out_t.len() < hidden * b_len {
            self.verify_out_t.resize(hidden * b_len, 0.0);
        }

        let g_rb = gate_exps.row_bytes;
        let u_rb = up_exps.row_bytes;
        let d_rb = down_exps.row_bytes;
        let g_ty = gate_exps.ggml_type;
        let u_ty = up_exps.ggml_type;
        let d_ty = down_exps.ggml_type;

        // 2. Stage 1: Gate + Up + SwiGLU — 1 flat rayon barrier across (buckets × tiles_per_exp)
        {
            let mut tasks: Vec<(usize, usize, &mut [f32])> =
                Vec::with_capacity(buckets.len() * tiles_per_exp);
            let mut rem = &mut self.verify_tile_acts[..total_pairs * exp_ffn];
            for (bi, (_, tok_list)) in buckets.iter().enumerate() {
                let tile_len = tok_list.len() * TILE;
                for ti in 0..tiles_per_exp {
                    let (head, tail) = rem.split_at_mut(tile_len);
                    tasks.push((bi, ti * TILE, head));
                    rem = tail;
                }
            }

            tasks.into_par_iter().for_each(|(bi, r0, tile_buf)| {
                let (exp_id, ref tok_list) = buckets[bi];
                let m = tok_list.len();
                #[cfg(target_arch = "x86_64")]
                let m4 = (m / 4) * 4;
                let g_exp = gate_exps.expert_bytes_slice(exp_id);
                let u_exp = up_exps.expert_bytes_slice(exp_id);

                for dr in 0..TILE {
                    let r = r0 + dr;
                    let g_row = &g_exp[r * g_rb..(r + 1) * g_rb];
                    let u_row = &u_exp[r * u_rb..(r + 1) * u_rb];

                    #[cfg(target_arch = "x86_64")]
                    let mut ti = 0usize;
                    #[cfg(not(target_arch = "x86_64"))]
                    let ti = 0usize;

                    #[cfg(target_arch = "x86_64")]
                    if matches!(simd, SimdLevel::Avx512Vnni)
                        && g_ty == GGML_TYPE_Q4_K
                        && u_ty == GGML_TYPE_Q4_K
                    {
                        while ti < m4 {
                            let t0 = tok_list[ti].0;
                            let t1 = tok_list[ti + 1].0;
                            let t2 = tok_list[ti + 2].0;
                            let t3 = tok_list[ti + 3].0;
                            let xq0 = &x_q8k_batch[t0 * n_blk_h..(t0 + 1) * n_blk_h];
                            let xq1 = &x_q8k_batch[t1 * n_blk_h..(t1 + 1) * n_blk_h];
                            let xq2 = &x_q8k_batch[t2 * n_blk_h..(t2 + 1) * n_blk_h];
                            let xq3 = &x_q8k_batch[t3 * n_blk_h..(t3 + 1) * n_blk_h];
                            let gv = unsafe {
                                dot_q4_k_q8_k_4x_avx512vnni(g_row, xq0, xq1, xq2, xq3)
                            };
                            let uv = unsafe {
                                dot_q4_k_q8_k_4x_avx512vnni(u_row, xq0, xq1, xq2, xq3)
                            };
                            for k4 in 0..4 {
                                let g = gv[k4];
                                tile_buf[(ti + k4) * TILE + dr] = (g / (1.0 + (-g).exp())) * uv[k4];
                            }
                            ti += 4;
                        }
                    }

                    for j in ti..m {
                        let t = tok_list[j].0;
                        let x_f = &x_norm_batch[t * hidden..(t + 1) * hidden];
                        let x_q = &x_q8k_batch[t * n_blk_h..(t + 1) * n_blk_h];
                        let gv = dot_quant_simd(g_ty, g_row, x_f, x_q, simd);
                        let uv = dot_quant_simd(u_ty, u_row, x_f, x_q, simd);
                        tile_buf[j * TILE + dr] = (gv / (1.0 + (-gv).exp())) * uv;
                    }
                }
            });
        }

        // Gather tiled activations into contiguous [pair * exp_ffn + r] & quantize Q8_K (L1-resident!)
        {
            let mut tile_off = 0usize;
            for (bi, (_, tok_list)) in buckets.iter().enumerate() {
                let m = tok_list.len();
                let p_base = pair_base[bi];
                let tile_len = m * TILE;
                for ti in 0..tiles_per_exp {
                    let r0 = ti * TILE;
                    let src_tile = &self.verify_tile_acts[tile_off..tile_off + tile_len];
                    for j in 0..m {
                        let dst_off = (p_base + j) * exp_ffn + r0;
                        self.verify_act_flat[dst_off..dst_off + TILE]
                            .copy_from_slice(&src_tile[j * TILE..(j + 1) * TILE]);
                    }
                    tile_off += tile_len;
                }
                for j in 0..m {
                    let p = p_base + j;
                    quantize_q8_k(
                        &self.verify_act_flat[p * exp_ffn..(p + 1) * exp_ffn],
                        &mut self.verify_act_q8k[p * n_blk_f..(p + 1) * n_blk_f],
                    );
                }
            }
        }

        // 3. Stage 2: Down projection — 1 flat rayon barrier over 64-row chunks of verify_out_t!
        let act_flat_ref = &self.verify_act_flat[..total_pairs * exp_ffn];
        let act_q8k_ref = &self.verify_act_q8k[..total_pairs * n_blk_f];
        let pair_base_ref = &pair_base;

        self.verify_out_t[..hidden * b_len]
            .par_chunks_mut(64 * b_len)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                out_chunk.fill(0.0);
                let r0 = chunk_idx * 64;
                let n_rows = (out_chunk.len() / b_len).min(hidden - r0);

                for (bi, (exp_id, tok_list)) in buckets.iter().enumerate() {
                    let m = tok_list.len();
                    #[cfg(target_arch = "x86_64")]
                    let m4 = (m / 4) * 4;
                    let p_base = pair_base_ref[bi];
                    let d_exp = down_exps.expert_bytes_slice(*exp_id);

                    for dr in 0..n_rows {
                        let r = r0 + dr;
                        let d_row = &d_exp[r * d_rb..(r + 1) * d_rb];
                        let row_out = &mut out_chunk[dr * b_len..(dr + 1) * b_len];

                        #[cfg(target_arch = "x86_64")]
                        let mut ti = 0usize;
                        #[cfg(not(target_arch = "x86_64"))]
                        let ti = 0usize;

                        #[cfg(target_arch = "x86_64")]
                        if matches!(simd, SimdLevel::Avx512Vnni)
                            && (d_ty == GGML_TYPE_Q5_K || d_ty == GGML_TYPE_Q4_K)
                        {
                            while ti < m4 {
                                let p0 = p_base + ti;
                                let aq0 = &act_q8k_ref[p0 * n_blk_f..(p0 + 1) * n_blk_f];
                                let aq1 = &act_q8k_ref[(p0 + 1) * n_blk_f..(p0 + 2) * n_blk_f];
                                let aq2 = &act_q8k_ref[(p0 + 2) * n_blk_f..(p0 + 3) * n_blk_f];
                                let aq3 = &act_q8k_ref[(p0 + 3) * n_blk_f..(p0 + 4) * n_blk_f];
                                let vals = if d_ty == GGML_TYPE_Q5_K {
                                    unsafe {
                                        dot_q5_k_q8_k_4x_avx512vnni(d_row, aq0, aq1, aq2, aq3)
                                    }
                                } else {
                                    unsafe {
                                        dot_q4_k_q8_k_4x_avx512vnni(d_row, aq0, aq1, aq2, aq3)
                                    }
                                };
                                for k4 in 0..4 {
                                    let (t, wt) = tok_list[ti + k4];
                                    row_out[t] += wt * vals[k4];
                                }
                                ti += 4;
                            }
                        }

                        for j in ti..m {
                            let (t, wt) = tok_list[j];
                            let p = p_base + j;
                            let a_f = &act_flat_ref[p * exp_ffn..(p + 1) * exp_ffn];
                            let a_q = &act_q8k_ref[p * n_blk_f..(p + 1) * n_blk_f];
                            let v = dot_quant_simd(d_ty, d_row, a_f, a_q, simd);
                            row_out[t] += wt * v;
                        }
                    }
                }
            });

        // Transpose verify_out_t [hidden][b_len] -> out_batch [b_len][hidden] (<= 64 KB in L1/L2)
        for t in 0..b_len {
            let dst = &mut out_batch[t * hidden..(t + 1) * hidden];
            for r in 0..hidden {
                dst[r] = self.verify_out_t[r * b_len + t];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kkama_core::quant::{dot_q4_k_f32, dot_q5_k_f32, dot_q6_k_f32};

    #[test]
    fn test_q4_k_q5_k_and_q6_k_simd_vs_f32_ref() {
        let x: Vec<f32> = (0..QK_K)
            .map(|i| ((i as f32 * 0.23).sin()) * 2.0 - 0.15)
            .collect();
        let mut x_q8k = vec![BlockQ8K::default(); 1];
        quantize_q8_k(&x, &mut x_q8k);
        let simd = SimdLevel::detect();

        // Q4_K block
        let mut q4 = vec![0u8; BLOCK_Q4_K_BYTES];
        q4[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        q4[2..4].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());
        for i in 0..12 {
            q4[4 + i] = ((i * 29 + 7) & 0xFF) as u8;
        }
        for i in 0..128 {
            q4[16 + i] = ((i * 17 + 3) & 0xFF) as u8;
        }
        let ref_q4 = dot_q4_k_f32(&q4, &x);
        let scalar_q4 = dot_q4_k_q8_k_scalar(&q4, &x_q8k);
        let simd_q4 = dot_quant_simd(GGML_TYPE_Q4_K, &q4, &x, &x_q8k, simd);
        assert!(
            (scalar_q4 - simd_q4).abs() < 1e-3,
            "Q4_K scalar={scalar_q4} vs simd={simd_q4}"
        );
        assert!(
            (ref_q4 - simd_q4).abs() / ref_q4.abs().max(1.0) < 0.02,
            "Q4_K ref={ref_q4} vs simd={simd_q4}"
        );

        // Q5_K block
        let mut q5 = vec![0u8; BLOCK_Q5_K_BYTES];
        q5[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        q5[2..4].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());
        for i in 0..12 {
            q5[4 + i] = ((i * 37 + 11) & 0xFF) as u8;
        }
        for i in 0..32 {
            q5[16 + i] = ((i * 19 + 5) & 0xFF) as u8;
        }
        for i in 0..128 {
            q5[48 + i] = ((i * 23 + 13) & 0xFF) as u8;
        }
        let ref_q5 = dot_q5_k_f32(&q5, &x);
        let scalar_q5 = dot_q5_k_q8_k_scalar(&q5, &x_q8k);
        let simd_q5 = dot_quant_simd(GGML_TYPE_Q5_K, &q5, &x, &x_q8k, simd);
        assert!(
            (scalar_q5 - simd_q5).abs() < 1e-3,
            "Q5_K scalar={scalar_q5} vs simd={simd_q5}"
        );
        assert!(
            (ref_q5 - simd_q5).abs() / ref_q5.abs().max(1.0) < 0.02,
            "Q5_K ref={ref_q5} vs simd={simd_q5}"
        );

        // Q6_K block
        let mut q6 = vec![0u8; BLOCK_Q6_K_BYTES];
        for i in 0..128 {
            q6[i] = ((i * 31 + 9) & 0xFF) as u8;
        }
        for i in 0..64 {
            q6[128 + i] = ((i * 47 + 3) & 0xFF) as u8;
        }
        for i in 0..16 {
            q6[192 + i] = ((i as i8) * 5 - 35) as u8;
        }
        q6[208..210].copy_from_slice(&f16::from_f32(0.0625).to_le_bytes());
        let ref_q6 = dot_q6_k_f32(&q6, &x);
        let scalar_q6 = dot_q6_k_q8_k_scalar(&q6, &x_q8k);
        let simd_q6 = dot_quant_simd(GGML_TYPE_Q6_K, &q6, &x, &x_q8k, simd);
        assert!(
            (scalar_q6 - simd_q6).abs() < 1e-3,
            "Q6_K scalar={scalar_q6} vs simd={simd_q6}"
        );
        assert!(
            (ref_q6 - simd_q6).abs() / ref_q6.abs().max(1.0) < 0.02,
            "Q6_K ref={ref_q6} vs simd={simd_q6}"
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_q4_k_and_q5_k_4x_avx512vnni_parity() {
        if !matches!(SimdLevel::detect(), SimdLevel::Avx512Vnni) {
            return;
        }
        let n_blk = 2usize;
        let dim = n_blk * QK_K;
        let mut xq = vec![vec![BlockQ8K::default(); n_blk]; 4];
        for t in 0..4 {
            let x: Vec<f32> = (0..dim)
                .map(|i| ((i as f32 * (0.17 + 0.09 * t as f32) + t as f32).sin()) * 2.5 - 0.2)
                .collect();
            quantize_q8_k(&x, &mut xq[t]);
        }

        // 2-block Q4_K row
        let mut q4 = vec![0u8; n_blk * BLOCK_Q4_K_BYTES];
        for b in 0..n_blk {
            let blk = &mut q4[b * BLOCK_Q4_K_BYTES..(b + 1) * BLOCK_Q4_K_BYTES];
            blk[0..2].copy_from_slice(&f16::from_f32(0.25 + 0.1 * b as f32).to_le_bytes());
            blk[2..4].copy_from_slice(&f16::from_f32(0.125 + 0.05 * b as f32).to_le_bytes());
            for i in 0..12 {
                blk[4 + i] = ((i * 29 + 7 + b * 13) & 0xFF) as u8;
            }
            for i in 0..128 {
                blk[16 + i] = ((i * 17 + 3 + b * 41) & 0xFF) as u8;
            }
        }
        let got_q4 = unsafe { dot_q4_k_q8_k_4x_avx512vnni(&q4, &xq[0], &xq[1], &xq[2], &xq[3]) };
        for t in 0..4 {
            let exp = dot_q4_k_q8_k_scalar(&q4, &xq[t]);
            assert!(
                (exp - got_q4[t]).abs() < 1e-3,
                "Q4_K 4x lane {t}: exp={exp} vs got={}",
                got_q4[t]
            );
        }

        // 2-block Q5_K row
        let mut q5 = vec![0u8; n_blk * BLOCK_Q5_K_BYTES];
        for b in 0..n_blk {
            let blk = &mut q5[b * BLOCK_Q5_K_BYTES..(b + 1) * BLOCK_Q5_K_BYTES];
            blk[0..2].copy_from_slice(&f16::from_f32(0.3 + 0.08 * b as f32).to_le_bytes());
            blk[2..4].copy_from_slice(&f16::from_f32(0.11 + 0.04 * b as f32).to_le_bytes());
            for i in 0..12 {
                blk[4 + i] = ((i * 37 + 11 + b * 17) & 0xFF) as u8;
            }
            for i in 0..32 {
                blk[16 + i] = ((i * 19 + 5 + b * 23) & 0xFF) as u8;
            }
            for i in 0..128 {
                blk[48 + i] = ((i * 23 + 13 + b * 29) & 0xFF) as u8;
            }
        }
        let got_q5 = unsafe { dot_q5_k_q8_k_4x_avx512vnni(&q5, &xq[0], &xq[1], &xq[2], &xq[3]) };
        for t in 0..4 {
            let exp = dot_q5_k_q8_k_scalar(&q5, &xq[t]);
            assert!(
                (exp - got_q5[t]).abs() < 1e-3,
                "Q5_K 4x lane {t}: exp={exp} vs got={}",
                got_q5[t]
            );
        }
    }

    #[test]
    fn test_run_experts_buckets_small_matches_single_token_accum() {
        let hidden = 256usize;
        let exp_ffn = 256usize;
        let n_exp = 3usize;
        let b_len = 5usize;

        let g_rb = BLOCK_Q4_K_BYTES;
        let u_rb = BLOCK_Q4_K_BYTES;
        let d_rb = BLOCK_Q5_K_BYTES;
        let mut gate_bytes = vec![0u8; n_exp * exp_ffn * g_rb];
        let mut up_bytes = vec![0u8; n_exp * exp_ffn * u_rb];
        let mut down_bytes = vec![0u8; n_exp * hidden * d_rb];

        for e in 0..n_exp {
            for r in 0..exp_ffn {
                let g_blk = &mut gate_bytes[(e * exp_ffn + r) * g_rb..(e * exp_ffn + r + 1) * g_rb];
                g_blk[0..2].copy_from_slice(&f16::from_f32(0.08 + 0.01 * e as f32).to_le_bytes());
                g_blk[2..4].copy_from_slice(&f16::from_f32(0.04).to_le_bytes());
                for i in 0..12 {
                    g_blk[4 + i] = ((e * 19 + r * 7 + i * 11) & 0xFF) as u8;
                }
                for i in 0..128 {
                    g_blk[16 + i] = ((e * 31 + r * 13 + i * 5) & 0xFF) as u8;
                }

                let u_blk = &mut up_bytes[(e * exp_ffn + r) * u_rb..(e * exp_ffn + r + 1) * u_rb];
                u_blk[0..2].copy_from_slice(&f16::from_f32(0.06 + 0.01 * e as f32).to_le_bytes());
                u_blk[2..4].copy_from_slice(&f16::from_f32(0.03).to_le_bytes());
                for i in 0..12 {
                    u_blk[4 + i] = ((e * 23 + r * 5 + i * 17) & 0xFF) as u8;
                }
                for i in 0..128 {
                    u_blk[16 + i] = ((e * 41 + r * 3 + i * 7) & 0xFF) as u8;
                }
            }
            for r in 0..hidden {
                let d_blk = &mut down_bytes[(e * hidden + r) * d_rb..(e * hidden + r + 1) * d_rb];
                d_blk[0..2].copy_from_slice(&f16::from_f32(0.05 + 0.01 * e as f32).to_le_bytes());
                d_blk[2..4].copy_from_slice(&f16::from_f32(0.02).to_le_bytes());
                for i in 0..12 {
                    d_blk[4 + i] = ((e * 29 + r * 11 + i * 3) & 0xFF) as u8;
                }
                for i in 0..32 {
                    d_blk[16 + i] = ((e * 17 + r * 7 + i * 13) & 0xFF) as u8;
                }
                for i in 0..128 {
                    d_blk[48 + i] = ((e * 13 + r * 19 + i * 9) & 0xFF) as u8;
                }
            }
        }

        let hg = HostExperts {
            bytes: &gate_bytes,
            ggml_type: GGML_TYPE_Q4_K,
            cols: hidden,
            rows: exp_ffn,
            row_bytes: g_rb,
            expert_bytes: exp_ffn * g_rb,
        };
        let hu = HostExperts {
            bytes: &up_bytes,
            ggml_type: GGML_TYPE_Q4_K,
            cols: hidden,
            rows: exp_ffn,
            row_bytes: u_rb,
            expert_bytes: exp_ffn * u_rb,
        };
        let hd = HostExperts {
            bytes: &down_bytes,
            ggml_type: GGML_TYPE_Q5_K,
            cols: exp_ffn,
            rows: hidden,
            row_bytes: d_rb,
            expert_bytes: hidden * d_rb,
        };

        let x_batch: Vec<f32> = (0..b_len * hidden)
            .map(|i| ((i as f32 * 0.13).sin()) * 1.5 - 0.1)
            .collect();

        // Expert 0 gets all 5 tokens (tests 4x VNNI + 1 tail), Expert 1 gets 2 tokens, Expert 2 gets 1 token
        let buckets = vec![
            (0usize, vec![(0, 0.5), (1, 0.4), (2, 0.6), (3, 0.3), (4, 0.7)]),
            (1usize, vec![(0, 0.5), (3, 0.7)]),
            (2usize, vec![(2, 0.4)]),
        ];

        let mut ws = CpuMoEWorkspace::new(hidden, exp_ffn, 8);
        let mut got_batch = vec![0.0f32; b_len * hidden];
        ws.run_experts_buckets(&x_batch, &buckets, b_len, hg, hu, hd, &mut got_batch);

        // Reference via single-token run_experts_accum
        let mut exp_tok = vec![0.0f32; hidden];
        for t in 0..b_len {
            let mut misses = Vec::new();
            for (eid, list) in &buckets {
                for &(tok_i, wt) in list {
                    if tok_i == t {
                        misses.push((*eid, wt));
                    }
                }
            }
            ws.run_experts_accum(
                &x_batch[t * hidden..(t + 1) * hidden],
                &misses,
                hg,
                hu,
                hd,
                &mut exp_tok,
            );
            for r in 0..hidden {
                let a = exp_tok[r];
                let b = got_batch[t * hidden + r];
                assert!(
                    (a - b).abs() < 1e-3,
                    "tok={t} row={r}: accum={a} vs buckets_small={b}"
                );
            }
        }
    }
}
