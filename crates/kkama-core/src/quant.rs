use half::f16;

// Standard GGML tensor type IDs (matches ggml.h `enum ggml_type`)
pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q8_1: u32 = 9;
pub const GGML_TYPE_Q2_K: u32 = 10;
pub const GGML_TYPE_Q3_K: u32 = 11;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_Q8_K: u32 = 15;
pub const GGML_TYPE_IQ2_XXS: u32 = 16;
pub const GGML_TYPE_IQ2_XS: u32 = 17;
pub const GGML_TYPE_IQ3_XXS: u32 = 18;
pub const GGML_TYPE_IQ1_S: u32 = 19;
pub const GGML_TYPE_IQ4_NL: u32 = 20;
pub const GGML_TYPE_IQ3_S: u32 = 21;
pub const GGML_TYPE_IQ2_S: u32 = 22;
pub const GGML_TYPE_IQ4_XS: u32 = 23;
pub const GGML_TYPE_I8: u32 = 24;
pub const GGML_TYPE_I16: u32 = 25;
pub const GGML_TYPE_I32: u32 = 26;
pub const GGML_TYPE_I64: u32 = 27;
pub const GGML_TYPE_F64: u32 = 28;
pub const GGML_TYPE_IQ1_M: u32 = 29;
pub const GGML_TYPE_BF16: u32 = 30;
pub const GGML_TYPE_MXFP4: u32 = 39;
// PrismML Ternary-Bonsai custom GGML types
pub const GGML_TYPE_Q2_0_G128: u32 = 42;
pub const GGML_TYPE_PTQ1_0: u32 = 143;

// Block element counts & byte sizes
pub const QK4_0: usize = 32;
pub const BLOCK_Q4_0_BYTES: usize = 18; // 2B f16 scale + 16B packed 4-bit nibbles

pub const QK8_0: usize = 32;
pub const BLOCK_Q8_0_BYTES: usize = 34; // 2B f16 scale + 32B i8 quants

pub const QK_K: usize = 256;
pub const BLOCK_Q2_K_BYTES: usize = 84;
pub const BLOCK_Q3_K_BYTES: usize = 110;
pub const BLOCK_Q4_K_BYTES: usize = 144; // 2B d + 2B dmin + 12B scales + 128B qs
pub const BLOCK_Q5_K_BYTES: usize = 176; // 2B d + 2B dmin + 12B scales + 32B qh + 128B qs
pub const BLOCK_Q6_K_BYTES: usize = 210; // 128B ql + 64B qh + 16B scales + 2B d
pub const BLOCK_Q8_K_BYTES: usize = 292; // 4B d + 256B qs + 32B bsums
pub const BLOCK_IQ4_NL_BYTES: usize = 18; // QK=32: 2B d + 16B qs
pub const BLOCK_IQ4_XS_BYTES: usize = 136; // QK=256: 2B d + 2B scales_h + 4B scales_l + 128B qs
pub const BLOCK_MXFP4_BYTES: usize = 17; // QK=32: 1B e8m0 + 16B fp4 nibbles

pub const QK2_0: usize = 128;
pub const BLOCK_Q2_0_BYTES: usize = 34; // 2B f16 scale + 32B packed 2-bit codes

pub const QK_PTQ1_0: usize = 128;
pub const BLOCK_PTQ1_0_BYTES: usize = 28; // 24B qs (120 trits) + 2B qh (8 trits) + 2B f16 scale

/// Non-linear 4-bit quantization table shared by `IQ4_NL` and `IQ4_XS` (exact ggml values).
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Human-readable GGML type name.
pub fn ggml_type_name(ggml_type: u32) -> &'static str {
    match ggml_type {
        GGML_TYPE_F32 => "F32",
        GGML_TYPE_F16 => "F16",
        GGML_TYPE_Q4_0 => "Q4_0",
        GGML_TYPE_Q4_1 => "Q4_1",
        GGML_TYPE_Q5_0 => "Q5_0",
        GGML_TYPE_Q5_1 => "Q5_1",
        GGML_TYPE_Q8_0 => "Q8_0",
        GGML_TYPE_Q8_1 => "Q8_1",
        GGML_TYPE_Q2_K => "Q2_K",
        GGML_TYPE_Q3_K => "Q3_K",
        GGML_TYPE_Q4_K => "Q4_K",
        GGML_TYPE_Q5_K => "Q5_K",
        GGML_TYPE_Q6_K => "Q6_K",
        GGML_TYPE_Q8_K => "Q8_K",
        GGML_TYPE_IQ2_XXS => "IQ2_XXS",
        GGML_TYPE_IQ2_XS => "IQ2_XS",
        GGML_TYPE_IQ3_XXS => "IQ3_XXS",
        GGML_TYPE_IQ1_S => "IQ1_S",
        GGML_TYPE_IQ4_NL => "IQ4_NL",
        GGML_TYPE_IQ3_S => "IQ3_S",
        GGML_TYPE_IQ2_S => "IQ2_S",
        GGML_TYPE_IQ4_XS => "IQ4_XS",
        GGML_TYPE_I8 => "I8",
        GGML_TYPE_I16 => "I16",
        GGML_TYPE_I32 => "I32",
        GGML_TYPE_I64 => "I64",
        GGML_TYPE_F64 => "F64",
        GGML_TYPE_IQ1_M => "IQ1_M",
        GGML_TYPE_BF16 => "BF16",
        GGML_TYPE_MXFP4 => "MXFP4",
        GGML_TYPE_Q2_0_G128 => "Q2_0_g128",
        GGML_TYPE_PTQ1_0 => "PTQ1_0",
        _ => "UNKNOWN",
    }
}

/// Returns `(block_elements, block_bytes)` for any supported GGML tensor type.
pub fn ggml_block_info(ggml_type: u32) -> Result<(usize, usize), String> {
    match ggml_type {
        GGML_TYPE_F32 => Ok((1, 4)),
        GGML_TYPE_F16 => Ok((1, 2)),
        GGML_TYPE_BF16 => Ok((1, 2)),
        GGML_TYPE_I8 => Ok((1, 1)),
        GGML_TYPE_I16 => Ok((1, 2)),
        GGML_TYPE_I32 => Ok((1, 4)),
        GGML_TYPE_I64 => Ok((1, 8)),
        GGML_TYPE_F64 => Ok((1, 8)),
        GGML_TYPE_Q4_0 => Ok((QK4_0, BLOCK_Q4_0_BYTES)),
        GGML_TYPE_Q4_1 => Ok((32, 20)),
        GGML_TYPE_Q5_0 => Ok((32, 22)),
        GGML_TYPE_Q5_1 => Ok((32, 24)),
        GGML_TYPE_Q8_0 => Ok((QK8_0, BLOCK_Q8_0_BYTES)),
        GGML_TYPE_Q8_1 => Ok((32, 36)),
        GGML_TYPE_Q2_K => Ok((QK_K, BLOCK_Q2_K_BYTES)),
        GGML_TYPE_Q3_K => Ok((QK_K, BLOCK_Q3_K_BYTES)),
        GGML_TYPE_Q4_K => Ok((QK_K, BLOCK_Q4_K_BYTES)),
        GGML_TYPE_Q5_K => Ok((QK_K, BLOCK_Q5_K_BYTES)),
        GGML_TYPE_Q6_K => Ok((QK_K, BLOCK_Q6_K_BYTES)),
        GGML_TYPE_Q8_K => Ok((QK_K, BLOCK_Q8_K_BYTES)),
        GGML_TYPE_IQ2_XXS => Ok((QK_K, 66)),
        GGML_TYPE_IQ2_XS => Ok((QK_K, 74)),
        GGML_TYPE_IQ3_XXS => Ok((QK_K, 98)),
        GGML_TYPE_IQ1_S => Ok((QK_K, 50)),
        GGML_TYPE_IQ4_NL => Ok((32, BLOCK_IQ4_NL_BYTES)),
        GGML_TYPE_IQ3_S => Ok((QK_K, 110)),
        GGML_TYPE_IQ2_S => Ok((QK_K, 82)),
        GGML_TYPE_IQ4_XS => Ok((QK_K, BLOCK_IQ4_XS_BYTES)),
        GGML_TYPE_IQ1_M => Ok((QK_K, 56)),
        GGML_TYPE_MXFP4 => Ok((32, BLOCK_MXFP4_BYTES)),
        GGML_TYPE_Q2_0_G128 => Ok((QK2_0, BLOCK_Q2_0_BYTES)),
        GGML_TYPE_PTQ1_0 => Ok((QK_PTQ1_0, BLOCK_PTQ1_0_BYTES)),
        other => Err(format!("unsupported ggml_type: {other}")),
    }
}

/// Compute total byte size for a GGML tensor of shape `dims` and quantization `ggml_type`.
pub fn tensor_byte_size(dims: &[u64], ggml_type: u32) -> Result<usize, String> {
    if dims.is_empty() {
        return Ok(0);
    }
    let (qk, block_bytes) = ggml_block_info(ggml_type)?;
    let ne0 = dims[0] as usize;
    if ne0 % qk != 0 {
        return Err(format!(
            "{} tensor inner dim {ne0} not divisible by block size {qk}",
            ggml_type_name(ggml_type)
        ));
    }
    let row_bytes = (ne0 / qk) * block_bytes;
    let n_rows: usize = dims[1..].iter().map(|&d| d as usize).product();
    Ok(row_bytes * n_rows)
}

/// Byte size of one contiguous inner row (`dims[0]` elements) of `ggml_type`.
pub fn row_byte_size(n_cols: usize, ggml_type: u32) -> Result<usize, String> {
    let (qk, block_bytes) = ggml_block_info(ggml_type)?;
    if n_cols % qk != 0 {
        return Err(format!(
            "{} row length {n_cols} not divisible by block size {qk}",
            ggml_type_name(ggml_type)
        ));
    }
    Ok((n_cols / qk) * block_bytes)
}

#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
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

// ============================================================================
// Floating-point & Standard GGML Quants (F32, F16, BF16, Q4_0, Q8_0)
// ============================================================================

#[inline]
pub fn dequantize_row_f16(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(row_bytes.len(), out.len() * 2);
    for (o, c) in out.iter_mut().zip(row_bytes.chunks_exact(2)) {
        *o = f16::from_le_bytes([c[0], c[1]]).to_f32();
    }
}

#[inline]
pub fn dot_f16_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len(), x.len() * 2);
    let mut sum = 0.0f32;
    for (&xv, c) in x.iter().zip(row_bytes.chunks_exact(2)) {
        sum += f16::from_le_bytes([c[0], c[1]]).to_f32() * xv;
    }
    sum
}

#[inline]
pub fn dequantize_row_bf16(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(row_bytes.len(), out.len() * 2);
    for (o, c) in out.iter_mut().zip(row_bytes.chunks_exact(2)) {
        *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
    }
}

#[inline]
pub fn dot_bf16_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(row_bytes.len(), x.len() * 2);
    let mut sum = 0.0f32;
    for (&xv, c) in x.iter().zip(row_bytes.chunks_exact(2)) {
        sum += bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) * xv;
    }
    sum
}

#[inline]
pub fn dequantize_row_q4_0(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % QK4_0, 0);
    debug_assert_eq!(row_bytes.len(), (out.len() / QK4_0) * BLOCK_Q4_0_BYTES);
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_Q4_0_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..18];
        let base = blk_idx * QK4_0;
        for (j, &b) in qs.iter().enumerate() {
            let x0 = (b & 0x0F) as i32 - 8;
            let x1 = (b >> 4) as i32 - 8;
            out[base + j] = (x0 as f32) * d;
            out[base + j + 16] = (x1 as f32) * d;
        }
    }
}

#[inline]
pub fn dot_q4_0_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK4_0, 0);
    debug_assert_eq!(row_bytes.len(), (x.len() / QK4_0) * BLOCK_Q4_0_BYTES);
    let mut total = 0.0f32;
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_Q4_0_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..18];
        let xb = &x[blk_idx * QK4_0..(blk_idx + 1) * QK4_0];
        let mut acc = 0.0f32;
        for (j, &b) in qs.iter().enumerate() {
            let q0 = (b & 0x0F) as i32 - 8;
            let q1 = (b >> 4) as i32 - 8;
            acc += (q0 as f32) * xb[j] + (q1 as f32) * xb[j + 16];
        }
        total += d * acc;
    }
    total
}

#[inline]
pub fn dequantize_row_q8_0(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % QK8_0, 0);
    debug_assert_eq!(row_bytes.len(), (out.len() / QK8_0) * BLOCK_Q8_0_BYTES);
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_Q8_0_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..34];
        let base = blk_idx * QK8_0;
        for (j, &b) in qs.iter().enumerate() {
            out[base + j] = (b as i8 as f32) * d;
        }
    }
}

#[inline]
pub fn dot_q8_0_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK8_0, 0);
    debug_assert_eq!(row_bytes.len(), (x.len() / QK8_0) * BLOCK_Q8_0_BYTES);
    let mut total = 0.0f32;
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_Q8_0_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..34];
        let xb = &x[blk_idx * QK8_0..(blk_idx + 1) * QK8_0];
        let mut acc = 0.0f32;
        for (j, &b) in qs.iter().enumerate() {
            acc += (b as i8 as f32) * xb[j];
        }
        total += d * acc;
    }
    total
}

// ============================================================================
// GGML K-Quants & I-Quants (Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS)
// ============================================================================

#[inline]
pub fn dequantize_row_q4_k(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % QK_K, 0);
    debug_assert_eq!(row_bytes.len(), (out.len() / QK_K) * BLOCK_Q4_K_BYTES);
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_Q4_K_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let base = blk_idx * QK_K;

        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let o = base + chunk * 64;
            for l in 0..32 {
                out[o + l] = d1 * ((q[l] & 0x0F) as f32) - min1;
                out[o + 32 + l] = d2 * ((q[l] >> 4) as f32) - min2;
            }
        }
    }
}

#[inline]
pub fn dot_q4_k_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK_K, 0);
    debug_assert_eq!(row_bytes.len(), (x.len() / QK_K) * BLOCK_Q4_K_BYTES);
    let mut total = 0.0f32;
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_Q4_K_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let xb = &x[blk_idx * QK_K..(blk_idx + 1) * QK_K];

        let mut blk_sum = 0.0f32;
        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let xc = &xb[chunk * 64..(chunk + 1) * 64];

            let mut s1 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut sx2 = 0.0f32;
            for l in 0..32 {
                let x0 = xc[l];
                let x1 = xc[l + 32];
                s1 += ((q[l] & 0x0F) as f32) * x0;
                sx1 += x0;
                s2 += ((q[l] >> 4) as f32) * x1;
                sx2 += x1;
            }
            blk_sum += (d1 * s1 - min1 * sx1) + (d2 * s2 - min2 * sx2);
        }
        total += blk_sum;
    }
    total
}

#[inline]
pub fn dequantize_row_q5_k(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % QK_K, 0);
    debug_assert_eq!(row_bytes.len(), (out.len() / QK_K) * BLOCK_Q5_K_BYTES);
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_Q5_K_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let base = blk_idx * QK_K;

        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let u1 = 1u8 << (2 * chunk);
            let u2 = 1u8 << (2 * chunk + 1);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let o = base + chunk * 64;
            for l in 0..32 {
                let q0 = (q[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let q1 = (q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                out[o + l] = d1 * (q0 as f32) - min1;
                out[o + 32 + l] = d2 * (q1 as f32) - min2;
            }
        }
    }
}

#[inline]
pub fn dot_q5_k_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK_K, 0);
    debug_assert_eq!(row_bytes.len(), (x.len() / QK_K) * BLOCK_Q5_K_BYTES);
    let mut total = 0.0f32;
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_Q5_K_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let xb = &x[blk_idx * QK_K..(blk_idx + 1) * QK_K];

        let mut blk_sum = 0.0f32;
        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = dmin * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = dmin * (m2 as f32);
            let u1 = 1u8 << (2 * chunk);
            let u2 = 1u8 << (2 * chunk + 1);
            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let xc = &xb[chunk * 64..(chunk + 1) * 64];

            let mut s1 = 0.0f32;
            let mut sx1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut sx2 = 0.0f32;
            for l in 0..32 {
                let q0 = (q[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                let q1 = (q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                let x0 = xc[l];
                let x1 = xc[l + 32];
                s1 += (q0 as f32) * x0;
                sx1 += x0;
                s2 += (q1 as f32) * x1;
                sx2 += x1;
            }
            blk_sum += (d1 * s1 - min1 * sx1) + (d2 * s2 - min2 * sx2);
        }
        total += blk_sum;
    }
    total
}

#[inline]
pub fn dequantize_row_q6_k(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % QK_K, 0);
    debug_assert_eq!(row_bytes.len(), (out.len() / QK_K) * BLOCK_Q6_K_BYTES);
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_Q6_K_BYTES).enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
        let base = blk_idx * QK_K;

        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let o = base + half * 128;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_h[l] & 0x0F) | (((qh_h[l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32;
                out[o + l] = d * (sc_h[is] as i8 as f32) * (q1 as f32);
                out[o + l + 32] = d * (sc_h[is + 2] as i8 as f32) * (q2 as f32);
                out[o + l + 64] = d * (sc_h[is + 4] as i8 as f32) * (q3 as f32);
                out[o + l + 96] = d * (sc_h[is + 6] as i8 as f32) * (q4 as f32);
            }
        }
    }
}

#[inline]
pub fn dot_q6_k_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK_K, 0);
    debug_assert_eq!(row_bytes.len(), (x.len() / QK_K) * BLOCK_Q6_K_BYTES);
    let mut total = 0.0f32;
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_Q6_K_BYTES).enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
        let xb = &x[blk_idx * QK_K..(blk_idx + 1) * QK_K];

        let mut blk_sum = 0.0f32;
        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let xh = &xb[half * 128..(half + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_h[l] & 0x0F) | (((qh_h[l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 3) << 4)) as i32 - 32;
                blk_sum += (sc_h[is] as i8 as f32) * (q1 as f32) * xh[l]
                    + (sc_h[is + 2] as i8 as f32) * (q2 as f32) * xh[l + 32]
                    + (sc_h[is + 4] as i8 as f32) * (q3 as f32) * xh[l + 64]
                    + (sc_h[is + 6] as i8 as f32) * (q4 as f32) * xh[l + 96];
            }
        }
        total += d * blk_sum;
    }
    total
}

#[inline]
pub fn dequantize_row_iq4_nl(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % 32, 0);
    debug_assert_eq!(row_bytes.len(), (out.len() / 32) * BLOCK_IQ4_NL_BYTES);
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_IQ4_NL_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..18];
        let base = blk_idx * 32;
        for (j, &b) in qs.iter().enumerate() {
            out[base + j] = d * (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32);
            out[base + j + 16] = d * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
        }
    }
}

#[inline]
pub fn dot_iq4_nl_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % 32, 0);
    debug_assert_eq!(row_bytes.len(), (x.len() / 32) * BLOCK_IQ4_NL_BYTES);
    let mut total = 0.0f32;
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_IQ4_NL_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..18];
        let xb = &x[blk_idx * 32..(blk_idx + 1) * 32];
        let mut acc = 0.0f32;
        for (j, &b) in qs.iter().enumerate() {
            acc += (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32) * xb[j]
                + (KVALUES_IQ4NL[(b >> 4) as usize] as f32) * xb[j + 16];
        }
        total += d * acc;
    }
    total
}

#[inline]
pub fn dequantize_row_iq4_xs(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % QK_K, 0);
    debug_assert_eq!(row_bytes.len(), (out.len() / QK_K) * BLOCK_IQ4_XS_BYTES);
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_IQ4_XS_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let base = blk_idx * QK_K;

        for ib in 0..8 {
            let ls_lo = (scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F;
            let ls_hi = ((scales_h >> (2 * ib)) & 3) as u8;
            let ls = (ls_lo | (ls_hi << 4)) as i32;
            let dl = d * ((ls - 32) as f32);
            let q = &qs[ib * 16..(ib + 1) * 16];
            let o = base + ib * 32;
            for j in 0..16 {
                out[o + j] = dl * (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32);
                out[o + j + 16] = dl * (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32);
            }
        }
    }
}

#[inline]
pub fn dot_iq4_xs_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK_K, 0);
    debug_assert_eq!(row_bytes.len(), (x.len() / QK_K) * BLOCK_IQ4_XS_BYTES);
    let mut total = 0.0f32;
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_IQ4_XS_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let xb = &x[blk_idx * QK_K..(blk_idx + 1) * QK_K];

        let mut blk_sum = 0.0f32;
        for ib in 0..8 {
            let ls_lo = (scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F;
            let ls_hi = ((scales_h >> (2 * ib)) & 3) as u8;
            let ls = (ls_lo | (ls_hi << 4)) as i32;
            let dl = d * ((ls - 32) as f32);
            let q = &qs[ib * 16..(ib + 1) * 16];
            let xc = &xb[ib * 32..(ib + 1) * 32];
            let mut acc = 0.0f32;
            for j in 0..16 {
                acc += (KVALUES_IQ4NL[(q[j] & 0x0F) as usize] as f32) * xc[j]
                    + (KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32) * xc[j + 16];
            }
            blk_sum += dl * acc;
        }
        total += blk_sum;
    }
    total
}

// ============================================================================
// PrismML Ternary Quants (Q2_0_g128 & PTQ1_0)
// ============================================================================

/// Bit packing convention for Q2_0_g128 32-byte payload (128 weights).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q2Layout {
    /// Linear/contiguous: byte j holds elements 4*j + {0,1,2,3} at bit shifts {0,2,4,6}.
    Linear,
    /// Strided (ggml Q4_0/TQ2_0 style): byte j holds elements j, j+32, j+64, j+96 at bit shifts {0,2,4,6}.
    Strided32,
}

/// Dequantize a single row of `Q2_0_g128` blocks into `out` (length = `n_blocks * 128`).
#[inline]
pub fn dequantize_row_q2_0(row_bytes: &[u8], out: &mut [f32], layout: Q2Layout) {
    debug_assert_eq!(out.len() % QK2_0, 0);
    debug_assert_eq!(row_bytes.len(), (out.len() / QK2_0) * BLOCK_Q2_0_BYTES);

    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_Q2_0_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..34];
        let base = blk_idx * QK2_0;

        match layout {
            Q2Layout::Linear => {
                for (j, &b) in qs.iter().enumerate() {
                    let o = base + j * 4;
                    out[o] = ((b & 3) as i32 - 1) as f32 * d;
                    out[o + 1] = (((b >> 2) & 3) as i32 - 1) as f32 * d;
                    out[o + 2] = (((b >> 4) & 3) as i32 - 1) as f32 * d;
                    out[o + 3] = (((b >> 6) & 3) as i32 - 1) as f32 * d;
                }
            }
            Q2Layout::Strided32 => {
                for (j, &b) in qs.iter().enumerate() {
                    out[base + j] = ((b & 3) as i32 - 1) as f32 * d;
                    out[base + 32 + j] = (((b >> 2) & 3) as i32 - 1) as f32 * d;
                    out[base + 64 + j] = (((b >> 4) & 3) as i32 - 1) as f32 * d;
                    out[base + 96 + j] = (((b >> 6) & 3) as i32 - 1) as f32 * d;
                }
            }
        }
    }
}

/// Fast dot product between a `Q2_0_g128` weight row and an `f32` activation vector.
#[inline]
pub fn dot_q2_0_f32(row_bytes: &[u8], x: &[f32], layout: Q2Layout) -> f32 {
    debug_assert_eq!(x.len() % QK2_0, 0);
    debug_assert_eq!(row_bytes.len(), (x.len() / QK2_0) * BLOCK_Q2_0_BYTES);

    let mut total = 0.0f32;
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_Q2_0_BYTES).enumerate() {
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let qs = &blk[2..34];
        let xb = &x[blk_idx * QK2_0..(blk_idx + 1) * QK2_0];
        let mut acc = 0.0f32;

        match layout {
            Q2Layout::Linear => {
                for (j, &b) in qs.iter().enumerate() {
                    let o = j * 4;
                    let q0 = (b & 3) as i32 - 1;
                    let q1 = ((b >> 2) & 3) as i32 - 1;
                    let q2 = ((b >> 4) & 3) as i32 - 1;
                    let q3 = ((b >> 6) & 3) as i32 - 1;
                    acc += (q0 as f32) * xb[o]
                        + (q1 as f32) * xb[o + 1]
                        + (q2 as f32) * xb[o + 2]
                        + (q3 as f32) * xb[o + 3];
                }
            }
            Q2Layout::Strided32 => {
                for (j, &b) in qs.iter().enumerate() {
                    let q0 = (b & 3) as i32 - 1;
                    let q1 = ((b >> 2) & 3) as i32 - 1;
                    let q2 = ((b >> 4) & 3) as i32 - 1;
                    let q3 = ((b >> 6) & 3) as i32 - 1;
                    acc += (q0 as f32) * xb[j]
                        + (q1 as f32) * xb[32 + j]
                        + (q2 as f32) * xb[64 + j]
                        + (q3 as f32) * xb[96 + j];
                }
            }
        }
        total += d * acc;
    }
    total
}

/// Dequantize a single row of `PTQ1_0` (Prism base-3 ternary, group 128) blocks into `out`.
/// Block layout (28 bytes): `qs[24]` (16-byte stage + 8-byte stage, 5 trits/byte = 120 weights),
/// `qh[2]` (4 trits/byte = 8 weights), `d: f16` (bytes [26..28]).
#[inline]
pub fn dequantize_row_ptq1_0(row_bytes: &[u8], out: &mut [f32]) {
    debug_assert_eq!(out.len() % QK_PTQ1_0, 0);
    debug_assert_eq!(row_bytes.len(), (out.len() / QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES);
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];

    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_PTQ1_0_BYTES).enumerate() {
        let qs = &blk[0..24];
        let qh = &blk[24..26];
        let d = f16::from_le_bytes([blk[26], blk[27]]).to_f32();
        let mut o = blk_idx * QK_PTQ1_0;

        for &p3 in &POW3 {
            for m in 0..16 {
                let q = qs[m].wrapping_mul(p3);
                let xi = ((q as u16 * 3) >> 8) as i32 - 1;
                out[o] = (xi as f32) * d;
                o += 1;
            }
        }
        for &p3 in &POW3 {
            for m in 0..8 {
                let q = qs[16 + m].wrapping_mul(p3);
                let xi = ((q as u16 * 3) >> 8) as i32 - 1;
                out[o] = (xi as f32) * d;
                o += 1;
            }
        }
        for &p3 in &POW3[..4] {
            for h in 0..2 {
                let q = qh[h].wrapping_mul(p3);
                let xi = ((q as u16 * 3) >> 8) as i32 - 1;
                out[o] = (xi as f32) * d;
                o += 1;
            }
        }
    }
}

/// Fast CPU dot product between a `PTQ1_0` weight row and an `f32` activation vector
/// using the exact telescoping base-3 collapse identity.
#[inline]
pub fn dot_ptq1_0_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    debug_assert_eq!(x.len() % QK_PTQ1_0, 0);
    debug_assert_eq!(row_bytes.len(), (x.len() / QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES);
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];

    let mut total = 0.0f32;
    for (blk_idx, blk) in row_bytes.chunks_exact(BLOCK_PTQ1_0_BYTES).enumerate() {
        let qs = &blk[0..24];
        let qh = &blk[24..26];
        let d = f16::from_le_bytes([blk[26], blk[27]]).to_f32();
        let xb = &x[blk_idx * QK_PTQ1_0..(blk_idx + 1) * QK_PTQ1_0];
        let mut acc = 0.0f32;
        let mut o = 0usize;

        for &p3 in &POW3 {
            for m in 0..16 {
                let q = qs[m].wrapping_mul(p3);
                let xi = ((q as u16 * 3) >> 8) as i32 - 1;
                acc += (xi as f32) * xb[o];
                o += 1;
            }
        }
        for &p3 in &POW3 {
            for m in 0..8 {
                let q = qs[16 + m].wrapping_mul(p3);
                let xi = ((q as u16 * 3) >> 8) as i32 - 1;
                acc += (xi as f32) * xb[o];
                o += 1;
            }
        }
        for &p3 in &POW3[..4] {
            for h in 0..2 {
                let q = qh[h].wrapping_mul(p3);
                let xi = ((q as u16 * 3) >> 8) as i32 - 1;
                acc += (xi as f32) * xb[o];
                o += 1;
            }
        }
        total += d * acc;
    }
    total
}

// ============================================================================
// Unified Row Dispatch (used by mixed-quant GGUFs like Qwen3.6-35B-A3B Q4_K_M)
// ============================================================================

pub fn dequantize_row(ggml_type: u32, row_bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    match ggml_type {
        GGML_TYPE_F32 => {
            debug_assert_eq!(row_bytes.len(), out.len() * 4);
            for (o, c) in out.iter_mut().zip(row_bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        GGML_TYPE_F16 => dequantize_row_f16(row_bytes, out),
        GGML_TYPE_BF16 => dequantize_row_bf16(row_bytes, out),
        GGML_TYPE_Q4_0 => dequantize_row_q4_0(row_bytes, out),
        GGML_TYPE_Q8_0 => dequantize_row_q8_0(row_bytes, out),
        GGML_TYPE_Q4_K => dequantize_row_q4_k(row_bytes, out),
        GGML_TYPE_Q5_K => dequantize_row_q5_k(row_bytes, out),
        GGML_TYPE_Q6_K => dequantize_row_q6_k(row_bytes, out),
        GGML_TYPE_IQ4_NL => dequantize_row_iq4_nl(row_bytes, out),
        GGML_TYPE_IQ4_XS => dequantize_row_iq4_xs(row_bytes, out),
        GGML_TYPE_Q2_0_G128 => dequantize_row_q2_0(row_bytes, out, Q2Layout::Linear),
        GGML_TYPE_PTQ1_0 => dequantize_row_ptq1_0(row_bytes, out),
        other => {
            return Err(format!(
                "dequantize_row not implemented for {} ({other})",
                ggml_type_name(other)
            ));
        }
    }
    Ok(())
}

pub fn dot_row_f32(ggml_type: u32, row_bytes: &[u8], x: &[f32]) -> Result<f32, String> {
    let val = match ggml_type {
        GGML_TYPE_F32 => {
            debug_assert_eq!(row_bytes.len(), x.len() * 4);
            let mut sum = 0.0f32;
            for (&xv, c) in x.iter().zip(row_bytes.chunks_exact(4)) {
                sum += f32::from_le_bytes(c.try_into().unwrap()) * xv;
            }
            sum
        }
        GGML_TYPE_F16 => dot_f16_f32(row_bytes, x),
        GGML_TYPE_BF16 => dot_bf16_f32(row_bytes, x),
        GGML_TYPE_Q4_0 => dot_q4_0_f32(row_bytes, x),
        GGML_TYPE_Q8_0 => dot_q8_0_f32(row_bytes, x),
        GGML_TYPE_Q4_K => dot_q4_k_f32(row_bytes, x),
        GGML_TYPE_Q5_K => dot_q5_k_f32(row_bytes, x),
        GGML_TYPE_Q6_K => dot_q6_k_f32(row_bytes, x),
        GGML_TYPE_IQ4_NL => dot_iq4_nl_f32(row_bytes, x),
        GGML_TYPE_IQ4_XS => dot_iq4_xs_f32(row_bytes, x),
        GGML_TYPE_Q2_0_G128 => dot_q2_0_f32(row_bytes, x, Q2Layout::Linear),
        GGML_TYPE_PTQ1_0 => dot_ptq1_0_f32(row_bytes, x),
        other => {
            return Err(format!(
                "dot_row_f32 not implemented for {} ({other})",
                ggml_type_name(other)
            ));
        }
    };
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    fn make_x(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i as f32 * 0.37).sin()) * 1.5 - 0.2).collect()
    }

    fn assert_close(a: f32, b: f32, tol: f32, label: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{label}: got {a}, expected {b} (diff {})",
            (a - b).abs()
        );
    }

    #[test]
    fn test_f16_and_bf16() {
        let vals = [0.0f32, 1.5, -2.25, 0.125, -42.5, 3.0, 0.5, -0.75];
        let x = make_x(vals.len());

        let f16_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_le_bytes())
            .collect();
        let mut dq = vec![0.0f32; vals.len()];
        dequantize_row_f16(&f16_bytes, &mut dq);
        assert_close(dot_f16_f32(&f16_bytes, &x), ref_dot(&dq, &x), 1e-4, "f16");
        for (&a, &b) in dq.iter().zip(&vals) {
            assert_close(a, b, 1e-2, "f16 val");
        }

        let bf16_bytes: Vec<u8> = vals
            .iter()
            .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        dequantize_row_bf16(&bf16_bytes, &mut dq);
        assert_close(
            dot_bf16_f32(&bf16_bytes, &x),
            ref_dot(&dq, &x),
            1e-4,
            "bf16",
        );
        for (&a, &b) in dq.iter().zip(&vals) {
            assert_close(a, b, 5e-2, "bf16 val");
        }
    }

    #[test]
    fn test_q4_0_and_q8_0_parity() {
        let x = make_x(64);

        // Q4_0: 2 blocks
        let mut q4 = vec![0u8; 2 * BLOCK_Q4_0_BYTES];
        for b in 0..2 {
            let off = b * BLOCK_Q4_0_BYTES;
            let scale = f16::from_f32(if b == 0 { 0.25 } else { -0.5 }).to_le_bytes();
            q4[off..off + 2].copy_from_slice(&scale);
            for j in 0..16 {
                q4[off + 2 + j] = ((j as u8) & 0xF) | (((15 - j as u8) & 0xF) << 4);
            }
        }
        let mut dq = vec![0.0f32; 64];
        dequantize_row_q4_0(&q4, &mut dq);
        assert_close(dq[0], -8.0 * 0.25, 1e-5, "q4_0 elem 0");
        assert_close(dq[16], 7.0 * 0.25, 1e-5, "q4_0 elem 16");
        assert_close(dot_q4_0_f32(&q4, &x), ref_dot(&dq, &x), 1e-4, "q4_0 dot");

        // Q8_0: 2 blocks
        let mut q8 = vec![0u8; 2 * BLOCK_Q8_0_BYTES];
        for b in 0..2 {
            let off = b * BLOCK_Q8_0_BYTES;
            let scale = f16::from_f32(0.125).to_le_bytes();
            q8[off..off + 2].copy_from_slice(&scale);
            for j in 0..32 {
                q8[off + 2 + j] = ((j as i8) * 3 - 40) as u8;
            }
        }
        dequantize_row_q8_0(&q8, &mut dq);
        assert_close(dq[0], -40.0 * 0.125, 1e-5, "q8_0 elem 0");
        assert_close(dot_q8_0_f32(&q8, &x), ref_dot(&dq, &x), 1e-4, "q8_0 dot");
    }

    #[test]
    fn test_q4_k_bit_exact_and_dot_parity() {
        let x = make_x(QK_K);
        let mut blk = vec![0u8; BLOCK_Q4_K_BYTES];
        blk[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes()); // d
        blk[2..4].copy_from_slice(&f16::from_f32(0.25).to_le_bytes()); // dmin
        // Pack 6-bit scales/mins: j=0..4 use lower 6 bits of scales[0..8], j=4..8 use scales[8..12] + top 2 bits
        for i in 0..12 {
            blk[4 + i] = ((i * 29 + 7) & 0xFF) as u8;
        }
        for i in 0..128 {
            blk[16 + i] = ((i * 17 + 3) & 0xFF) as u8;
        }

        let mut dq = vec![0.0f32; QK_K];
        dequantize_row_q4_k(&blk, &mut dq);

        // Spot check sub-block 0 (j=0) and sub-block 5 (j=5, uses packed upper bits!)
        let (sc0, m0) = get_scale_min_k4(0, &blk[4..16]);
        let expected_0 = 0.5 * (sc0 as f32) * ((blk[16] & 0xF) as f32) - 0.25 * (m0 as f32);
        assert_close(dq[0], expected_0, 1e-5, "q4_k elem 0");

        let (sc5, m5) = get_scale_min_k4(5, &blk[4..16]);
        let expected_160 =
            0.5 * (sc5 as f32) * ((blk[16 + 64] >> 4) as f32) - 0.25 * (m5 as f32);
        assert_close(dq[160], expected_160, 1e-5, "q4_k elem 160 (j=5)");

        assert_close(dot_q4_k_f32(&blk, &x), ref_dot(&dq, &x), 1e-3, "q4_k dot");
    }

    #[test]
    fn test_q5_k_bit_exact_and_dot_parity() {
        let x = make_x(QK_K);
        let mut blk = vec![0u8; BLOCK_Q5_K_BYTES];
        blk[0..2].copy_from_slice(&f16::from_f32(0.25).to_le_bytes());
        blk[2..4].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());
        for i in 0..12 {
            blk[4 + i] = ((i * 37 + 11) & 0xFF) as u8;
        }
        for i in 0..32 {
            blk[16 + i] = ((i * 19 + 5) & 0xFF) as u8; // qh
        }
        for i in 0..128 {
            blk[48 + i] = ((i * 23 + 13) & 0xFF) as u8; // qs
        }

        let mut dq = vec![0.0f32; QK_K];
        dequantize_row_q5_k(&blk, &mut dq);
        assert_close(dot_q5_k_f32(&blk, &x), ref_dot(&dq, &x), 1e-3, "q5_k dot");
    }

    #[test]
    fn test_q6_k_bit_exact_and_dot_parity() {
        let x = make_x(QK_K);
        let mut blk = vec![0u8; BLOCK_Q6_K_BYTES];
        for i in 0..128 {
            blk[i] = ((i * 31 + 9) & 0xFF) as u8; // ql
        }
        for i in 0..64 {
            blk[128 + i] = ((i * 47 + 3) & 0xFF) as u8; // qh
        }
        for i in 0..16 {
            blk[192 + i] = ((i as i8) * 5 - 35) as u8; // signed scales
        }
        blk[208..210].copy_from_slice(&f16::from_f32(0.0625).to_le_bytes());

        let mut dq = vec![0.0f32; QK_K];
        dequantize_row_q6_k(&blk, &mut dq);

        // Spot check elem 0: ql[0]&0xF | (qh[0]&3)<<4 - 32
        let q1 = ((blk[0] & 0xF) | ((blk[128] & 3) << 4)) as i32 - 32;
        let expected_0 = 0.0625 * (blk[192] as i8 as f32) * (q1 as f32);
        assert_close(dq[0], expected_0, 1e-5, "q6_k elem 0");

        assert_close(dot_q6_k_f32(&blk, &x), ref_dot(&dq, &x), 1e-3, "q6_k dot");
    }

    #[test]
    fn test_iq4_nl_and_iq4_xs_parity() {
        let x = make_x(QK_K);

        // IQ4_NL: 8 blocks of 32 = 256 elems
        let mut nl = vec![0u8; 8 * BLOCK_IQ4_NL_BYTES];
        for b in 0..8 {
            let off = b * BLOCK_IQ4_NL_BYTES;
            nl[off..off + 2].copy_from_slice(&f16::from_f32(0.015625).to_le_bytes());
            for j in 0..16 {
                nl[off + 2 + j] = ((j as u8) & 0xF) | ((((j + 5) as u8) & 0xF) << 4);
            }
        }
        let mut dq = vec![0.0f32; QK_K];
        dequantize_row_iq4_nl(&nl, &mut dq);
        assert_close(dq[0], 0.015625 * (-127.0), 1e-5, "iq4_nl elem 0");
        assert_close(
            dot_iq4_nl_f32(&nl, &x),
            ref_dot(&dq, &x),
            1e-3,
            "iq4_nl dot",
        );

        // IQ4_XS: 1 block of 256 elems
        let mut xs = vec![0u8; BLOCK_IQ4_XS_BYTES];
        xs[0..2].copy_from_slice(&f16::from_f32(0.0078125).to_le_bytes());
        xs[2..4].copy_from_slice(&0b10_01_11_00_01_10_00_11u16.to_le_bytes());
        xs[4..8].copy_from_slice(&[0x3A, 0x72, 0xE1, 0x4C]);
        for i in 0..128 {
            xs[8 + i] = ((i * 13 + 7) & 0xFF) as u8;
        }
        dequantize_row_iq4_xs(&xs, &mut dq);
        // Sub-block 0: ls_lo = 0xA (10), ls_hi = 0b11 (3) => ls = 10 | 48 = 58 => ls - 32 = 26
        let dl0 = 0.0078125 * 26.0;
        let expected_0 = dl0 * (KVALUES_IQ4NL[(xs[8] & 0xF) as usize] as f32);
        assert_close(dq[0], expected_0, 1e-5, "iq4_xs elem 0");
        assert_close(
            dot_iq4_xs_f32(&xs, &x),
            ref_dot(&dq, &x),
            1e-3,
            "iq4_xs dot",
        );
    }

    #[test]
    fn test_tensor_byte_size_qwen36_moe_shapes() {
        // 3D routed expert tensor: [2048, 512, 256] in Q4_K
        let sz = tensor_byte_size(&[2048, 512, 256], GGML_TYPE_Q4_K).unwrap();
        assert_eq!(sz, (2048 / 256) * 144 * 512 * 256);
        // Same tensor in IQ4_XS
        let sz_iq = tensor_byte_size(&[2048, 512, 256], GGML_TYPE_IQ4_XS).unwrap();
        assert_eq!(sz_iq, (2048 / 256) * 136 * 512 * 256);
    }
}
