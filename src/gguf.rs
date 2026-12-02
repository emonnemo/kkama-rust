use half::f16;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q2_0_G128: u32 = 42;
pub const GGML_TYPE_PTQ1_0: u32 = 143;

pub const QK4_0: usize = 32;
pub const BLOCK_Q4_0_BYTES: usize = 18; // 2 bytes f16 scale + 16 bytes packed 4-bit nibbles

pub const QK2_0: usize = 128;
pub const BLOCK_Q2_0_BYTES: usize = 34; // 2 bytes f16 scale + 32 bytes packed 2-bit codes

pub const QK_PTQ1_0: usize = 128;
pub const BLOCK_PTQ1_0_BYTES: usize = 28; // 24 bytes qs (120 trits) + 2 bytes qh (8 trits) + 2 bytes f16 scale

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            GgufValue::U32(v) => Some(v),
            GgufValue::I32(v) => u32::try_from(v).ok(),
            GgufValue::U64(v) => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            GgufValue::U32(v) => Some(v as usize),
            GgufValue::I32(v) => usize::try_from(v).ok(),
            GgufValue::U64(v) => usize::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            GgufValue::F32(v) => Some(v),
            GgufValue::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            GgufValue::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// GGML dimension order: dims[0] is inner/contiguous dimension (columns), dims[1] is rows.
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Offset relative to `data_offset` in bytes.
    pub offset: u64,
    pub byte_size: usize,
}

#[allow(dead_code)]
pub struct GgufFile {
    mmap: Mmap,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub data_offset: usize,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.bytes.len() {
            return Err(format!(
                "unexpected EOF at offset {} (needed {} bytes, len {})",
                self.pos,
                n,
                self.bytes.len()
            ));
        }
        let slice = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_exact(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }
    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_exact(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.read_exact(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }
    fn read_str(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_exact(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue, String> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_str()?)),
            9 => {
                let atype = self.read_u32()?;
                let alen = self.read_u64()? as usize;
                let mut arr = Vec::with_capacity(alen);
                for _ in 0..alen {
                    arr.push(self.read_value(atype)?);
                }
                Ok(GgufValue::Array(arr))
            }
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(format!("unknown GGUF value type: {other}")),
        }
    }
}

fn tensor_byte_size(dims: &[u64], ggml_type: u32) -> Result<usize, String> {
    let n_elems: usize = dims.iter().map(|&d| d as usize).product();
    match ggml_type {
        GGML_TYPE_F32 => Ok(n_elems * 4),
        GGML_TYPE_Q4_0 => {
            if n_elems % QK4_0 != 0 {
                return Err(format!(
                    "Q4_0 tensor element count {n_elems} not divisible by {QK4_0}"
                ));
            }
            Ok((n_elems / QK4_0) * BLOCK_Q4_0_BYTES)
        }
        GGML_TYPE_Q2_0_G128 => {
            if n_elems % QK2_0 != 0 {
                return Err(format!(
                    "Q2_0_g128 tensor element count {n_elems} not divisible by {QK2_0}"
                ));
            }
            Ok((n_elems / QK2_0) * BLOCK_Q2_0_BYTES)
        }
        GGML_TYPE_PTQ1_0 => {
            if n_elems % QK_PTQ1_0 != 0 {
                return Err(format!(
                    "PTQ1_0 tensor element count {n_elems} not divisible by {QK_PTQ1_0}"
                ));
            }
            Ok((n_elems / QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES)
        }
        other => Err(format!("unsupported ggml_type: {other}")),
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("failed to open {}: {e}", path.as_ref().display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("failed to mmap {}: {e}", path.as_ref().display()))?;

        let mut cur = Cursor::new(&mmap);
        let magic = cur.read_exact(4)?;
        if magic != b"GGUF" {
            return Err(format!("invalid GGUF magic: {magic:?}"));
        }

        let version = cur.read_u32()?;
        if version != 3 {
            return Err(format!("unsupported GGUF version: {version} (expected 3)"));
        }

        let n_tensors = cur.read_u64()? as usize;
        let n_kv = cur.read_u64()? as usize;

        let mut metadata = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.read_str()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.read_str()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.read_u64()?);
            }
            let ggml_type = cur.read_u32()?;
            let offset = cur.read_u64()?;
            let byte_size = tensor_byte_size(&dims, ggml_type)?;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                    byte_size,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(32);
        let data_offset = (cur.pos + alignment - 1) / alignment * alignment;

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], String> {
        let info = self.tensor_info(name)?;
        let start = self.data_offset + info.offset as usize;
        let end = start + info.byte_size;
        if end > self.mmap.len() {
            return Err(format!("tensor '{name}' exceeds file length"));
        }
        Ok(&self.mmap[start..end])
    }

    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let info = self.tensor_info(name)?;
        if info.ggml_type != GGML_TYPE_F32 {
            return Err(format!(
                "tensor '{name}' expected F32 (0), got {}",
                info.ggml_type
            ));
        }
        let bytes = self.tensor_bytes(name)?;
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(out)
    }

    /// Raw slice of the entire mmap'd GGUF file (page-aligned at offset 0),
    /// suitable for zero-copy Metal buffer creation on Apple Silicon.
    pub fn file_bytes(&self) -> &[u8] {
        &self.mmap[..]
    }

    pub fn meta_u32(&self, key: &str) -> Result<u32, String> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_u32())
            .ok_or_else(|| format!("missing or non-u32 metadata '{key}'"))
    }

    pub fn meta_f32(&self, key: &str) -> Result<f32, String> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_f32())
            .ok_or_else(|| format!("missing or non-f32 metadata '{key}'"))
    }

    pub fn meta_str(&self, key: &str) -> Result<&str, String> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("missing or non-string metadata '{key}'"))
    }
}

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

        // Stage 1: qs[0..16], 5 trits per byte (80 elements)
        for &p3 in &POW3 {
            for m in 0..16 {
                let q = qs[m].wrapping_mul(p3);
                let xi = ((q as u16 * 3) >> 8) as i32 - 1;
                out[o] = (xi as f32) * d;
                o += 1;
            }
        }
        // Stage 2: qs[16..24], 5 trits per byte (40 elements)
        for &p3 in &POW3 {
            for m in 0..8 {
                let q = qs[16 + m].wrapping_mul(p3);
                let xi = ((q as u16 * 3) >> 8) as i32 - 1;
                out[o] = (xi as f32) * d;
                o += 1;
            }
        }
        // Tail: qh[0..2], 4 trits per byte (8 elements)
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
