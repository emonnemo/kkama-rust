pub use crate::quant::*;

use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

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

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U64(v) => Some(v),
            GgufValue::U32(v) => Some(v as u64),
            GgufValue::I32(v) => u64::try_from(v).ok(),
            GgufValue::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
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
        if version != 2 && version != 3 {
            return Err(format!(
                "unsupported GGUF version: {version} (expected 2 or 3)"
            ));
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
                "tensor '{name}' expected F32 (0), got {} ({})",
                ggml_type_name(info.ggml_type),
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

    /// Read a tensor as `Vec<f32>`, automatically converting F32, F16, BF16, or any supported quant.
    pub fn tensor_f32_any(&self, name: &str) -> Result<Vec<f32>, String> {
        let info = self.tensor_info(name)?;
        let n_elems: usize = info.dims.iter().map(|&d| d as usize).product();
        let bytes = self.tensor_bytes(name)?;
        let mut out = vec![0.0f32; n_elems];
        dequantize_row(info.ggml_type, bytes, &mut out)?;
        Ok(out)
    }

    /// Raw slice of the entire mmap'd GGUF file (page-aligned at offset 0),
    /// suitable for zero-copy GPU buffer creation or pinned host registration.
    pub fn file_bytes(&self) -> &[u8] {
        &self.mmap[..]
    }

    pub fn meta_u32(&self, key: &str) -> Result<u32, String> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_u32())
            .ok_or_else(|| format!("missing or non-u32 metadata '{key}'"))
    }

    pub fn meta_usize(&self, key: &str) -> Result<usize, String> {
        self.metadata
            .get(key)
            .and_then(|v| v.as_usize())
            .ok_or_else(|| format!("missing or non-usize metadata '{key}'"))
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
