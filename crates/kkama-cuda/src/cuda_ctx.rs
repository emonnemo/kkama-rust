#![allow(dead_code)]

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::ptr;

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUdeviceptr = u64;

const CUDA_SUCCESS: CUresult = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;

#[link(name = "cuda")]
unsafe extern "C" {
    fn cuInit(flags: c_uint) -> CUresult;
    fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
    fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
    fn cuCtxCreate_v2(pctx: *mut CUcontext, flags: c_uint, dev: CUdevice) -> CUresult;
    fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult;
    fn cuCtxSynchronize() -> CUresult;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
    fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
    fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
    fn cuMemsetD8_v2(dst: CUdeviceptr, uc: u8, n: usize) -> CUresult;
    fn cuMemcpyHtoD_v2(dst: CUdeviceptr, src: *const c_void, byte_count: usize) -> CUresult;
    fn cuMemcpyDtoH_v2(dst: *mut c_void, src: CUdeviceptr, byte_count: usize) -> CUresult;
    fn cuMemcpyHtoDAsync_v2(
        dst: CUdeviceptr,
        src: *const c_void,
        byte_count: usize,
        hstream: CUstream,
    ) -> CUresult;
    fn cuMemcpyDtoHAsync_v2(
        dst: *mut c_void,
        src: CUdeviceptr,
        byte_count: usize,
        hstream: CUstream,
    ) -> CUresult;
    fn cuMemHostAlloc(pp: *mut *mut c_void, bytesize: usize, flags: c_uint) -> CUresult;
    fn cuMemFreeHost(p: *mut c_void) -> CUresult;
    fn cuStreamCreate(phstream: *mut CUstream, flags: c_uint) -> CUresult;
    fn cuStreamSynchronize(hstream: CUstream) -> CUresult;
    fn cuStreamDestroy_v2(hstream: CUstream) -> CUresult;
    fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    fn cuModuleUnload(hmod: CUmodule) -> CUresult;
    fn cuModuleGetFunction(
        hfunc: *mut CUfunction,
        hmod: CUmodule,
        name: *const c_char,
    ) -> CUresult;
    fn cuLaunchKernel(
        f: CUfunction,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        shared_mem_bytes: c_uint,
        hstream: CUstream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult;
    fn cuGetErrorName(error: CUresult, pstr: *mut *const c_char) -> CUresult;
}

#[inline]
pub fn cu_check(res: CUresult, op: &str) -> Result<(), String> {
    if res == CUDA_SUCCESS {
        return Ok(());
    }
    let mut name_ptr: *const c_char = ptr::null();
    let err_name = unsafe {
        if cuGetErrorName(res, &mut name_ptr) == CUDA_SUCCESS && !name_ptr.is_null() {
            CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
        } else {
            format!("CUresult({res})")
        }
    };
    Err(format!("CUDA error in {op}: {err_name} (code {res})"))
}

pub struct CudaContext {
    ctx: CUcontext,
    pub device_name: String,
}

impl CudaContext {
    pub fn new(device_ordinal: i32) -> Result<Self, String> {
        unsafe {
            cu_check(cuInit(0), "cuInit")?;
            let mut dev: CUdevice = 0;
            cu_check(cuDeviceGet(&mut dev, device_ordinal), "cuDeviceGet")?;
            let mut name_buf = [0i8; 256];
            cu_check(
                cuDeviceGetName(name_buf.as_mut_ptr() as *mut c_char, 256, dev),
                "cuDeviceGetName",
            )?;
            let device_name = CStr::from_ptr(name_buf.as_ptr() as *const c_char)
                .to_string_lossy()
                .into_owned();
            let mut ctx: CUcontext = ptr::null_mut();
            cu_check(cuCtxCreate_v2(&mut ctx, 0, dev), "cuCtxCreate_v2")?;
            Ok(Self { ctx, device_name })
        }
    }

    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe { cu_check(cuMemGetInfo_v2(&mut free, &mut total), "cuMemGetInfo_v2")? };
        Ok((free, total))
    }

    pub fn synchronize(&self) -> Result<(), String> {
        unsafe { cu_check(cuCtxSynchronize(), "cuCtxSynchronize") }
    }

    pub fn create_stream(&self) -> Result<CudaStream, String> {
        let mut s: CUstream = ptr::null_mut();
        unsafe { cu_check(cuStreamCreate(&mut s, CU_STREAM_NON_BLOCKING), "cuStreamCreate")? };
        Ok(CudaStream { raw: s })
    }

    pub fn load_ptx(&self, ptx: &str) -> Result<CudaModule, String> {
        let c_ptx = CString::new(ptx).map_err(|e| format!("PTX contains interior NUL: {e}"))?;
        let mut module: CUmodule = ptr::null_mut();
        unsafe {
            cu_check(
                cuModuleLoadData(&mut module, c_ptx.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;
        }
        Ok(CudaModule { raw: module })
    }

    pub fn alloc(&self, bytes: usize) -> Result<CudaBuffer, String> {
        let alloc_bytes = bytes.max(16);
        let mut ptr: CUdeviceptr = 0;
        unsafe { cu_check(cuMemAlloc_v2(&mut ptr, alloc_bytes), "cuMemAlloc_v2")? };
        Ok(CudaBuffer {
            ptr,
            len: alloc_bytes,
        })
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<CudaBuffer, String> {
        let buf = self.alloc(bytes)?;
        buf.zero()?;
        Ok(buf)
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<CudaBuffer, String> {
        let buf = self.alloc(data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<CudaBuffer, String> {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
        };
        self.upload_bytes(bytes)
    }

    pub fn alloc_pinned<T: Copy>(&self, len: usize) -> Result<PinnedHostBuf<T>, String> {
        let bytes = (len * std::mem::size_of::<T>()).max(64);
        let mut p: *mut c_void = ptr::null_mut();
        unsafe {
            cu_check(
                cuMemHostAlloc(
                    &mut p,
                    bytes,
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                ),
                "cuMemHostAlloc",
            )?;
            ptr::write_bytes(p as *mut u8, 0, bytes);
        }
        Ok(PinnedHostBuf {
            ptr: p as *mut T,
            len,
            _marker: PhantomData,
        })
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                let _ = cuCtxDestroy_v2(self.ctx);
            }
        }
    }
}

pub struct CudaStream {
    pub raw: CUstream,
}

impl CudaStream {
    pub fn sync(&self) -> Result<(), String> {
        unsafe { cu_check(cuStreamSynchronize(self.raw), "cuStreamSynchronize") }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = cuStreamDestroy_v2(self.raw);
            }
        }
    }
}

pub struct CudaModule {
    raw: CUmodule,
}

impl CudaModule {
    pub fn func(&self, name: &str) -> Result<CudaFunction, String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let mut f: CUfunction = ptr::null_mut();
        unsafe {
            cu_check(
                cuModuleGetFunction(&mut f, self.raw, cname.as_ptr()),
                &format!("cuModuleGetFunction({name})"),
            )?;
        }
        Ok(CudaFunction { raw: f })
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = cuModuleUnload(self.raw);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct CudaFunction {
    raw: CUfunction,
}

impl CudaFunction {
    #[inline]
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: &CudaStream,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        unsafe {
            cu_check(
                cuLaunchKernel(
                    self.raw,
                    grid.0,
                    grid.1,
                    grid.2,
                    block.0,
                    block.1,
                    block.2,
                    shared_mem_bytes,
                    stream.raw,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }
}

pub struct CudaBuffer {
    pub ptr: CUdeviceptr,
    pub len: usize,
}

impl CudaBuffer {
    pub fn zero(&self) -> Result<(), String> {
        unsafe { cu_check(cuMemsetD8_v2(self.ptr, 0, self.len), "cuMemsetD8_v2") }
    }

    pub fn copy_from_host(&self, src: &[u8]) -> Result<(), String> {
        debug_assert!(src.len() <= self.len);
        unsafe {
            cu_check(
                cuMemcpyHtoD_v2(self.ptr, src.as_ptr() as *const c_void, src.len()),
                "cuMemcpyHtoD_v2",
            )
        }
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), String> {
        debug_assert!(dst.len() <= self.len);
        unsafe {
            cu_check(
                cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len()),
                "cuMemcpyDtoH_v2",
            )
        }
    }

    pub fn copy_from_host_async<T>(
        &self,
        src: &[T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        let bytes = src.len() * std::mem::size_of::<T>();
        debug_assert!(bytes <= self.len);
        unsafe {
            cu_check(
                cuMemcpyHtoDAsync_v2(
                    self.ptr,
                    src.as_ptr() as *const c_void,
                    bytes,
                    stream.raw,
                ),
                "cuMemcpyHtoDAsync_v2",
            )
        }
    }

    pub fn copy_to_host_async<T>(
        &self,
        dst: &mut [T],
        stream: &CudaStream,
    ) -> Result<(), String> {
        let bytes = dst.len() * std::mem::size_of::<T>();
        debug_assert!(bytes <= self.len);
        unsafe {
            cu_check(
                cuMemcpyDtoHAsync_v2(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    bytes,
                    stream.raw,
                ),
                "cuMemcpyDtoHAsync_v2",
            )
        }
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = cuMemFree_v2(self.ptr);
            }
        }
    }
}

pub struct PinnedHostBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
    _marker: PhantomData<T>,
}

unsafe impl<T: Copy + Send> Send for PinnedHostBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for PinnedHostBuf<T> {}

impl<T: Copy> PinnedHostBuf<T> {
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T: Copy> Drop for PinnedHostBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cuMemFreeHost(self.ptr as *mut c_void);
            }
        }
    }
}
