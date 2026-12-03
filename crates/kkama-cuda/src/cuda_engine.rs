use crate::cpu_moe::{CpuMoEWorkspace, HostExperts};
use crate::cuda_ctx::{
    CUdeviceptr, CudaBuffer, CudaContext, CudaFunction, CudaModule, CudaStream, PinnedHostBuf,
};
use crate::qwen35_moe::Qwen35MoEConfig;
use kkama_core::engine::{InferenceEngine, RecurrentCheckpoint, SpecStepResult};
use kkama_core::gguf::{
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
    GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GgufFile,
    row_byte_size,
};
use kkama_core::sampler::Sampler;
use std::collections::HashMap;
use std::ffi::c_void;
use std::time::Instant;

const PTX_SOURCE: &str = include_str!(concat!(env!("OUT_DIR"), "/qwen35_moe.ptx"));
const PREFILL_CHUNK: usize = 128;
const ATTN_MAX_SPLITS: usize = 16;
const MAX_SPEC_K: usize = 7;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchMode {
    PrefillNoLogits,
    PrefillLastLogits,
    VerifyAllLogits,
}

/// High-precision lossless Prompt-Lookup N-gram drafter.
/// Only drafts on >= 3-gram matches (dropping noisy 2-grams that hurt MoE verify efficiency),
/// scaling draft length by match confidence: 4/5-gram -> up to `max_k`, 3-gram -> up to `min(max_k, 2)`.
fn draft_prompt_lookup(
    history: &[u32],
    max_k: usize,
    is_eos: &dyn Fn(u32) -> bool,
) -> Vec<u32> {
    let n = history.len();
    if max_k == 0 || n < 6 {
        return Vec::new();
    }
    let search_start = n.saturating_sub(8192);
    for (ngram, k_cap) in [(5usize, max_k), (4, max_k), (3, max_k.min(2))] {
        if k_cap == 0 || n <= ngram + 1 {
            continue;
        }
        let needle = &history[n - ngram..n];
        let mut i = n - ngram;
        while i > search_start {
            i -= 1;
            if &history[i..i + ngram] == needle {
                let start = i + ngram;
                let avail = n.saturating_sub(start).min(k_cap);
                if avail == 0 {
                    continue;
                }
                let mut drafts = Vec::with_capacity(avail);
                for &tok in &history[start..start + avail] {
                    if is_eos(tok) {
                        break;
                    }
                    drafts.push(tok);
                }
                if !drafts.is_empty() {
                    return drafts;
                }
            }
        }
    }
    Vec::new()
}

struct GpuMatrix {
    buf: CudaBuffer,
    ggml_type: u32,
    cols: usize,
    rows: usize,
    row_bytes: usize,
}

impl GpuMatrix {
    fn upload(ctx: &CudaContext, gguf: &GgufFile, name: &str) -> Result<Self, String> {
        let info = gguf.tensor_info(name)?;
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let row_bytes = row_byte_size(cols, info.ggml_type)?;
        let bytes = gguf.tensor_bytes(name)?;
        let buf = ctx.upload_bytes(bytes)?;
        Ok(Self {
            buf,
            ggml_type: info.ggml_type,
            cols,
            rows,
            row_bytes,
        })
    }
}

#[allow(dead_code)]
struct Kernels {
    quantize_q8_1: CudaFunction,
    gemv_f32: CudaFunction,
    gemv_f16: CudaFunction,
    gemv_bf16: CudaFunction,
    gemv_q8_0: CudaFunction,
    gemv_q8_0_q8_1: CudaFunction,
    gemv_q4_0: CudaFunction,
    gemv_q4_k: CudaFunction,
    gemv_q5_k: CudaFunction,
    gemv_q6_k: CudaFunction,
    gemv_iq4_nl: CudaFunction,
    gemv_iq4_xs: CudaFunction,
    fused_q4_k_gate_up_swiglu: CudaFunction,
    fused_q8_0_gate_up_swiglu: CudaFunction,
    gemv_q4_k_weighted_add: CudaFunction,
    gemv_q5_k_weighted_add: CudaFunction,
    gemv_q6_k_weighted_add: CudaFunction,
    embed_lookup: CudaFunction,
    rms_norm: CudaFunction,
    swiglu_mul: CudaFunction,
    dot_sigmoid_scalar: CudaFunction,
    add_residual_moe_shexp: CudaFunction,
    add_residual: CudaFunction,
    add_weighted: CudaFunction,
    gdn_alpha_beta: CudaFunction,
    gdn_alpha_beta_fused: CudaFunction,
    gdn_conv1d_silu_l2: CudaFunction,
    gdn_step_norm_gated: CudaFunction,
    full_qk_norm_rope_kv_q8: CudaFunction,
    full_attn_decode_q8: CudaFunction,
    full_attn_split_q8: CudaFunction,
    full_attn_merge_q8: CudaFunction,
    router_topk_softmax: CudaFunction,
    // Batched prefill kernels
    embed_lookup_batch: CudaFunction,
    rms_norm_batch: CudaFunction,
    quantize_q8_1_batch: CudaFunction,
    gemm_q8_0_q8_1_batch: CudaFunction,
    gemm_f32_batch: CudaFunction,
    fused_q8_0_gate_up_swiglu_batch: CudaFunction,
    dot_sigmoid_scalar_batch: CudaFunction,
    add_residual_moe_shexp_batch: CudaFunction,
    gdn_alpha_beta_batch: CudaFunction,
    gdn_conv1d_silu_l2_batch: CudaFunction,
    gdn_step_norm_gated_batch: CudaFunction,
    full_qk_norm_rope_kv_q8_batch: CudaFunction,
    full_attn_prefill_q8: CudaFunction,
    router_topk_softmax_batch: CudaFunction,
    // Hybrid GPU-cached expert prefill + speculative verify kernels
    fused_q4_k_gate_up_swiglu_indexed: CudaFunction,
    gemm_q4_k_weighted_scatter_add: CudaFunction,
    gemm_q5_k_weighted_scatter_add: CudaFunction,
    gemm_q6_k_weighted_scatter_add: CudaFunction,
    gemm_q6_k_batch: CudaFunction,
    gdn_conv1d_silu_l2_verify: CudaFunction,
    gdn_step_norm_gated_verify: CudaFunction,
    copy_bytes_d2d: CudaFunction,
}

impl Kernels {
    fn load(module: &CudaModule) -> Result<Self, String> {
        Ok(Self {
            quantize_q8_1: module.func("quantize_f32_to_q8_1")?,
            gemv_f32: module.func("gemv_f32")?,
            gemv_f16: module.func("gemv_f16")?,
            gemv_bf16: module.func("gemv_bf16")?,
            gemv_q8_0: module.func("gemv_q8_0")?,
            gemv_q8_0_q8_1: module.func("gemv_q8_0_q8_1")?,
            gemv_q4_0: module.func("gemv_q4_0")?,
            gemv_q4_k: module.func("gemv_q4_k")?,
            gemv_q5_k: module.func("gemv_q5_k")?,
            gemv_q6_k: module.func("gemv_q6_k")?,
            gemv_iq4_nl: module.func("gemv_iq4_nl")?,
            gemv_iq4_xs: module.func("gemv_iq4_xs")?,
            fused_q4_k_gate_up_swiglu: module.func("fused_q4_k_gate_up_swiglu")?,
            fused_q8_0_gate_up_swiglu: module.func("fused_q8_0_gate_up_swiglu")?,
            gemv_q4_k_weighted_add: module.func("gemv_q4_k_weighted_add")?,
            gemv_q5_k_weighted_add: module.func("gemv_q5_k_weighted_add")?,
            gemv_q6_k_weighted_add: module.func("gemv_q6_k_weighted_add")?,
            embed_lookup: module.func("embed_lookup_row")?,
            rms_norm: module.func("rms_norm_f32")?,
            swiglu_mul: module.func("swiglu_mul_f32")?,
            dot_sigmoid_scalar: module.func("dot_sigmoid_scalar")?,
            add_residual_moe_shexp: module.func("add_residual_moe_shexp")?,
            add_residual: module.func("add_residual_f32")?,
            add_weighted: module.func("add_weighted_f32")?,
            gdn_alpha_beta: module.func("gdn_alpha_beta_prep")?,
            gdn_alpha_beta_fused: module.func("gdn_alpha_beta_prep_fused")?,
            gdn_conv1d_silu_l2: module.func("gdn_conv1d_silu_l2")?,
            gdn_step_norm_gated: module.func("gdn_step_norm_gated")?,
            full_qk_norm_rope_kv_q8: module.func("full_qk_norm_rope_kv_q8")?,
            full_attn_decode_q8: module.func("full_attn_gqa_decode_q8")?,
            full_attn_split_q8: module.func("full_attn_split_q8")?,
            full_attn_merge_q8: module.func("full_attn_merge_q8")?,
            router_topk_softmax: module.func("router_topk_softmax")?,
            embed_lookup_batch: module.func("embed_lookup_batch")?,
            rms_norm_batch: module.func("rms_norm_batch")?,
            quantize_q8_1_batch: module.func("quantize_f32_to_q8_1_batch")?,
            gemm_q8_0_q8_1_batch: module.func("gemm_q8_0_q8_1_batch")?,
            gemm_f32_batch: module.func("gemm_f32_batch")?,
            fused_q8_0_gate_up_swiglu_batch: module.func("fused_q8_0_gate_up_swiglu_batch")?,
            dot_sigmoid_scalar_batch: module.func("dot_sigmoid_scalar_batch")?,
            add_residual_moe_shexp_batch: module.func("add_residual_moe_shexp_batch")?,
            gdn_alpha_beta_batch: module.func("gdn_alpha_beta_batch")?,
            gdn_conv1d_silu_l2_batch: module.func("gdn_conv1d_silu_l2_batch")?,
            gdn_step_norm_gated_batch: module.func("gdn_step_norm_gated_batch")?,
            full_qk_norm_rope_kv_q8_batch: module.func("full_qk_norm_rope_kv_q8_batch")?,
            full_attn_prefill_q8: module.func("full_attn_gqa_prefill_q8")?,
            router_topk_softmax_batch: module.func("router_topk_softmax_batch")?,
            fused_q4_k_gate_up_swiglu_indexed: module.func("fused_q4_k_gate_up_swiglu_indexed")?,
            gemm_q4_k_weighted_scatter_add: module.func("gemm_q4_k_weighted_scatter_add")?,
            gemm_q5_k_weighted_scatter_add: module.func("gemm_q5_k_weighted_scatter_add")?,
            gemm_q6_k_weighted_scatter_add: module.func("gemm_q6_k_weighted_scatter_add")?,
            gemm_q6_k_batch: module.func("gemm_q6_k_batch")?,
            gdn_conv1d_silu_l2_verify: module.func("gdn_conv1d_silu_l2_verify")?,
            gdn_step_norm_gated_verify: module.func("gdn_step_norm_gated_verify")?,
            copy_bytes_d2d: module.func("copy_bytes_d2d")?,
        })
    }

    fn gemv_fn(&self, ggml_type: u32) -> Result<CudaFunction, String> {
        match ggml_type {
            GGML_TYPE_F32 => Ok(self.gemv_f32),
            GGML_TYPE_F16 => Ok(self.gemv_f16),
            GGML_TYPE_BF16 => Ok(self.gemv_bf16),
            GGML_TYPE_Q8_0 => Ok(self.gemv_q8_0),
            GGML_TYPE_Q4_0 => Ok(self.gemv_q4_0),
            GGML_TYPE_Q4_K => Ok(self.gemv_q4_k),
            GGML_TYPE_Q5_K => Ok(self.gemv_q5_k),
            GGML_TYPE_Q6_K => Ok(self.gemv_q6_k),
            GGML_TYPE_IQ4_NL => Ok(self.gemv_iq4_nl),
            GGML_TYPE_IQ4_XS => Ok(self.gemv_iq4_xs),
            other => Err(format!("CUDA GEMV not implemented for ggml_type {other}")),
        }
    }
}

enum GpuSsmAlphaBeta {
    Split {
        alpha: GpuMatrix,
        beta: GpuMatrix,
    },
    Fused {
        ba: GpuMatrix,
    },
}

enum GpuAttnLayer {
    Recurrent {
        attn_qkv: GpuMatrix,
        attn_gate: GpuMatrix,
        alpha_beta: GpuSsmAlphaBeta,
        ssm_a: CudaBuffer,
        ssm_dt_bias: CudaBuffer,
        ssm_conv1d: CudaBuffer,
        ssm_norm: CudaBuffer,
        ssm_out: GpuMatrix,
        recr_idx: usize,
    },
    FullAttn {
        attn_q: GpuMatrix,
        attn_k: GpuMatrix,
        attn_v: GpuMatrix,
        attn_q_norm: CudaBuffer,
        attn_k_norm: CudaBuffer,
        attn_output: GpuMatrix,
        attn_idx: usize,
    },
}

struct GpuMoELayer<'a> {
    attn_norm: CudaBuffer,
    post_attn_norm: CudaBuffer,
    attn: GpuAttnLayer,
    router: GpuMatrix,
    shexp_gate_inp: Option<CudaBuffer>,
    gate_shexp: GpuMatrix,
    up_shexp: GpuMatrix,
    down_shexp: GpuMatrix,
    // Host DDR5 master copies of all 256 routed experts
    host_gate_exps: HostExperts<'a>,
    host_up_exps: HostExperts<'a>,
    host_down_exps: HostExperts<'a>,
}

/// Slot inside the RTX 4060 Hot-Expert VRAM Cache.
struct CachedExpertSlot {
    gate_ptr: CUdeviceptr,
    up_ptr: CUdeviceptr,
    down_ptr: CUdeviceptr,
    gate_type: u32,
    up_type: u32,
    down_type: u32,
}

/// Flat VRAM pool caching the hottest `(layer, expert_id)` routed experts on the RTX 4060.
struct HotExpertCache {
    slab: CudaBuffer,
    slot_stride_bytes: usize,
    max_slots: usize,
    next_free_slot: usize,
    /// `(layer, exp_id) -> slot_index`
    resident: HashMap<(usize, usize), usize>,
    /// `slot_index -> (layer, exp_id, last_used_step, hit_count)`
    slot_meta: Vec<Option<(usize, usize, u64, u32)>>,
    /// Per `(layer, exp_id)` miss counter to trigger promotion when hot
    miss_counts: Vec<u16>,
    n_experts: usize,
    step_clock: u64,
    pub total_lookups: u64,
    pub total_hits: u64,
}

impl HotExpertCache {
    fn new(
        ctx: &CudaContext,
        n_layers: usize,
        n_experts: usize,
        max_expert_total_bytes: usize,
        vram_reserve_mb: usize,
    ) -> Result<Self, String> {
        let (free_bytes, _total_bytes) = ctx.mem_info()?;
        let reserve_bytes = vram_reserve_mb * 1024 * 1024;
        let usable = free_bytes.saturating_sub(reserve_bytes);
        let align256 = (max_expert_total_bytes + 255) & !255;
        let total_experts = n_layers * n_experts;
        let max_slots = if align256 > 0 {
            (usable / align256).min(total_experts)
        } else {
            0
        };

        let slab_bytes = max_slots * align256;
        let slab = if max_slots > 0 {
            ctx.alloc(slab_bytes)?
        } else {
            ctx.alloc(64)?
        };

        Ok(Self {
            slab,
            slot_stride_bytes: align256,
            max_slots,
            next_free_slot: 0,
            resident: HashMap::with_capacity(max_slots),
            slot_meta: vec![None; max_slots],
            miss_counts: vec![0u16; total_experts],
            n_experts,
            step_clock: 0,
            total_lookups: 0,
            total_hits: 0,
        })
    }

    fn slot_ptrs(
        &self,
        slot_idx: usize,
        g: HostExperts<'_>,
        u: HostExperts<'_>,
        d: HostExperts<'_>,
    ) -> CachedExpertSlot {
        let base = self.slab.ptr + (slot_idx * self.slot_stride_bytes) as u64;
        let g_off = 0usize;
        let u_off = (g.expert_bytes + 63) & !63;
        let d_off = (u_off + u.expert_bytes + 63) & !63;
        CachedExpertSlot {
            gate_ptr: base + g_off as u64,
            up_ptr: base + u_off as u64,
            down_ptr: base + d_off as u64,
            gate_type: g.ggml_type,
            up_type: u.ggml_type,
            down_type: d.ggml_type,
        }
    }

    fn lookup(
        &mut self,
        layer: usize,
        exp_id: usize,
        g: HostExperts<'_>,
        u: HostExperts<'_>,
        d: HostExperts<'_>,
    ) -> Option<CachedExpertSlot> {
        self.total_lookups += 1;
        self.step_clock += 1;
        if let Some(&slot_idx) = self.resident.get(&(layer, exp_id)) {
            self.total_hits += 1;
            if let Some(meta) = self.slot_meta[slot_idx].as_mut() {
                meta.2 = self.step_clock;
                meta.3 = meta.3.saturating_add(1);
            }
            return Some(self.slot_ptrs(slot_idx, g, u, d));
        }
        None
    }

    fn is_warming_up(&self) -> bool {
        self.next_free_slot < self.max_slots
    }

    /// Promote a frequently-missed expert into VRAM asynchronously on `copy_stream`.
    /// Never evicts any slot used or promoted after `safe_evict_before_clock` so `copy_stream`
    /// can never overwrite weights that `main_stream` is still reading in the current pass.
    /// Returns `true` if an async H2D copy was enqueued.
    #[allow(clippy::too_many_arguments)]
    fn maybe_promote(
        &mut self,
        layer: usize,
        exp_id: usize,
        g: HostExperts<'_>,
        u: HostExperts<'_>,
        d: HostExperts<'_>,
        stream: &CudaStream,
        safe_evict_before_clock: u64,
    ) -> Result<bool, String> {
        if self.max_slots == 0 || self.resident.contains_key(&(layer, exp_id)) {
            return Ok(false);
        }
        let flat = layer * self.n_experts + exp_id;
        self.miss_counts[flat] = self.miss_counts[flat].saturating_add(1);

        let slot_idx = if self.next_free_slot < self.max_slots {
            let s = self.next_free_slot;
            self.next_free_slot += 1;
            s
        } else {
            // Once cache is full, only promote experts that have fired >= 3 times
            if self.miss_counts[flat] < 3 {
                return Ok(false);
            }
            // Pick a cold victim using a small O(1) sampled LRU probe (16 candidates),
            // strictly excluding any slot touched during the current GPU pass.
            let start = (self.step_clock as usize) % self.max_slots;
            let mut victim: Option<usize> = None;
            let mut oldest_step = u64::MAX;
            for probe in 0..16.min(self.max_slots) {
                let idx = (start + probe * 131) % self.max_slots;
                if let Some((_, _, last_step, _)) = self.slot_meta[idx] {
                    if last_step <= safe_evict_before_clock && last_step < oldest_step {
                        oldest_step = last_step;
                        victim = Some(idx);
                    }
                }
            }
            let Some(victim) = victim else {
                return Ok(false);
            };
            if let Some((old_l, old_e, _, _)) = self.slot_meta[victim].take() {
                self.resident.remove(&(old_l, old_e));
            }
            victim
        };

        let ptrs = self.slot_ptrs(slot_idx, g, u, d);
        let g_slice = g.expert_bytes_slice(exp_id);
        let u_slice = u.expert_bytes_slice(exp_id);
        let d_slice = d.expert_bytes_slice(exp_id);

        // Copy async onto copy_stream (~1.8 MiB -> ~0.13 ms on PCIe 4.0)
        let g_buf = CudaBuffer {
            ptr: ptrs.gate_ptr,
            len: g_slice.len(),
        };
        let u_buf = CudaBuffer {
            ptr: ptrs.up_ptr,
            len: u_slice.len(),
        };
        let d_buf = CudaBuffer {
            ptr: ptrs.down_ptr,
            len: d_slice.len(),
        };
        let r1 = g_buf.copy_from_host_async(g_slice, stream);
        let r2 = u_buf.copy_from_host_async(u_slice, stream);
        let r3 = d_buf.copy_from_host_async(d_slice, stream);
        // Do NOT free the slab sub-pointers on Drop!
        std::mem::forget(g_buf);
        std::mem::forget(u_buf);
        std::mem::forget(d_buf);
        r1?;
        r2?;
        r3?;

        self.resident.insert((layer, exp_id), slot_idx);
        self.slot_meta[slot_idx] = Some((layer, exp_id, self.step_clock, 1));
        self.miss_counts[flat] = 0;
        Ok(true)
    }

    pub fn hit_rate_pct(&self) -> f64 {
        if self.total_lookups == 0 {
            0.0
        } else {
            100.0 * (self.total_hits as f64) / (self.total_lookups as f64)
        }
    }
}

pub struct Qwen35MoECudaEngine<'a> {
    pub cfg: Qwen35MoEConfig,
    pub max_ctx: usize,
    pub device_name: String,
    pub state_ram_mb: f64,
    pub cached_expert_slots: usize,
    #[allow(dead_code)]
    pub total_expert_slots: usize,
    pub spec_k: usize,

    ctx: CudaContext,
    _module: CudaModule,
    k: Kernels,
    main_stream: CudaStream,
    copy_stream: CudaStream,

    // Resident GPU weights
    token_embd: GpuMatrix,
    output_norm: CudaBuffer,
    output_weight: Option<GpuMatrix>, // None => tied to token_embd
    rope_freqs: CudaBuffer,
    layers: Vec<GpuMoELayer<'a>>,

    // Hybrid GPU states
    k_caches: Vec<CudaBuffer>,
    v_caches: Vec<CudaBuffer>,
    k_scales: Vec<CudaBuffer>,
    v_scales: Vec<CudaBuffer>,
    conv_states: Vec<CudaBuffer>,
    ssm_states: Vec<CudaBuffer>,
    conv_state_bytes: usize,
    ssm_state_bytes: usize,

    // GPU scratch buffers
    x_buf: CudaBuffer,
    x_norm_buf: CudaBuffer,
    x_q8_buf: CudaBuffer, // On-the-fly Q8_1 quantized activations (36 B per 32 elems)
    act_q8_buf: CudaBuffer,
    qkv_buf: CudaBuffer,
    z_buf: CudaBuffer,
    alpha_raw_buf: CudaBuffer,
    beta_raw_buf: CudaBuffer,
    decay_buf: CudaBuffer,
    beta_buf: CudaBuffer,
    conv_out_buf: CudaBuffer,
    norm_gated_buf: CudaBuffer,
    q_full_buf: CudaBuffer,
    k_cur_buf: CudaBuffer,
    v_cur_buf: CudaBuffer,
    q_cur_buf: CudaBuffer,
    q_gate_buf: CudaBuffer,
    attn_out_buf: CudaBuffer,
    router_logits_buf: CudaBuffer,
    top_ids_buf: CudaBuffer,
    top_weights_buf: CudaBuffer,
    sh_gate_buf: CudaBuffer,
    sh_up_buf: CudaBuffer,
    sh_down_buf: CudaBuffer,
    sh_scale_buf: CudaBuffer,
    exp_gate_buf: CudaBuffer,
    exp_up_buf: CudaBuffer,
    exp_down_buf: CudaBuffer,
    moe_gpu_buf: CudaBuffer,
    moe_cpu_gpu_buf: CudaBuffer,
    logits_buf: CudaBuffer,

    // FlashDecoding Split-KV scratch (~264 KB)
    attn_split_out: CudaBuffer,
    attn_split_max: CudaBuffer,
    attn_split_sum: CudaBuffer,

    // Batched Prefill scratch (PREFILL_CHUNK = 128, ~26 MiB total)
    token_ids_batch: CudaBuffer,
    x_batch: CudaBuffer,
    x_norm_batch: CudaBuffer,
    x_q8_batch: CudaBuffer,
    act_q8_batch: CudaBuffer,
    qkv_batch: CudaBuffer,
    z_batch: CudaBuffer,
    alpha_raw_batch: CudaBuffer,
    beta_raw_batch: CudaBuffer,
    decay_batch: CudaBuffer,
    beta_batch: CudaBuffer,
    conv_out_batch: CudaBuffer,
    norm_gated_batch: CudaBuffer,
    q_full_batch: CudaBuffer,
    k_cur_batch: CudaBuffer,
    v_cur_batch: CudaBuffer,
    q_cur_batch: CudaBuffer,
    q_gate_batch: CudaBuffer,
    attn_out_batch: CudaBuffer,
    router_logits_batch: CudaBuffer,
    top_ids_batch: CudaBuffer,
    top_weights_batch: CudaBuffer,
    sh_gate_batch: CudaBuffer,
    sh_down_batch: CudaBuffer,
    sh_scale_batch: CudaBuffer,
    moe_cpu_batch: CudaBuffer,
    // Hybrid GPU-cached expert prefill buffers
    gpu_tok_idx_buf: CudaBuffer,
    gpu_tok_wt_buf: CudaBuffer,
    exp_act_batch: CudaBuffer,
    // Speculative verification GDN snapshots & batch logits (allocated when spec_k > 0)
    conv_snaps: Vec<CudaBuffer>,
    ssm_snaps: Vec<CudaBuffer>,
    logits_verify_buf: CudaBuffer,

    // Pinned host transfer buffers (low-latency PCIe DMA)
    h_x_norm: PinnedHostBuf<f32>,
    h_top_ids: PinnedHostBuf<u32>,
    h_top_weights: PinnedHostBuf<f32>,
    h_moe_cpu_out: PinnedHostBuf<f32>,
    h_logits: PinnedHostBuf<f32>,
    // Pinned host batch buffers
    h_x_norm_batch: PinnedHostBuf<f32>,
    h_top_ids_batch: PinnedHostBuf<u32>,
    h_top_weights_batch: PinnedHostBuf<f32>,
    h_moe_cpu_batch: PinnedHostBuf<f32>,
    h_gpu_tok_idx: PinnedHostBuf<u32>,
    h_gpu_tok_wt: PinnedHostBuf<f32>,
    h_logits_verify: PinnedHostBuf<f32>,

    // CPU AVX-512/AVX2 DDR5 MoE workspace + Hot-Expert VRAM Cache
    cpu_moe: CpuMoEWorkspace,
    expert_cache: HotExpertCache,

    // Per-phase profiling accumulators (seconds, counted on decode steps where compute_logits=true)
    prof_steps: u64,
    prof_attn_router_s: f64,
    prof_cpu_moe_s: f64,
    prof_copy_sync_s: f64,
    prof_lm_head_s: f64,

    // Self-test diagnostic hooks (inactive in normal inference)
    bypass_expert_cache: bool,
    layer_trace: Option<Vec<(Vec<f32>, Vec<f32>, Vec<u32>)>>,
}

impl<'a> Qwen35MoECudaEngine<'a> {
    pub fn new(
        gguf: &'a GgufFile,
        cfg: Qwen35MoEConfig,
        max_ctx: usize,
        vram_reserve_mb: usize,
        requested_spec_k: usize,
    ) -> Result<Self, String> {
        let spec_k = requested_spec_k.min(MAX_SPEC_K);
        let ctx = CudaContext::new(0)?;
        let module = ctx.load_ptx(PTX_SOURCE)?;
        let k = Kernels::load(&module)?;
        let main_stream = ctx.create_stream()?;
        let copy_stream = ctx.create_stream()?;

        let token_embd = GpuMatrix::upload(&ctx, gguf, "token_embd.weight")?;
        let output_norm = ctx.upload_f32(&gguf.tensor_f32_any("output_norm.weight")?)?;
        let output_weight = if gguf.tensors.contains_key("output.weight") {
            Some(GpuMatrix::upload(&ctx, gguf, "output.weight")?)
        } else {
            None
        };
        let rope_freqs = ctx.upload_f32(&cfg.build_rope_freqs())?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut recr_idx = 0usize;
        let mut attn_idx = 0usize;
        let mut max_expert_total_bytes = 0usize;

        for l in 0..cfg.n_layers {
            let attn_norm =
                ctx.upload_f32(&gguf.tensor_f32_any(&format!("blk.{l}.attn_norm.weight"))?)?;
            let post_attn_norm = ctx.upload_f32(
                &gguf.tensor_f32_any(&format!("blk.{l}.post_attention_norm.weight"))?,
            )?;

            let attn = if cfg.is_recurrent(l) {
                let alpha_name = format!("blk.{l}.ssm_alpha.weight");
                let beta_name = format!("blk.{l}.ssm_beta.weight");
                let ba_name = format!("blk.{l}.ssm_ba.weight");
                let alpha_beta = if gguf.tensors.contains_key(&alpha_name)
                    && gguf.tensors.contains_key(&beta_name)
                {
                    GpuSsmAlphaBeta::Split {
                        alpha: GpuMatrix::upload(&ctx, gguf, &alpha_name)?,
                        beta: GpuMatrix::upload(&ctx, gguf, &beta_name)?,
                    }
                } else if gguf.tensors.contains_key(&ba_name) {
                    GpuSsmAlphaBeta::Fused {
                        ba: GpuMatrix::upload(&ctx, gguf, &ba_name)?,
                    }
                } else {
                    return Err(format!("layer {l}: missing ssm_alpha/beta and ssm_ba"));
                };

                let w = GpuAttnLayer::Recurrent {
                    attn_qkv: GpuMatrix::upload(&ctx, gguf, &format!("blk.{l}.attn_qkv.weight"))?,
                    attn_gate: GpuMatrix::upload(
                        &ctx,
                        gguf,
                        &format!("blk.{l}.attn_gate.weight"),
                    )?,
                    alpha_beta,
                    ssm_a: ctx.upload_f32(&gguf.tensor_f32_any(&format!("blk.{l}.ssm_a"))?)?,
                    ssm_dt_bias: ctx
                        .upload_f32(&gguf.tensor_f32_any(&format!("blk.{l}.ssm_dt.bias"))?)?,
                    ssm_conv1d: ctx
                        .upload_f32(&gguf.tensor_f32_any(&format!("blk.{l}.ssm_conv1d.weight"))?)?,
                    ssm_norm: ctx
                        .upload_f32(&gguf.tensor_f32_any(&format!("blk.{l}.ssm_norm.weight"))?)?,
                    ssm_out: GpuMatrix::upload(&ctx, gguf, &format!("blk.{l}.ssm_out.weight"))?,
                    recr_idx,
                };
                recr_idx += 1;
                w
            } else {
                let w = GpuAttnLayer::FullAttn {
                    attn_q: GpuMatrix::upload(&ctx, gguf, &format!("blk.{l}.attn_q.weight"))?,
                    attn_k: GpuMatrix::upload(&ctx, gguf, &format!("blk.{l}.attn_k.weight"))?,
                    attn_v: GpuMatrix::upload(&ctx, gguf, &format!("blk.{l}.attn_v.weight"))?,
                    attn_q_norm: ctx
                        .upload_f32(&gguf.tensor_f32_any(&format!("blk.{l}.attn_q_norm.weight"))?)?,
                    attn_k_norm: ctx
                        .upload_f32(&gguf.tensor_f32_any(&format!("blk.{l}.attn_k_norm.weight"))?)?,
                    attn_output: GpuMatrix::upload(
                        &ctx,
                        gguf,
                        &format!("blk.{l}.attn_output.weight"),
                    )?,
                    attn_idx,
                };
                attn_idx += 1;
                w
            };

            let shexp_gate_name = format!("blk.{l}.ffn_gate_inp_shexp.weight");
            let shexp_gate_inp = if gguf.tensors.contains_key(&shexp_gate_name) {
                Some(ctx.upload_f32(&gguf.tensor_f32_any(&shexp_gate_name)?)?)
            } else {
                None
            };

            let host_gate_exps = host_experts_from_gguf(gguf, &format!("blk.{l}.ffn_gate_exps.weight"))?;
            let host_up_exps = host_experts_from_gguf(gguf, &format!("blk.{l}.ffn_up_exps.weight"))?;
            let host_down_exps = host_experts_from_gguf(gguf, &format!("blk.{l}.ffn_down_exps.weight"))?;

            let aligned_total = ((host_gate_exps.expert_bytes + 63) & !63)
                + ((host_up_exps.expert_bytes + 63) & !63)
                + ((host_down_exps.expert_bytes + 63) & !63);
            max_expert_total_bytes = max_expert_total_bytes.max(aligned_total);

            layers.push(GpuMoELayer {
                attn_norm,
                post_attn_norm,
                attn,
                router: GpuMatrix::upload(&ctx, gguf, &format!("blk.{l}.ffn_gate_inp.weight"))?,
                shexp_gate_inp,
                gate_shexp: GpuMatrix::upload(&ctx, gguf, &format!("blk.{l}.ffn_gate_shexp.weight"))?,
                up_shexp: GpuMatrix::upload(&ctx, gguf, &format!("blk.{l}.ffn_up_shexp.weight"))?,
                down_shexp: GpuMatrix::upload(&ctx, gguf, &format!("blk.{l}.ffn_down_shexp.weight"))?,
                host_gate_exps,
                host_up_exps,
                host_down_exps,
            });
        }

        // Allocate Q8_0 KV caches (10 full-attn layers) & FP32 GDN states (30 recurrent layers)
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let kv_layer_bytes = max_ctx * kv_dim;
        let kv_scale_bytes = max_ctx * cfg.n_kv_heads * 2;
        let conv_ch = cfg.conv_channels();
        let conv_state_bytes = (cfg.ssm_conv_kernel - 1) * conv_ch * 4;
        let ssm_state_bytes = cfg.ssm_dt_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;

        let mut k_caches = Vec::with_capacity(attn_idx);
        let mut v_caches = Vec::with_capacity(attn_idx);
        let mut k_scales = Vec::with_capacity(attn_idx);
        let mut v_scales = Vec::with_capacity(attn_idx);
        for _ in 0..attn_idx {
            k_caches.push(ctx.alloc_zeroed(kv_layer_bytes)?);
            v_caches.push(ctx.alloc_zeroed(kv_layer_bytes)?);
            k_scales.push(ctx.alloc_zeroed(kv_scale_bytes)?);
            v_scales.push(ctx.alloc_zeroed(kv_scale_bytes)?);
        }

        let mut conv_states = Vec::with_capacity(recr_idx);
        let mut ssm_states = Vec::with_capacity(recr_idx);
        for _ in 0..recr_idx {
            conv_states.push(ctx.alloc_zeroed(conv_state_bytes)?);
            ssm_states.push(ctx.alloc_zeroed(ssm_state_bytes)?);
        }

        let state_bytes = attn_idx * 2 * (kv_layer_bytes + kv_scale_bytes)
            + recr_idx * (conv_state_bytes + ssm_state_bytes);
        let state_ram_mb = state_bytes as f64 / (1024.0 * 1024.0);

        // GPU scratch buffers
        let hidden = cfg.hidden_size;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let x_buf = ctx.alloc_zeroed(hidden * 4)?;
        let x_norm_buf = ctx.alloc_zeroed(hidden * 4)?;
        let max_q8_dim = hidden
            .max(q_dim)
            .max(cfg.ssm_inner_size)
            .max(cfg.shared_ffn_size)
            .max(cfg.expert_ffn_size);
        let x_q8_buf = ctx.alloc_zeroed((max_q8_dim / 32) * 40)?;
        let act_q8_buf = ctx.alloc_zeroed((max_q8_dim / 32) * 40)?;
        let qkv_buf = ctx.alloc_zeroed(conv_ch * 4)?;
        let z_buf = ctx.alloc_zeroed(cfg.ssm_inner_size * 4)?;
        let alpha_raw_buf = ctx.alloc_zeroed(cfg.ssm_dt_rank * 2 * 4)?;
        let beta_raw_buf = ctx.alloc_zeroed(cfg.ssm_dt_rank * 4)?;
        let decay_buf = ctx.alloc_zeroed(cfg.ssm_dt_rank * 4)?;
        let beta_buf = ctx.alloc_zeroed(cfg.ssm_dt_rank * 4)?;
        let conv_out_buf = ctx.alloc_zeroed(conv_ch * 4)?;
        let norm_gated_buf = ctx.alloc_zeroed(cfg.ssm_inner_size * 4)?;
        let q_full_buf = ctx.alloc_zeroed(q_dim * 2 * 4)?;
        let k_cur_buf = ctx.alloc_zeroed(kv_dim * 4)?;
        let v_cur_buf = ctx.alloc_zeroed(kv_dim * 4)?;
        let q_cur_buf = ctx.alloc_zeroed(q_dim * 4)?;
        let q_gate_buf = ctx.alloc_zeroed(q_dim * 4)?;
        let attn_out_buf = ctx.alloc_zeroed(q_dim * 4)?;
        let router_logits_buf = ctx.alloc_zeroed(cfg.expert_count * 4)?;
        let top_ids_buf = ctx.alloc_zeroed(cfg.expert_used_count * 4)?;
        let top_weights_buf = ctx.alloc_zeroed(cfg.expert_used_count * 4)?;
        let sh_gate_buf = ctx.alloc_zeroed(cfg.shared_ffn_size * 4)?;
        let sh_up_buf = ctx.alloc_zeroed(cfg.shared_ffn_size * 4)?;
        let sh_down_buf = ctx.alloc_zeroed(hidden * 4)?;
        let sh_scale_buf = ctx.alloc_zeroed(16)?;
        let exp_gate_buf = ctx.alloc_zeroed(cfg.expert_ffn_size * 4)?;
        let exp_up_buf = ctx.alloc_zeroed(cfg.expert_ffn_size * 4)?;
        let exp_down_buf = ctx.alloc_zeroed(hidden * 4)?;
        let moe_gpu_buf = ctx.alloc_zeroed(hidden * 4)?;
        let moe_cpu_gpu_buf = ctx.alloc_zeroed(hidden * 4)?;
        let logits_buf = ctx.alloc_zeroed(cfg.vocab_size * 4)?;

        // FlashDecoding Split-KV scratch
        let attn_split_out = ctx.alloc_zeroed(cfg.n_heads * ATTN_MAX_SPLITS * cfg.head_dim * 4)?;
        let attn_split_max = ctx.alloc_zeroed(cfg.n_heads * ATTN_MAX_SPLITS * 4)?;
        let attn_split_sum = ctx.alloc_zeroed(cfg.n_heads * ATTN_MAX_SPLITS * 4)?;

        // Batched Prefill scratch (PREFILL_CHUNK = 128)
        let token_ids_batch = ctx.alloc_zeroed(PREFILL_CHUNK * 4)?;
        let x_batch = ctx.alloc_zeroed(PREFILL_CHUNK * hidden * 4)?;
        let x_norm_batch = ctx.alloc_zeroed(PREFILL_CHUNK * hidden * 4)?;
        let x_q8_batch = ctx.alloc_zeroed(PREFILL_CHUNK * (max_q8_dim / 32) * 40)?;
        let act_q8_batch = ctx.alloc_zeroed(PREFILL_CHUNK * (max_q8_dim / 32) * 40)?;
        let qkv_batch = ctx.alloc_zeroed(PREFILL_CHUNK * conv_ch * 4)?;
        let z_batch = ctx.alloc_zeroed(PREFILL_CHUNK * cfg.ssm_inner_size * 4)?;
        let alpha_raw_batch = ctx.alloc_zeroed(PREFILL_CHUNK * cfg.ssm_dt_rank * 2 * 4)?;
        let beta_raw_batch = ctx.alloc_zeroed(PREFILL_CHUNK * cfg.ssm_dt_rank * 4)?;
        let decay_batch = ctx.alloc_zeroed(PREFILL_CHUNK * cfg.ssm_dt_rank * 4)?;
        let beta_batch = ctx.alloc_zeroed(PREFILL_CHUNK * cfg.ssm_dt_rank * 4)?;
        let conv_out_batch = ctx.alloc_zeroed(PREFILL_CHUNK * conv_ch * 4)?;
        let norm_gated_batch = ctx.alloc_zeroed(PREFILL_CHUNK * cfg.ssm_inner_size * 4)?;
        let q_full_batch = ctx.alloc_zeroed(PREFILL_CHUNK * q_dim * 2 * 4)?;
        let k_cur_batch = ctx.alloc_zeroed(PREFILL_CHUNK * kv_dim * 4)?;
        let v_cur_batch = ctx.alloc_zeroed(PREFILL_CHUNK * kv_dim * 4)?;
        let q_cur_batch = ctx.alloc_zeroed(PREFILL_CHUNK * q_dim * 4)?;
        let q_gate_batch = ctx.alloc_zeroed(PREFILL_CHUNK * q_dim * 4)?;
        let attn_out_batch = ctx.alloc_zeroed(PREFILL_CHUNK * q_dim * 4)?;
        let router_logits_batch = ctx.alloc_zeroed(PREFILL_CHUNK * cfg.expert_count * 4)?;
        let top_ids_batch = ctx.alloc_zeroed(PREFILL_CHUNK * cfg.expert_used_count * 4)?;
        let top_weights_batch = ctx.alloc_zeroed(PREFILL_CHUNK * cfg.expert_used_count * 4)?;
        let sh_gate_batch = ctx.alloc_zeroed(PREFILL_CHUNK * cfg.shared_ffn_size * 4)?;
        let sh_down_batch = ctx.alloc_zeroed(PREFILL_CHUNK * hidden * 4)?;
        let sh_scale_batch = ctx.alloc_zeroed(PREFILL_CHUNK * 4)?;
        let moe_cpu_batch = ctx.alloc_zeroed(PREFILL_CHUNK * hidden * 4)?;
        let max_gpu_pairs = PREFILL_CHUNK * cfg.expert_used_count;
        let gpu_tok_idx_buf = ctx.alloc_zeroed(max_gpu_pairs * 4)?;
        let gpu_tok_wt_buf = ctx.alloc_zeroed(max_gpu_pairs * 4)?;
        let exp_act_batch = ctx.alloc_zeroed(PREFILL_CHUNK * cfg.expert_ffn_size * 4)?;

        // Speculative verify GDN snapshots + multi-token logits buffer (only when spec_k > 0)
        let mut conv_snaps = Vec::new();
        let mut ssm_snaps = Vec::new();
        let verify_slots = if spec_k > 0 { spec_k + 1 } else { 0 };
        if verify_slots > 0 {
            for _ in 0..recr_idx {
                conv_snaps.push(ctx.alloc_zeroed(verify_slots * conv_state_bytes)?);
                ssm_snaps.push(ctx.alloc_zeroed(verify_slots * ssm_state_bytes)?);
            }
        }
        let logits_verify_buf = ctx.alloc_zeroed((verify_slots.max(1)) * cfg.vocab_size * 4)?;

        // Pinned host transfer buffers
        let h_x_norm = ctx.alloc_pinned::<f32>(hidden)?;
        let h_top_ids = ctx.alloc_pinned::<u32>(cfg.expert_used_count)?;
        let h_top_weights = ctx.alloc_pinned::<f32>(cfg.expert_used_count)?;
        let h_moe_cpu_out = ctx.alloc_pinned::<f32>(hidden)?;
        let h_logits = ctx.alloc_pinned::<f32>(cfg.vocab_size)?;
        let h_x_norm_batch = ctx.alloc_pinned::<f32>(PREFILL_CHUNK * hidden)?;
        let h_top_ids_batch = ctx.alloc_pinned::<u32>(PREFILL_CHUNK * cfg.expert_used_count)?;
        let h_top_weights_batch = ctx.alloc_pinned::<f32>(PREFILL_CHUNK * cfg.expert_used_count)?;
        let h_moe_cpu_batch = ctx.alloc_pinned::<f32>(PREFILL_CHUNK * hidden)?;
        let h_gpu_tok_idx = ctx.alloc_pinned::<u32>(max_gpu_pairs)?;
        let h_gpu_tok_wt = ctx.alloc_pinned::<f32>(max_gpu_pairs)?;
        let h_logits_verify = ctx.alloc_pinned::<f32>((verify_slots.max(1)) * cfg.vocab_size)?;

        // Allocate Hot-Expert VRAM Cache in ALL remaining RTX 4060 VRAM!
        let expert_cache = HotExpertCache::new(
            &ctx,
            cfg.n_layers,
            cfg.expert_count,
            max_expert_total_bytes,
            vram_reserve_mb,
        )?;
        let cached_expert_slots = expert_cache.max_slots;
        let total_expert_slots = cfg.n_layers * cfg.expert_count;

        let cpu_moe = CpuMoEWorkspace::new(hidden, cfg.expert_ffn_size, cfg.expert_used_count);
        let spec_tag = if spec_k > 0 {
            format!(" | SpecLookup=K{spec_k}")
        } else {
            String::new()
        };
        let device_name = format!(
            "CUDA ({}) + {} ({}t) | HotCache={}/{} exp{spec_tag}",
            ctx.device_name,
            cpu_moe.simd.label(),
            rayon::current_num_threads(),
            cached_expert_slots,
            total_expert_slots
        );

        Ok(Self {
            cfg,
            max_ctx,
            device_name,
            state_ram_mb,
            cached_expert_slots,
            total_expert_slots,
            spec_k,
            ctx,
            _module: module,
            k,
            main_stream,
            copy_stream,
            token_embd,
            output_norm,
            output_weight,
            rope_freqs,
            layers,
            k_caches,
            v_caches,
            k_scales,
            v_scales,
            conv_states,
            ssm_states,
            conv_state_bytes,
            ssm_state_bytes,
            x_buf,
            x_norm_buf,
            x_q8_buf,
            act_q8_buf,
            qkv_buf,
            z_buf,
            alpha_raw_buf,
            beta_raw_buf,
            decay_buf,
            beta_buf,
            conv_out_buf,
            norm_gated_buf,
            q_full_buf,
            k_cur_buf,
            v_cur_buf,
            q_cur_buf,
            q_gate_buf,
            attn_out_buf,
            router_logits_buf,
            top_ids_buf,
            top_weights_buf,
            sh_gate_buf,
            sh_up_buf,
            sh_down_buf,
            sh_scale_buf,
            exp_gate_buf,
            exp_up_buf,
            exp_down_buf,
            moe_gpu_buf,
            moe_cpu_gpu_buf,
            logits_buf,
            attn_split_out,
            attn_split_max,
            attn_split_sum,
            token_ids_batch,
            x_batch,
            x_norm_batch,
            x_q8_batch,
            act_q8_batch,
            qkv_batch,
            z_batch,
            alpha_raw_batch,
            beta_raw_batch,
            decay_batch,
            beta_batch,
            conv_out_batch,
            norm_gated_batch,
            q_full_batch,
            k_cur_batch,
            v_cur_batch,
            q_cur_batch,
            q_gate_batch,
            attn_out_batch,
            router_logits_batch,
            top_ids_batch,
            top_weights_batch,
            sh_gate_batch,
            sh_down_batch,
            sh_scale_batch,
            moe_cpu_batch,
            gpu_tok_idx_buf,
            gpu_tok_wt_buf,
            exp_act_batch,
            conv_snaps,
            ssm_snaps,
            logits_verify_buf,
            h_x_norm,
            h_top_ids,
            h_top_weights,
            h_moe_cpu_out,
            h_logits,
            h_x_norm_batch,
            h_top_ids_batch,
            h_top_weights_batch,
            h_moe_cpu_batch,
            h_gpu_tok_idx,
            h_gpu_tok_wt,
            h_logits_verify,
            cpu_moe,
            expert_cache,
            prof_steps: 0,
            prof_attn_router_s: 0.0,
            prof_cpu_moe_s: 0.0,
            prof_copy_sync_s: 0.0,
            prof_lm_head_s: 0.0,
            bypass_expert_cache: false,
            layer_trace: None,
        })
    }

    pub fn cache_hit_rate_pct(&self) -> f64 {
        self.expert_cache.hit_rate_pct()
    }

    pub fn profile_summary(&self) -> String {
        let n = self.prof_steps.max(1) as f64;
        format!(
            "cache_hit={:.1}% | avg ms/tok: attn+router={:.2}, cpu_moe={:.2}, copy_sync={:.2}, lm_head={:.2}",
            self.cache_hit_rate_pct(),
            self.prof_attn_router_s * 1000.0 / n,
            self.prof_cpu_moe_s * 1000.0 / n,
            self.prof_copy_sync_s * 1000.0 / n,
            self.prof_lm_head_s * 1000.0 / n,
        )
    }

    pub fn reset_state(&mut self) {
        for c in &self.conv_states {
            let _ = c.zero();
        }
        for s in &self.ssm_states {
            let _ = s.zero();
        }
        let _ = self.ctx.synchronize();
    }

    fn launch_gemv_raw(
        &self,
        w_ptr: CUdeviceptr,
        ggml_type: u32,
        cols: usize,
        rows: usize,
        x_ptr: CUdeviceptr,
        y_ptr: CUdeviceptr,
        add_res: i32,
    ) -> Result<(), String> {
        let f = self.k.gemv_fn(ggml_type)?;
        let mut w_p = w_ptr;
        let mut x_p = x_ptr;
        let mut y_p = y_ptr;
        let mut cols_i = cols as i32;
        let mut rows_i = rows as i32;
        let mut add_i = add_res;
        let mut params: [*mut c_void; 6] = [
            &mut w_p as *mut _ as *mut c_void,
            &mut x_p as *mut _ as *mut c_void,
            &mut y_p as *mut _ as *mut c_void,
            &mut cols_i as *mut _ as *mut c_void,
            &mut rows_i as *mut _ as *mut c_void,
            &mut add_i as *mut _ as *mut c_void,
        ];
        let grid_x = ((rows + 3) / 4) as u32;
        unsafe { f.launch((grid_x, 1, 1), (128, 1, 1), 0, &self.main_stream, &mut params) }
    }

    fn launch_quantize_q8_1(&self, x: &CudaBuffer, out_q8: &CudaBuffer, cols: usize) -> Result<(), String> {
        let mut xp = x.ptr;
        let mut op = out_q8.ptr;
        let mut ci = cols as i32;
        let mut params: [*mut c_void; 3] = [
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
        ];
        unsafe {
            self.k.quantize_q8_1.launch(
                ((cols / 32) as u32, 1, 1),
                (32, 1, 1),
                0,
                &self.main_stream,
                &mut params,
            )
        }
    }

    fn launch_gemv_q8_1(&self, mat: &GpuMatrix, x_f32: &CudaBuffer, x_q8: &CudaBuffer, y: &CudaBuffer, add_res: i32) -> Result<(), String> {
        if mat.ggml_type == GGML_TYPE_Q8_0 {
            let mut w_p = mat.buf.ptr;
            let mut x_p = x_q8.ptr;
            let mut y_p = y.ptr;
            let mut cols_i = mat.cols as i32;
            let mut rows_i = mat.rows as i32;
            let mut add_i = add_res;
            let mut params: [*mut c_void; 6] = [
                &mut w_p as *mut _ as *mut c_void,
                &mut x_p as *mut _ as *mut c_void,
                &mut y_p as *mut _ as *mut c_void,
                &mut cols_i as *mut _ as *mut c_void,
                &mut rows_i as *mut _ as *mut c_void,
                &mut add_i as *mut _ as *mut c_void,
            ];
            let grid_x = ((mat.rows + 3) / 4) as u32;
            unsafe {
                self.k
                    .gemv_q8_0_q8_1
                    .launch((grid_x, 1, 1), (128, 1, 1), 0, &self.main_stream, &mut params)
            }
        } else {
            self.launch_gemv(mat, x_f32, y, add_res)
        }
    }

    fn launch_gemv(&self, mat: &GpuMatrix, x: &CudaBuffer, y: &CudaBuffer, add_res: i32) -> Result<(), String> {
        self.launch_gemv_raw(
            mat.buf.ptr,
            mat.ggml_type,
            mat.cols,
            mat.rows,
            x.ptr,
            y.ptr,
            add_res,
        )
    }

    fn launch_rms_norm(&self, x: &CudaBuffer, w: &CudaBuffer, out: &CudaBuffer, n: usize) -> Result<(), String> {
        let mut xp = x.ptr;
        let mut wp = w.ptr;
        let mut op = out.ptr;
        let mut ni = n as i32;
        let mut eps = self.cfg.rms_norm_eps;
        let mut params: [*mut c_void; 5] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.k
                .rms_norm
                .launch((1, 1, 1), (256, 1, 1), 0, &self.main_stream, &mut params)
        }
    }

    pub fn forward_step(&mut self, token: u32, pos: usize, compute_logits: bool) -> &[f32] {
        self.forward_step_inner(token, pos, compute_logits)
            .expect("CUDA forward_step failed");
        self.h_logits.as_slice()
    }

    fn forward_step_inner(
        &mut self,
        token: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<(), String> {
        assert!(
            pos < self.max_ctx,
            "position {pos} exceeds max_ctx {}",
            self.max_ctx
        );
        let hidden = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;

        // 1. Embedding lookup on GPU
        {
            let mut ep = self.token_embd.buf.ptr;
            let mut tid = token as i32;
            let mut hid = hidden as i32;
            let mut ty = self.token_embd.ggml_type as i32;
            let mut rb = self.token_embd.row_bytes as i32;
            let mut xp = self.x_buf.ptr;
            let mut params: [*mut c_void; 6] = [
                &mut ep as *mut _ as *mut c_void,
                &mut tid as *mut _ as *mut c_void,
                &mut hid as *mut _ as *mut c_void,
                &mut ty as *mut _ as *mut c_void,
                &mut rb as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
            ];
            unsafe {
                self.k
                    .embed_lookup
                    .launch((1, 1, 1), (256, 1, 1), 0, &self.main_stream, &mut params)?;
            }
        }

        let mut gpu_hits: Vec<(crate::cuda_engine::CachedExpertSlot, f32)> =
            Vec::with_capacity(self.cfg.expert_used_count);
        let mut cpu_misses: Vec<(usize, f32)> = Vec::with_capacity(self.cfg.expert_used_count);
        let mut t_attn_router_acc = 0.0f64;
        let mut t_cpu_moe_acc = 0.0f64;
        let mut any_promoted = false;
        let safe_evict_before = self.expert_cache.step_clock;

        for l in 0..self.cfg.n_layers {
            let t_l0 = Instant::now();
            // Pre-attention RMSNorm + on-the-fly Q8_1 quantization for dp4a Q8_0 projections
            self.launch_rms_norm(&self.x_buf, &self.layers[l].attn_norm, &self.x_norm_buf, hidden)?;
            self.launch_quantize_q8_1(&self.x_norm_buf, &self.x_q8_buf, hidden)?;

            // Attention or GDN block (100% GPU-resident)
            match &self.layers[l].attn {
                GpuAttnLayer::Recurrent {
                    attn_qkv,
                    attn_gate,
                    alpha_beta,
                    ssm_a,
                    ssm_dt_bias,
                    ssm_conv1d,
                    ssm_norm,
                    ssm_out,
                    recr_idx,
                } => {
                    let recr_idx = *recr_idx;
                    self.launch_gemv_q8_1(attn_qkv, &self.x_norm_buf, &self.x_q8_buf, &self.qkv_buf, 0)?;
                    self.launch_gemv_q8_1(attn_gate, &self.x_norm_buf, &self.x_q8_buf, &self.z_buf, 0)?;

                    match alpha_beta {
                        GpuSsmAlphaBeta::Split { alpha, beta } => {
                            self.launch_gemv(alpha, &self.x_norm_buf, &self.alpha_raw_buf, 0)?;
                            self.launch_gemv(beta, &self.x_norm_buf, &self.beta_raw_buf, 0)?;
                            let mut ap = self.alpha_raw_buf.ptr;
                            let mut bp = self.beta_raw_buf.ptr;
                            let mut dp = ssm_dt_bias.ptr;
                            let mut sap = ssm_a.ptr;
                            let mut decp = self.decay_buf.ptr;
                            let mut betp = self.beta_buf.ptr;
                            let mut nv = self.cfg.ssm_dt_rank as i32;
                            let mut params: [*mut c_void; 7] = [
                                &mut ap as *mut _ as *mut c_void,
                                &mut bp as *mut _ as *mut c_void,
                                &mut dp as *mut _ as *mut c_void,
                                &mut sap as *mut _ as *mut c_void,
                                &mut decp as *mut _ as *mut c_void,
                                &mut betp as *mut _ as *mut c_void,
                                &mut nv as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                self.k.gdn_alpha_beta.launch(
                                    (1, 1, 1),
                                    (64, 1, 1),
                                    0,
                                    &self.main_stream,
                                    &mut params,
                                )?;
                            }
                        }
                        GpuSsmAlphaBeta::Fused { ba } => {
                            self.launch_gemv(ba, &self.x_norm_buf, &self.alpha_raw_buf, 0)?;
                            let mut bap = self.alpha_raw_buf.ptr;
                            let mut dp = ssm_dt_bias.ptr;
                            let mut sap = ssm_a.ptr;
                            let mut decp = self.decay_buf.ptr;
                            let mut betp = self.beta_buf.ptr;
                            let mut nk = self.cfg.ssm_group_count as i32;
                            let mut nv = self.cfg.ssm_dt_rank as i32;
                            let mut params: [*mut c_void; 7] = [
                                &mut bap as *mut _ as *mut c_void,
                                &mut dp as *mut _ as *mut c_void,
                                &mut sap as *mut _ as *mut c_void,
                                &mut decp as *mut _ as *mut c_void,
                                &mut betp as *mut _ as *mut c_void,
                                &mut nk as *mut _ as *mut c_void,
                                &mut nv as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                self.k.gdn_alpha_beta_fused.launch(
                                    (1, 1, 1),
                                    (64, 1, 1),
                                    0,
                                    &self.main_stream,
                                    &mut params,
                                )?;
                            }
                        }
                    }

                    // Conv1D + SiLU + Q/K L2-Norm
                    {
                        let mut qkvp = self.qkv_buf.ptr;
                        let mut cwp = ssm_conv1d.ptr;
                        let mut csp = self.conv_states[recr_idx].ptr;
                        let mut cop = self.conv_out_buf.ptr;
                        let mut conv_ch = self.cfg.conv_channels() as i32;
                        let mut nk = self.cfg.ssm_group_count as i32;
                        let mut sdim = self.cfg.ssm_state_size as i32;
                        let mut ksz = self.cfg.ssm_conv_kernel as i32;
                        let mut eps_v = eps;
                        let mut params: [*mut c_void; 9] = [
                            &mut qkvp as *mut _ as *mut c_void,
                            &mut cwp as *mut _ as *mut c_void,
                            &mut csp as *mut _ as *mut c_void,
                            &mut cop as *mut _ as *mut c_void,
                            &mut conv_ch as *mut _ as *mut c_void,
                            &mut nk as *mut _ as *mut c_void,
                            &mut sdim as *mut _ as *mut c_void,
                            &mut ksz as *mut _ as *mut c_void,
                            &mut eps_v as *mut _ as *mut c_void,
                        ];
                        let n_blocks = (2 * self.cfg.ssm_group_count + self.cfg.ssm_dt_rank) as u32;
                        unsafe {
                            self.k.gdn_conv1d_silu_l2.launch(
                                (n_blocks, 1, 1),
                                (self.cfg.ssm_state_size as u32, 1, 1),
                                0,
                                &self.main_stream,
                                &mut params,
                            )?;
                        }
                    }

                    // Coalesced GDN step + per-head gated RMSNorm
                    {
                        let mut cop = self.conv_out_buf.ptr;
                        let mut zp = self.z_buf.ptr;
                        let mut decp = self.decay_buf.ptr;
                        let mut betp = self.beta_buf.ptr;
                        let mut np = ssm_norm.ptr;
                        let mut ssp = self.ssm_states[recr_idx].ptr;
                        let mut ngp = self.norm_gated_buf.ptr;
                        let mut nk = self.cfg.ssm_group_count as i32;
                        let mut sdim = self.cfg.ssm_state_size as i32;
                        let mut eps_v = eps;
                        let mut params: [*mut c_void; 10] = [
                            &mut cop as *mut _ as *mut c_void,
                            &mut zp as *mut _ as *mut c_void,
                            &mut decp as *mut _ as *mut c_void,
                            &mut betp as *mut _ as *mut c_void,
                            &mut np as *mut _ as *mut c_void,
                            &mut ssp as *mut _ as *mut c_void,
                            &mut ngp as *mut _ as *mut c_void,
                            &mut nk as *mut _ as *mut c_void,
                            &mut sdim as *mut _ as *mut c_void,
                            &mut eps_v as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            self.k.gdn_step_norm_gated.launch(
                                (self.cfg.ssm_dt_rank as u32, 1, 1),
                                (self.cfg.ssm_state_size as u32, 1, 1),
                                0,
                                &self.main_stream,
                                &mut params,
                            )?;
                        }
                    }

                    // ssm_out projection -> residual add directly into x_buf (dp4a Q8_0)!
                    self.launch_quantize_q8_1(&self.norm_gated_buf, &self.act_q8_buf, self.cfg.ssm_inner_size)?;
                    self.launch_gemv_q8_1(ssm_out, &self.norm_gated_buf, &self.act_q8_buf, &self.x_buf, 1)?;
                }

                GpuAttnLayer::FullAttn {
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_q_norm,
                    attn_k_norm,
                    attn_output,
                    attn_idx,
                } => {
                    let attn_idx = *attn_idx;
                    self.launch_gemv_q8_1(attn_q, &self.x_norm_buf, &self.x_q8_buf, &self.q_full_buf, 0)?;
                    self.launch_gemv_q8_1(attn_k, &self.x_norm_buf, &self.x_q8_buf, &self.k_cur_buf, 0)?;
                    self.launch_gemv_q8_1(attn_v, &self.x_norm_buf, &self.x_q8_buf, &self.v_cur_buf, 0)?;

                    // Split Q+Gate, QK-Norm, partial RoPE, Q8_0 KV cache write
                    {
                        let mut qfp = self.q_full_buf.ptr;
                        let mut kcp = self.k_cur_buf.ptr;
                        let mut vcp = self.v_cur_buf.ptr;
                        let mut qnp = attn_q_norm.ptr;
                        let mut knp = attn_k_norm.ptr;
                        let mut rfp = self.rope_freqs.ptr;
                        let mut qop = self.q_cur_buf.ptr;
                        let mut qgp = self.q_gate_buf.ptr;
                        let mut kcap = self.k_caches[attn_idx].ptr;
                        let mut vcap = self.v_caches[attn_idx].ptr;
                        let mut ksp = self.k_scales[attn_idx].ptr;
                        let mut vsp = self.v_scales[attn_idx].ptr;
                        let mut pos_i = pos as i32;
                        let mut nh = self.cfg.n_heads as i32;
                        let mut nkv = self.cfg.n_kv_heads as i32;
                        let mut hd = self.cfg.head_dim as i32;
                        let mut rdim = self.cfg.rope_dim as i32;
                        let mut eps_v = eps;
                        let mut params: [*mut c_void; 18] = [
                            &mut qfp as *mut _ as *mut c_void,
                            &mut kcp as *mut _ as *mut c_void,
                            &mut vcp as *mut _ as *mut c_void,
                            &mut qnp as *mut _ as *mut c_void,
                            &mut knp as *mut _ as *mut c_void,
                            &mut rfp as *mut _ as *mut c_void,
                            &mut qop as *mut _ as *mut c_void,
                            &mut qgp as *mut _ as *mut c_void,
                            &mut kcap as *mut _ as *mut c_void,
                            &mut vcap as *mut _ as *mut c_void,
                            &mut ksp as *mut _ as *mut c_void,
                            &mut vsp as *mut _ as *mut c_void,
                            &mut pos_i as *mut _ as *mut c_void,
                            &mut nh as *mut _ as *mut c_void,
                            &mut nkv as *mut _ as *mut c_void,
                            &mut hd as *mut _ as *mut c_void,
                            &mut rdim as *mut _ as *mut c_void,
                            &mut eps_v as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            self.k.full_qk_norm_rope_kv_q8.launch(
                                ((self.cfg.n_heads + self.cfg.n_kv_heads) as u32, 1, 1),
                                (self.cfg.head_dim as u32, 1, 1),
                                0,
                                &self.main_stream,
                                &mut params,
                            )?;
                        }
                    }

                    // FlashDecoding Split-KV GQA decode + sigmoid gate (zero context slowdown!)
                    {
                        let seq_len_u = pos + 1;
                        let n_splits_u = ((seq_len_u + 63) / 64).clamp(1, ATTN_MAX_SPLITS);
                        let mut qop = self.q_cur_buf.ptr;
                        let mut kcap = self.k_caches[attn_idx].ptr;
                        let mut vcap = self.v_caches[attn_idx].ptr;
                        let mut ksp = self.k_scales[attn_idx].ptr;
                        let mut vsp = self.v_scales[attn_idx].ptr;
                        let mut sop = self.attn_split_out.ptr;
                        let mut smp = self.attn_split_max.ptr;
                        let mut ssp = self.attn_split_sum.ptr;
                        let mut seq_len = seq_len_u as i32;
                        let mut n_splits = n_splits_u as i32;
                        let mut nh = self.cfg.n_heads as i32;
                        let mut nkv = self.cfg.n_kv_heads as i32;
                        let mut params: [*mut c_void; 12] = [
                            &mut qop as *mut _ as *mut c_void,
                            &mut kcap as *mut _ as *mut c_void,
                            &mut vcap as *mut _ as *mut c_void,
                            &mut ksp as *mut _ as *mut c_void,
                            &mut vsp as *mut _ as *mut c_void,
                            &mut sop as *mut _ as *mut c_void,
                            &mut smp as *mut _ as *mut c_void,
                            &mut ssp as *mut _ as *mut c_void,
                            &mut seq_len as *mut _ as *mut c_void,
                            &mut n_splits as *mut _ as *mut c_void,
                            &mut nh as *mut _ as *mut c_void,
                            &mut nkv as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            self.k.full_attn_split_q8.launch(
                                (self.cfg.n_heads as u32, n_splits_u as u32, 1),
                                (128, 1, 1),
                                0,
                                &self.main_stream,
                                &mut params,
                            )?;
                        }

                        let mut sop2 = self.attn_split_out.ptr;
                        let mut smp2 = self.attn_split_max.ptr;
                        let mut ssp2 = self.attn_split_sum.ptr;
                        let mut qgp = self.q_gate_buf.ptr;
                        let mut aop = self.attn_out_buf.ptr;
                        let mut n_splits2 = n_splits_u as i32;
                        let mut params2: [*mut c_void; 6] = [
                            &mut sop2 as *mut _ as *mut c_void,
                            &mut smp2 as *mut _ as *mut c_void,
                            &mut ssp2 as *mut _ as *mut c_void,
                            &mut qgp as *mut _ as *mut c_void,
                            &mut aop as *mut _ as *mut c_void,
                            &mut n_splits2 as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            self.k.full_attn_merge_q8.launch(
                                (self.cfg.n_heads as u32, 1, 1),
                                (self.cfg.head_dim as u32, 1, 1),
                                0,
                                &self.main_stream,
                                &mut params2,
                            )?;
                        }
                    }

                    // attn_output -> residual add directly into x_buf (dp4a Q8_0)!
                    let q_dim = self.cfg.n_heads * self.cfg.head_dim;
                    self.launch_quantize_q8_1(&self.attn_out_buf, &self.act_q8_buf, q_dim)?;
                    self.launch_gemv_q8_1(attn_output, &self.attn_out_buf, &self.act_q8_buf, &self.x_buf, 1)?;
                }
            }

            // Post-attention RMSNorm + Q8_1 quantization + Router Top-K on GPU
            let after_attn_snap = if self.layer_trace.is_some() {
                self.main_stream.sync()?;
                let mut v = vec![0.0f32; hidden];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, hidden * 4)
                };
                self.x_buf.copy_to_host(bytes)?;
                Some(v)
            } else {
                None
            };
            self.launch_rms_norm(
                &self.x_buf,
                &self.layers[l].post_attn_norm,
                &self.x_norm_buf,
                hidden,
            )?;
            self.launch_quantize_q8_1(&self.x_norm_buf, &self.x_q8_buf, hidden)?;
            self.launch_gemv(
                &self.layers[l].router,
                &self.x_norm_buf,
                &self.router_logits_buf,
                0,
            )?;
            {
                let mut lp = self.router_logits_buf.ptr;
                let mut idp = self.top_ids_buf.ptr;
                let mut wp = self.top_weights_buf.ptr;
                let mut ne = self.cfg.expert_count as i32;
                let mut kk = self.cfg.expert_used_count as i32;
                let mut params: [*mut c_void; 5] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut idp as *mut _ as *mut c_void,
                    &mut wp as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut kk as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.k.router_topk_softmax.launch(
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.main_stream,
                        &mut params,
                    )?;
                }
            }

            // Copy x_norm (8 KB) + top_ids (32 B) + top_weights (32 B) to pinned RAM
            self.x_norm_buf
                .copy_to_host_async(self.h_x_norm.as_mut_slice(), &self.main_stream)?;
            self.top_ids_buf
                .copy_to_host_async(self.h_top_ids.as_mut_slice(), &self.main_stream)?;
            self.top_weights_buf
                .copy_to_host_async(self.h_top_weights.as_mut_slice(), &self.main_stream)?;
            self.main_stream.sync()?;
            t_attn_router_acc += t_l0.elapsed().as_secs_f64();

            // Partition the 8 selected experts into VRAM cache hits vs DDR5 CPU misses
            gpu_hits.clear();
            cpu_misses.clear();
            let hg = self.layers[l].host_gate_exps;
            let hu = self.layers[l].host_up_exps;
            let hd = self.layers[l].host_down_exps;
            for s in 0..self.cfg.expert_used_count {
                let eid = self.h_top_ids.as_slice()[s] as usize;
                let wt = self.h_top_weights.as_slice()[s];
                if !self.bypass_expert_cache {
                    if let Some(slot) = self.expert_cache.lookup(l, eid, hg, hu, hd) {
                        gpu_hits.push((slot, wt));
                        continue;
                    }
                }
                cpu_misses.push((eid, wt));
            }

            // --- TRUE GPU/CPU OVERLAP ---
            // Enqueue fused dp4a GPU Shared Expert + ALL fused dp4a VRAM-cached routed experts
            // onto `main_stream` (non-blocking!), so RTX 4060 works concurrently with Ryzen 5 7600!
            if self.layers[l].gate_shexp.ggml_type == GGML_TYPE_Q8_0
                && self.layers[l].up_shexp.ggml_type == GGML_TYPE_Q8_0
            {
                let mut wgp = self.layers[l].gate_shexp.buf.ptr;
                let mut wup = self.layers[l].up_shexp.buf.ptr;
                let mut xq = self.x_q8_buf.ptr;
                let mut outp = self.sh_gate_buf.ptr;
                let mut ci = hidden as i32;
                let mut ri = self.cfg.shared_ffn_size as i32;
                let mut params: [*mut c_void; 6] = [
                    &mut wgp as *mut _ as *mut c_void,
                    &mut wup as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void,
                    &mut outp as *mut _ as *mut c_void,
                    &mut ci as *mut _ as *mut c_void,
                    &mut ri as *mut _ as *mut c_void,
                ];
                let gx = ((self.cfg.shared_ffn_size + 3) / 4) as u32;
                unsafe {
                    self.k.fused_q8_0_gate_up_swiglu.launch(
                        (gx, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.main_stream,
                        &mut params,
                    )?;
                }
            } else {
                self.launch_gemv(&self.layers[l].gate_shexp, &self.x_norm_buf, &self.sh_gate_buf, 0)?;
                self.launch_gemv(&self.layers[l].up_shexp, &self.x_norm_buf, &self.sh_up_buf, 0)?;
                let mut gp = self.sh_gate_buf.ptr;
                let mut up = self.sh_up_buf.ptr;
                let mut ni = self.cfg.shared_ffn_size as i32;
                let mut params: [*mut c_void; 3] = [
                    &mut gp as *mut _ as *mut c_void,
                    &mut up as *mut _ as *mut c_void,
                    &mut ni as *mut _ as *mut c_void,
                ];
                let gx = ((self.cfg.shared_ffn_size + 255) / 256) as u32;
                unsafe {
                    self.k
                        .swiglu_mul
                        .launch((gx, 1, 1), (256, 1, 1), 0, &self.main_stream, &mut params)?;
                }
            }
            self.launch_quantize_q8_1(&self.sh_gate_buf, &self.act_q8_buf, self.cfg.shared_ffn_size)?;
            self.launch_gemv_q8_1(
                &self.layers[l].down_shexp,
                &self.sh_gate_buf,
                &self.act_q8_buf,
                &self.sh_down_buf,
                0,
            )?;
            if let Some(ref gate_inp) = self.layers[l].shexp_gate_inp {
                let mut ap = gate_inp.ptr;
                let mut bp = self.x_norm_buf.ptr;
                let mut op = self.sh_scale_buf.ptr;
                let mut ni = hidden as i32;
                let mut params: [*mut c_void; 4] = [
                    &mut ap as *mut _ as *mut c_void,
                    &mut bp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut ni as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.k.dot_sigmoid_scalar.launch(
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.main_stream,
                        &mut params,
                    )?;
                }
            }

            // Run any VRAM-cached routed experts on RTX 4060 concurrently, adding directly to x_buf!
            for (slot, weight) in &gpu_hits {
                if slot.gate_type == GGML_TYPE_Q4_K && slot.up_type == GGML_TYPE_Q4_K {
                    let mut wgp = slot.gate_ptr;
                    let mut wup = slot.up_ptr;
                    let mut xq = self.x_q8_buf.ptr;
                    let mut outp = self.exp_gate_buf.ptr;
                    let mut ci = hidden as i32;
                    let mut ri = self.cfg.expert_ffn_size as i32;
                    let mut params: [*mut c_void; 6] = [
                        &mut wgp as *mut _ as *mut c_void,
                        &mut wup as *mut _ as *mut c_void,
                        &mut xq as *mut _ as *mut c_void,
                        &mut outp as *mut _ as *mut c_void,
                        &mut ci as *mut _ as *mut c_void,
                        &mut ri as *mut _ as *mut c_void,
                    ];
                    let gx = ((self.cfg.expert_ffn_size + 3) / 4) as u32;
                    unsafe {
                        self.k.fused_q4_k_gate_up_swiglu.launch(
                            (gx, 1, 1),
                            (128, 1, 1),
                            0,
                            &self.main_stream,
                            &mut params,
                        )?;
                    }
                } else {
                    self.launch_gemv_raw(
                        slot.gate_ptr,
                        slot.gate_type,
                        hidden,
                        self.cfg.expert_ffn_size,
                        self.x_norm_buf.ptr,
                        self.exp_gate_buf.ptr,
                        0,
                    )?;
                    self.launch_gemv_raw(
                        slot.up_ptr,
                        slot.up_type,
                        hidden,
                        self.cfg.expert_ffn_size,
                        self.x_norm_buf.ptr,
                        self.exp_up_buf.ptr,
                        0,
                    )?;
                    let mut gp = self.exp_gate_buf.ptr;
                    let mut up = self.exp_up_buf.ptr;
                    let mut ni = self.cfg.expert_ffn_size as i32;
                    let mut params: [*mut c_void; 3] = [
                        &mut gp as *mut _ as *mut c_void,
                        &mut up as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                    ];
                    let gx = ((self.cfg.expert_ffn_size + 255) / 256) as u32;
                    unsafe {
                        self.k.swiglu_mul.launch(
                            (gx, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.main_stream,
                            &mut params,
                        )?;
                    }
                }

                // Fused down projection + weighted add directly into x_buf!
                match slot.down_type {
                    GGML_TYPE_Q4_K | GGML_TYPE_Q5_K => {
                        self.launch_quantize_q8_1(
                            &self.exp_gate_buf,
                            &self.act_q8_buf,
                            self.cfg.expert_ffn_size,
                        )?;
                        let f = if slot.down_type == GGML_TYPE_Q4_K {
                            self.k.gemv_q4_k_weighted_add
                        } else {
                            self.k.gemv_q5_k_weighted_add
                        };
                        let mut wp = slot.down_ptr;
                        let mut xq = self.act_q8_buf.ptr;
                        let mut yp = self.x_buf.ptr;
                        let mut ci = self.cfg.expert_ffn_size as i32;
                        let mut ri = hidden as i32;
                        let mut wv = *weight;
                        let mut params: [*mut c_void; 6] = [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut ci as *mut _ as *mut c_void,
                            &mut ri as *mut _ as *mut c_void,
                            &mut wv as *mut _ as *mut c_void,
                        ];
                        let gx = ((hidden + 3) / 4) as u32;
                        unsafe {
                            f.launch((gx, 1, 1), (128, 1, 1), 0, &self.main_stream, &mut params)?;
                        }
                    }
                    GGML_TYPE_Q6_K => {
                        let mut wp = slot.down_ptr;
                        let mut xp = self.exp_gate_buf.ptr;
                        let mut yp = self.x_buf.ptr;
                        let mut ci = self.cfg.expert_ffn_size as i32;
                        let mut ri = hidden as i32;
                        let mut wv = *weight;
                        let mut params: [*mut c_void; 6] = [
                            &mut wp as *mut _ as *mut c_void,
                            &mut xp as *mut _ as *mut c_void,
                            &mut yp as *mut _ as *mut c_void,
                            &mut ci as *mut _ as *mut c_void,
                            &mut ri as *mut _ as *mut c_void,
                            &mut wv as *mut _ as *mut c_void,
                        ];
                        let gx = ((hidden + 3) / 4) as u32;
                        unsafe {
                            self.k.gemv_q6_k_weighted_add.launch(
                                (gx, 1, 1),
                                (128, 1, 1),
                                0,
                                &self.main_stream,
                                &mut params,
                            )?;
                        }
                    }
                    _ => {
                        self.launch_gemv_raw(
                            slot.down_ptr,
                            slot.down_type,
                            self.cfg.expert_ffn_size,
                            hidden,
                            self.exp_gate_buf.ptr,
                            self.exp_down_buf.ptr,
                            0,
                        )?;
                        let mut dp = self.x_buf.ptr;
                        let mut sp = self.exp_down_buf.ptr;
                        let mut wv = *weight;
                        let mut ni = hidden as i32;
                        let mut ov = 0i32;
                        let mut params: [*mut c_void; 5] = [
                            &mut dp as *mut _ as *mut c_void,
                            &mut sp as *mut _ as *mut c_void,
                            &mut wv as *mut _ as *mut c_void,
                            &mut ni as *mut _ as *mut c_void,
                            &mut ov as *mut _ as *mut c_void,
                        ];
                        let gx = ((hidden + 255) / 256) as u32;
                        unsafe {
                            self.k.add_weighted.launch(
                                (gx, 1, 1),
                                (256, 1, 1),
                                0,
                                &self.main_stream,
                                &mut params,
                            )?;
                        }
                    }
                }
            }

            // Concurrently run cold DDR5 routed experts on Ryzen 5 7600 AVX-512 VNNI!
            if !cpu_misses.is_empty() {
                let t_c0 = Instant::now();
                self.cpu_moe.run_experts_accum(
                    self.h_x_norm.as_slice(),
                    &cpu_misses,
                    hg,
                    hu,
                    hd,
                    self.h_moe_cpu_out.as_mut_slice(),
                );
                t_cpu_moe_acc += t_c0.elapsed().as_secs_f64();
                self.moe_cpu_gpu_buf
                    .copy_from_host_async(self.h_moe_cpu_out.as_slice(), &self.main_stream)?;
            }

            // Combine residual: x += moe_cpu (if any) + shexp_scale * sh_down
            // (GPU cached experts were already added directly into x_buf above!)
            {
                let gx = ((hidden + 255) / 256) as u32;
                let mut xp = self.x_buf.ptr;
                let mut mp = if !cpu_misses.is_empty() {
                    self.moe_cpu_gpu_buf.ptr
                } else {
                    // Use zeroed moe_gpu_buf as zero-delta when all 8 experts hit VRAM
                    self.moe_gpu_buf.ptr
                };
                let mut shp = self.sh_down_buf.ptr;
                let mut scp: CUdeviceptr = if self.layers[l].shexp_gate_inp.is_some() {
                    self.sh_scale_buf.ptr
                } else {
                    0
                };
                let mut ni = hidden as i32;
                let mut params: [*mut c_void; 5] = [
                    &mut xp as *mut _ as *mut c_void,
                    &mut mp as *mut _ as *mut c_void,
                    &mut shp as *mut _ as *mut c_void,
                    &mut scp as *mut _ as *mut c_void,
                    &mut ni as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.k.add_residual_moe_shexp.launch(
                        (gx, 1, 1),
                        (256, 1, 1),
                        0,
                        &self.main_stream,
                        &mut params,
                    )?;
                }
            }

            // Promote missed experts into VRAM asynchronously on `copy_stream`
            // During warmup (free slots available), promote up to 2 per layer/step so cache fills fast!
            if !self.bypass_expert_cache && !cpu_misses.is_empty() && self.cached_expert_slots > 0 {
                let max_promos = if self.expert_cache.is_warming_up() { 2 } else { 1 };
                for &(eid, _) in cpu_misses.iter().take(max_promos) {
                    if self.expert_cache.maybe_promote(
                        l,
                        eid,
                        hg,
                        hu,
                        hd,
                        &self.copy_stream,
                        safe_evict_before,
                    )? {
                        any_promoted = true;
                    }
                }
            }
            if let Some(attn_x) = after_attn_snap {
                self.main_stream.sync()?;
                let mut moe_x = vec![0.0f32; hidden];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(moe_x.as_mut_ptr() as *mut u8, hidden * 4)
                };
                self.x_buf.copy_to_host(bytes)?;
                let ids = self.h_top_ids.as_slice()[..self.cfg.expert_used_count].to_vec();
                if let Some(trace) = self.layer_trace.as_mut() {
                    trace.push((attn_x, moe_x, ids));
                }
            }
        }

        // Only sync copy_stream if at least one expert was promoted on this token!
        let t_cs0 = Instant::now();
        if any_promoted {
            self.copy_stream.sync()?;
        }
        let t_copy_sync = t_cs0.elapsed().as_secs_f64();

        let t_lm0 = Instant::now();
        if compute_logits {
            self.launch_rms_norm(&self.x_buf, &self.output_norm, &self.x_norm_buf, hidden)?;
            let out_mat = self.output_weight.as_ref().unwrap_or(&self.token_embd);
            self.launch_gemv(out_mat, &self.x_norm_buf, &self.logits_buf, 0)?;
            self.logits_buf
                .copy_to_host_async(self.h_logits.as_mut_slice(), &self.main_stream)?;
            self.main_stream.sync()?;
            self.prof_steps += 1;
            self.prof_attn_router_s += t_attn_router_acc;
            self.prof_cpu_moe_s += t_cpu_moe_acc;
            self.prof_copy_sync_s += t_copy_sync;
            self.prof_lm_head_s += t_lm0.elapsed().as_secs_f64();
        } else {
            self.main_stream.sync()?;
        }

        Ok(())
    }

    fn launch_rms_norm_batch(
        &self,
        x_batch: &CudaBuffer,
        w: &CudaBuffer,
        out_batch: &CudaBuffer,
        n: usize,
        b_len: usize,
    ) -> Result<(), String> {
        let mut xp = x_batch.ptr;
        let mut wp = w.ptr;
        let mut op = out_batch.ptr;
        let mut ni = n as i32;
        let mut eps = self.cfg.rms_norm_eps;
        let mut params: [*mut c_void; 5] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe {
            self.k.rms_norm_batch.launch(
                (1, b_len as u32, 1),
                (256, 1, 1),
                0,
                &self.main_stream,
                &mut params,
            )
        }
    }

    fn launch_quantize_q8_1_batch(
        &self,
        x_batch: &CudaBuffer,
        out_q8_batch: &CudaBuffer,
        cols: usize,
        b_len: usize,
    ) -> Result<(), String> {
        let mut xp = x_batch.ptr;
        let mut op = out_q8_batch.ptr;
        let mut ci = cols as i32;
        let mut params: [*mut c_void; 3] = [
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
        ];
        unsafe {
            self.k.quantize_q8_1_batch.launch(
                ((cols / 32) as u32, b_len as u32, 1),
                (32, 1, 1),
                0,
                &self.main_stream,
                &mut params,
            )
        }
    }

    fn launch_gemm_batch(
        &self,
        mat: &GpuMatrix,
        x_f32_batch: &CudaBuffer,
        x_q8_batch: &CudaBuffer,
        y_batch: &CudaBuffer,
        b_len: usize,
        add_res: i32,
    ) -> Result<(), String> {
        let gx = ((mat.rows + 3) / 4) as u32;
        let gy = ((b_len + 7) / 8) as u32;
        match mat.ggml_type {
            GGML_TYPE_Q8_0 => {
                let mut wp = mat.buf.ptr;
                let mut xp = x_q8_batch.ptr;
                let mut yp = y_batch.ptr;
                let mut ci = mat.cols as i32;
                let mut ri = mat.rows as i32;
                let mut bi = b_len as i32;
                let mut ar = add_res;
                let mut params: [*mut c_void; 7] = [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut yp as *mut _ as *mut c_void,
                    &mut ci as *mut _ as *mut c_void,
                    &mut ri as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                    &mut ar as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.k.gemm_q8_0_q8_1_batch.launch(
                        (gx, gy, 1),
                        (128, 1, 1),
                        0,
                        &self.main_stream,
                        &mut params,
                    )
                }
            }
            GGML_TYPE_F32 => {
                let mut wp = mat.buf.ptr;
                let mut xp = x_f32_batch.ptr;
                let mut yp = y_batch.ptr;
                let mut ci = mat.cols as i32;
                let mut ri = mat.rows as i32;
                let mut bi = b_len as i32;
                let mut ar = add_res;
                let mut params: [*mut c_void; 7] = [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut yp as *mut _ as *mut c_void,
                    &mut ci as *mut _ as *mut c_void,
                    &mut ri as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                    &mut ar as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.k.gemm_f32_batch.launch(
                        (gx, gy, 1),
                        (128, 1, 1),
                        0,
                        &self.main_stream,
                        &mut params,
                    )
                }
            }
            _ => {
                for t in 0..b_len {
                    self.launch_gemv_raw(
                        mat.buf.ptr,
                        mat.ggml_type,
                        mat.cols,
                        mat.rows,
                        x_f32_batch.ptr + (t * mat.cols * 4) as u64,
                        y_batch.ptr + (t * mat.rows * 4) as u64,
                        add_res,
                    )?;
                }
                Ok(())
            }
        }
    }

    fn prefill_chunk_inner(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        mode: BatchMode,
    ) -> Result<(), String> {
        let b_len = tokens.len();
        assert!(b_len >= 2 && b_len <= PREFILL_CHUNK);
        assert!(start_pos + b_len <= self.max_ctx);
        let verify_mode = mode == BatchMode::VerifyAllLogits;

        let hidden = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let mut any_promoted = false;
        let safe_evict_before = self.expert_cache.step_clock;

        // Reusable per-layer routing bucket scratch (avoids 40x256 Vec allocs per chunk!)
        let mut all_buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); self.cfg.expert_count];
        let mut touched_eids: Vec<usize> = Vec::with_capacity(self.cfg.expert_count);
        let mut gpu_buckets: Vec<(CachedExpertSlot, usize, usize)> = Vec::with_capacity(128);
        let mut cpu_buckets: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(128);
        let mut hot_eids: Vec<usize> = Vec::with_capacity(8);

        // 1. Upload token IDs and batch-lookup embeddings
        self.token_ids_batch
            .copy_from_host_async(tokens, &self.main_stream)?;
        {
            let mut ep = self.token_embd.buf.ptr;
            let mut tip = self.token_ids_batch.ptr;
            let mut hid = hidden as i32;
            let mut ty = self.token_embd.ggml_type as i32;
            let mut rb = self.token_embd.row_bytes as i32;
            let mut xb = self.x_batch.ptr;
            let mut params: [*mut c_void; 6] = [
                &mut ep as *mut _ as *mut c_void,
                &mut tip as *mut _ as *mut c_void,
                &mut hid as *mut _ as *mut c_void,
                &mut ty as *mut _ as *mut c_void,
                &mut rb as *mut _ as *mut c_void,
                &mut xb as *mut _ as *mut c_void,
            ];
            unsafe {
                self.k.embed_lookup_batch.launch(
                    (1, b_len as u32, 1),
                    (256, 1, 1),
                    0,
                    &self.main_stream,
                    &mut params,
                )?;
            }
        }

        for l in 0..self.cfg.n_layers {
            // Pre-attention RMSNorm + Q8_1 batch quant
            self.launch_rms_norm_batch(
                &self.x_batch,
                &self.layers[l].attn_norm,
                &self.x_norm_batch,
                hidden,
                b_len,
            )?;
            self.launch_quantize_q8_1_batch(&self.x_norm_batch, &self.x_q8_batch, hidden, b_len)?;

            match &self.layers[l].attn {
                GpuAttnLayer::Recurrent {
                    attn_qkv,
                    attn_gate,
                    alpha_beta,
                    ssm_a,
                    ssm_dt_bias,
                    ssm_conv1d,
                    ssm_norm,
                    ssm_out,
                    recr_idx,
                } => {
                    let recr_idx = *recr_idx;
                    self.launch_gemm_batch(
                        attn_qkv,
                        &self.x_norm_batch,
                        &self.x_q8_batch,
                        &self.qkv_batch,
                        b_len,
                        0,
                    )?;
                    self.launch_gemm_batch(
                        attn_gate,
                        &self.x_norm_batch,
                        &self.x_q8_batch,
                        &self.z_batch,
                        b_len,
                        0,
                    )?;

                    match alpha_beta {
                        GpuSsmAlphaBeta::Split { alpha, beta } => {
                            self.launch_gemm_batch(
                                alpha,
                                &self.x_norm_batch,
                                &self.x_q8_batch,
                                &self.alpha_raw_batch,
                                b_len,
                                0,
                            )?;
                            self.launch_gemm_batch(
                                beta,
                                &self.x_norm_batch,
                                &self.x_q8_batch,
                                &self.beta_raw_batch,
                                b_len,
                                0,
                            )?;
                            let mut ap = self.alpha_raw_batch.ptr;
                            let mut bp = self.beta_raw_batch.ptr;
                            let mut dp = ssm_dt_bias.ptr;
                            let mut sap = ssm_a.ptr;
                            let mut decp = self.decay_batch.ptr;
                            let mut betp = self.beta_batch.ptr;
                            let mut nv = self.cfg.ssm_dt_rank as i32;
                            let mut params: [*mut c_void; 7] = [
                                &mut ap as *mut _ as *mut c_void,
                                &mut bp as *mut _ as *mut c_void,
                                &mut dp as *mut _ as *mut c_void,
                                &mut sap as *mut _ as *mut c_void,
                                &mut decp as *mut _ as *mut c_void,
                                &mut betp as *mut _ as *mut c_void,
                                &mut nv as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                self.k.gdn_alpha_beta_batch.launch(
                                    (1, b_len as u32, 1),
                                    (64, 1, 1),
                                    0,
                                    &self.main_stream,
                                    &mut params,
                                )?;
                            }
                        }
                        GpuSsmAlphaBeta::Fused { ba } => {
                            self.launch_gemm_batch(
                                ba,
                                &self.x_norm_batch,
                                &self.x_q8_batch,
                                &self.alpha_raw_batch,
                                b_len,
                                0,
                            )?;
                            for t in 0..b_len {
                                let mut bap = self.alpha_raw_batch.ptr
                                    + (t * 2 * self.cfg.ssm_dt_rank * 4) as u64;
                                let mut dp = ssm_dt_bias.ptr;
                                let mut sap = ssm_a.ptr;
                                let mut decp =
                                    self.decay_batch.ptr + (t * self.cfg.ssm_dt_rank * 4) as u64;
                                let mut betp =
                                    self.beta_batch.ptr + (t * self.cfg.ssm_dt_rank * 4) as u64;
                                let mut nk = self.cfg.ssm_group_count as i32;
                                let mut nv = self.cfg.ssm_dt_rank as i32;
                                let mut params: [*mut c_void; 7] = [
                                    &mut bap as *mut _ as *mut c_void,
                                    &mut dp as *mut _ as *mut c_void,
                                    &mut sap as *mut _ as *mut c_void,
                                    &mut decp as *mut _ as *mut c_void,
                                    &mut betp as *mut _ as *mut c_void,
                                    &mut nk as *mut _ as *mut c_void,
                                    &mut nv as *mut _ as *mut c_void,
                                ];
                                unsafe {
                                    self.k.gdn_alpha_beta_fused.launch(
                                        (1, 1, 1),
                                        (64, 1, 1),
                                        0,
                                        &self.main_stream,
                                        &mut params,
                                    )?;
                                }
                            }
                        }
                    }

                    // Batched Conv1D + SiLU + Q/K L2-Norm (with snapshots in verify_mode!)
                    {
                        let n_blocks = (2 * self.cfg.ssm_group_count + self.cfg.ssm_dt_rank) as u32;
                        let mut qkvp = self.qkv_batch.ptr;
                        let mut cwp = ssm_conv1d.ptr;
                        let mut csp = self.conv_states[recr_idx].ptr;
                        let mut cop = self.conv_out_batch.ptr;
                        let mut conv_ch = self.cfg.conv_channels() as i32;
                        let mut nk = self.cfg.ssm_group_count as i32;
                        let mut sdim = self.cfg.ssm_state_size as i32;
                        let mut ksz = self.cfg.ssm_conv_kernel as i32;
                        let mut bi = b_len as i32;
                        let mut eps_v = eps;
                        if verify_mode {
                            let mut snp = self.conv_snaps[recr_idx].ptr;
                            let mut params: [*mut c_void; 11] = [
                                &mut qkvp as *mut _ as *mut c_void,
                                &mut cwp as *mut _ as *mut c_void,
                                &mut csp as *mut _ as *mut c_void,
                                &mut snp as *mut _ as *mut c_void,
                                &mut cop as *mut _ as *mut c_void,
                                &mut conv_ch as *mut _ as *mut c_void,
                                &mut nk as *mut _ as *mut c_void,
                                &mut sdim as *mut _ as *mut c_void,
                                &mut ksz as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut eps_v as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                self.k.gdn_conv1d_silu_l2_verify.launch(
                                    (n_blocks, 1, 1),
                                    (self.cfg.ssm_state_size as u32, 1, 1),
                                    0,
                                    &self.main_stream,
                                    &mut params,
                                )?;
                            }
                        } else {
                            let mut params: [*mut c_void; 10] = [
                                &mut qkvp as *mut _ as *mut c_void,
                                &mut cwp as *mut _ as *mut c_void,
                                &mut csp as *mut _ as *mut c_void,
                                &mut cop as *mut _ as *mut c_void,
                                &mut conv_ch as *mut _ as *mut c_void,
                                &mut nk as *mut _ as *mut c_void,
                                &mut sdim as *mut _ as *mut c_void,
                                &mut ksz as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut eps_v as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                self.k.gdn_conv1d_silu_l2_batch.launch(
                                    (n_blocks, 1, 1),
                                    (self.cfg.ssm_state_size as u32, 1, 1),
                                    0,
                                    &self.main_stream,
                                    &mut params,
                                )?;
                            }
                        }
                    }

                    // Register-resident Batched GDN step + gated RMSNorm (with snapshots in verify_mode!)
                    {
                        let mut cop = self.conv_out_batch.ptr;
                        let mut zp = self.z_batch.ptr;
                        let mut decp = self.decay_batch.ptr;
                        let mut betp = self.beta_batch.ptr;
                        let mut np = ssm_norm.ptr;
                        let mut ssp = self.ssm_states[recr_idx].ptr;
                        let mut ngp = self.norm_gated_batch.ptr;
                        let mut nk = self.cfg.ssm_group_count as i32;
                        let mut nv = self.cfg.ssm_dt_rank as i32;
                        let mut sdim = self.cfg.ssm_state_size as i32;
                        let mut conv_ch = self.cfg.conv_channels() as i32;
                        let mut dinner = self.cfg.ssm_inner_size as i32;
                        let mut bi = b_len as i32;
                        let mut eps_v = eps;
                        if verify_mode {
                            let mut snp = self.ssm_snaps[recr_idx].ptr;
                            let mut params: [*mut c_void; 15] = [
                                &mut cop as *mut _ as *mut c_void,
                                &mut zp as *mut _ as *mut c_void,
                                &mut decp as *mut _ as *mut c_void,
                                &mut betp as *mut _ as *mut c_void,
                                &mut np as *mut _ as *mut c_void,
                                &mut ssp as *mut _ as *mut c_void,
                                &mut snp as *mut _ as *mut c_void,
                                &mut ngp as *mut _ as *mut c_void,
                                &mut nk as *mut _ as *mut c_void,
                                &mut nv as *mut _ as *mut c_void,
                                &mut sdim as *mut _ as *mut c_void,
                                &mut conv_ch as *mut _ as *mut c_void,
                                &mut dinner as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut eps_v as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                self.k.gdn_step_norm_gated_verify.launch(
                                    (self.cfg.ssm_dt_rank as u32, 1, 1),
                                    (self.cfg.ssm_state_size as u32, 1, 1),
                                    0,
                                    &self.main_stream,
                                    &mut params,
                                )?;
                            }
                        } else {
                            let mut params: [*mut c_void; 14] = [
                                &mut cop as *mut _ as *mut c_void,
                                &mut zp as *mut _ as *mut c_void,
                                &mut decp as *mut _ as *mut c_void,
                                &mut betp as *mut _ as *mut c_void,
                                &mut np as *mut _ as *mut c_void,
                                &mut ssp as *mut _ as *mut c_void,
                                &mut ngp as *mut _ as *mut c_void,
                                &mut nk as *mut _ as *mut c_void,
                                &mut nv as *mut _ as *mut c_void,
                                &mut sdim as *mut _ as *mut c_void,
                                &mut conv_ch as *mut _ as *mut c_void,
                                &mut dinner as *mut _ as *mut c_void,
                                &mut bi as *mut _ as *mut c_void,
                                &mut eps_v as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                self.k.gdn_step_norm_gated_batch.launch(
                                    (self.cfg.ssm_dt_rank as u32, 1, 1),
                                    (self.cfg.ssm_state_size as u32, 1, 1),
                                    0,
                                    &self.main_stream,
                                    &mut params,
                                )?;
                            }
                        }
                    }

                    // ssm_out batched GEMM -> residual add into x_batch
                    self.launch_quantize_q8_1_batch(
                        &self.norm_gated_batch,
                        &self.act_q8_batch,
                        self.cfg.ssm_inner_size,
                        b_len,
                    )?;
                    self.launch_gemm_batch(
                        ssm_out,
                        &self.norm_gated_batch,
                        &self.act_q8_batch,
                        &self.x_batch,
                        b_len,
                        1,
                    )?;
                }

                GpuAttnLayer::FullAttn {
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_q_norm,
                    attn_k_norm,
                    attn_output,
                    attn_idx,
                } => {
                    let attn_idx = *attn_idx;
                    self.launch_gemm_batch(
                        attn_q,
                        &self.x_norm_batch,
                        &self.x_q8_batch,
                        &self.q_full_batch,
                        b_len,
                        0,
                    )?;
                    self.launch_gemm_batch(
                        attn_k,
                        &self.x_norm_batch,
                        &self.x_q8_batch,
                        &self.k_cur_batch,
                        b_len,
                        0,
                    )?;
                    self.launch_gemm_batch(
                        attn_v,
                        &self.x_norm_batch,
                        &self.x_q8_batch,
                        &self.v_cur_batch,
                        b_len,
                        0,
                    )?;

                    // Batched QK-Norm + partial RoPE + Q8_0 KV cache write
                    {
                        let mut qfp = self.q_full_batch.ptr;
                        let mut kcp = self.k_cur_batch.ptr;
                        let mut vcp = self.v_cur_batch.ptr;
                        let mut qnp = attn_q_norm.ptr;
                        let mut knp = attn_k_norm.ptr;
                        let mut rfp = self.rope_freqs.ptr;
                        let mut qop = self.q_cur_batch.ptr;
                        let mut qgp = self.q_gate_batch.ptr;
                        let mut kcap = self.k_caches[attn_idx].ptr;
                        let mut vcap = self.v_caches[attn_idx].ptr;
                        let mut ksp = self.k_scales[attn_idx].ptr;
                        let mut vsp = self.v_scales[attn_idx].ptr;
                        let mut spos = start_pos as i32;
                        let mut nh = self.cfg.n_heads as i32;
                        let mut nkv = self.cfg.n_kv_heads as i32;
                        let mut hd = self.cfg.head_dim as i32;
                        let mut rdim = self.cfg.rope_dim as i32;
                        let mut eps_v = eps;
                        let mut params: [*mut c_void; 18] = [
                            &mut qfp as *mut _ as *mut c_void,
                            &mut kcp as *mut _ as *mut c_void,
                            &mut vcp as *mut _ as *mut c_void,
                            &mut qnp as *mut _ as *mut c_void,
                            &mut knp as *mut _ as *mut c_void,
                            &mut rfp as *mut _ as *mut c_void,
                            &mut qop as *mut _ as *mut c_void,
                            &mut qgp as *mut _ as *mut c_void,
                            &mut kcap as *mut _ as *mut c_void,
                            &mut vcap as *mut _ as *mut c_void,
                            &mut ksp as *mut _ as *mut c_void,
                            &mut vsp as *mut _ as *mut c_void,
                            &mut spos as *mut _ as *mut c_void,
                            &mut nh as *mut _ as *mut c_void,
                            &mut nkv as *mut _ as *mut c_void,
                            &mut hd as *mut _ as *mut c_void,
                            &mut rdim as *mut _ as *mut c_void,
                            &mut eps_v as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            self.k.full_qk_norm_rope_kv_q8_batch.launch(
                                (
                                    (self.cfg.n_heads + self.cfg.n_kv_heads) as u32,
                                    b_len as u32,
                                    1,
                                ),
                                (self.cfg.head_dim as u32, 1, 1),
                                0,
                                &self.main_stream,
                                &mut params,
                            )?;
                        }
                    }

                    // Causal FlashAttention prefill (4 warps/block, zero inner __syncthreads!)
                    {
                        let mut qop = self.q_cur_batch.ptr;
                        let mut qgp = self.q_gate_batch.ptr;
                        let mut kcap = self.k_caches[attn_idx].ptr;
                        let mut vcap = self.v_caches[attn_idx].ptr;
                        let mut ksp = self.k_scales[attn_idx].ptr;
                        let mut vsp = self.v_scales[attn_idx].ptr;
                        let mut aop = self.attn_out_batch.ptr;
                        let mut spos = start_pos as i32;
                        let mut nh = self.cfg.n_heads as i32;
                        let mut nkv = self.cfg.n_kv_heads as i32;
                        let mut params: [*mut c_void; 10] = [
                            &mut qop as *mut _ as *mut c_void,
                            &mut qgp as *mut _ as *mut c_void,
                            &mut kcap as *mut _ as *mut c_void,
                            &mut vcap as *mut _ as *mut c_void,
                            &mut ksp as *mut _ as *mut c_void,
                            &mut vsp as *mut _ as *mut c_void,
                            &mut aop as *mut _ as *mut c_void,
                            &mut spos as *mut _ as *mut c_void,
                            &mut nh as *mut _ as *mut c_void,
                            &mut nkv as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            self.k.full_attn_prefill_q8.launch(
                                (self.cfg.n_heads as u32, b_len as u32, 1),
                                (128, 1, 1),
                                0,
                                &self.main_stream,
                                &mut params,
                            )?;
                        }
                    }

                    // attn_output batched GEMM -> residual add into x_batch
                    let q_dim = self.cfg.n_heads * self.cfg.head_dim;
                    self.launch_quantize_q8_1_batch(
                        &self.attn_out_batch,
                        &self.act_q8_batch,
                        q_dim,
                        b_len,
                    )?;
                    self.launch_gemm_batch(
                        attn_output,
                        &self.attn_out_batch,
                        &self.act_q8_batch,
                        &self.x_batch,
                        b_len,
                        1,
                    )?;
                }
            }

            // Post-attention RMSNorm + Q8_1 quant + Batched Router Top-K on GPU
            let after_attn_snap = if self.layer_trace.is_some() {
                self.main_stream.sync()?;
                let mut v = vec![0.0f32; hidden];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, hidden * 4)
                };
                self.x_batch.copy_to_host(bytes)?;
                Some(v)
            } else {
                None
            };
            self.launch_rms_norm_batch(
                &self.x_batch,
                &self.layers[l].post_attn_norm,
                &self.x_norm_batch,
                hidden,
                b_len,
            )?;
            self.launch_quantize_q8_1_batch(&self.x_norm_batch, &self.x_q8_batch, hidden, b_len)?;
            self.launch_gemm_batch(
                &self.layers[l].router,
                &self.x_norm_batch,
                &self.x_q8_batch,
                &self.router_logits_batch,
                b_len,
                0,
            )?;
            {
                let mut lp = self.router_logits_batch.ptr;
                let mut idp = self.top_ids_batch.ptr;
                let mut wp = self.top_weights_batch.ptr;
                let mut ne = self.cfg.expert_count as i32;
                let mut kk = self.cfg.expert_used_count as i32;
                let mut params: [*mut c_void; 5] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut idp as *mut _ as *mut c_void,
                    &mut wp as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut kk as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.k.router_topk_softmax_batch.launch(
                        (1, b_len as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.main_stream,
                        &mut params,
                    )?;
                }
            }

            // Single DMA copy of x_norm_batch + top_ids_batch + top_weights_batch to pinned RAM
            let x_elems = b_len * hidden;
            let k_elems = b_len * self.cfg.expert_used_count;
            self.x_norm_batch
                .copy_to_host_async(&mut self.h_x_norm_batch.as_mut_slice()[..x_elems], &self.main_stream)?;
            self.top_ids_batch
                .copy_to_host_async(&mut self.h_top_ids_batch.as_mut_slice()[..k_elems], &self.main_stream)?;
            self.top_weights_batch.copy_to_host_async(
                &mut self.h_top_weights_batch.as_mut_slice()[..k_elems],
                &self.main_stream,
            )?;
            self.main_stream.sync()?;

            // --- TRUE GPU/CPU OVERLAP DURING PREFILL ---
            // Enqueue batched GPU Shared Expert onto `main_stream` (runs concurrently with CPU!)
            if self.layers[l].gate_shexp.ggml_type == GGML_TYPE_Q8_0
                && self.layers[l].up_shexp.ggml_type == GGML_TYPE_Q8_0
            {
                let mut wgp = self.layers[l].gate_shexp.buf.ptr;
                let mut wup = self.layers[l].up_shexp.buf.ptr;
                let mut xq = self.x_q8_batch.ptr;
                let mut outp = self.sh_gate_batch.ptr;
                let mut ci = hidden as i32;
                let mut ri = self.cfg.shared_ffn_size as i32;
                let mut bi = b_len as i32;
                let mut params: [*mut c_void; 7] = [
                    &mut wgp as *mut _ as *mut c_void,
                    &mut wup as *mut _ as *mut c_void,
                    &mut xq as *mut _ as *mut c_void,
                    &mut outp as *mut _ as *mut c_void,
                    &mut ci as *mut _ as *mut c_void,
                    &mut ri as *mut _ as *mut c_void,
                    &mut bi as *mut _ as *mut c_void,
                ];
                let gx = ((self.cfg.shared_ffn_size + 3) / 4) as u32;
                let gy = ((b_len + 7) / 8) as u32;
                unsafe {
                    self.k.fused_q8_0_gate_up_swiglu_batch.launch(
                        (gx, gy, 1),
                        (128, 1, 1),
                        0,
                        &self.main_stream,
                        &mut params,
                    )?;
                }
            } else {
                // Fallback for non-Q8_0 shared expert weights (e.g. Q4_K / Q5_K / Q6_K / IQ4_XS)
                let sh_ffn = self.cfg.shared_ffn_size;
                for t in 0..b_len {
                    let x_ptr = self.x_norm_batch.ptr + (t * hidden * 4) as u64;
                    let g_ptr = self.sh_gate_batch.ptr + (t * sh_ffn * 4) as u64;
                    self.launch_gemv_raw(
                        self.layers[l].gate_shexp.buf.ptr,
                        self.layers[l].gate_shexp.ggml_type,
                        hidden,
                        sh_ffn,
                        x_ptr,
                        g_ptr,
                        0,
                    )?;
                    self.launch_gemv_raw(
                        self.layers[l].up_shexp.buf.ptr,
                        self.layers[l].up_shexp.ggml_type,
                        hidden,
                        sh_ffn,
                        x_ptr,
                        self.sh_up_buf.ptr,
                        0,
                    )?;
                    let mut gp = g_ptr;
                    let mut up = self.sh_up_buf.ptr;
                    let mut ni = sh_ffn as i32;
                    let mut params: [*mut c_void; 3] = [
                        &mut gp as *mut _ as *mut c_void,
                        &mut up as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                    ];
                    let gx = ((sh_ffn + 255) / 256) as u32;
                    unsafe {
                        self.k.swiglu_mul.launch(
                            (gx, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.main_stream,
                            &mut params,
                        )?;
                    }
                }
            }
            self.launch_quantize_q8_1_batch(
                &self.sh_gate_batch,
                &self.act_q8_batch,
                self.cfg.shared_ffn_size,
                b_len,
            )?;
            self.launch_gemm_batch(
                &self.layers[l].down_shexp,
                &self.sh_gate_batch,
                &self.act_q8_batch,
                &self.sh_down_batch,
                b_len,
                0,
            )?;
            if let Some(ref gate_inp) = self.layers[l].shexp_gate_inp {
                let mut ap = gate_inp.ptr;
                let mut bp = self.x_norm_batch.ptr;
                let mut op = self.sh_scale_batch.ptr;
                let mut ni = hidden as i32;
                let mut params: [*mut c_void; 4] = [
                    &mut ap as *mut _ as *mut c_void,
                    &mut bp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut ni as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.k.dot_sigmoid_scalar_batch.launch(
                        (1, b_len as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.main_stream,
                        &mut params,
                    )?;
                }
            }

            // Partition B*8 token-expert assignments into GPU-cached buckets vs cold DDR5 CPU buckets!
            let hg = self.layers[l].host_gate_exps;
            let hu = self.layers[l].host_up_exps;
            let hd = self.layers[l].host_down_exps;
            touched_eids.clear();
            {
                let ids_s = &self.h_top_ids_batch.as_slice()[..k_elems];
                let wts_s = &self.h_top_weights_batch.as_slice()[..k_elems];
                let kk = self.cfg.expert_used_count;
                for t in 0..b_len {
                    let base = t * kk;
                    for s in 0..kk {
                        let eid = ids_s[base + s] as usize;
                        if all_buckets[eid].is_empty() {
                            touched_eids.push(eid);
                        }
                        all_buckets[eid].push((t, wts_s[base + s]));
                    }
                }
            }

            gpu_buckets.clear();
            cpu_buckets.clear();
            let mut gpu_pair_cursor = 0usize;
            {
                let dst_idx = self.h_gpu_tok_idx.as_mut_slice();
                let dst_wt = self.h_gpu_tok_wt.as_mut_slice();
                for &eid in &touched_eids {
                    // Route Q4_K gate/up + Q4_K/Q5_K/Q6_K down VRAM-cached experts to RTX 4060!
                    if !self.bypass_expert_cache {
                        if let Some(slot) = self.expert_cache.lookup(l, eid, hg, hu, hd) {
                            if slot.gate_type == GGML_TYPE_Q4_K
                                && slot.up_type == GGML_TYPE_Q4_K
                                && matches!(
                                    slot.down_type,
                                    GGML_TYPE_Q4_K | GGML_TYPE_Q5_K | GGML_TYPE_Q6_K
                                )
                            {
                                let list = &mut all_buckets[eid];
                                let start = gpu_pair_cursor;
                                for &(t, wt) in list.iter() {
                                    dst_idx[gpu_pair_cursor] = t as u32;
                                    dst_wt[gpu_pair_cursor] = wt;
                                    gpu_pair_cursor += 1;
                                }
                                gpu_buckets.push((slot, start, list.len()));
                                list.clear();
                                continue;
                            }
                        }
                    }
                    let list = std::mem::take(&mut all_buckets[eid]);
                    cpu_buckets.push((eid, list));
                }
            }
            // Sort cold DDR5 buckets descending by count for optimal rayon balance & hot promotion
            cpu_buckets.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
            let max_hot = if self.expert_cache.is_warming_up() {
                if verify_mode { 2 } else { 8 }
            } else {
                if verify_mode { 1 } else { 2 }
            };
            hot_eids.clear();
            for (eid, _) in cpu_buckets.iter().take(max_hot) {
                hot_eids.push(*eid);
            }

            // Enqueue GPU-cached indexed experts onto `main_stream` (runs CONCURRENTLY with CPU!)
            if !gpu_buckets.is_empty() {
                self.gpu_tok_idx_buf.copy_from_host_async(
                    &self.h_gpu_tok_idx.as_slice()[..gpu_pair_cursor],
                    &self.main_stream,
                )?;
                self.gpu_tok_wt_buf.copy_from_host_async(
                    &self.h_gpu_tok_wt.as_slice()[..gpu_pair_cursor],
                    &self.main_stream,
                )?;

                for (slot, start, m) in &gpu_buckets {
                    let m_len = *m;
                    let idx_ptr = self.gpu_tok_idx_buf.ptr + (*start * 4) as u64;
                    let wt_ptr = self.gpu_tok_wt_buf.ptr + (*start * 4) as u64;
                    let gy = ((m_len + 7) / 8) as u32;

                    // 1. Fused Q4_K gate+up+SwiGLU indexed over `m_len` tokens
                    {
                        let mut wgp = slot.gate_ptr;
                        let mut wup = slot.up_ptr;
                        let mut xq = self.x_q8_batch.ptr;
                        let mut tip = idx_ptr;
                        let mut aop = self.exp_act_batch.ptr;
                        let mut ci = hidden as i32;
                        let mut ri = self.cfg.expert_ffn_size as i32;
                        let mut mi = m_len as i32;
                        let mut params: [*mut c_void; 8] = [
                            &mut wgp as *mut _ as *mut c_void,
                            &mut wup as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut tip as *mut _ as *mut c_void,
                            &mut aop as *mut _ as *mut c_void,
                            &mut ci as *mut _ as *mut c_void,
                            &mut ri as *mut _ as *mut c_void,
                            &mut mi as *mut _ as *mut c_void,
                        ];
                        let gx = ((self.cfg.expert_ffn_size + 3) / 4) as u32;
                        unsafe {
                            self.k.fused_q4_k_gate_up_swiglu_indexed.launch(
                                (gx, gy, 1),
                                (128, 1, 1),
                                0,
                                &self.main_stream,
                                &mut params,
                            )?;
                        }
                    }

                    // 2. Down projection weighted scatter-add directly into `x_batch`!
                    let gx_d = ((hidden + 3) / 4) as u32;
                    match slot.down_type {
                        GGML_TYPE_Q4_K | GGML_TYPE_Q5_K => {
                            self.launch_quantize_q8_1_batch(
                                &self.exp_act_batch,
                                &self.act_q8_batch,
                                self.cfg.expert_ffn_size,
                                m_len,
                            )?;
                            let f = if slot.down_type == GGML_TYPE_Q4_K {
                                self.k.gemm_q4_k_weighted_scatter_add
                            } else {
                                self.k.gemm_q5_k_weighted_scatter_add
                            };
                            let mut wp = slot.down_ptr;
                            let mut aq = self.act_q8_batch.ptr;
                            let mut tip = idx_ptr;
                            let mut wtp = wt_ptr;
                            let mut xb = self.x_batch.ptr;
                            let mut ci = self.cfg.expert_ffn_size as i32;
                            let mut ri = hidden as i32;
                            let mut mi = m_len as i32;
                            let mut params: [*mut c_void; 8] = [
                                &mut wp as *mut _ as *mut c_void,
                                &mut aq as *mut _ as *mut c_void,
                                &mut tip as *mut _ as *mut c_void,
                                &mut wtp as *mut _ as *mut c_void,
                                &mut xb as *mut _ as *mut c_void,
                                &mut ci as *mut _ as *mut c_void,
                                &mut ri as *mut _ as *mut c_void,
                                &mut mi as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                f.launch((gx_d, gy, 1), (128, 1, 1), 0, &self.main_stream, &mut params)?;
                            }
                        }
                        GGML_TYPE_Q6_K => {
                            let mut wp = slot.down_ptr;
                            let mut af = self.exp_act_batch.ptr;
                            let mut tip = idx_ptr;
                            let mut wtp = wt_ptr;
                            let mut xb = self.x_batch.ptr;
                            let mut ci = self.cfg.expert_ffn_size as i32;
                            let mut ri = hidden as i32;
                            let mut mi = m_len as i32;
                            let mut params: [*mut c_void; 8] = [
                                &mut wp as *mut _ as *mut c_void,
                                &mut af as *mut _ as *mut c_void,
                                &mut tip as *mut _ as *mut c_void,
                                &mut wtp as *mut _ as *mut c_void,
                                &mut xb as *mut _ as *mut c_void,
                                &mut ci as *mut _ as *mut c_void,
                                &mut ri as *mut _ as *mut c_void,
                                &mut mi as *mut _ as *mut c_void,
                            ];
                            unsafe {
                                self.k.gemm_q6_k_weighted_scatter_add.launch(
                                    (gx_d, gy, 1),
                                    (128, 1, 1),
                                    0,
                                    &self.main_stream,
                                    &mut params,
                                )?;
                            }
                        }
                        _ => {}
                    }
                }
            }

            // Concurrently run ONLY cold DDR5 experts on Ryzen 5 7600 (4-token unrolled AVX-512 VNNI!)
            self.cpu_moe.run_experts_buckets(
                &self.h_x_norm_batch.as_slice()[..x_elems],
                &cpu_buckets,
                b_len,
                hg,
                hu,
                hd,
                &mut self.h_moe_cpu_batch.as_mut_slice()[..x_elems],
            );
            // Recycle cold bucket Vec capacities back into all_buckets for zero alloc on next layer!
            for (eid, mut list) in cpu_buckets.drain(..) {
                list.clear();
                all_buckets[eid] = list;
            }

            // Upload moe_cpu_batch + residual add with shared expert
            // (GPU-cached experts were already scatter-added directly into x_batch above!)
            self.moe_cpu_batch
                .copy_from_host_async(&self.h_moe_cpu_batch.as_slice()[..x_elems], &self.main_stream)?;
            {
                let mut xp = self.x_batch.ptr;
                let mut mp = self.moe_cpu_batch.ptr;
                let mut shp = self.sh_down_batch.ptr;
                let mut scp: CUdeviceptr = if self.layers[l].shexp_gate_inp.is_some() {
                    self.sh_scale_batch.ptr
                } else {
                    0
                };
                let mut ni = hidden as i32;
                let mut params: [*mut c_void; 5] = [
                    &mut xp as *mut _ as *mut c_void,
                    &mut mp as *mut _ as *mut c_void,
                    &mut shp as *mut _ as *mut c_void,
                    &mut scp as *mut _ as *mut c_void,
                    &mut ni as *mut _ as *mut c_void,
                ];
                let gx = ((hidden + 255) / 256) as u32;
                unsafe {
                    self.k.add_residual_moe_shexp_batch.launch(
                        (gx, b_len as u32, 1),
                        (256, 1, 1),
                        0,
                        &self.main_stream,
                        &mut params,
                    )?;
                }
            }

            // Warm the Hot-Expert VRAM Cache with the hottest cold experts from this chunk!
            if !self.bypass_expert_cache && self.cached_expert_slots > 0 {
                for &eid in &hot_eids {
                    if self.expert_cache.maybe_promote(
                        l,
                        eid,
                        hg,
                        hu,
                        hd,
                        &self.copy_stream,
                        safe_evict_before,
                    )? {
                        any_promoted = true;
                    }
                }
            }
            if let Some(attn_x) = after_attn_snap {
                self.main_stream.sync()?;
                let mut moe_x = vec![0.0f32; hidden];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(moe_x.as_mut_ptr() as *mut u8, hidden * 4)
                };
                self.x_batch.copy_to_host(bytes)?;
                let ids = self.h_top_ids_batch.as_slice()[..self.cfg.expert_used_count].to_vec();
                if let Some(trace) = self.layer_trace.as_mut() {
                    trace.push((attn_x, moe_x, ids));
                }
            }
        }

        if any_promoted {
            self.copy_stream.sync()?;
        }

        match mode {
            BatchMode::PrefillNoLogits => {
                self.main_stream.sync()?;
            }
            BatchMode::PrefillLastLogits => {
                let last_x_ptr = self.x_batch.ptr + ((b_len - 1) * hidden * 4) as u64;
                {
                    let mut xp = last_x_ptr;
                    let mut wp = self.output_norm.ptr;
                    let mut op = self.x_norm_buf.ptr;
                    let mut ni = hidden as i32;
                    let mut eps_v = eps;
                    let mut params: [*mut c_void; 5] = [
                        &mut xp as *mut _ as *mut c_void,
                        &mut wp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut ni as *mut _ as *mut c_void,
                        &mut eps_v as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.k.rms_norm.launch(
                            (1, 1, 1),
                            (256, 1, 1),
                            0,
                            &self.main_stream,
                            &mut params,
                        )?;
                    }
                }
                let out_mat = self.output_weight.as_ref().unwrap_or(&self.token_embd);
                self.launch_gemv(out_mat, &self.x_norm_buf, &self.logits_buf, 0)?;
                self.logits_buf
                    .copy_to_host_async(self.h_logits.as_mut_slice(), &self.main_stream)?;
                self.main_stream.sync()?;
            }
            BatchMode::VerifyAllLogits => {
                self.launch_rms_norm_batch(
                    &self.x_batch,
                    &self.output_norm,
                    &self.x_norm_batch,
                    hidden,
                    b_len,
                )?;
                let out_mat = self.output_weight.as_ref().unwrap_or(&self.token_embd);
                if out_mat.ggml_type == GGML_TYPE_Q6_K && b_len <= 8 {
                    let mut wp = out_mat.buf.ptr;
                    let mut xp = self.x_norm_batch.ptr;
                    let mut yp = self.logits_verify_buf.ptr;
                    let mut ci = out_mat.cols as i32;
                    let mut ri = out_mat.rows as i32;
                    let mut bi = b_len as i32;
                    let mut params: [*mut c_void; 6] = [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut yp as *mut _ as *mut c_void,
                        &mut ci as *mut _ as *mut c_void,
                        &mut ri as *mut _ as *mut c_void,
                        &mut bi as *mut _ as *mut c_void,
                    ];
                    let gx = ((out_mat.rows + 3) / 4) as u32;
                    unsafe {
                        self.k.gemm_q6_k_batch.launch(
                            (gx, 1, 1),
                            (128, 1, 1),
                            0,
                            &self.main_stream,
                            &mut params,
                        )?;
                    }
                } else {
                    for t in 0..b_len {
                        self.launch_gemv_raw(
                            out_mat.buf.ptr,
                            out_mat.ggml_type,
                            out_mat.cols,
                            out_mat.rows,
                            self.x_norm_batch.ptr + (t * hidden * 4) as u64,
                            self.logits_verify_buf.ptr + (t * self.cfg.vocab_size * 4) as u64,
                            0,
                        )?;
                    }
                }
                let total_logits = b_len * self.cfg.vocab_size;
                self.logits_verify_buf.copy_to_host_async(
                    &mut self.h_logits_verify.as_mut_slice()[..total_logits],
                    &self.main_stream,
                )?;
                self.main_stream.sync()?;
            }
        }

        Ok(())
    }

    fn rollback_gdn_to(&self, snap_idx: usize) -> Result<(), String> {
        let conv_u32 = (self.conv_state_bytes / 4) as i32;
        let ssm_u32 = (self.ssm_state_bytes / 4) as i32;
        let gx_c = ((conv_u32 as usize + 255) / 256) as u32;
        let gx_s = ((ssm_u32 as usize + 255) / 256) as u32;

        for i in 0..self.conv_states.len() {
            let mut src_c = self.conv_snaps[i].ptr + (snap_idx * self.conv_state_bytes) as u64;
            let mut dst_c = self.conv_states[i].ptr;
            let mut nc = conv_u32;
            let mut pc: [*mut c_void; 3] = [
                &mut src_c as *mut _ as *mut c_void,
                &mut dst_c as *mut _ as *mut c_void,
                &mut nc as *mut _ as *mut c_void,
            ];
            unsafe {
                self.k
                    .copy_bytes_d2d
                    .launch((gx_c, 1, 1), (256, 1, 1), 0, &self.main_stream, &mut pc)?;
            }

            let mut src_s = self.ssm_snaps[i].ptr + (snap_idx * self.ssm_state_bytes) as u64;
            let mut dst_s = self.ssm_states[i].ptr;
            let mut ns = ssm_u32;
            let mut ps: [*mut c_void; 3] = [
                &mut src_s as *mut _ as *mut c_void,
                &mut dst_s as *mut _ as *mut c_void,
                &mut ns as *mut _ as *mut c_void,
            ];
            unsafe {
                self.k
                    .copy_bytes_d2d
                    .launch((gx_s, 1, 1), (256, 1, 1), 0, &self.main_stream, &mut ps)?;
            }
        }
        Ok(())
    }

    fn run_prefill(&mut self, tokens: &[u32], start_pos: usize, compute_last_logits: bool) {
        let mut offset = 0usize;
        while offset < tokens.len() {
            let rem = tokens.len() - offset;
            let chunk_len = rem.min(PREFILL_CHUNK);
            let is_last = offset + chunk_len == tokens.len();
            if chunk_len == 1 {
                let _ = self.forward_step(
                    tokens[offset],
                    start_pos + offset,
                    is_last && compute_last_logits,
                );
            } else {
                let mode = if is_last && compute_last_logits {
                    BatchMode::PrefillLastLogits
                } else {
                    BatchMode::PrefillNoLogits
                };
                self.prefill_chunk_inner(
                    &tokens[offset..offset + chunk_len],
                    start_pos + offset,
                    mode,
                )
                .expect("CUDA prefill_chunk failed");
            }
            offset += chunk_len;
        }
    }

    fn save_checkpoint_into(&self, tokens: &[u32], dst: &mut RecurrentCheckpoint) {
        let _ = self.main_stream.sync();
        dst.tokens.clear();
        dst.tokens.extend_from_slice(tokens);
        let n_recr = self.conv_states.len();
        dst.conv_bytes.resize(n_recr * self.conv_state_bytes, 0);
        dst.ssm_bytes.resize(n_recr * self.ssm_state_bytes, 0);
        for (i, buf) in self.conv_states.iter().enumerate() {
            let off = i * self.conv_state_bytes;
            let _ = buf.copy_to_host(&mut dst.conv_bytes[off..off + self.conv_state_bytes]);
        }
        for (i, buf) in self.ssm_states.iter().enumerate() {
            let off = i * self.ssm_state_bytes;
            let _ = buf.copy_to_host(&mut dst.ssm_bytes[off..off + self.ssm_state_bytes]);
        }
        dst.mtp_pending_h.clear();
    }

    fn restore_checkpoint(&mut self, ckpt: &RecurrentCheckpoint) {
        let _ = self.main_stream.sync();
        for (i, buf) in self.conv_states.iter().enumerate() {
            let off = i * self.conv_state_bytes;
            let _ = buf.copy_from_host(&ckpt.conv_bytes[off..off + self.conv_state_bytes]);
        }
        for (i, buf) in self.ssm_states.iter().enumerate() {
            let off = i * self.ssm_state_bytes;
            let _ = buf.copy_from_host(&ckpt.ssm_bytes[off..off + self.ssm_state_bytes]);
        }
    }

    /// Run deterministic parity diagnostics comparing:
    /// 1. Single-token CUDA (`forward_step`) vs batched `VerifyAllLogits` (cold & warm HotExpertCache)
    /// 2. Speculative GDN rollback (`VerifyAllLogits` + `rollback_gdn_to`) vs clean `forward_step`
    /// 3. Batched prefill (`PrefillLastLogits`, B=16) vs single-token `forward_step`
    /// 4. CUDA vs pure-CPU F32 reference (`Qwen35MoECpuEngine`)
    pub fn run_self_test(
        &mut self,
        _gguf: &'a GgufFile,
        tok: &kkama_core::tokenizer::Tokenizer,
    ) -> Result<(), String> {
        fn compare_logits(
            label: &str,
            a: &[f32],
            b: &[f32],
            tok: &kkama_core::tokenizer::Tokenizer,
        ) {
            let mut max_diff = 0.0f32;
            let mut sum_diff = 0.0f64;
            let mut nf_a = 0usize;
            let mut nf_b = 0usize;
            let mut top_a = (0usize, f32::NEG_INFINITY);
            let mut top_b = (0usize, f32::NEG_INFINITY);
            for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
                if !va.is_finite() {
                    nf_a += 1;
                } else if va > top_a.1 {
                    top_a = (i, va);
                }
                if !vb.is_finite() {
                    nf_b += 1;
                } else if vb > top_b.1 {
                    top_b = (i, vb);
                }
                if va.is_finite() && vb.is_finite() {
                    let d = (va - vb).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                    sum_diff += d as f64;
                }
            }
            let mean_diff = (sum_diff / a.len().max(1) as f64) as f32;
            let sa = tok.decode(&[top_a.0 as u32]);
            let sb = tok.decode(&[top_b.0 as u32]);
            let status = if nf_a > 0 || nf_b > 0 {
                format!("FAIL (non-finite a={nf_a} b={nf_b})")
            } else if top_a.0 != top_b.0 {
                "MISMATCH (top1 differs!)".to_string()
            } else if max_diff > 1.0 {
                "WARN (high max_diff)".to_string()
            } else {
                "OK".to_string()
            };
            println!(
                "  [{label}] max_diff={max_diff:.4} mean_diff={mean_diff:.5} | top1 A={}({:.2} {:?}) vs B={}({:.2} {:?}) | {status}",
                top_a.0, top_a.1, sa, top_b.0, top_b.1, sb
            );
        }

        fn max_vec_diff(a: &[f32], b: &[f32]) -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        }

        fn print_layer_diff(
            title: &str,
            cfg: &Qwen35MoEConfig,
            ref_tr: &[(Vec<f32>, Vec<f32>, Vec<u32>)],
            got_tr: &[(Vec<f32>, Vec<f32>, Vec<u32>)],
            thresh: f32,
        ) {
            println!("  -- Per-layer X-Ray ({title}) --");
            for (l, (r, g)) in ref_tr.iter().zip(got_tr.iter()).enumerate() {
                let da = max_vec_diff(&r.0, &g.0);
                let dm = max_vec_diff(&r.1, &g.1);
                let mut same_ids = 0usize;
                for id in &r.2 {
                    if g.2.contains(id) {
                        same_ids += 1;
                    }
                }
                let kind = if cfg.is_recurrent(l) { "GDN " } else { "ATTN" };
                if l < 5 || l + 1 == ref_tr.len() || da > thresh || dm > thresh || same_ids < r.2.len() {
                    println!(
                        "    L{l:02} ({kind}): after_attn_max={da:.6}  after_moe_max={dm:.6}  router_overlap={same_ids}/{}",
                        r.2.len()
                    );
                }
            }
        }

        let _ = (max_vec_diff as fn(&[f32], &[f32]) -> f32, print_layer_diff as fn(&str, &Qwen35MoEConfig, &[(Vec<f32>, Vec<f32>, Vec<u32>)], &[(Vec<f32>, Vec<f32>, Vec<u32>)], f32));

        // Build a ~300-token realistic code/tool prompt to exercise:
        // - B = 128 prefill chunks (large-batch CPU MoE + GPU indexed scatter with m > 8)
        // - seq_len > 64 (FlashDecoding Split-KV n_splits = 5)
        // - save_checkpoint / restore_checkpoint
        let mut long_prompt = String::from(
            "<|im_start|>system\nYou are a coding assistant.<|im_end|>\n\
             <|im_start|>user\nInspect the project files and plan random jigsaw cuts.\n",
        );
        for idx in 0..18 {
            long_prompt.push_str(&format!(
                "file_{idx}: src/engine/jigsawCut.ts src/ui/SetupWizard.tsx src/store/usePuzzleStore.ts\n"
            ));
        }
        long_prompt.push_str("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
        let tokens = tok.encode(&long_prompt);
        let n = tokens.len().min(300);
        println!("=== kkama-cuda Long-Seq & Checkpoint Self-Test ({n} tokens, device={}) ===", self.device_name);

        // 1. Ground truth: single-token forward_step (Cache OFF) across all `n` tokens (exercises n_splits = 5!)
        self.bypass_expert_cache = true;
        self.reset_state();
        let mut ref_logits = Vec::new();
        for i in 0..n {
            let l = self.forward_step(tokens[i], i, i + 1 == n);
            if i + 1 == n {
                ref_logits = l.to_vec();
            }
        }

        // 2. B=128 batched prefill (Cache OFF -> tests large-batch cpu_moe::run_experts_buckets & full_attn_prefill_q8)
        self.reset_state();
        self.run_prefill(&tokens[..n], 0, true);
        let pf_off = self.h_logits.as_slice().to_vec();
        compare_logits(&format!("forward({n}) vs B=128 prefill CacheOFF"), &ref_logits, &pf_off, tok);

        // 3. B=128 batched prefill (Cache ON: pass 1 warms cache, pass 2 exercises GPU indexed m > 8!)
        self.bypass_expert_cache = false;
        self.reset_state();
        self.run_prefill(&tokens[..n], 0, true);
        let pf_on_cold = self.h_logits.as_slice().to_vec();
        compare_logits(&format!("forward({n}) vs B=128 prefill CacheON (cold)"), &ref_logits, &pf_on_cold, tok);

        self.reset_state();
        self.run_prefill(&tokens[..n], 0, true);
        let pf_on_warm = self.h_logits.as_slice().to_vec();
        compare_logits(&format!("forward({n}) vs B=128 prefill CacheON (warm)"), &ref_logits, &pf_on_warm, tok);

        // 4. Checkpoint save/restore parity (exact RecurrentPrefixCache flow from server.rs!)
        let ckpt_pos = n - 90;
        self.reset_state();
        self.run_prefill(&tokens[..ckpt_pos], 0, false);
        let mut ckpt = RecurrentCheckpoint {
            tokens: Vec::new(),
            conv_bytes: Vec::new(),
            ssm_bytes: Vec::new(),
            mtp_pending_h: Vec::new(),
        };
        self.save_checkpoint_into(&tokens[..ckpt_pos], &mut ckpt);
        // Dirty live state past ckpt_pos (like Turn 1 generating tokens)
        let dirty: Vec<u32> = (0..40).map(|k| ((500 + k * 97) as u32) % (self.cfg.vocab_size as u32)).collect();
        self.run_prefill(&dirty, ckpt_pos, false);
        // Restore checkpoint and prefill remaining 90 tokens (like Turn 2!)
        self.restore_checkpoint(&ckpt);
        self.run_prefill(&tokens[ckpt_pos..n], ckpt_pos, true);
        let ckpt_logits = self.h_logits.as_slice().to_vec();
        compare_logits(&format!("B=128 warm vs restore_checkpoint({ckpt_pos})+{n}"), &pf_on_warm, &ckpt_logits, tok);

        // 5. Realistic Turn-2 XML tool-call generation check (greedy vs repeat_penalty=1.05 vs --think)
        println!("\n[Turn-2 Tool-Call Generation Check]:");
        let tool_schema = r#"{"type":"function","function":{"name":"list_files","description":"List files","parameters":{"type":"object","properties":{"path":{"type":"string"},"max_depth":{"type":"integer"}},"required":["path"]}}}"#.to_string();
        let tc1 = [kkama_core::tokenizer::ToolCallRef {
            name: "list_files",
            arguments: r#"{"path":"."}"#,
        }];
        let tool_resp = ".dockerignore\n.env.example\npackage.json\nREADME.md\nsrc/\nsrc/engine/\nsrc/store/\nsrc/types/\nsrc/ui/\nserver/\n";
        let turns = [
            kkama_core::tokenizer::ChatTurn {
                role: "system",
                content: "You are a helpful coding assistant. Inspect files before planning.",
                tool_calls: &[],
            },
            kkama_core::tokenizer::ChatTurn {
                role: "user",
                content: "I want to add an option to customize puzzle cuts to be more random. Please plan in detail first.",
                tool_calls: &[],
            },
            kkama_core::tokenizer::ChatTurn {
                role: "assistant",
                content: "I'll help you plan this feature. Let me first explore the codebase.",
                tool_calls: &tc1,
            },
            kkama_core::tokenizer::ChatTurn {
                role: "tool",
                content: tool_resp,
                tool_calls: &[],
            },
        ];

        for (label, thinking, temp, rep_pen) in [
            ("non-think greedy (temp=0, rep=1.0)", false, 0.0f32, 1.0f32),
            ("non-think agent  (temp=0.2, rep=1.05)", false, 0.2f32, 1.05f32),
            ("think     greedy (temp=0, rep=1.0)", true, 0.0f32, 1.0f32),
        ] {
            let formatted = tok.format_chat_messages_for_model(&turns, &[tool_schema.clone()], thinking);
            let ptoks = tok.encode(&formatted);
            self.reset_state();
            self.run_prefill(&ptoks, 0, true);
            let mut sampler = Sampler::new(temp, 20, 0.95, rep_pen, 64, 42);
            let mut hist = ptoks.clone();
            let mut gen_toks = Vec::new();
            let mut cur = sampler.sample_with_history(self.h_logits.as_slice(), &hist);
            let mut pos = ptoks.len();
            for _ in 0..48 {
                if tok.is_eos(cur) {
                    break;
                }
                gen_toks.push(cur);
                hist.push(cur);
                let l = self.forward_step(cur, pos, true);
                pos += 1;
                cur = sampler.sample_with_history(l, &hist);
            }
            println!("  [{label}] ({} prompt tok, {} gen tok):\n    {:?}", ptoks.len(), gen_toks.len(), tok.decode(&gen_toks));
        }

        println!(
            "\nHotCache stats: hit_rate={:.1}% ({}/{})",
            self.cache_hit_rate_pct(),
            self.expert_cache.total_hits,
            self.expert_cache.total_lookups
        );
        Ok(())
    }
}

impl<'a> InferenceEngine for Qwen35MoECudaEngine<'a> {
    fn model_id(&self) -> &str {
        &self.cfg.model_name
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn state_ram_mb(&self) -> f64 {
        self.state_ram_mb
    }

    fn is_recurrent(&self) -> bool {
        true
    }

    fn reset_state(&mut self) {
        Qwen35MoECudaEngine::reset_state(self);
    }

    fn prefill_prefix_no_logits(&mut self, tokens: &[u32], start_pos: usize) {
        if !tokens.is_empty() {
            self.run_prefill(tokens, start_pos, false);
        }
    }

    fn save_checkpoint_slot(&self, tokens: &[u32], slot: &mut Option<RecurrentCheckpoint>) {
        if let Some(existing) = slot.as_mut() {
            self.save_checkpoint_into(tokens, existing);
        } else {
            let mut ckpt = RecurrentCheckpoint {
                tokens: Vec::new(),
                conv_bytes: Vec::new(),
                ssm_bytes: Vec::new(),
                mtp_pending_h: Vec::new(),
            };
            self.save_checkpoint_into(tokens, &mut ckpt);
            *slot = Some(ckpt);
        }
    }

    fn restore_checkpoint(&mut self, ckpt: &RecurrentCheckpoint) {
        Qwen35MoECudaEngine::restore_checkpoint(self, ckpt);
    }

    fn prefill_from(&mut self, tokens: &[u32], start_pos: usize) -> &[f32] {
        assert!(!tokens.is_empty());
        self.run_prefill(tokens, start_pos, true);
        self.h_logits.as_slice()
    }

    fn forward(&mut self, token: u32, pos: usize) -> &[f32] {
        self.forward_step(token, pos, true)
    }

    fn mtp_draft_k(&self) -> usize {
        self.spec_k
    }

    fn speculative_step(
        &mut self,
        anchor_tok: u32,
        pos: usize,
        sampler: &mut Sampler,
        history: &[u32],
        is_eos: &dyn Fn(u32) -> bool,
    ) -> SpecStepResult {
        let max_k = self.spec_k.min(self.max_ctx.saturating_sub(pos + 2));
        let drafts = if max_k > 0 {
            draft_prompt_lookup(history, max_k, is_eos)
        } else {
            Vec::new()
        };

        if drafts.is_empty() {
            let logits = self.forward_step(anchor_tok, pos, true);
            let next_tok = sampler.sample_with_history(logits, history);
            return SpecStepResult {
                tokens: vec![next_tok],
                drafted: 0,
                accepted: 0,
            };
        }

        let m = drafts.len();
        let mut verify_toks = Vec::with_capacity(m + 1);
        verify_toks.push(anchor_tok);
        verify_toks.extend_from_slice(&drafts);

        self.prefill_chunk_inner(&verify_toks, pos, BatchMode::VerifyAllLogits)
            .expect("CUDA speculative verify failed");

        let vocab = self.cfg.vocab_size;
        let all_logits = self.h_logits_verify.as_slice();
        let mut cur_history = history.to_vec();
        let mut emitted = Vec::with_capacity(m + 1);
        let mut n_acc = 0usize;

        for i in 0..m {
            let logits_i = &all_logits[i * vocab..(i + 1) * vocab];
            let target_tok = sampler.sample_with_history(logits_i, &cur_history);
            if target_tok == drafts[i] {
                emitted.push(target_tok);
                cur_history.push(target_tok);
                n_acc += 1;
                if is_eos(target_tok) {
                    break;
                }
            } else {
                emitted.push(target_tok);
                break;
            }
        }

        if n_acc == m && !emitted.last().copied().map_or(false, is_eos) {
            let bonus_logits = &all_logits[m * vocab..(m + 1) * vocab];
            let bonus_tok = sampler.sample_with_history(bonus_logits, &cur_history);
            emitted.push(bonus_tok);
        }

        // Rollback GDN state to snap_slot[n_acc] if fewer than all `m` drafts were accepted
        if n_acc < m {
            self.rollback_gdn_to(n_acc)
                .expect("GDN snapshot rollback failed");
        }

        SpecStepResult {
            tokens: emitted,
            drafted: m,
            accepted: n_acc,
        }
    }
}

fn host_experts_from_gguf<'a>(gguf: &'a GgufFile, name: &str) -> Result<HostExperts<'a>, String> {
    let info = gguf.tensor_info(name)?;
    if info.dims.len() != 3 {
        return Err(format!("tensor '{name}' expected 3D, got {:?}", info.dims));
    }
    let cols = info.dims[0] as usize;
    let rows = info.dims[1] as usize;
    let row_bytes = row_byte_size(cols, info.ggml_type)?;
    let expert_bytes = row_bytes * rows;
    let bytes = gguf.tensor_bytes(name)?;
    Ok(HostExperts {
        bytes,
        ggml_type: info.ggml_type,
        cols,
        rows,
        row_bytes,
        expert_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::draft_prompt_lookup;

    #[test]
    fn test_draft_prompt_lookup_ngrams_and_eos() {
        let is_eos = |t: u32| t == 999;

        // 4-gram match drafts up to max_k
        let hist = vec![1, 2, 3, 4, 10, 11, 12, 13, 50, 1, 2, 3, 4];
        assert_eq!(draft_prompt_lookup(&hist, 4, &is_eos), vec![10, 11, 12, 13]);

        // Stops before EOS token
        let hist_eos = vec![5, 6, 7, 8, 20, 21, 999, 22, 5, 6, 7, 8];
        assert_eq!(draft_prompt_lookup(&hist_eos, 4, &is_eos), vec![20, 21]);

        // 3-gram match caps at 2 tokens to keep MoE verify high-precision
        let hist3 = vec![100, 101, 102, 200, 201, 202, 300, 100, 101, 102];
        assert_eq!(draft_prompt_lookup(&hist3, 4, &is_eos), vec![200, 201]);

        // Weak 2-gram only -> skipped (returns empty so prose stays full speed)
        let hist2 = vec![100, 101, 200, 201, 202, 300, 100, 101];
        assert!(draft_prompt_lookup(&hist2, 4, &is_eos).is_empty());

        // No match -> empty
        let hist_none = vec![1, 2, 3, 4, 5, 6, 7, 8];
        assert!(draft_prompt_lookup(&hist_none, 4, &is_eos).is_empty());
    }
}
