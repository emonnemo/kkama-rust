use crate::config::ModelConfig;
use kkama_core::engine::InferenceEngine;
use kkama_core::gguf::{GgufFile, QK2_0};
use metal::{
    Buffer, CommandQueue, CompileOptions, ComputeCommandEncoderRef, ComputePipelineState, Device,
    MTLResourceOptions, MTLSize,
};
use std::ffi::c_void;

const SHADER_SOURCE: &str = include_str!("shaders/bonsai_qwen3.metal");
const PREFILL_CHUNK: usize = 128;

struct LayerOffsets {
    attn_norm: u64,
    attn_q: u64,
    attn_k: u64,
    attn_v: u64,
    attn_q_norm: u64,
    attn_k_norm: u64,
    attn_output: u64,
    ffn_norm: u64,
    ffn_gate: u64,
    ffn_up: u64,
    ffn_down: u64,
}

pub struct MetalEngine {
    pub cfg: ModelConfig,
    pub max_ctx: usize,
    pub device_name: String,
    pub kv_cache_mb: f64,
    queue: CommandQueue,
    // Single-token decode pipelines
    p_embed: ComputePipelineState,
    p_rmsnorm_f16: ComputePipelineState,
    p_gemv_h: ComputePipelineState,
    p_gemv_qkv_h: ComputePipelineState,
    p_gemv_swiglu_h: ComputePipelineState,
    p_qk_norm_rope_kv_q8: ComputePipelineState,
    p_attn_q8: ComputePipelineState,
    // Batched prefill pipelines (BN=64 GEMM + Tiled Q8 FlashAttention)
    p_embed_batch: ComputePipelineState,
    p_rmsnorm_batch: ComputePipelineState,
    p_gemm: ComputePipelineState,
    p_q_norm_rope_batch: ComputePipelineState,
    p_k_norm_rope_kv_batch_q8: ComputePipelineState,
    p_attn_prefill_q8: ComputePipelineState,
    p_swiglu: ComputePipelineState,
    // Zero-copy mmap weights buffer (entire GGUF file)
    weights_buf: Buffer,
    token_embd_off: u64,
    output_norm_off: u64,
    output_weight_off: u64,
    layers: Vec<LayerOffsets>,
    // RoPE params
    rope_freqs_buf: Buffer,
    rope_mscale: f32,
    // Q8_0 KV cache: int8 data [n_layers * max_ctx * kv_dim] + half scales [n_layers * max_ctx * n_kv_heads]
    k_cache_buf: Buffer,
    v_cache_buf: Buffer,
    k_scales_buf: Buffer,
    v_scales_buf: Buffer,
    layer_kv_stride_bytes: u64,
    layer_scale_stride_bytes: u64,
    // Activation scratch buffers
    token_ids_buf: Buffer,
    x_buf: Buffer,
    x_norm_buf: Buffer,
    q_buf: Buffer,
    k_buf: Buffer,
    v_buf: Buffer,
    attn_out_buf: Buffer,
    gate_buf: Buffer,
    up_buf: Buffer,
    x_sum_buf: Buffer,
    gate_sum_buf: Buffer,
    logits_buf: Buffer,
}

fn compile_pipeline(
    device: &Device,
    library: &metal::Library,
    name: &str,
) -> Result<ComputePipelineState, String> {
    let func = library
        .get_function(name, None)
        .map_err(|e| format!("metal function '{name}' not found: {e}"))?;
    device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| format!("failed to build pipeline '{name}': {e}"))
}

fn alloc_shared(device: &Device, byte_len: usize) -> Buffer {
    device.new_buffer(byte_len as u64, MTLResourceOptions::StorageModeShared)
}

fn tensor_abs_offset(gguf: &GgufFile, name: &str) -> Result<u64, String> {
    let info = gguf.tensor_info(name)?;
    Ok(gguf.data_offset as u64 + info.offset)
}

impl MetalEngine {
    pub fn new(gguf: &GgufFile, cfg: ModelConfig, max_ctx: usize) -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal GPU device found")?;
        let device_name = device.name().to_string();
        let queue = device.new_command_queue();

        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(true);
        let library = device
            .new_library_with_source(SHADER_SOURCE, &opts)
            .map_err(|e| format!("Metal shader compilation failed:\n{e}"))?;

        let p_embed = compile_pipeline(&device, &library, "embed_q2_0")?;
        let p_rmsnorm_f16 = compile_pipeline(&device, &library, "rmsnorm_f32_to_f16")?;
        let p_gemv_h = compile_pipeline(&device, &library, "gemv_q2_0_g128_h")?;
        let p_gemv_qkv_h = compile_pipeline(&device, &library, "gemv_q2_0_qkv_h")?;
        let p_gemv_swiglu_h = compile_pipeline(&device, &library, "gemv_q2_0_swiglu_h")?;
        let p_qk_norm_rope_kv_q8 = compile_pipeline(&device, &library, "qk_norm_rope_kv_q8")?;
        let p_attn_q8 = compile_pipeline(&device, &library, "attention_gqa_decode_q8")?;

        let p_embed_batch = compile_pipeline(&device, &library, "embed_q2_0_batch")?;
        let p_rmsnorm_batch = compile_pipeline(&device, &library, "rmsnorm_f32_batch")?;
        let p_gemm = compile_pipeline(&device, &library, "gemm_q2_0_g128")?;
        let p_q_norm_rope_batch = compile_pipeline(&device, &library, "q_norm_rope_batch")?;
        let p_k_norm_rope_kv_batch_q8 =
            compile_pipeline(&device, &library, "k_norm_rope_and_kv_cache_batch_q8")?;
        let p_attn_prefill_q8 = compile_pipeline(&device, &library, "attention_gqa_prefill_q8")?;
        let p_swiglu = compile_pipeline(&device, &library, "swiglu_inplace")?;

        // Zero-copy Metal buffer over the entire mmap'd GGUF file (Apple Silicon Unified Memory).
        let file_bytes = gguf.file_bytes();
        let page_size = 16384usize;
        let aligned_len = (file_bytes.len() + page_size - 1) & !(page_size - 1);
        let weights_buf = device.new_buffer_with_bytes_no_copy(
            file_bytes.as_ptr() as *const c_void,
            aligned_len as u64,
            MTLResourceOptions::StorageModeShared,
            None,
        );

        let token_embd_off = tensor_abs_offset(gguf, "token_embd.weight")?;
        let output_norm_off = tensor_abs_offset(gguf, "output_norm.weight")?;
        let output_weight_off = tensor_abs_offset(gguf, "output.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            layers.push(LayerOffsets {
                attn_norm: tensor_abs_offset(gguf, &format!("blk.{l}.attn_norm.weight"))?,
                attn_q: tensor_abs_offset(gguf, &format!("blk.{l}.attn_q.weight"))?,
                attn_k: tensor_abs_offset(gguf, &format!("blk.{l}.attn_k.weight"))?,
                attn_v: tensor_abs_offset(gguf, &format!("blk.{l}.attn_v.weight"))?,
                attn_q_norm: tensor_abs_offset(gguf, &format!("blk.{l}.attn_q_norm.weight"))?,
                attn_k_norm: tensor_abs_offset(gguf, &format!("blk.{l}.attn_k_norm.weight"))?,
                attn_output: tensor_abs_offset(gguf, &format!("blk.{l}.attn_output.weight"))?,
                ffn_norm: tensor_abs_offset(gguf, &format!("blk.{l}.ffn_norm.weight"))?,
                ffn_gate: tensor_abs_offset(gguf, &format!("blk.{l}.ffn_gate.weight"))?,
                ffn_up: tensor_abs_offset(gguf, &format!("blk.{l}.ffn_up.weight"))?,
                ffn_down: tensor_abs_offset(gguf, &format!("blk.{l}.ffn_down.weight"))?,
            });
        }

        let (rope_freqs, rope_mscale) = cfg.build_rope_params();
        let rope_freqs_buf = device.new_buffer_with_data(
            rope_freqs.as_ptr() as *const c_void,
            (rope_freqs.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let q_dim = cfg.n_heads * cfg.head_dim;

        // Q8_0 KV cache: 1 byte per element + 1 half scale per head (cuts KV RAM by ~49%!)
        let layer_kv_stride_bytes = (max_ctx * kv_dim) as u64;
        let layer_scale_stride_bytes = (max_ctx * cfg.n_kv_heads * 2) as u64;
        let total_kv_bytes = (cfg.n_layers as u64 * layer_kv_stride_bytes) as usize;
        let total_scale_bytes = (cfg.n_layers as u64 * layer_scale_stride_bytes) as usize;
        let kv_cache_mb = (2 * (total_kv_bytes + total_scale_bytes)) as f64 / (1024.0 * 1024.0);

        let k_cache_buf = alloc_shared(&device, total_kv_bytes);
        let v_cache_buf = alloc_shared(&device, total_kv_bytes);
        let k_scales_buf = alloc_shared(&device, total_scale_bytes);
        let v_scales_buf = alloc_shared(&device, total_scale_bytes);

        let token_ids_buf = alloc_shared(&device, PREFILL_CHUNK * 4);
        let x_buf = alloc_shared(&device, PREFILL_CHUNK * cfg.hidden_size * 4);
        let x_norm_buf = alloc_shared(&device, PREFILL_CHUNK * cfg.hidden_size * 4);
        let q_buf = alloc_shared(&device, PREFILL_CHUNK * q_dim * 4);
        let k_buf = alloc_shared(&device, PREFILL_CHUNK * kv_dim * 4);
        let v_buf = alloc_shared(&device, PREFILL_CHUNK * kv_dim * 4);
        let attn_out_buf = alloc_shared(&device, PREFILL_CHUNK * q_dim * 4);
        let gate_buf = alloc_shared(&device, PREFILL_CHUNK * cfg.intermediate_size * 4);
        let up_buf = alloc_shared(&device, PREFILL_CHUNK * cfg.intermediate_size * 4);
        let max_dim = cfg.intermediate_size.max(cfg.hidden_size).max(q_dim);
        let x_sum_buf = alloc_shared(&device, (max_dim / 8) * 2);
        let gate_sum_buf = alloc_shared(&device, (cfg.intermediate_size / 8) * 2);
        let logits_buf = alloc_shared(&device, cfg.vocab_size * 4);

        Ok(Self {
            cfg,
            max_ctx,
            device_name,
            kv_cache_mb,
            queue,
            p_embed,
            p_rmsnorm_f16,
            p_gemv_h,
            p_gemv_qkv_h,
            p_gemv_swiglu_h,
            p_qk_norm_rope_kv_q8,
            p_attn_q8,
            p_embed_batch,
            p_rmsnorm_batch,
            p_gemm,
            p_q_norm_rope_batch,
            p_k_norm_rope_kv_batch_q8,
            p_attn_prefill_q8,
            p_swiglu,
            weights_buf,
            token_embd_off,
            output_norm_off,
            output_weight_off,
            layers,
            rope_freqs_buf,
            rope_mscale,
            k_cache_buf,
            v_cache_buf,
            k_scales_buf,
            v_scales_buf,
            layer_kv_stride_bytes,
            layer_scale_stride_bytes,
            token_ids_buf,
            x_buf,
            x_norm_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_out_buf,
            gate_buf,
            up_buf,
            x_sum_buf,
            gate_sum_buf,
            logits_buf,
        })
    }

    fn encode_token(
        &self,
        enc: &ComputeCommandEncoderRef,
        token: u32,
        pos: usize,
        compute_logits: bool,
    ) {
        let hidden = self.cfg.hidden_size as u32;
        let q_dim = (self.cfg.n_heads * self.cfg.head_dim) as u32;
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as u32;
        let n_heads = self.cfg.n_heads as u32;
        let n_kv_heads = self.cfg.n_kv_heads as u32;
        let inter = self.cfg.intermediate_size as u32;
        let vocab = self.cfg.vocab_size as u32;
        let eps = self.cfg.rms_norm_eps;
        let pos_u32 = pos as u32;
        let seq_len = (pos + 1) as u32;
        let kv_dim4 = kv_dim / 4;
        let gqa_ratio = (self.cfg.n_heads / self.cfg.n_kv_heads) as u32;
        let zero_u32 = 0u32;
        let one_u32 = 1u32;

        // 1. Embedding lookup
        let n_embd_blocks = (self.cfg.hidden_size / QK2_0) as u32;
        enc.set_compute_pipeline_state(&self.p_embed);
        enc.set_buffer(0, Some(&self.weights_buf), self.token_embd_off);
        enc.set_buffer(1, Some(&self.x_buf), 0);
        set_bytes(enc, 2, &token);
        set_bytes(enc, 3, &n_embd_blocks);
        enc.dispatch_thread_groups(
            MTLSize::new(n_embd_blocks as u64, 1, 1),
            MTLSize::new(32, 1, 1),
        );

        // 2. 36 Transformer layers (8 fused dispatches per layer!)
        let qkv_tg = ((q_dim + 2 * kv_dim) as u64 + 15) / 16;
        let qk_heads_total = (self.cfg.n_heads + self.cfg.n_kv_heads) as u64;
        let swiglu_tg = (inter as u64 + 7) / 8;
        let attn_tg = (self.cfg.n_heads / 2) as u64;

        for (l, layer) in self.layers.iter().enumerate() {
            let kv_layer_off = l as u64 * self.layer_kv_stride_bytes;
            let scale_layer_off = l as u64 * self.layer_scale_stride_bytes;

            // (1) RMSNorm f32 -> pre-prescaled f16 + per-8-element sum
            self.dispatch_rmsnorm_f16(enc, &self.x_buf, 0, layer.attn_norm, &self.x_norm_buf, hidden, eps);

            // (2) Fused Q + K + V GEMV
            enc.set_compute_pipeline_state(&self.p_gemv_qkv_h);
            enc.set_buffer(0, Some(&self.weights_buf), layer.attn_q);
            enc.set_buffer(1, Some(&self.weights_buf), layer.attn_k);
            enc.set_buffer(2, Some(&self.weights_buf), layer.attn_v);
            enc.set_buffer(3, Some(&self.x_norm_buf), 0);
            enc.set_buffer(4, Some(&self.x_sum_buf), 0);
            enc.set_buffer(5, Some(&self.q_buf), 0);
            enc.set_buffer(6, Some(&self.k_buf), 0);
            enc.set_buffer(7, Some(&self.v_buf), 0);
            set_bytes(enc, 8, &hidden);
            set_bytes(enc, 9, &q_dim);
            set_bytes(enc, 10, &kv_dim);
            enc.dispatch_thread_groups(MTLSize::new(qkv_tg, 1, 1), MTLSize::new(128, 1, 1));

            // (3) Fused Q-Norm + K-Norm + NeoX YaRN RoPE + Q8_0 KV Cache append
            enc.set_compute_pipeline_state(&self.p_qk_norm_rope_kv_q8);
            enc.set_buffer(0, Some(&self.q_buf), 0);
            enc.set_buffer(1, Some(&self.k_buf), 0);
            enc.set_buffer(2, Some(&self.v_buf), 0);
            enc.set_buffer(3, Some(&self.weights_buf), layer.attn_q_norm);
            enc.set_buffer(4, Some(&self.weights_buf), layer.attn_k_norm);
            enc.set_buffer(5, Some(&self.rope_freqs_buf), 0);
            enc.set_buffer(6, Some(&self.k_cache_buf), kv_layer_off);
            enc.set_buffer(7, Some(&self.v_cache_buf), kv_layer_off);
            enc.set_buffer(8, Some(&self.k_scales_buf), scale_layer_off);
            enc.set_buffer(9, Some(&self.v_scales_buf), scale_layer_off);
            set_bytes(enc, 10, &pos_u32);
            set_bytes(enc, 11, &n_heads);
            set_bytes(enc, 12, &n_kv_heads);
            set_bytes(enc, 13, &kv_dim);
            set_bytes(enc, 14, &self.rope_mscale);
            set_bytes(enc, 15, &eps);
            enc.dispatch_thread_groups(MTLSize::new(qk_heads_total, 1, 1), MTLSize::new(64, 1, 1));

            // (4) Flash-Decode GQA Attention (Q8_0 KV cache, 2 Q heads/TG, 8 simdgroups)
            enc.set_compute_pipeline_state(&self.p_attn_q8);
            enc.set_buffer(0, Some(&self.q_buf), 0);
            enc.set_buffer(1, Some(&self.k_cache_buf), kv_layer_off);
            enc.set_buffer(2, Some(&self.v_cache_buf), kv_layer_off);
            enc.set_buffer(3, Some(&self.k_scales_buf), scale_layer_off);
            enc.set_buffer(4, Some(&self.v_scales_buf), scale_layer_off);
            enc.set_buffer(5, Some(&self.attn_out_buf), 0);
            enc.set_buffer(6, Some(&self.x_sum_buf), 0);
            set_bytes(enc, 7, &seq_len);
            set_bytes(enc, 8, &n_kv_heads);
            set_bytes(enc, 9, &kv_dim4);
            set_bytes(enc, 10, &gqa_ratio);
            enc.dispatch_thread_groups(MTLSize::new(attn_tg, 1, 1), MTLSize::new(256, 1, 1));

            // (5) Attention output projection + fused residual add into x_buf
            self.dispatch_gemv_h(
                enc,
                layer.attn_output,
                &self.attn_out_buf,
                &self.x_sum_buf,
                &self.x_buf,
                q_dim,
                hidden,
                one_u32,
            );

            // (6) Post-attention RMSNorm f32 -> pre-prescaled f16 + per-8-element sum
            self.dispatch_rmsnorm_f16(enc, &self.x_buf, 0, layer.ffn_norm, &self.x_norm_buf, hidden, eps);

            // (7) Fused Gate + Up + SwiGLU -> pre-prescaled f16 gate_buf + gate_sum_buf
            enc.set_compute_pipeline_state(&self.p_gemv_swiglu_h);
            enc.set_buffer(0, Some(&self.weights_buf), layer.ffn_gate);
            enc.set_buffer(1, Some(&self.weights_buf), layer.ffn_up);
            enc.set_buffer(2, Some(&self.x_norm_buf), 0);
            enc.set_buffer(3, Some(&self.x_sum_buf), 0);
            enc.set_buffer(4, Some(&self.gate_buf), 0);
            enc.set_buffer(5, Some(&self.gate_sum_buf), 0);
            set_bytes(enc, 6, &hidden);
            set_bytes(enc, 7, &inter);
            enc.dispatch_thread_groups(MTLSize::new(swiglu_tg, 1, 1), MTLSize::new(128, 1, 1));

            // (8) FFN down projection + fused residual add into x_buf
            self.dispatch_gemv_h(
                enc,
                layer.ffn_down,
                &self.gate_buf,
                &self.gate_sum_buf,
                &self.x_buf,
                inter,
                hidden,
                one_u32,
            );
        }

        // 3. Final RMSNorm (f32 -> f16) + LM Head
        if compute_logits {
            self.dispatch_rmsnorm_f16(
                enc,
                &self.x_buf,
                0,
                self.output_norm_off,
                &self.x_norm_buf,
                hidden,
                eps,
            );
            self.dispatch_gemv_h(
                enc,
                self.output_weight_off,
                &self.x_norm_buf,
                &self.x_sum_buf,
                &self.logits_buf,
                hidden,
                vocab,
                zero_u32,
            );
        }
    }

    fn encode_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        batch: usize,
        start_pos: usize,
        compute_last_logits: bool,
    ) {
        let hidden = self.cfg.hidden_size as u32;
        let q_dim = (self.cfg.n_heads * self.cfg.head_dim) as u32;
        let kv_dim = (self.cfg.n_kv_heads * self.cfg.head_dim) as u32;
        let n_kv_heads = self.cfg.n_kv_heads as u32;
        let inter = self.cfg.intermediate_size as u32;
        let vocab = self.cfg.vocab_size as u32;
        let eps = self.cfg.rms_norm_eps;
        let batch_u32 = batch as u32;
        let start_pos_u32 = start_pos as u32;
        let q_dim4 = q_dim / 4;
        let kv_dim4 = kv_dim / 4;
        let gqa_ratio = (self.cfg.n_heads / self.cfg.n_kv_heads) as u32;
        let zero_u32 = 0u32;
        let one_u32 = 1u32;

        // 1. Batched embedding lookup
        let n_embd_blocks = (self.cfg.hidden_size / QK2_0) as u32;
        enc.set_compute_pipeline_state(&self.p_embed_batch);
        enc.set_buffer(0, Some(&self.weights_buf), self.token_embd_off);
        enc.set_buffer(1, Some(&self.token_ids_buf), 0);
        enc.set_buffer(2, Some(&self.x_buf), 0);
        set_bytes(enc, 3, &n_embd_blocks);
        enc.dispatch_thread_groups(
            MTLSize::new(n_embd_blocks as u64, batch as u64, 1),
            MTLSize::new(32, 1, 1),
        );

        let attn_prefill_gx = (self.cfg.n_heads / 2) as u64;
        let attn_prefill_gy = (batch as u64 + 7) / 8;

        // 2. 36 Transformer layers (BN=64 GEMM + Tiled 16x-reuse Q8 FlashAttention)
        for (l, layer) in self.layers.iter().enumerate() {
            let kv_layer_off = l as u64 * self.layer_kv_stride_bytes;
            let scale_layer_off = l as u64 * self.layer_scale_stride_bytes;

            self.dispatch_rmsnorm_batch(enc, &self.x_buf, layer.attn_norm, &self.x_norm_buf, hidden, eps, batch);

            self.dispatch_gemm(enc, layer.attn_q, &self.x_norm_buf, &self.q_buf, hidden, q_dim, batch_u32, zero_u32);
            self.dispatch_gemm(enc, layer.attn_k, &self.x_norm_buf, &self.k_buf, hidden, kv_dim, batch_u32, zero_u32);
            self.dispatch_gemm(enc, layer.attn_v, &self.x_norm_buf, &self.v_buf, hidden, kv_dim, batch_u32, zero_u32);

            enc.set_compute_pipeline_state(&self.p_q_norm_rope_batch);
            enc.set_buffer(0, Some(&self.q_buf), 0);
            enc.set_buffer(1, Some(&self.weights_buf), layer.attn_q_norm);
            enc.set_buffer(2, Some(&self.rope_freqs_buf), 0);
            set_bytes(enc, 3, &start_pos_u32);
            set_bytes(enc, 4, &q_dim);
            set_bytes(enc, 5, &self.rope_mscale);
            set_bytes(enc, 6, &eps);
            enc.dispatch_thread_groups(
                MTLSize::new(self.cfg.n_heads as u64, batch as u64, 1),
                MTLSize::new(64, 1, 1),
            );

            enc.set_compute_pipeline_state(&self.p_k_norm_rope_kv_batch_q8);
            enc.set_buffer(0, Some(&self.k_buf), 0);
            enc.set_buffer(1, Some(&self.v_buf), 0);
            enc.set_buffer(2, Some(&self.weights_buf), layer.attn_k_norm);
            enc.set_buffer(3, Some(&self.rope_freqs_buf), 0);
            enc.set_buffer(4, Some(&self.k_cache_buf), kv_layer_off);
            enc.set_buffer(5, Some(&self.v_cache_buf), kv_layer_off);
            enc.set_buffer(6, Some(&self.k_scales_buf), scale_layer_off);
            enc.set_buffer(7, Some(&self.v_scales_buf), scale_layer_off);
            set_bytes(enc, 8, &start_pos_u32);
            set_bytes(enc, 9, &n_kv_heads);
            set_bytes(enc, 10, &kv_dim);
            set_bytes(enc, 11, &self.rope_mscale);
            set_bytes(enc, 12, &eps);
            enc.dispatch_thread_groups(
                MTLSize::new(self.cfg.n_kv_heads as u64, batch as u64, 1),
                MTLSize::new(64, 1, 1),
            );

            // Tiled 16x-reuse Q8 FlashAttention Prefill
            enc.set_compute_pipeline_state(&self.p_attn_prefill_q8);
            enc.set_buffer(0, Some(&self.q_buf), 0);
            enc.set_buffer(1, Some(&self.k_cache_buf), kv_layer_off);
            enc.set_buffer(2, Some(&self.v_cache_buf), kv_layer_off);
            enc.set_buffer(3, Some(&self.k_scales_buf), scale_layer_off);
            enc.set_buffer(4, Some(&self.v_scales_buf), scale_layer_off);
            enc.set_buffer(5, Some(&self.attn_out_buf), 0);
            set_bytes(enc, 6, &start_pos_u32);
            set_bytes(enc, 7, &batch_u32);
            set_bytes(enc, 8, &n_kv_heads);
            set_bytes(enc, 9, &q_dim4);
            set_bytes(enc, 10, &kv_dim4);
            set_bytes(enc, 11, &gqa_ratio);
            enc.dispatch_thread_groups(
                MTLSize::new(attn_prefill_gx, attn_prefill_gy, 1),
                MTLSize::new(256, 1, 1),
            );

            self.dispatch_gemm(
                enc,
                layer.attn_output,
                &self.attn_out_buf,
                &self.x_buf,
                q_dim,
                hidden,
                batch_u32,
                one_u32,
            );

            self.dispatch_rmsnorm_batch(enc, &self.x_buf, layer.ffn_norm, &self.x_norm_buf, hidden, eps, batch);

            self.dispatch_gemm(enc, layer.ffn_gate, &self.x_norm_buf, &self.gate_buf, hidden, inter, batch_u32, zero_u32);
            self.dispatch_gemm(enc, layer.ffn_up, &self.x_norm_buf, &self.up_buf, hidden, inter, batch_u32, zero_u32);

            let total_inter = batch_u32 * inter;
            enc.set_compute_pipeline_state(&self.p_swiglu);
            enc.set_buffer(0, Some(&self.gate_buf), 0);
            enc.set_buffer(1, Some(&self.up_buf), 0);
            set_bytes(enc, 2, &total_inter);
            enc.dispatch_thread_groups(
                MTLSize::new((total_inter as u64 + 255) / 256, 1, 1),
                MTLSize::new(256, 1, 1),
            );

            self.dispatch_gemm(
                enc,
                layer.ffn_down,
                &self.gate_buf,
                &self.x_buf,
                inter,
                hidden,
                batch_u32,
                one_u32,
            );
        }

        // 3. Final RMSNorm (f32 -> f16) + LM Head for ONLY the last token in the batch
        if compute_last_logits {
            let last_x_off = ((batch - 1) * self.cfg.hidden_size * 4) as u64;
            self.dispatch_rmsnorm_f16(
                enc,
                &self.x_buf,
                last_x_off,
                self.output_norm_off,
                &self.x_norm_buf,
                hidden,
                eps,
            );
            self.dispatch_gemv_h(
                enc,
                self.output_weight_off,
                &self.x_norm_buf,
                &self.x_sum_buf,
                &self.logits_buf,
                hidden,
                vocab,
                zero_u32,
            );
        }
    }

    fn dispatch_rmsnorm_f16(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        x_off: u64,
        w_off: u64,
        out_h: &Buffer,
        dim: u32,
        eps: f32,
    ) {
        enc.set_compute_pipeline_state(&self.p_rmsnorm_f16);
        enc.set_buffer(0, Some(x), x_off);
        enc.set_buffer(1, Some(&self.weights_buf), w_off);
        enc.set_buffer(2, Some(out_h), 0);
        enc.set_buffer(3, Some(&self.x_sum_buf), 0);
        set_bytes(enc, 4, &dim);
        set_bytes(enc, 5, &eps);
        enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
    }

    fn dispatch_rmsnorm_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        x: &Buffer,
        w_off: u64,
        out: &Buffer,
        dim: u32,
        eps: f32,
        batch: usize,
    ) {
        enc.set_compute_pipeline_state(&self.p_rmsnorm_batch);
        enc.set_buffer(0, Some(x), 0);
        enc.set_buffer(1, Some(&self.weights_buf), w_off);
        enc.set_buffer(2, Some(out), 0);
        set_bytes(enc, 3, &dim);
        set_bytes(enc, 4, &eps);
        enc.dispatch_thread_groups(MTLSize::new(batch as u64, 1, 1), MTLSize::new(256, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemv_h(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_off: u64,
        x_h: &Buffer,
        x_sum: &Buffer,
        out: &Buffer,
        in_dim: u32,
        out_dim: u32,
        add_res: u32,
    ) {
        enc.set_compute_pipeline_state(&self.p_gemv_h);
        enc.set_buffer(0, Some(&self.weights_buf), w_off);
        enc.set_buffer(1, Some(x_h), 0);
        enc.set_buffer(2, Some(x_sum), 0);
        enc.set_buffer(3, Some(out), 0);
        set_bytes(enc, 4, &in_dim);
        set_bytes(enc, 5, &out_dim);
        set_bytes(enc, 6, &add_res);
        let n_tg = (out_dim as u64 + 15) / 16;
        enc.dispatch_thread_groups(MTLSize::new(n_tg, 1, 1), MTLSize::new(128, 1, 1));
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemm(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_off: u64,
        x: &Buffer,
        out: &Buffer,
        in_dim: u32,
        out_dim: u32,
        batch: u32,
        add_res: u32,
    ) {
        enc.set_compute_pipeline_state(&self.p_gemm);
        enc.set_buffer(0, Some(&self.weights_buf), w_off);
        enc.set_buffer(1, Some(x), 0);
        enc.set_buffer(2, Some(out), 0);
        set_bytes(enc, 3, &in_dim);
        set_bytes(enc, 4, &out_dim);
        set_bytes(enc, 5, &batch);
        set_bytes(enc, 6, &add_res);
        // BM=32 rows, BN=64 tokens per TG, 256 threads (8 simdgroups)
        let gx = (out_dim as u64 + 31) / 32;
        let gy = (batch as u64 + 63) / 64;
        enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(256, 1, 1));
    }

    /// Prefill prompt tokens starting at `start_pos` using batched `simdgroup_matrix` GEMM chunks.
    pub fn prefill_from(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_last_logits: bool,
    ) -> &[f32] {
        assert!(
            start_pos + tokens.len() <= self.max_ctx,
            "prompt end {} exceeds max_ctx {}",
            start_pos + tokens.len(),
            self.max_ctx
        );
        if tokens.is_empty() {
            return self.logits_slice();
        }

        if tokens.len() < 4 {
            let cmd = self.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();
            for (i, &tok) in tokens.iter().enumerate() {
                let is_last = compute_last_logits && (i + 1 == tokens.len());
                self.encode_token(enc, tok, start_pos + i, is_last);
            }
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            return self.logits_slice();
        }

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(PREFILL_CHUNK);
            let chunk = &tokens[offset..offset + chunk_len];
            let is_final = offset + chunk_len == tokens.len();

            if chunk_len < 4 {
                let cmd = self.queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                for (i, &tok) in chunk.iter().enumerate() {
                    let is_last = is_final && compute_last_logits && (i + 1 == chunk_len);
                    self.encode_token(enc, tok, start_pos + offset + i, is_last);
                }
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
            } else {
                unsafe {
                    let dst = self.token_ids_buf.contents() as *mut u32;
                    std::ptr::copy_nonoverlapping(chunk.as_ptr(), dst, chunk_len);
                }
                let cmd = self.queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                self.encode_batch(
                    enc,
                    chunk_len,
                    start_pos + offset,
                    is_final && compute_last_logits,
                );
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
            }

            offset += chunk_len;
        }

        self.logits_slice()
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> &[f32] {
        self.prefill_from(tokens, 0, true)
    }

    /// Decode a single token at `pos` inside a single Metal command buffer.
    pub fn forward(&mut self, token: u32, pos: usize) -> &[f32] {
        assert!(
            pos < self.max_ctx,
            "position {pos} exceeds max_ctx {}",
            self.max_ctx
        );
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        self.encode_token(enc, token, pos, true);
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        self.logits_slice()
    }

    fn logits_slice(&self) -> &[f32] {
        unsafe {
            std::slice::from_raw_parts(
                self.logits_buf.contents() as *const f32,
                self.cfg.vocab_size,
            )
        }
    }
}

impl InferenceEngine for MetalEngine {
    fn model_id(&self) -> &str {
        "Ternary-Bonsai-8B"
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn state_ram_mb(&self) -> f64 {
        self.kv_cache_mb
    }

    fn prefill_from(&mut self, tokens: &[u32], start_pos: usize) -> &[f32] {
        MetalEngine::prefill_from(self, tokens, start_pos, true)
    }

    fn forward(&mut self, token: u32, pos: usize) -> &[f32] {
        MetalEngine::forward(self, token, pos)
    }
}

#[inline]
fn set_bytes<T>(enc: &ComputeCommandEncoderRef, index: u64, val: &T) {
    enc.set_bytes(
        index,
        std::mem::size_of::<T>() as u64,
        (val as *const T) as *const c_void,
    );
}
