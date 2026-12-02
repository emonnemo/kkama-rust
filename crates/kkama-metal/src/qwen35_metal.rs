use crate::qwen35::Qwen35Config;
use kkama_core::engine::{InferenceEngine, RecurrentCheckpoint, SpecStepResult};
use kkama_core::gguf::GgufFile;
use kkama_core::sampler::Sampler;
use metal::{
    Buffer, CommandQueue, CompileOptions, ComputeCommandEncoderRef, ComputePipelineState, Device,
    FunctionConstantValues, MTLDataType, MTLResourceOptions, MTLSize,
};
use std::ffi::c_void;

const SHADER_SOURCE: &str = include_str!("shaders/bonsai_qwen35.metal");

// 4 x half4 = 32 bytes per sub-lane, 8 sub-lanes per 128-elem block.
const PTQ1_LANE_ACT_BYTES: usize = 32;
const PREFILL_CHUNK: usize = 128;
const MAX_MTP_DRAFT: usize = 7;

struct MtpOffsets {
    enorm: u64,
    hnorm: u64,
    eh_proj: u64,
    attn_norm: u64,
    attn_q: u64,
    attn_k: u64,
    attn_v: u64,
    attn_q_norm: u64,
    attn_k_norm: u64,
    attn_output: u64,
    post_attn_norm: u64,
    ffn_gate: u64,
    ffn_up: u64,
    ffn_down: u64,
    shared_head_norm: u64,
}

struct MtpRuntime {
    offsets: MtpOffsets,
    draft_k: usize,
    // 1-layer Q8_0 KV cache for blk.64
    k_cache_buf: Buffer,
    v_cache_buf: Buffer,
    k_scales_buf: Buffer,
    v_scales_buf: Buffer,
    // MTP hidden & scratch buffers
    pending_h_buf: Buffer,      // [hidden] f32 (h_{pos-1}, post-output_norm)
    h_curr_buf: Buffer,         // [hidden] f32
    h_next_buf: Buffer,         // [hidden] f32
    e_buf: Buffer,              // [hidden] f32
    concat_buf: Buffer,         // [PREFILL_CHUNK * 2 * hidden] f32
    x_buf: Buffer,              // [PREFILL_CHUNK * hidden] f32
    x_norm_buf: Buffer,         // [PREFILL_CHUNK * hidden] f32
    draft_tokens_buf: Buffer,   // [16] u32 ([anchor, d_1, ..., d_K])
    argmax_vals_buf: Buffer,    // [256] f32
    argmax_ids_buf: Buffer,     // [256] u32
    logits_verify_buf: Buffer,  // [(draft_k + 1) * vocab_size] f32
    // Deferred KV-only catch-up rows from the previous speculative step (0..=draft_k)
    catchup_tokens_buf: Buffer, // [16] u32
    catchup_h_buf: Buffer,      // [16 * hidden] f32
    catchup_count: usize,
    catchup_pos: usize,
}

enum AttnOffsets {
    Recurrent {
        attn_qkv: u64,
        attn_gate: u64,
        ssm_alpha: u64,
        ssm_beta: u64,
        ssm_a: u64,
        ssm_dt_bias: u64,
        ssm_conv1d: u64,
        ssm_norm: u64,
        ssm_out: u64,
        recr_idx: usize,
    },
    FullAttn {
        attn_q: u64,
        attn_k: u64,
        attn_v: u64,
        attn_q_norm: u64,
        attn_k_norm: u64,
        attn_output: u64,
        attn_idx: usize,
    },
}

struct LayerOffsets {
    attn_norm: u64,
    post_attn_norm: u64,
    attn: AttnOffsets,
    ffn_gate: u64,
    ffn_up: u64,
    ffn_down: u64,
}

#[allow(dead_code)]
pub struct Qwen35MetalEngine {
    pub cfg: Qwen35Config,
    pub max_ctx: usize,
    pub device_name: String,
    pub state_ram_mb: f64,
    queue: CommandQueue,
    // Fused single-token decode pipelines (untouched)
    p_embed: ComputePipelineState,
    p_rmsnorm_hadamard_prep: ComputePipelineState,
    p_hadamard_prep: ComputePipelineState,
    p_gemv: ComputePipelineState,
    p_gemv_swiglu: ComputePipelineState,
    p_gemv_gdn_qkvz_ab: ComputePipelineState,
    p_gemv_full_qkv: ComputePipelineState,
    p_gdn_conv1d_l2: ComputePipelineState,
    p_gdn_step_norm_gated: ComputePipelineState,
    p_full_qk_rope_kv: ComputePipelineState,
    p_full_attn_decode: ComputePipelineState,
    // Batched prefill pipelines (PREFILL_CHUNK = 128)
    p_embed_batch: ComputePipelineState,
    p_rmsnorm_hadamard_prep_batch: ComputePipelineState,
    p_hadamard_prep_batch: ComputePipelineState,
    p_gemm_batch: ComputePipelineState,
    p_swiglu_batch: ComputePipelineState,
    p_gdn_alpha_beta_batch: ComputePipelineState,
    p_gdn_conv1d_l2_batch: ComputePipelineState,
    p_gdn_step_batch: ComputePipelineState,
    p_gdn_norm_gated_perm_batch: ComputePipelineState,
    p_full_qk_rope_kv_batch: ComputePipelineState,
    p_full_attn_prefill: ComputePipelineState,
    // MTP speculative verify & draft pipelines (compile-time specialized on VERIFY_B!)
    verify_b_spec: usize,
    p_gemv_verify: ComputePipelineState,
    p_gemv_verify_generic: ComputePipelineState,
    p_gemv_swiglu_verify: ComputePipelineState,
    p_gemv_gdn_qkvz_ab_verify: ComputePipelineState,
    p_gemv_gdn_qkvz_ab_verify_generic: ComputePipelineState,
    p_gemv_full_qkv_verify: ComputePipelineState,
    p_gemv_full_qkv_verify_generic: ComputePipelineState,
    p_gdn_conv1d_l2_verify: ComputePipelineState,
    p_gdn_step_verify: ComputePipelineState,
    p_embed_indirect: ComputePipelineState,
    p_mtp_enorm_hnorm_concat: ComputePipelineState,
    p_rmsnorm_mtp: ComputePipelineState,
    p_gemv_q4_0: ComputePipelineState,
    p_gemv_q4_0_swiglu: ComputePipelineState,
    p_gemv_q4_0_full_qkv: ComputePipelineState,
    p_full_kv_rope_q8_batch: ComputePipelineState,
    p_argmax_stage1: ComputePipelineState,
    p_argmax_stage2: ComputePipelineState,
    // Zero-copy mmap weights buffer (entire GGUF file)
    weights_buf: Buffer,
    token_embd_off: u64,
    output_norm_off: u64,
    output_weight_off: u64,
    layers: Vec<LayerOffsets>,
    // Hadamard signs, RoPE freqs & PTQ1_0 constant LUT
    signs_hidden_buf: Buffer,
    signs_inner_buf: Buffer,
    signs_inter_buf: Buffer,
    rope_freqs_buf: Buffer,
    ptq1_lut_lo_buf: Buffer,
    ptq1_lut_hi_buf: Buffer,
    // Recurrent GDN state (48 layers; ring-slotted for 0 ms speculative rollback when MTP active)
    conv_states_buf: Buffer,
    ssm_states_buf: Buffer,
    conv_state_stride_bytes: u64,
    ssm_state_stride_bytes: u64,
    conv_snap_stride_bytes: u64,
    ssm_snap_stride_bytes: u64,
    gdn_num_slots: usize,
    gdn_active_slot: usize,
    // Full-Attention Q8_0 KV cache (16 layers)
    k_cache_buf: Buffer,
    v_cache_buf: Buffer,
    k_scales_buf: Buffer,
    v_scales_buf: Buffer,
    layer_kv_stride_bytes: u64,
    layer_scale_stride_bytes: u64,
    // Optional MTP draft runtime (blk.64, Q4_0)
    mtp: Option<MtpRuntime>,
    // Single-token decode scratch buffers (no aliasing within any single dispatch)
    x_buf: Buffer,
    x_norm_buf: Buffer,
    act_buf: Buffer,
    qkv_buf: Buffer,        // 12288 f32 (GDN qkv_mixed 10240 / Full q_full 12288)
    z_buf: Buffer,          // 6144 f32 (GDN z / Full q_out)
    gate_buf: Buffer,       // 6144 f32 (Full q_gate)
    norm_gated_buf: Buffer, // 6144 f32 (GDN norm_gated / Full attn_out)
    k_buf: Buffer,          // 1024 f32
    v_buf: Buffer,          // 1024 f32
    conv_silu_buf: Buffer,  // 10240 f32
    decay_buf: Buffer,      // 48 f32
    beta_buf: Buffer,       // 48 f32
    ffn_mid_buf: Buffer,    // 17408 f32
    logits_buf: Buffer,     // vocab_size f32
    // Batched prefill scratch buffers (PREFILL_CHUNK = 32, ~12 MB total)
    token_ids_buf: Buffer,
    x_batch: Buffer,
    x_norm_batch: Buffer,
    act_batch: Buffer,
    qkv_batch: Buffer,
    z_batch: Buffer,
    gate_batch: Buffer,
    norm_gated_batch: Buffer,
    gdn_out_batch: Buffer,
    k_batch: Buffer,
    v_batch: Buffer,
    conv_silu_batch: Buffer,
    decay_batch: Buffer,
    beta_batch: Buffer,
    ffn_gate_batch: Buffer,
    ffn_up_batch: Buffer,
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

fn compile_pipeline_with_b(
    device: &Device,
    library: &metal::Library,
    name: &str,
    verify_b: u32,
) -> Result<ComputePipelineState, String> {
    let consts = FunctionConstantValues::new();
    consts.set_constant_value_at_index(
        &verify_b as *const u32 as *const c_void,
        MTLDataType::UInt,
        0,
    );
    let func = library
        .get_function(name, Some(consts))
        .map_err(|e| format!("metal function '{name}' (B={verify_b}) not found: {e}"))?;
    device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| format!("failed to build pipeline '{name}' (B={verify_b}): {e}"))
}

fn alloc_shared(device: &Device, byte_len: usize) -> Buffer {
    let aligned = (byte_len.max(16) + 255) & !255;
    device.new_buffer(aligned as u64, MTLResourceOptions::StorageModeShared)
}

fn alloc_zeroed(device: &Device, byte_len: usize) -> Buffer {
    let buf = alloc_shared(device, byte_len);
    unsafe {
        std::ptr::write_bytes(buf.contents() as *mut u8, 0, byte_len);
    }
    buf
}

fn upload_f32(device: &Device, data: &[f32]) -> Buffer {
    device.new_buffer_with_data(
        data.as_ptr() as *const c_void,
        (data.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn tensor_abs_offset(gguf: &GgufFile, name: &str) -> Result<u64, String> {
    let info = gguf.tensor_info(name)?;
    Ok(gguf.data_offset as u64 + info.offset)
}

#[inline]
fn align256(n: usize) -> usize {
    (n + 255) & !255
}

impl Qwen35MetalEngine {
    pub fn new(
        gguf: &GgufFile,
        cfg: Qwen35Config,
        max_ctx: usize,
        requested_mtp_k: usize,
    ) -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal GPU device found")?;
        let device_name = device.name().to_string();
        let queue = device.new_command_queue();

        let opts = CompileOptions::new();
        opts.set_fast_math_enabled(true);
        let library = device
            .new_library_with_source(SHADER_SOURCE, &opts)
            .map_err(|e| format!("Metal shader compilation failed:\n{e}"))?;

        let p_embed = compile_pipeline(&device, &library, "embed_ptq1_0_inv_hadamard")?;
        let p_rmsnorm_hadamard_prep =
            compile_pipeline(&device, &library, "rmsnorm_hadamard_prep_ptq1")?;
        let p_hadamard_prep = compile_pipeline(&device, &library, "hadamard_prep_ptq1")?;
        let p_gemv = compile_pipeline(&device, &library, "gemv_ptq1_0")?;
        let p_gemv_swiglu = compile_pipeline(&device, &library, "gemv_ptq1_0_swiglu")?;
        let p_gemv_gdn_qkvz_ab = compile_pipeline(&device, &library, "gemv_ptq1_0_gdn_qkvz_ab")?;
        let p_gemv_full_qkv = compile_pipeline(&device, &library, "gemv_ptq1_0_full_qkv")?;
        let p_gdn_conv1d_l2 = compile_pipeline(&device, &library, "gdn_conv1d_silu_l2")?;
        let p_gdn_step_norm_gated = compile_pipeline(&device, &library, "gdn_step_norm_gated")?;
        let p_full_qk_rope_kv = compile_pipeline(&device, &library, "full_qk_norm_rope_kv_q8")?;
        let p_full_attn_decode = compile_pipeline(&device, &library, "full_attn_gqa_decode_q8")?;

        let p_embed_batch =
            compile_pipeline(&device, &library, "embed_ptq1_0_inv_hadamard_batch")?;
        let p_rmsnorm_hadamard_prep_batch =
            compile_pipeline(&device, &library, "rmsnorm_hadamard_prep_ptq1_batch")?;
        let p_hadamard_prep_batch =
            compile_pipeline(&device, &library, "hadamard_prep_ptq1_batch")?;
        let p_gemm_batch = compile_pipeline(&device, &library, "gemm_ptq1_0_batch")?;
        let p_swiglu_batch = compile_pipeline(&device, &library, "swiglu_inplace_batch")?;
        let p_gdn_alpha_beta_batch =
            compile_pipeline(&device, &library, "gdn_alpha_beta_batch")?;
        let p_gdn_conv1d_l2_batch =
            compile_pipeline(&device, &library, "gdn_conv1d_silu_l2_batch")?;
        let p_gdn_step_batch = compile_pipeline(&device, &library, "gdn_step_batch")?;
        let p_gdn_norm_gated_perm_batch =
            compile_pipeline(&device, &library, "gdn_norm_gated_perm_batch")?;
        let p_full_qk_rope_kv_batch =
            compile_pipeline(&device, &library, "full_qk_norm_rope_kv_q8_batch")?;
        let p_full_attn_prefill =
            compile_pipeline(&device, &library, "full_attn_gqa_prefill_q8")?;

        let target_b = if requested_mtp_k > 0 {
            let b = requested_mtp_k.min(MAX_MTP_DRAFT) + 1;
            if (2..=5).contains(&b) { b } else { 0 }
        } else {
            0
        };
        let p_gemv_verify =
            compile_pipeline_with_b(&device, &library, "gemv_ptq1_0_verify", target_b as u32)?;
        let p_gemv_verify_generic =
            compile_pipeline_with_b(&device, &library, "gemv_ptq1_0_verify", 0)?;
        let p_gemv_swiglu_verify = compile_pipeline_with_b(
            &device,
            &library,
            "gemv_ptq1_0_swiglu_verify",
            if target_b >= 2 { target_b as u32 } else { 4 },
        )?;
        let p_gemv_gdn_qkvz_ab_verify = compile_pipeline_with_b(
            &device,
            &library,
            "gemv_ptq1_0_gdn_qkvz_ab_verify",
            target_b as u32,
        )?;
        let p_gemv_gdn_qkvz_ab_verify_generic = compile_pipeline_with_b(
            &device,
            &library,
            "gemv_ptq1_0_gdn_qkvz_ab_verify",
            0,
        )?;
        let p_gemv_full_qkv_verify = compile_pipeline_with_b(
            &device,
            &library,
            "gemv_ptq1_0_full_qkv_verify",
            target_b as u32,
        )?;
        let p_gemv_full_qkv_verify_generic = compile_pipeline_with_b(
            &device,
            &library,
            "gemv_ptq1_0_full_qkv_verify",
            0,
        )?;
        let p_gdn_conv1d_l2_verify =
            compile_pipeline(&device, &library, "gdn_conv1d_silu_l2_verify")?;
        let p_gdn_step_verify = compile_pipeline(&device, &library, "gdn_step_verify")?;
        let p_embed_indirect =
            compile_pipeline(&device, &library, "embed_ptq1_0_inv_hadamard_indirect")?;
        let p_mtp_enorm_hnorm_concat =
            compile_pipeline(&device, &library, "mtp_enorm_hnorm_concat")?;
        let p_rmsnorm_mtp = compile_pipeline(&device, &library, "rmsnorm_f32_batch_mtp")?;
        let p_gemv_q4_0 = compile_pipeline(&device, &library, "gemv_q4_0_batch")?;
        let p_gemv_q4_0_swiglu = compile_pipeline(&device, &library, "gemv_q4_0_swiglu")?;
        let p_gemv_q4_0_full_qkv = compile_pipeline(&device, &library, "gemv_q4_0_full_qkv")?;
        let p_full_kv_rope_q8_batch =
            compile_pipeline(&device, &library, "full_kv_norm_rope_q8_batch")?;
        let p_argmax_stage1 = compile_pipeline(&device, &library, "argmax_f32_stage1")?;
        let p_argmax_stage2 = compile_pipeline(&device, &library, "argmax_f32_stage2")?;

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
        let mut recr_idx = 0usize;
        let mut attn_idx = 0usize;

        for l in 0..cfg.n_layers {
            let attn_norm = tensor_abs_offset(gguf, &format!("blk.{l}.attn_norm.weight"))?;
            let post_attn_norm =
                tensor_abs_offset(gguf, &format!("blk.{l}.post_attention_norm.weight"))?;
            let attn = if cfg.is_recurrent(l) {
                let a = AttnOffsets::Recurrent {
                    attn_qkv: tensor_abs_offset(gguf, &format!("blk.{l}.attn_qkv.weight"))?,
                    attn_gate: tensor_abs_offset(gguf, &format!("blk.{l}.attn_gate.weight"))?,
                    ssm_alpha: tensor_abs_offset(gguf, &format!("blk.{l}.ssm_alpha.weight"))?,
                    ssm_beta: tensor_abs_offset(gguf, &format!("blk.{l}.ssm_beta.weight"))?,
                    ssm_a: tensor_abs_offset(gguf, &format!("blk.{l}.ssm_a"))?,
                    ssm_dt_bias: tensor_abs_offset(gguf, &format!("blk.{l}.ssm_dt.bias"))?,
                    ssm_conv1d: tensor_abs_offset(gguf, &format!("blk.{l}.ssm_conv1d.weight"))?,
                    ssm_norm: tensor_abs_offset(gguf, &format!("blk.{l}.ssm_norm.weight"))?,
                    ssm_out: tensor_abs_offset(gguf, &format!("blk.{l}.ssm_out.weight"))?,
                    recr_idx,
                };
                recr_idx += 1;
                a
            } else {
                let a = AttnOffsets::FullAttn {
                    attn_q: tensor_abs_offset(gguf, &format!("blk.{l}.attn_q.weight"))?,
                    attn_k: tensor_abs_offset(gguf, &format!("blk.{l}.attn_k.weight"))?,
                    attn_v: tensor_abs_offset(gguf, &format!("blk.{l}.attn_v.weight"))?,
                    attn_q_norm: tensor_abs_offset(gguf, &format!("blk.{l}.attn_q_norm.weight"))?,
                    attn_k_norm: tensor_abs_offset(gguf, &format!("blk.{l}.attn_k_norm.weight"))?,
                    attn_output: tensor_abs_offset(gguf, &format!("blk.{l}.attn_output.weight"))?,
                    attn_idx,
                };
                attn_idx += 1;
                a
            };

            layers.push(LayerOffsets {
                attn_norm,
                post_attn_norm,
                attn,
                ffn_gate: tensor_abs_offset(gguf, &format!("blk.{l}.ffn_gate.weight"))?,
                ffn_up: tensor_abs_offset(gguf, &format!("blk.{l}.ffn_up.weight"))?,
                ffn_down: tensor_abs_offset(gguf, &format!("blk.{l}.ffn_down.weight"))?,
            });
        }

        let signs_hidden = cfg
            .hadamard_signs
            .get(&cfg.hidden_size)
            .ok_or("missing hadamard signs for hidden_size")?;
        let signs_inner = cfg
            .hadamard_signs
            .get(&cfg.ssm_inner_size)
            .ok_or("missing hadamard signs for ssm_inner_size")?;
        let signs_inter = cfg
            .hadamard_signs
            .get(&cfg.intermediate_size)
            .ok_or("missing hadamard signs for intermediate_size")?;

        let signs_hidden_buf = upload_f32(&device, signs_hidden);
        let signs_inner_buf = upload_f32(&device, signs_inner);
        let signs_inter_buf = upload_f32(&device, signs_inter);

        let rope_freqs = cfg.build_rope_freqs();
        let rope_freqs_buf = upload_f32(&device, &rope_freqs);

        // Pre-computed FP16 PTQ1_0 trit LUTs in constant cache (2.0 KB + 0.5 KB)
        let mut lut_lo_bits = [0u16; 256 * 4];
        let mut lut_hi_bits = [0u16; 256];
        for b in 0u32..256 {
            let trit_f16 = |pow3: u32| -> u16 {
                let q = (b.wrapping_mul(pow3)) & 0xFF;
                let t = ((q * 3) >> 8) as i32 - 1;
                half::f16::from_f32(t as f32).to_bits()
            };
            let base = (b as usize) * 4;
            lut_lo_bits[base] = trit_f16(1);
            lut_lo_bits[base + 1] = trit_f16(3);
            lut_lo_bits[base + 2] = trit_f16(9);
            lut_lo_bits[base + 3] = trit_f16(27);
            lut_hi_bits[b as usize] = trit_f16(81);
        }
        let ptq1_lut_lo_buf = device.new_buffer_with_data(
            lut_lo_bits.as_ptr() as *const c_void,
            (lut_lo_bits.len() * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let ptq1_lut_hi_buf = device.new_buffer_with_data(
            lut_hi_bits.as_ptr() as *const c_void,
            (lut_hi_bits.len() * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        // Auto-detect optional MTP draft layer (blk.64.*)
        let mtp_draft_k = if cfg.nextn_predict_layers > 0 && requested_mtp_k > 0 {
            let il = cfg.n_layers;
            if gguf.tensors.contains_key(&format!("blk.{il}.nextn.eh_proj.weight")) {
                requested_mtp_k.min(MAX_MTP_DRAFT)
            } else {
                0
            }
        } else {
            0
        };

        // Recurrent GDN state buffers (48 layers; ring-slotted when MTP is active for 0 ms rollback)
        let n_recr = cfg.num_recurrent_layers();
        let conv_ch = cfg.ssm_inner_size + 2 * cfg.ssm_group_count * cfg.ssm_state_size; // 10240
        let conv_hist = cfg.ssm_conv_kernel - 1; // 3
        let conv_state_stride_bytes = align256(conv_hist * conv_ch * 4) as u64;
        let ssm_state_stride_bytes =
            align256(cfg.ssm_dt_rank * cfg.ssm_state_size * cfg.ssm_state_size * 2) as u64;
        let conv_snap_stride_bytes = n_recr as u64 * conv_state_stride_bytes;
        let ssm_snap_stride_bytes = n_recr as u64 * ssm_state_stride_bytes;
        let gdn_num_slots = if mtp_draft_k > 0 { mtp_draft_k + 2 } else { 1 };

        let total_conv_bytes = gdn_num_slots * conv_snap_stride_bytes as usize;
        let total_ssm_bytes = gdn_num_slots * ssm_snap_stride_bytes as usize;
        let conv_states_buf = alloc_zeroed(&device, total_conv_bytes);
        let ssm_states_buf = alloc_zeroed(&device, total_ssm_bytes);

        // Full-Attention Q8_0 KV cache (16 layers)
        let n_full = cfg.num_full_attn_layers();
        let kv_dim = cfg.n_kv_heads * cfg.head_dim; // 1024
        let q_dim = cfg.n_heads * cfg.head_dim; // 6144
        let layer_kv_stride_bytes = align256(max_ctx * kv_dim) as u64;
        let layer_scale_stride_bytes = align256(max_ctx * cfg.n_kv_heads * 2) as u64;

        let total_kv_bytes = n_full * layer_kv_stride_bytes as usize;
        let total_scale_bytes = n_full * layer_scale_stride_bytes as usize;
        let k_cache_buf = alloc_shared(&device, total_kv_bytes);
        let v_cache_buf = alloc_shared(&device, total_kv_bytes);
        let k_scales_buf = alloc_shared(&device, total_scale_bytes);
        let v_scales_buf = alloc_shared(&device, total_scale_bytes);

        // Optional MTP runtime (blk.64, Q4_0 weights + 1-layer Q8_0 KV cache)
        let mut mtp_extra_bytes = 0usize;
        let mtp = if mtp_draft_k > 0 {
            let il = cfg.n_layers;
            let shared_head_norm =
                tensor_abs_offset(gguf, &format!("blk.{il}.nextn.shared_head_norm.weight"))
                    .unwrap_or(output_norm_off);
            let offsets = MtpOffsets {
                enorm: tensor_abs_offset(gguf, &format!("blk.{il}.nextn.enorm.weight"))?,
                hnorm: tensor_abs_offset(gguf, &format!("blk.{il}.nextn.hnorm.weight"))?,
                eh_proj: tensor_abs_offset(gguf, &format!("blk.{il}.nextn.eh_proj.weight"))?,
                attn_norm: tensor_abs_offset(gguf, &format!("blk.{il}.attn_norm.weight"))?,
                attn_q: tensor_abs_offset(gguf, &format!("blk.{il}.attn_q.weight"))?,
                attn_k: tensor_abs_offset(gguf, &format!("blk.{il}.attn_k.weight"))?,
                attn_v: tensor_abs_offset(gguf, &format!("blk.{il}.attn_v.weight"))?,
                attn_q_norm: tensor_abs_offset(gguf, &format!("blk.{il}.attn_q_norm.weight"))?,
                attn_k_norm: tensor_abs_offset(gguf, &format!("blk.{il}.attn_k_norm.weight"))?,
                attn_output: tensor_abs_offset(gguf, &format!("blk.{il}.attn_output.weight"))?,
                post_attn_norm: tensor_abs_offset(
                    gguf,
                    &format!("blk.{il}.post_attention_norm.weight"),
                )?,
                ffn_gate: tensor_abs_offset(gguf, &format!("blk.{il}.ffn_gate.weight"))?,
                ffn_up: tensor_abs_offset(gguf, &format!("blk.{il}.ffn_up.weight"))?,
                ffn_down: tensor_abs_offset(gguf, &format!("blk.{il}.ffn_down.weight"))?,
                shared_head_norm,
            };
            let mtp_kv_bytes = layer_kv_stride_bytes as usize;
            let mtp_sc_bytes = layer_scale_stride_bytes as usize;
            let mtp_logits_bytes = (mtp_draft_k + 1) * cfg.vocab_size * 4;
            mtp_extra_bytes = 2 * mtp_kv_bytes + 2 * mtp_sc_bytes + mtp_logits_bytes;

            Some(MtpRuntime {
                offsets,
                draft_k: mtp_draft_k,
                k_cache_buf: alloc_shared(&device, mtp_kv_bytes),
                v_cache_buf: alloc_shared(&device, mtp_kv_bytes),
                k_scales_buf: alloc_shared(&device, mtp_sc_bytes),
                v_scales_buf: alloc_shared(&device, mtp_sc_bytes),
                pending_h_buf: alloc_zeroed(&device, cfg.hidden_size * 4),
                h_curr_buf: alloc_zeroed(&device, cfg.hidden_size * 4),
                h_next_buf: alloc_zeroed(&device, cfg.hidden_size * 4),
                e_buf: alloc_shared(&device, cfg.hidden_size * 4),
                concat_buf: alloc_shared(&device, PREFILL_CHUNK * 2 * cfg.hidden_size * 4),
                x_buf: alloc_shared(&device, PREFILL_CHUNK * cfg.hidden_size * 4),
                x_norm_buf: alloc_shared(&device, PREFILL_CHUNK * cfg.hidden_size * 4),
                draft_tokens_buf: alloc_zeroed(&device, 16 * 4),
                argmax_vals_buf: alloc_shared(&device, 256 * 4),
                argmax_ids_buf: alloc_shared(&device, 256 * 4),
                logits_verify_buf: alloc_shared(&device, mtp_logits_bytes),
                catchup_tokens_buf: alloc_zeroed(&device, 16 * 4),
                catchup_h_buf: alloc_zeroed(&device, 16 * cfg.hidden_size * 4),
                catchup_count: 0,
                catchup_pos: 0,
            })
        } else {
            None
        };

        let state_ram_mb = (total_conv_bytes
            + total_ssm_bytes
            + 2 * total_kv_bytes
            + 2 * total_scale_bytes
            + mtp_extra_bytes) as f64
            / (1024.0 * 1024.0);

        // Scratch buffers
        let max_in_dim = cfg
            .intermediate_size
            .max(cfg.ssm_inner_size)
            .max(cfg.hidden_size);
        let act_bytes = (max_in_dim / 128) * 8 * PTQ1_LANE_ACT_BYTES;
        let qkv_elems = (q_dim * 2).max(conv_ch); // 12288

        let x_buf = alloc_shared(&device, cfg.hidden_size * 4);
        let x_norm_buf = alloc_shared(&device, cfg.hidden_size * 4);
        let act_buf = alloc_shared(&device, act_bytes);
        let qkv_buf = alloc_shared(&device, qkv_elems * 4);
        let z_buf = alloc_shared(&device, q_dim.max(cfg.ssm_inner_size) * 4);
        let gate_buf = alloc_shared(&device, q_dim.max(cfg.ssm_inner_size) * 4);
        let norm_gated_buf = alloc_shared(&device, q_dim.max(cfg.ssm_inner_size) * 4);
        let k_buf = alloc_shared(&device, kv_dim * 4);
        let v_buf = alloc_shared(&device, kv_dim * 4);
        let conv_silu_buf = alloc_shared(&device, conv_ch * 4);
        let decay_buf = alloc_shared(&device, cfg.ssm_dt_rank * 4);
        let beta_buf = alloc_shared(&device, cfg.ssm_dt_rank * 4);
        let ffn_mid_buf = alloc_shared(&device, cfg.intermediate_size * 4);
        let logits_buf = alloc_shared(&device, cfg.vocab_size * 4);

        // Batched prefill scratch buffers (PREFILL_CHUNK = 32)
        let inner_max = q_dim.max(cfg.ssm_inner_size);
        let token_ids_buf = alloc_shared(&device, PREFILL_CHUNK * 4);
        let x_batch = alloc_shared(&device, PREFILL_CHUNK * cfg.hidden_size * 4);
        let x_norm_batch = alloc_shared(&device, PREFILL_CHUNK * cfg.hidden_size * 4);
        let act_batch = alloc_shared(&device, PREFILL_CHUNK * act_bytes);
        let qkv_batch = alloc_shared(&device, PREFILL_CHUNK * qkv_elems * 4);
        let z_batch = alloc_shared(&device, PREFILL_CHUNK * inner_max * 4);
        let gate_batch = alloc_shared(&device, PREFILL_CHUNK * inner_max * 4);
        let norm_gated_batch = alloc_shared(&device, PREFILL_CHUNK * inner_max * 4);
        let gdn_out_batch = alloc_shared(&device, PREFILL_CHUNK * cfg.ssm_inner_size * 4);
        let k_batch = alloc_shared(&device, PREFILL_CHUNK * kv_dim * 4);
        let v_batch = alloc_shared(&device, PREFILL_CHUNK * kv_dim * 4);
        let conv_silu_batch = alloc_shared(&device, PREFILL_CHUNK * conv_ch * 4);
        let decay_batch = alloc_shared(&device, PREFILL_CHUNK * cfg.ssm_dt_rank * 4);
        let beta_batch = alloc_shared(&device, PREFILL_CHUNK * cfg.ssm_dt_rank * 4);
        let ffn_gate_batch = alloc_shared(&device, PREFILL_CHUNK * cfg.intermediate_size * 4);
        let ffn_up_batch = alloc_shared(&device, PREFILL_CHUNK * cfg.intermediate_size * 4);

        Ok(Self {
            cfg,
            max_ctx,
            device_name,
            state_ram_mb,
            queue,
            p_embed,
            p_rmsnorm_hadamard_prep,
            p_hadamard_prep,
            p_gemv,
            p_gemv_swiglu,
            p_gemv_gdn_qkvz_ab,
            p_gemv_full_qkv,
            p_gdn_conv1d_l2,
            p_gdn_step_norm_gated,
            p_full_qk_rope_kv,
            p_full_attn_decode,
            p_embed_batch,
            p_rmsnorm_hadamard_prep_batch,
            p_hadamard_prep_batch,
            p_gemm_batch,
            p_swiglu_batch,
            p_gdn_alpha_beta_batch,
            p_gdn_conv1d_l2_batch,
            p_gdn_step_batch,
            p_gdn_norm_gated_perm_batch,
            p_full_qk_rope_kv_batch,
            p_full_attn_prefill,
            verify_b_spec: target_b,
            p_gemv_verify,
            p_gemv_verify_generic,
            p_gemv_swiglu_verify,
            p_gemv_gdn_qkvz_ab_verify,
            p_gemv_gdn_qkvz_ab_verify_generic,
            p_gemv_full_qkv_verify,
            p_gemv_full_qkv_verify_generic,
            p_gdn_conv1d_l2_verify,
            p_gdn_step_verify,
            p_embed_indirect,
            p_mtp_enorm_hnorm_concat,
            p_rmsnorm_mtp,
            p_gemv_q4_0,
            p_gemv_q4_0_swiglu,
            p_gemv_q4_0_full_qkv,
            p_full_kv_rope_q8_batch,
            p_argmax_stage1,
            p_argmax_stage2,
            weights_buf,
            token_embd_off,
            output_norm_off,
            output_weight_off,
            layers,
            signs_hidden_buf,
            signs_inner_buf,
            signs_inter_buf,
            rope_freqs_buf,
            ptq1_lut_lo_buf,
            ptq1_lut_hi_buf,
            conv_states_buf,
            ssm_states_buf,
            conv_state_stride_bytes,
            ssm_state_stride_bytes,
            conv_snap_stride_bytes,
            ssm_snap_stride_bytes,
            gdn_num_slots,
            gdn_active_slot: 0,
            k_cache_buf,
            v_cache_buf,
            k_scales_buf,
            v_scales_buf,
            layer_kv_stride_bytes,
            layer_scale_stride_bytes,
            mtp,
            x_buf,
            x_norm_buf,
            act_buf,
            qkv_buf,
            z_buf,
            gate_buf,
            norm_gated_buf,
            k_buf,
            v_buf,
            conv_silu_buf,
            decay_buf,
            beta_buf,
            ffn_mid_buf,
            logits_buf,
            token_ids_buf,
            x_batch,
            x_norm_batch,
            act_batch,
            qkv_batch,
            z_batch,
            gate_batch,
            norm_gated_batch,
            gdn_out_batch,
            k_batch,
            v_batch,
            conv_silu_batch,
            decay_batch,
            beta_batch,
            ffn_gate_batch,
            ffn_up_batch,
        })
    }

    pub fn mtp_enabled(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn mtp_draft_k(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.draft_k)
    }

    #[inline]
    fn conv_layer_off(&self, recr_idx: usize) -> u64 {
        self.gdn_active_slot as u64 * self.conv_snap_stride_bytes
            + recr_idx as u64 * self.conv_state_stride_bytes
    }

    #[inline]
    fn ssm_layer_off(&self, recr_idx: usize) -> u64 {
        self.gdn_active_slot as u64 * self.ssm_snap_stride_bytes
            + recr_idx as u64 * self.ssm_state_stride_bytes
    }

    pub fn reset_state(&mut self) {
        self.gdn_active_slot = 0;
        let slot_conv = self.conv_snap_stride_bytes as usize;
        let slot_ssm = self.ssm_snap_stride_bytes as usize;
        unsafe {
            std::ptr::write_bytes(self.conv_states_buf.contents() as *mut u8, 0, slot_conv);
            std::ptr::write_bytes(self.ssm_states_buf.contents() as *mut u8, 0, slot_ssm);
        }
        if let Some(mtp) = &mut self.mtp {
            unsafe {
                std::ptr::write_bytes(
                    mtp.pending_h_buf.contents() as *mut u8,
                    0,
                    self.cfg.hidden_size * 4,
                );
            }
            mtp.catchup_count = 0;
            mtp.catchup_pos = 0;
        }
    }

    /// Snapshot the active GDN recurrent state (+ MTP pending_h) for instant multi-turn prefix reuse.
    pub fn save_checkpoint(&self, tokens: &[u32]) -> RecurrentCheckpoint {
        let slot_conv = self.conv_snap_stride_bytes as usize;
        let slot_ssm = self.ssm_snap_stride_bytes as usize;
        let mut ckpt = RecurrentCheckpoint {
            tokens: Vec::with_capacity(tokens.len()),
            conv_bytes: vec![0u8; slot_conv],
            ssm_bytes: vec![0u8; slot_ssm],
            mtp_pending_h: if self.mtp.is_some() {
                vec![0.0f32; self.cfg.hidden_size]
            } else {
                Vec::new()
            },
        };
        self.save_checkpoint_into(tokens, &mut ckpt);
        ckpt
    }

    /// Overwrite an existing checkpoint in-place (zero heap reallocation on repeated turns).
    pub fn save_checkpoint_into(&self, tokens: &[u32], dst: &mut RecurrentCheckpoint) {
        let slot_conv = self.conv_snap_stride_bytes as usize;
        let slot_ssm = self.ssm_snap_stride_bytes as usize;
        dst.tokens.clear();
        dst.tokens.extend_from_slice(tokens);
        dst.conv_bytes.resize(slot_conv, 0);
        dst.ssm_bytes.resize(slot_ssm, 0);
        unsafe {
            let conv_src = (self.conv_states_buf.contents() as *const u8)
                .add(self.gdn_active_slot * slot_conv);
            std::ptr::copy_nonoverlapping(conv_src, dst.conv_bytes.as_mut_ptr(), slot_conv);
            let ssm_src = (self.ssm_states_buf.contents() as *const u8)
                .add(self.gdn_active_slot * slot_ssm);
            std::ptr::copy_nonoverlapping(ssm_src, dst.ssm_bytes.as_mut_ptr(), slot_ssm);
        }
        if let Some(mtp) = &self.mtp {
            let hidden = self.cfg.hidden_size;
            dst.mtp_pending_h.resize(hidden, 0.0);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    mtp.pending_h_buf.contents() as *const f32,
                    dst.mtp_pending_h.as_mut_ptr(),
                    hidden,
                );
            }
        }
    }

    /// Restore a saved GDN recurrent state (+ MTP pending_h) into active slot 0 (~0.6 ms memcpy).
    pub fn restore_checkpoint(&mut self, ckpt: &RecurrentCheckpoint) {
        self.gdn_active_slot = 0;
        let slot_conv = self.conv_snap_stride_bytes as usize;
        let slot_ssm = self.ssm_snap_stride_bytes as usize;
        debug_assert_eq!(ckpt.conv_bytes.len(), slot_conv);
        debug_assert_eq!(ckpt.ssm_bytes.len(), slot_ssm);
        unsafe {
            std::ptr::copy_nonoverlapping(
                ckpt.conv_bytes.as_ptr(),
                self.conv_states_buf.contents() as *mut u8,
                slot_conv,
            );
            std::ptr::copy_nonoverlapping(
                ckpt.ssm_bytes.as_ptr(),
                self.ssm_states_buf.contents() as *mut u8,
                slot_ssm,
            );
        }
        if let Some(mtp) = &mut self.mtp {
            let hidden = self.cfg.hidden_size;
            debug_assert_eq!(ckpt.mtp_pending_h.len(), hidden);
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ckpt.mtp_pending_h.as_ptr(),
                    mtp.pending_h_buf.contents() as *mut f32,
                    hidden,
                );
            }
            mtp.catchup_count = 0;
            mtp.catchup_pos = 0;
        }
    }

    #[inline]
    fn set_u32(enc: &ComputeCommandEncoderRef, idx: u64, val: u32) {
        enc.set_bytes(idx, 4, &val as *const u32 as *const c_void);
    }

    #[inline]
    fn set_f32(enc: &ComputeCommandEncoderRef, idx: u64, val: f32) {
        enc.set_bytes(idx, 4, &val as *const f32 as *const c_void);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_rmsnorm_hadamard_prep_ext(
        &self,
        enc: &ComputeCommandEncoderRef,
        x_buf: &Buffer,
        x_off: u64,
        norm_off: u64,
        x_norm_out: &Buffer,
        write_norm: bool,
    ) {
        let hidden = self.cfg.hidden_size;
        enc.set_compute_pipeline_state(&self.p_rmsnorm_hadamard_prep);
        enc.set_buffer(0, Some(x_buf), x_off);
        enc.set_buffer(1, Some(&self.weights_buf), norm_off);
        enc.set_buffer(2, Some(&self.signs_hidden_buf), 0);
        enc.set_buffer(3, Some(x_norm_out), 0);
        enc.set_buffer(4, Some(&self.act_buf), 0);
        Self::set_u32(enc, 5, hidden as u32);
        Self::set_f32(enc, 6, self.cfg.rms_norm_eps);
        Self::set_u32(enc, 7, if write_norm { 1 } else { 0 });
        enc.dispatch_thread_groups(
            MTLSize::new((hidden / 1024) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    fn encode_rmsnorm_hadamard_prep_from(
        &self,
        enc: &ComputeCommandEncoderRef,
        x_buf: &Buffer,
        x_off: u64,
        norm_off: u64,
        write_norm: bool,
    ) {
        self.encode_rmsnorm_hadamard_prep_ext(enc, x_buf, x_off, norm_off, &self.x_norm_buf, write_norm);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_verify(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_off: u64,
        out_buf: &Buffer,
        in_dim: usize,
        out_dim: usize,
        batch: usize,
        add_res: bool,
    ) {
        let pipe = if batch == self.verify_b_spec && self.verify_b_spec >= 2 {
            &self.p_gemv_verify
        } else {
            &self.p_gemv_verify_generic
        };
        enc.set_compute_pipeline_state(pipe);
        enc.set_buffer(0, Some(&self.weights_buf), w_off);
        enc.set_buffer(1, Some(&self.act_batch), 0);
        enc.set_buffer(2, Some(out_buf), 0);
        Self::set_u32(enc, 3, in_dim as u32);
        Self::set_u32(enc, 4, out_dim as u32);
        Self::set_u32(enc, 5, batch as u32);
        Self::set_u32(enc, 6, if add_res { 1 } else { 0 });
        enc.dispatch_thread_groups(
            MTLSize::new(out_dim.div_ceil(16) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemv_q4_0(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_off: u64,
        in_buf: &Buffer,
        out_buf: &Buffer,
        in_dim: usize,
        out_dim: usize,
        batch: usize,
        add_res: bool,
    ) {
        enc.set_compute_pipeline_state(&self.p_gemv_q4_0);
        enc.set_buffer(0, Some(&self.weights_buf), w_off);
        enc.set_buffer(1, Some(in_buf), 0);
        enc.set_buffer(2, Some(out_buf), 0);
        Self::set_u32(enc, 3, in_dim as u32);
        Self::set_u32(enc, 4, out_dim as u32);
        Self::set_u32(enc, 5, batch as u32);
        Self::set_u32(enc, 6, if add_res { 1 } else { 0 });
        let grid = if batch == 1 {
            MTLSize::new(out_dim.div_ceil(16) as u64, 1, 1)
        } else {
            MTLSize::new(out_dim.div_ceil(8) as u64, batch.div_ceil(4) as u64, 1)
        };
        enc.dispatch_thread_groups(grid, MTLSize::new(128, 1, 1));
    }

    fn encode_rmsnorm_mtp(
        &self,
        enc: &ComputeCommandEncoderRef,
        in_buf: &Buffer,
        norm_off: u64,
        out_buf: &Buffer,
        dim: usize,
        batch: usize,
    ) {
        enc.set_compute_pipeline_state(&self.p_rmsnorm_mtp);
        enc.set_buffer(0, Some(in_buf), 0);
        enc.set_buffer(1, Some(&self.weights_buf), norm_off);
        enc.set_buffer(2, Some(out_buf), 0);
        Self::set_u32(enc, 3, dim as u32);
        Self::set_f32(enc, 4, self.cfg.rms_norm_eps);
        enc.dispatch_thread_groups(
            MTLSize::new(batch as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    fn encode_rmsnorm_hadamard_prep(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm_off: u64,
        write_norm: bool,
    ) {
        self.encode_rmsnorm_hadamard_prep_from(enc, &self.x_buf, 0, norm_off, write_norm);
    }

    fn encode_rmsnorm_hadamard_prep_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        norm_off: u64,
        write_norm: bool,
        batch: usize,
    ) {
        let hidden = self.cfg.hidden_size;
        enc.set_compute_pipeline_state(&self.p_rmsnorm_hadamard_prep_batch);
        enc.set_buffer(0, Some(&self.x_batch), 0);
        enc.set_buffer(1, Some(&self.weights_buf), norm_off);
        enc.set_buffer(2, Some(&self.signs_hidden_buf), 0);
        enc.set_buffer(3, Some(&self.x_norm_batch), 0);
        enc.set_buffer(4, Some(&self.act_batch), 0);
        Self::set_u32(enc, 5, hidden as u32);
        Self::set_f32(enc, 6, self.cfg.rms_norm_eps);
        Self::set_u32(enc, 7, if write_norm { 1 } else { 0 });
        enc.dispatch_thread_groups(
            MTLSize::new((hidden / 1024) as u64, batch as u64, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    fn encode_hadamard_prep_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        in_buf: &Buffer,
        signs_buf: &Buffer,
        dim: usize,
        batch: usize,
    ) {
        enc.set_compute_pipeline_state(&self.p_hadamard_prep_batch);
        enc.set_buffer(0, Some(in_buf), 0);
        enc.set_buffer(1, Some(signs_buf), 0);
        enc.set_buffer(2, Some(&self.act_batch), 0);
        Self::set_u32(enc, 3, dim as u32);
        enc.dispatch_thread_groups(
            MTLSize::new((dim / 1024) as u64, batch as u64, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gemm_batch(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_off: u64,
        out_buf: &Buffer,
        in_dim: usize,
        out_dim: usize,
        batch: usize,
        add_res: bool,
    ) {
        enc.set_compute_pipeline_state(&self.p_gemm_batch);
        enc.set_buffer(0, Some(&self.weights_buf), w_off);
        enc.set_buffer(1, Some(&self.act_batch), 0);
        enc.set_buffer(2, Some(out_buf), 0);
        Self::set_u32(enc, 3, in_dim as u32);
        Self::set_u32(enc, 4, out_dim as u32);
        Self::set_u32(enc, 5, batch as u32);
        Self::set_u32(enc, 6, if add_res { 1 } else { 0 });
        enc.set_buffer(7, Some(&self.ptq1_lut_lo_buf), 0);
        enc.set_buffer(8, Some(&self.ptq1_lut_hi_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize::new(out_dim.div_ceil(64) as u64, batch.div_ceil(64) as u64, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    fn encode_hadamard_prep(
        &self,
        enc: &ComputeCommandEncoderRef,
        in_buf: &Buffer,
        signs_buf: &Buffer,
        dim: usize,
    ) {
        enc.set_compute_pipeline_state(&self.p_hadamard_prep);
        enc.set_buffer(0, Some(in_buf), 0);
        enc.set_buffer(1, Some(signs_buf), 0);
        enc.set_buffer(2, Some(&self.act_buf), 0);
        enc.dispatch_thread_groups(
            MTLSize::new((dim / 1024) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    fn encode_gemv(
        &self,
        enc: &ComputeCommandEncoderRef,
        w_off: u64,
        out_buf: &Buffer,
        in_dim: usize,
        out_dim: usize,
        add_res: bool,
    ) {
        enc.set_compute_pipeline_state(&self.p_gemv);
        enc.set_buffer(0, Some(&self.weights_buf), w_off);
        enc.set_buffer(1, Some(&self.act_buf), 0);
        enc.set_buffer(2, Some(out_buf), 0);
        Self::set_u32(enc, 3, in_dim as u32);
        Self::set_u32(enc, 4, out_dim as u32);
        Self::set_u32(enc, 5, if add_res { 1 } else { 0 });
        enc.dispatch_thread_groups(
            MTLSize::new(out_dim.div_ceil(16) as u64, 1, 1),
            MTLSize::new(128, 1, 1),
        );
    }

    fn encode_token(
        &self,
        enc: &ComputeCommandEncoderRef,
        token: u32,
        pos: usize,
        compute_logits: bool,
    ) {
        let hidden = self.cfg.hidden_size; // 5120
        let inter = self.cfg.intermediate_size; // 17408
        let d_inner = self.cfg.ssm_inner_size; // 6144
        let n_k = self.cfg.ssm_group_count; // 16
        let n_v = self.cfg.ssm_dt_rank; // 48
        let s_dim = self.cfg.ssm_state_size; // 128
        let conv_ch = d_inner + 2 * n_k * s_dim; // 10240
        let rep = n_v / n_k; // 3

        let n_heads = self.cfg.n_heads; // 24
        let n_kv_heads = self.cfg.n_kv_heads; // 4
        let head_dim = self.cfg.head_dim; // 256
        let q_dim = n_heads * head_dim; // 6144
        let kv_dim = n_kv_heads * head_dim; // 1024
        let gqa_ratio = n_heads / n_kv_heads; // 6
        let eps = self.cfg.rms_norm_eps;

        // 1) Embedding + Inverse Hadamard: x = D * H_1024(embd[token])
        enc.set_compute_pipeline_state(&self.p_embed);
        enc.set_buffer(0, Some(&self.weights_buf), self.token_embd_off);
        enc.set_buffer(1, Some(&self.signs_hidden_buf), 0);
        enc.set_buffer(2, Some(&self.x_buf), 0);
        Self::set_u32(enc, 3, token);
        Self::set_u32(enc, 4, hidden as u32);
        enc.dispatch_thread_groups(
            MTLSize::new((hidden / 1024) as u64, 1, 1),
            MTLSize::new(256, 1, 1),
        );

        // 2) 64 Hybrid Layers (48 GDN + 16 Full Gated Attention)
        for layer in &self.layers {
            match &layer.attn {
                AttnOffsets::Recurrent {
                    attn_qkv,
                    attn_gate,
                    ssm_alpha,
                    ssm_beta,
                    ssm_a,
                    ssm_dt_bias,
                    ssm_conv1d,
                    ssm_norm,
                    ssm_out,
                    recr_idx,
                } => {
                    // Fused RMSNorm + Hadamard-5120 + PTQ1 Prep (also writes x_norm for alpha/beta)
                    self.encode_rmsnorm_hadamard_prep(enc, layer.attn_norm, true);

                    // Fused QKV (10240) + Z Gate (6144) + Alpha/Beta (48) in ONE dispatch!
                    let qkvz_tgs = (conv_ch + d_inner).div_ceil(16);
                    enc.set_compute_pipeline_state(&self.p_gemv_gdn_qkvz_ab);
                    enc.set_buffer(0, Some(&self.weights_buf), *attn_qkv);
                    enc.set_buffer(1, Some(&self.weights_buf), *attn_gate);
                    enc.set_buffer(2, Some(&self.act_buf), 0);
                    enc.set_buffer(3, Some(&self.qkv_buf), 0);
                    enc.set_buffer(4, Some(&self.z_buf), 0);
                    enc.set_buffer(5, Some(&self.x_norm_buf), 0);
                    enc.set_buffer(6, Some(&self.weights_buf), *ssm_alpha);
                    enc.set_buffer(7, Some(&self.weights_buf), *ssm_beta);
                    enc.set_buffer(8, Some(&self.weights_buf), *ssm_dt_bias);
                    enc.set_buffer(9, Some(&self.weights_buf), *ssm_a);
                    enc.set_buffer(10, Some(&self.decay_buf), 0);
                    enc.set_buffer(11, Some(&self.beta_buf), 0);
                    Self::set_u32(enc, 12, hidden as u32);
                    Self::set_u32(enc, 13, conv_ch as u32);
                    Self::set_u32(enc, 14, d_inner as u32);
                    Self::set_u32(enc, 15, qkvz_tgs as u32);
                    enc.dispatch_thread_groups(
                        MTLSize::new((qkvz_tgs + n_v) as u64, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    // Fused Causal Conv1D (k=4) + SiLU + Q/K L2-Norm!
                    let conv_off = self.conv_layer_off(*recr_idx);
                    enc.set_compute_pipeline_state(&self.p_gdn_conv1d_l2);
                    enc.set_buffer(0, Some(&self.qkv_buf), 0);
                    enc.set_buffer(1, Some(&self.weights_buf), *ssm_conv1d);
                    enc.set_buffer(2, Some(&self.conv_states_buf), conv_off);
                    enc.set_buffer(3, Some(&self.conv_silu_buf), 0);
                    Self::set_u32(enc, 4, (conv_ch / 4) as u32);
                    Self::set_u32(enc, 5, (2 * n_k) as u32);
                    Self::set_f32(enc, 6, eps);
                    enc.dispatch_thread_groups(
                        MTLSize::new((conv_ch / s_dim) as u64, 1, 1),
                        MTLSize::new(32, 1, 1),
                    );

                    // Fused GDN State Update + Gated RMSNorm + Tiled->Grouped Perm!
                    let ssm_off = self.ssm_layer_off(*recr_idx);
                    enc.set_compute_pipeline_state(&self.p_gdn_step_norm_gated);
                    enc.set_buffer(0, Some(&self.conv_silu_buf), 0);
                    enc.set_buffer(1, Some(&self.decay_buf), 0);
                    enc.set_buffer(2, Some(&self.beta_buf), 0);
                    enc.set_buffer(3, Some(&self.ssm_states_buf), ssm_off);
                    enc.set_buffer(4, Some(&self.z_buf), 0);
                    enc.set_buffer(5, Some(&self.weights_buf), *ssm_norm);
                    enc.set_buffer(6, Some(&self.norm_gated_buf), 0);
                    Self::set_u32(enc, 7, n_k as u32);
                    Self::set_u32(enc, 8, rep as u32);
                    Self::set_f32(enc, 9, eps);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n_v as u64, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    // Hadamard-6144 + ssm_out PTQ1_0 GEMV + residual add into x_buf
                    self.encode_hadamard_prep(
                        enc,
                        &self.norm_gated_buf,
                        &self.signs_inner_buf,
                        d_inner,
                    );
                    self.encode_gemv(enc, *ssm_out, &self.x_buf, d_inner, hidden, true);
                }

                AttnOffsets::FullAttn {
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_q_norm,
                    attn_k_norm,
                    attn_output,
                    attn_idx,
                } => {
                    let q_full = q_dim * 2; // 12288

                    // Fused RMSNorm + Hadamard-5120 + PTQ1 Prep (no x_norm write needed!)
                    self.encode_rmsnorm_hadamard_prep(enc, layer.attn_norm, false);

                    // Fused Q(interleaved+gate) + K + V PTQ1_0 GEMV
                    enc.set_compute_pipeline_state(&self.p_gemv_full_qkv);
                    enc.set_buffer(0, Some(&self.weights_buf), *attn_q);
                    enc.set_buffer(1, Some(&self.weights_buf), *attn_k);
                    enc.set_buffer(2, Some(&self.weights_buf), *attn_v);
                    enc.set_buffer(3, Some(&self.act_buf), 0);
                    enc.set_buffer(4, Some(&self.qkv_buf), 0);
                    enc.set_buffer(5, Some(&self.k_buf), 0);
                    enc.set_buffer(6, Some(&self.v_buf), 0);
                    Self::set_u32(enc, 7, hidden as u32);
                    Self::set_u32(enc, 8, q_full as u32);
                    Self::set_u32(enc, 9, kv_dim as u32);
                    enc.dispatch_thread_groups(
                        MTLSize::new((q_full + 2 * kv_dim).div_ceil(16) as u64, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    // Q-split + QK-Norm + Partial NeoX RoPE (0..64) + Q8_0 KV Cache Append
                    let kv_off = *attn_idx as u64 * self.layer_kv_stride_bytes;
                    let sc_off = *attn_idx as u64 * self.layer_scale_stride_bytes;
                    enc.set_compute_pipeline_state(&self.p_full_qk_rope_kv);
                    enc.set_buffer(0, Some(&self.qkv_buf), 0);
                    enc.set_buffer(1, Some(&self.k_buf), 0);
                    enc.set_buffer(2, Some(&self.v_buf), 0);
                    enc.set_buffer(3, Some(&self.weights_buf), *attn_q_norm);
                    enc.set_buffer(4, Some(&self.weights_buf), *attn_k_norm);
                    enc.set_buffer(5, Some(&self.rope_freqs_buf), 0);
                    enc.set_buffer(6, Some(&self.z_buf), 0);
                    enc.set_buffer(7, Some(&self.gate_buf), 0);
                    enc.set_buffer(8, Some(&self.k_cache_buf), kv_off);
                    enc.set_buffer(9, Some(&self.v_cache_buf), kv_off);
                    enc.set_buffer(10, Some(&self.k_scales_buf), sc_off);
                    enc.set_buffer(11, Some(&self.v_scales_buf), sc_off);
                    Self::set_u32(enc, 12, pos as u32);
                    Self::set_u32(enc, 13, n_heads as u32);
                    Self::set_u32(enc, 14, n_kv_heads as u32);
                    Self::set_u32(enc, 15, kv_dim as u32);
                    Self::set_f32(enc, 16, eps);
                    enc.dispatch_thread_groups(
                        MTLSize::new((n_heads + n_kv_heads) as u64, 1, 1),
                        MTLSize::new(64, 1, 1),
                    );

                    // GQA Decode (24:4, hd=256, Q8_0 KV) + Sigmoid Gate -> norm_gated_buf
                    enc.set_compute_pipeline_state(&self.p_full_attn_decode);
                    enc.set_buffer(0, Some(&self.z_buf), 0);
                    enc.set_buffer(1, Some(&self.gate_buf), 0);
                    enc.set_buffer(2, Some(&self.k_cache_buf), kv_off);
                    enc.set_buffer(3, Some(&self.v_cache_buf), kv_off);
                    enc.set_buffer(4, Some(&self.k_scales_buf), sc_off);
                    enc.set_buffer(5, Some(&self.v_scales_buf), sc_off);
                    enc.set_buffer(6, Some(&self.norm_gated_buf), 0);
                    Self::set_u32(enc, 7, (pos + 1) as u32);
                    Self::set_u32(enc, 8, n_kv_heads as u32);
                    Self::set_u32(enc, 9, (kv_dim / 4) as u32);
                    Self::set_u32(enc, 10, gqa_ratio as u32);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n_heads as u64, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    // Hadamard-6144 + attn_output PTQ1_0 GEMV + residual add into x_buf
                    self.encode_hadamard_prep(
                        enc,
                        &self.norm_gated_buf,
                        &self.signs_inner_buf,
                        q_dim,
                    );
                    self.encode_gemv(enc, *attn_output, &self.x_buf, q_dim, hidden, true);
                }
            }

            // Fused Post-Attention RMSNorm + Hadamard-5120 + PTQ1 Prep -> SwiGLU -> Hadamard-17408 -> Down
            self.encode_rmsnorm_hadamard_prep(enc, layer.post_attn_norm, false);

            enc.set_compute_pipeline_state(&self.p_gemv_swiglu);
            enc.set_buffer(0, Some(&self.weights_buf), layer.ffn_gate);
            enc.set_buffer(1, Some(&self.weights_buf), layer.ffn_up);
            enc.set_buffer(2, Some(&self.act_buf), 0);
            enc.set_buffer(3, Some(&self.ffn_mid_buf), 0);
            Self::set_u32(enc, 4, hidden as u32);
            Self::set_u32(enc, 5, inter as u32);
            enc.dispatch_thread_groups(
                MTLSize::new(inter.div_ceil(8) as u64, 1, 1),
                MTLSize::new(128, 1, 1),
            );

            self.encode_hadamard_prep(enc, &self.ffn_mid_buf, &self.signs_inter_buf, inter);
            self.encode_gemv(enc, layer.ffn_down, &self.x_buf, inter, hidden, true);
        }

        // 3) Fused Final RMSNorm + Hadamard-5120 + LM Head (PTQ1_0)
        //    When MTP is enabled, always write post-output_norm `x_norm_buf` (h_nextn).
        let need_h = self.mtp.is_some();
        if compute_logits || need_h {
            self.encode_rmsnorm_hadamard_prep(enc, self.output_norm_off, need_h);
        }
        if compute_logits {
            self.encode_gemv(
                enc,
                self.output_weight_off,
                &self.logits_buf,
                hidden,
                self.cfg.vocab_size,
                false,
            );
        }
    }

    fn encode_prefill_chunk(
        &self,
        enc: &ComputeCommandEncoderRef,
        batch: usize,
        start_pos: usize,
        compute_logits: bool,
    ) {
        let hidden = self.cfg.hidden_size; // 5120
        let inter = self.cfg.intermediate_size; // 17408
        let d_inner = self.cfg.ssm_inner_size; // 6144
        let n_k = self.cfg.ssm_group_count; // 16
        let n_v = self.cfg.ssm_dt_rank; // 48
        let s_dim = self.cfg.ssm_state_size; // 128
        let conv_ch = d_inner + 2 * n_k * s_dim; // 10240
        let rep = n_v / n_k; // 3

        let n_heads = self.cfg.n_heads; // 24
        let n_kv_heads = self.cfg.n_kv_heads; // 4
        let head_dim = self.cfg.head_dim; // 256
        let q_dim = n_heads * head_dim; // 6144
        let kv_dim = n_kv_heads * head_dim; // 1024
        let gqa_ratio = n_heads / n_kv_heads; // 6
        let eps = self.cfg.rms_norm_eps;

        // 1) Batched Embedding + Inverse Hadamard: x_batch[t] = D * H_1024(embd[token_ids[t]])
        enc.set_compute_pipeline_state(&self.p_embed_batch);
        enc.set_buffer(0, Some(&self.weights_buf), self.token_embd_off);
        enc.set_buffer(1, Some(&self.signs_hidden_buf), 0);
        enc.set_buffer(2, Some(&self.token_ids_buf), 0);
        enc.set_buffer(3, Some(&self.x_batch), 0);
        Self::set_u32(enc, 4, hidden as u32);
        enc.dispatch_thread_groups(
            MTLSize::new((hidden / 1024) as u64, batch as u64, 1),
            MTLSize::new(256, 1, 1),
        );

        // 2) 64 Hybrid Layers (48 GDN + 16 Full Gated Attention)
        for layer in &self.layers {
            match &layer.attn {
                AttnOffsets::Recurrent {
                    attn_qkv,
                    attn_gate,
                    ssm_alpha,
                    ssm_beta,
                    ssm_a,
                    ssm_dt_bias,
                    ssm_conv1d,
                    ssm_norm,
                    ssm_out,
                    recr_idx,
                } => {
                    // Batched RMSNorm + Hadamard-5120 + PTQ1 Prep (writes x_norm_batch for alpha/beta)
                    self.encode_rmsnorm_hadamard_prep_batch(enc, layer.attn_norm, true, batch);

                    // Batched PTQ1_0 GEMMs for QKV (10240) and Z Gate (6144)
                    self.encode_gemm_batch(enc, *attn_qkv, &self.qkv_batch, hidden, conv_ch, batch, false);
                    self.encode_gemm_batch(enc, *attn_gate, &self.z_batch, hidden, d_inner, batch, false);

                    // Batched Alpha / Beta projection
                    enc.set_compute_pipeline_state(&self.p_gdn_alpha_beta_batch);
                    enc.set_buffer(0, Some(&self.x_norm_batch), 0);
                    enc.set_buffer(1, Some(&self.weights_buf), *ssm_alpha);
                    enc.set_buffer(2, Some(&self.weights_buf), *ssm_beta);
                    enc.set_buffer(3, Some(&self.weights_buf), *ssm_dt_bias);
                    enc.set_buffer(4, Some(&self.weights_buf), *ssm_a);
                    enc.set_buffer(5, Some(&self.decay_batch), 0);
                    enc.set_buffer(6, Some(&self.beta_batch), 0);
                    Self::set_u32(enc, 7, hidden as u32);
                    Self::set_u32(enc, 8, n_v as u32);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n_v as u64, batch as u64, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    // Batched Causal Conv1D (k=4) + SiLU + Q/K L2-Norm (register-resident state)
                    let conv_off = self.conv_layer_off(*recr_idx);
                    enc.set_compute_pipeline_state(&self.p_gdn_conv1d_l2_batch);
                    enc.set_buffer(0, Some(&self.qkv_batch), 0);
                    enc.set_buffer(1, Some(&self.weights_buf), *ssm_conv1d);
                    enc.set_buffer(2, Some(&self.conv_states_buf), conv_off);
                    enc.set_buffer(3, Some(&self.conv_silu_batch), 0);
                    Self::set_u32(enc, 4, (conv_ch / 4) as u32);
                    Self::set_u32(enc, 5, (2 * n_k) as u32);
                    Self::set_u32(enc, 6, batch as u32);
                    Self::set_f32(enc, 7, eps);
                    enc.dispatch_thread_groups(
                        MTLSize::new((conv_ch / s_dim) as u64, 1, 1),
                        MTLSize::new(32, 1, 1),
                    );

                    // Batched GDN Recurrent State Update (register-resident S[h] across all B tokens)
                    let ssm_off = self.ssm_layer_off(*recr_idx);
                    enc.set_compute_pipeline_state(&self.p_gdn_step_batch);
                    enc.set_buffer(0, Some(&self.conv_silu_batch), 0);
                    enc.set_buffer(1, Some(&self.decay_batch), 0);
                    enc.set_buffer(2, Some(&self.beta_batch), 0);
                    enc.set_buffer(3, Some(&self.ssm_states_buf), ssm_off);
                    enc.set_buffer(4, Some(&self.gdn_out_batch), 0);
                    Self::set_u32(enc, 5, n_k as u32);
                    Self::set_u32(enc, 6, n_v as u32);
                    Self::set_u32(enc, 7, (conv_ch / 4) as u32);
                    Self::set_u32(enc, 8, batch as u32);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n_v as u64, 4, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    // Batched GDN Per-Head Gated RMSNorm + Tiled->Grouped Perm
                    enc.set_compute_pipeline_state(&self.p_gdn_norm_gated_perm_batch);
                    enc.set_buffer(0, Some(&self.gdn_out_batch), 0);
                    enc.set_buffer(1, Some(&self.z_batch), 0);
                    enc.set_buffer(2, Some(&self.weights_buf), *ssm_norm);
                    enc.set_buffer(3, Some(&self.norm_gated_batch), 0);
                    Self::set_u32(enc, 4, n_k as u32);
                    Self::set_u32(enc, 5, n_v as u32);
                    Self::set_u32(enc, 6, rep as u32);
                    Self::set_f32(enc, 7, eps);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n_v as u64, batch as u64, 1),
                        MTLSize::new(32, 1, 1),
                    );

                    // Hadamard-6144 + ssm_out PTQ1_0 GEMM + residual add into x_batch
                    self.encode_hadamard_prep_batch(
                        enc,
                        &self.norm_gated_batch,
                        &self.signs_inner_buf,
                        d_inner,
                        batch,
                    );
                    self.encode_gemm_batch(enc, *ssm_out, &self.x_batch, d_inner, hidden, batch, true);
                }

                AttnOffsets::FullAttn {
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_q_norm,
                    attn_k_norm,
                    attn_output,
                    attn_idx,
                } => {
                    let q_full = q_dim * 2; // 12288

                    // Batched RMSNorm + Hadamard-5120 + PTQ1 Prep
                    self.encode_rmsnorm_hadamard_prep_batch(enc, layer.attn_norm, false, batch);

                    // Batched Q(interleaved+gate), K, V PTQ1_0 GEMMs
                    self.encode_gemm_batch(enc, *attn_q, &self.qkv_batch, hidden, q_full, batch, false);
                    self.encode_gemm_batch(enc, *attn_k, &self.k_batch, hidden, kv_dim, batch, false);
                    self.encode_gemm_batch(enc, *attn_v, &self.v_batch, hidden, kv_dim, batch, false);

                    // Batched Q-split + QK-Norm + Partial NeoX RoPE (0..64) + Q8_0 KV Cache Append
                    let kv_off = *attn_idx as u64 * self.layer_kv_stride_bytes;
                    let sc_off = *attn_idx as u64 * self.layer_scale_stride_bytes;
                    enc.set_compute_pipeline_state(&self.p_full_qk_rope_kv_batch);
                    enc.set_buffer(0, Some(&self.qkv_batch), 0);
                    enc.set_buffer(1, Some(&self.k_batch), 0);
                    enc.set_buffer(2, Some(&self.v_batch), 0);
                    enc.set_buffer(3, Some(&self.weights_buf), *attn_q_norm);
                    enc.set_buffer(4, Some(&self.weights_buf), *attn_k_norm);
                    enc.set_buffer(5, Some(&self.rope_freqs_buf), 0);
                    enc.set_buffer(6, Some(&self.z_batch), 0);
                    enc.set_buffer(7, Some(&self.gate_batch), 0);
                    enc.set_buffer(8, Some(&self.k_cache_buf), kv_off);
                    enc.set_buffer(9, Some(&self.v_cache_buf), kv_off);
                    enc.set_buffer(10, Some(&self.k_scales_buf), sc_off);
                    enc.set_buffer(11, Some(&self.v_scales_buf), sc_off);
                    Self::set_u32(enc, 12, start_pos as u32);
                    Self::set_u32(enc, 13, n_heads as u32);
                    Self::set_u32(enc, 14, n_kv_heads as u32);
                    Self::set_u32(enc, 15, kv_dim as u32);
                    Self::set_f32(enc, 16, eps);
                    enc.dispatch_thread_groups(
                        MTLSize::new((n_heads + n_kv_heads) as u64, batch as u64, 1),
                        MTLSize::new(64, 1, 1),
                    );

                    // Batched Causal GQA Prefill (24:4, hd=256, Q8_0 KV) + Sigmoid Gate -> norm_gated_batch
                    enc.set_compute_pipeline_state(&self.p_full_attn_prefill);
                    enc.set_buffer(0, Some(&self.z_batch), 0);
                    enc.set_buffer(1, Some(&self.gate_batch), 0);
                    enc.set_buffer(2, Some(&self.k_cache_buf), kv_off);
                    enc.set_buffer(3, Some(&self.v_cache_buf), kv_off);
                    enc.set_buffer(4, Some(&self.k_scales_buf), sc_off);
                    enc.set_buffer(5, Some(&self.v_scales_buf), sc_off);
                    enc.set_buffer(6, Some(&self.norm_gated_batch), 0);
                    Self::set_u32(enc, 7, start_pos as u32);
                    Self::set_u32(enc, 8, n_heads as u32);
                    Self::set_u32(enc, 9, n_kv_heads as u32);
                    Self::set_u32(enc, 10, (kv_dim / 4) as u32);
                    Self::set_u32(enc, 11, gqa_ratio as u32);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n_heads as u64, batch as u64, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    // Hadamard-6144 + attn_output PTQ1_0 GEMM + residual add into x_batch
                    self.encode_hadamard_prep_batch(
                        enc,
                        &self.norm_gated_batch,
                        &self.signs_inner_buf,
                        q_dim,
                        batch,
                    );
                    self.encode_gemm_batch(enc, *attn_output, &self.x_batch, q_dim, hidden, batch, true);
                }
            }

            // Batched Post-Attention RMSNorm + Hadamard-5120 -> Gate & Up GEMM -> SwiGLU -> Hadamard-17408 -> Down GEMM
            self.encode_rmsnorm_hadamard_prep_batch(enc, layer.post_attn_norm, false, batch);
            self.encode_gemm_batch(enc, layer.ffn_gate, &self.ffn_gate_batch, hidden, inter, batch, false);
            self.encode_gemm_batch(enc, layer.ffn_up, &self.ffn_up_batch, hidden, inter, batch, false);

            let total_inter = batch * inter;
            enc.set_compute_pipeline_state(&self.p_swiglu_batch);
            enc.set_buffer(0, Some(&self.ffn_gate_batch), 0);
            enc.set_buffer(1, Some(&self.ffn_up_batch), 0);
            Self::set_u32(enc, 2, total_inter as u32);
            enc.dispatch_thread_groups(
                MTLSize::new(total_inter.div_ceil(256) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );

            self.encode_hadamard_prep_batch(
                enc,
                &self.ffn_gate_batch,
                &self.signs_inter_buf,
                inter,
                batch,
            );
            self.encode_gemm_batch(enc, layer.ffn_down, &self.x_batch, inter, hidden, batch, true);
        }

        // 3) Final RMSNorm + LM Head + optional MTP KV-only prefill catch-up
        if let Some(mtp) = &self.mtp {
            // Compute post-output_norm `h_nextn` for all `batch` tokens -> `x_norm_batch` (and `act_batch`)
            self.encode_rmsnorm_hadamard_prep_batch(enc, self.output_norm_off, true, batch);
            if compute_logits {
                let act_stride_bytes = (hidden / 128) * 8 * PTQ1_LANE_ACT_BYTES;
                let last_act_off = ((batch - 1) * act_stride_bytes) as u64;
                enc.set_compute_pipeline_state(&self.p_gemv);
                enc.set_buffer(0, Some(&self.weights_buf), self.output_weight_off);
                enc.set_buffer(1, Some(&self.act_batch), last_act_off);
                enc.set_buffer(2, Some(&self.logits_buf), 0);
                Self::set_u32(enc, 3, hidden as u32);
                Self::set_u32(enc, 4, self.cfg.vocab_size as u32);
                Self::set_u32(enc, 5, 0);
                enc.dispatch_thread_groups(
                    MTLSize::new(self.cfg.vocab_size.div_ceil(16) as u64, 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            }
            // KV-only MTP catch-up for this chunk (shift_h = true: tok[0] pairs with pending_h)
            self.encode_mtp_kv_only(
                enc,
                mtp,
                &self.token_ids_buf,
                &self.x_norm_batch,
                true,
                batch,
                start_pos,
            );
        } else if compute_logits {
            let last_x_off = ((batch - 1) * hidden * 4) as u64;
            self.encode_rmsnorm_hadamard_prep_from(
                enc,
                &self.x_batch,
                last_x_off,
                self.output_norm_off,
                false,
            );
            self.encode_gemv(
                enc,
                self.output_weight_off,
                &self.logits_buf,
                hidden,
                self.cfg.vocab_size,
                false,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_mtp_kv_only(
        &self,
        enc: &ComputeCommandEncoderRef,
        mtp: &MtpRuntime,
        tok_ids_buf: &Buffer,
        h_in_buf: &Buffer,
        shift_h: bool,
        batch: usize,
        start_pos: usize,
    ) {
        let hidden = self.cfg.hidden_size; // 5120
        let n_kv_heads = self.cfg.n_kv_heads; // 4
        let kv_dim = n_kv_heads * self.cfg.head_dim; // 1024
        let eps = self.cfg.rms_norm_eps;

        // 1) Embed tokens into `self.x_batch` (reusable scratch after trunk finishes)
        enc.set_compute_pipeline_state(&self.p_embed_batch);
        enc.set_buffer(0, Some(&self.weights_buf), self.token_embd_off);
        enc.set_buffer(1, Some(&self.signs_hidden_buf), 0);
        enc.set_buffer(2, Some(tok_ids_buf), 0);
        enc.set_buffer(3, Some(&self.x_batch), 0);
        Self::set_u32(enc, 4, hidden as u32);
        enc.dispatch_thread_groups(
            MTLSize::new((hidden / 1024) as u64, batch as u64, 1),
            MTLSize::new(256, 1, 1),
        );

        // 2) [RMSNorm(e, enorm), RMSNorm(h, hnorm)] -> mtp.concat_buf
        enc.set_compute_pipeline_state(&self.p_mtp_enorm_hnorm_concat);
        enc.set_buffer(0, Some(&self.x_batch), 0);
        enc.set_buffer(1, Some(h_in_buf), 0);
        enc.set_buffer(2, Some(&mtp.pending_h_buf), 0);
        enc.set_buffer(3, Some(&self.weights_buf), mtp.offsets.enorm);
        enc.set_buffer(4, Some(&self.weights_buf), mtp.offsets.hnorm);
        enc.set_buffer(5, Some(&mtp.concat_buf), 0);
        Self::set_u32(enc, 6, hidden as u32);
        Self::set_f32(enc, 7, eps);
        Self::set_u32(enc, 8, if shift_h { 1 } else { 0 });
        enc.dispatch_thread_groups(
            MTLSize::new(2, batch as u64, 1),
            MTLSize::new(256, 1, 1),
        );

        // 3) eh_proj (Q4_0, 10240 -> 5120) -> mtp.x_buf
        self.encode_gemv_q4_0(
            enc,
            mtp.offsets.eh_proj,
            &mtp.concat_buf,
            &mtp.x_buf,
            hidden * 2,
            hidden,
            batch,
            false,
        );

        // 4) attn_norm (f32) -> mtp.x_norm_buf
        self.encode_rmsnorm_mtp(
            enc,
            &mtp.x_buf,
            mtp.offsets.attn_norm,
            &mtp.x_norm_buf,
            hidden,
            batch,
        );

        // 5) K & V projections (Q4_0, 5120 -> 1024 each; skips Q/attn/FFN/head!)
        self.encode_gemv_q4_0(
            enc,
            mtp.offsets.attn_k,
            &mtp.x_norm_buf,
            &self.k_batch,
            hidden,
            kv_dim,
            batch,
            false,
        );
        self.encode_gemv_q4_0(
            enc,
            mtp.offsets.attn_v,
            &mtp.x_norm_buf,
            &self.v_batch,
            hidden,
            kv_dim,
            batch,
            false,
        );

        // 6) K-Norm + Partial NeoX RoPE + Q8_0 KV Cache Append into blk.64 cache
        enc.set_compute_pipeline_state(&self.p_full_kv_rope_q8_batch);
        enc.set_buffer(0, Some(&self.k_batch), 0);
        enc.set_buffer(1, Some(&self.v_batch), 0);
        enc.set_buffer(2, Some(&self.weights_buf), mtp.offsets.attn_k_norm);
        enc.set_buffer(3, Some(&self.rope_freqs_buf), 0);
        enc.set_buffer(4, Some(&mtp.k_cache_buf), 0);
        enc.set_buffer(5, Some(&mtp.v_cache_buf), 0);
        enc.set_buffer(6, Some(&mtp.k_scales_buf), 0);
        enc.set_buffer(7, Some(&mtp.v_scales_buf), 0);
        Self::set_u32(enc, 8, start_pos as u32);
        Self::set_u32(enc, 9, n_kv_heads as u32);
        Self::set_u32(enc, 10, kv_dim as u32);
        Self::set_f32(enc, 11, eps);
        enc.dispatch_thread_groups(
            MTLSize::new(n_kv_heads as u64, batch as u64, 1),
            MTLSize::new(64, 1, 1),
        );
    }

    fn encode_mtp_draft_chain(
        &self,
        enc: &ComputeCommandEncoderRef,
        mtp: &MtpRuntime,
        k: usize,
        anchor_pos: usize,
    ) {
        let hidden = self.cfg.hidden_size; // 5120
        let inter = self.cfg.intermediate_size; // 17408
        let n_heads = self.cfg.n_heads; // 24
        let n_kv_heads = self.cfg.n_kv_heads; // 4
        let head_dim = self.cfg.head_dim; // 256
        let q_dim = n_heads * head_dim; // 6144
        let q_full = q_dim * 2; // 12288
        let kv_dim = n_kv_heads * head_dim; // 1024
        let gqa_ratio = n_heads / n_kv_heads; // 6
        let eps = self.cfg.rms_norm_eps;

        // Deferred KV-only catch-up for previously accepted draft tokens (0..=K rows)
        if mtp.catchup_count > 0 {
            self.encode_mtp_kv_only(
                enc,
                mtp,
                &mtp.catchup_tokens_buf,
                &mtp.catchup_h_buf,
                false,
                mtp.catchup_count,
                mtp.catchup_pos,
            );
        }

        for step in 0..k {
            let step_pos = anchor_pos + step;
            let (h_src, h_dst) = if step % 2 == 0 {
                (&mtp.h_curr_buf, &mtp.h_next_buf)
            } else {
                (&mtp.h_next_buf, &mtp.h_curr_buf)
            };

            // 1) Indirect embed(draft_tokens_buf[step]) -> mtp.e_buf
            enc.set_compute_pipeline_state(&self.p_embed_indirect);
            enc.set_buffer(0, Some(&self.weights_buf), self.token_embd_off);
            enc.set_buffer(1, Some(&self.signs_hidden_buf), 0);
            enc.set_buffer(2, Some(&mtp.draft_tokens_buf), 0);
            enc.set_buffer(3, Some(&mtp.e_buf), 0);
            Self::set_u32(enc, 4, step as u32);
            Self::set_u32(enc, 5, hidden as u32);
            enc.dispatch_thread_groups(
                MTLSize::new((hidden / 1024) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );

            // 2) [RMSNorm(e, enorm), RMSNorm(h_src, hnorm)] -> mtp.concat_buf
            enc.set_compute_pipeline_state(&self.p_mtp_enorm_hnorm_concat);
            enc.set_buffer(0, Some(&mtp.e_buf), 0);
            enc.set_buffer(1, Some(h_src), 0);
            enc.set_buffer(2, Some(h_src), 0);
            enc.set_buffer(3, Some(&self.weights_buf), mtp.offsets.enorm);
            enc.set_buffer(4, Some(&self.weights_buf), mtp.offsets.hnorm);
            enc.set_buffer(5, Some(&mtp.concat_buf), 0);
            Self::set_u32(enc, 6, hidden as u32);
            Self::set_f32(enc, 7, eps);
            Self::set_u32(enc, 8, 0);
            enc.dispatch_thread_groups(MTLSize::new(2, 1, 1), MTLSize::new(256, 1, 1));

            // 3) eh_proj (Q4_0, 10240 -> 5120) -> mtp.x_buf
            self.encode_gemv_q4_0(
                enc,
                mtp.offsets.eh_proj,
                &mtp.concat_buf,
                &mtp.x_buf,
                hidden * 2,
                hidden,
                1,
                false,
            );

            // 4) attn_norm -> mtp.x_norm_buf
            self.encode_rmsnorm_mtp(
                enc,
                &mtp.x_buf,
                mtp.offsets.attn_norm,
                &mtp.x_norm_buf,
                hidden,
                1,
            );

            // 5) Fused Q(interleaved+gate) + K + V (Q4_0) in ONE dispatch!
            enc.set_compute_pipeline_state(&self.p_gemv_q4_0_full_qkv);
            enc.set_buffer(0, Some(&self.weights_buf), mtp.offsets.attn_q);
            enc.set_buffer(1, Some(&self.weights_buf), mtp.offsets.attn_k);
            enc.set_buffer(2, Some(&self.weights_buf), mtp.offsets.attn_v);
            enc.set_buffer(3, Some(&mtp.x_norm_buf), 0);
            enc.set_buffer(4, Some(&self.qkv_buf), 0);
            enc.set_buffer(5, Some(&self.k_buf), 0);
            enc.set_buffer(6, Some(&self.v_buf), 0);
            Self::set_u32(enc, 7, hidden as u32);
            Self::set_u32(enc, 8, q_full as u32);
            Self::set_u32(enc, 9, kv_dim as u32);
            enc.dispatch_thread_groups(
                MTLSize::new((q_full + 2 * kv_dim).div_ceil(16) as u64, 1, 1),
                MTLSize::new(128, 1, 1),
            );

            // 6) Q-split + QK-Norm + Partial NeoX RoPE + Q8_0 KV Append (blk.64 cache)
            enc.set_compute_pipeline_state(&self.p_full_qk_rope_kv);
            enc.set_buffer(0, Some(&self.qkv_buf), 0);
            enc.set_buffer(1, Some(&self.k_buf), 0);
            enc.set_buffer(2, Some(&self.v_buf), 0);
            enc.set_buffer(3, Some(&self.weights_buf), mtp.offsets.attn_q_norm);
            enc.set_buffer(4, Some(&self.weights_buf), mtp.offsets.attn_k_norm);
            enc.set_buffer(5, Some(&self.rope_freqs_buf), 0);
            enc.set_buffer(6, Some(&self.z_buf), 0);
            enc.set_buffer(7, Some(&self.gate_buf), 0);
            enc.set_buffer(8, Some(&mtp.k_cache_buf), 0);
            enc.set_buffer(9, Some(&mtp.v_cache_buf), 0);
            enc.set_buffer(10, Some(&mtp.k_scales_buf), 0);
            enc.set_buffer(11, Some(&mtp.v_scales_buf), 0);
            Self::set_u32(enc, 12, step_pos as u32);
            Self::set_u32(enc, 13, n_heads as u32);
            Self::set_u32(enc, 14, n_kv_heads as u32);
            Self::set_u32(enc, 15, kv_dim as u32);
            Self::set_f32(enc, 16, eps);
            enc.dispatch_thread_groups(
                MTLSize::new((n_heads + n_kv_heads) as u64, 1, 1),
                MTLSize::new(64, 1, 1),
            );

            // 7) GQA Decode (blk.64 cache) + Sigmoid Gate -> norm_gated_buf
            enc.set_compute_pipeline_state(&self.p_full_attn_decode);
            enc.set_buffer(0, Some(&self.z_buf), 0);
            enc.set_buffer(1, Some(&self.gate_buf), 0);
            enc.set_buffer(2, Some(&mtp.k_cache_buf), 0);
            enc.set_buffer(3, Some(&mtp.v_cache_buf), 0);
            enc.set_buffer(4, Some(&mtp.k_scales_buf), 0);
            enc.set_buffer(5, Some(&mtp.v_scales_buf), 0);
            enc.set_buffer(6, Some(&self.norm_gated_buf), 0);
            Self::set_u32(enc, 7, (step_pos + 1) as u32);
            Self::set_u32(enc, 8, n_kv_heads as u32);
            Self::set_u32(enc, 9, (kv_dim / 4) as u32);
            Self::set_u32(enc, 10, gqa_ratio as u32);
            enc.dispatch_thread_groups(
                MTLSize::new(n_heads as u64, 1, 1),
                MTLSize::new(128, 1, 1),
            );

            // 8) attn_output (Q4_0) + residual add into mtp.x_buf
            self.encode_gemv_q4_0(
                enc,
                mtp.offsets.attn_output,
                &self.norm_gated_buf,
                &mtp.x_buf,
                q_dim,
                hidden,
                1,
                true,
            );

            // 9) post_attention_norm -> mtp.x_norm_buf
            self.encode_rmsnorm_mtp(
                enc,
                &mtp.x_buf,
                mtp.offsets.post_attn_norm,
                &mtp.x_norm_buf,
                hidden,
                1,
            );

            // 10-12) Fused Gate+Up+SwiGLU (Q4_0) + Down + residual add into mtp.x_buf
            enc.set_compute_pipeline_state(&self.p_gemv_q4_0_swiglu);
            enc.set_buffer(0, Some(&self.weights_buf), mtp.offsets.ffn_gate);
            enc.set_buffer(1, Some(&self.weights_buf), mtp.offsets.ffn_up);
            enc.set_buffer(2, Some(&mtp.x_norm_buf), 0);
            enc.set_buffer(3, Some(&self.ffn_gate_batch), 0);
            Self::set_u32(enc, 4, hidden as u32);
            Self::set_u32(enc, 5, inter as u32);
            enc.dispatch_thread_groups(
                MTLSize::new(inter.div_ceil(8) as u64, 1, 1),
                MTLSize::new(128, 1, 1),
            );
            self.encode_gemv_q4_0(
                enc,
                mtp.offsets.ffn_down,
                &self.ffn_gate_batch,
                &mtp.x_buf,
                inter,
                hidden,
                1,
                true,
            );

            // 13) shared_head_norm + Hadamard-5120 -> writes `h_dst` (for next draft step) & `act_buf`
            self.encode_rmsnorm_hadamard_prep_ext(
                enc,
                &mtp.x_buf,
                0,
                mtp.offsets.shared_head_norm,
                h_dst,
                true,
            );

            // 14) Shared LM head (PTQ1_0) -> logits_buf
            self.encode_gemv(
                enc,
                self.output_weight_off,
                &self.logits_buf,
                hidden,
                self.cfg.vocab_size,
                false,
            );

            // 15) GPU Argmax -> mtp.draft_tokens_buf[step + 1]
            enc.set_compute_pipeline_state(&self.p_argmax_stage1);
            enc.set_buffer(0, Some(&self.logits_buf), 0);
            enc.set_buffer(1, Some(&mtp.argmax_vals_buf), 0);
            enc.set_buffer(2, Some(&mtp.argmax_ids_buf), 0);
            Self::set_u32(enc, 3, self.cfg.vocab_size as u32);
            enc.dispatch_thread_groups(MTLSize::new(256, 1, 1), MTLSize::new(256, 1, 1));

            enc.set_compute_pipeline_state(&self.p_argmax_stage2);
            enc.set_buffer(0, Some(&mtp.argmax_vals_buf), 0);
            enc.set_buffer(1, Some(&mtp.argmax_ids_buf), 0);
            enc.set_buffer(2, Some(&mtp.draft_tokens_buf), 0);
            Self::set_u32(enc, 3, (step + 1) as u32);
            enc.dispatch_thread_groups(MTLSize::new(1, 1, 1), MTLSize::new(256, 1, 1));
        }
    }

    fn encode_verify_trunk(
        &self,
        enc: &ComputeCommandEncoderRef,
        mtp: &MtpRuntime,
        batch: usize,
        start_pos: usize,
    ) {
        let hidden = self.cfg.hidden_size; // 5120
        let inter = self.cfg.intermediate_size; // 17408
        let d_inner = self.cfg.ssm_inner_size; // 6144
        let n_k = self.cfg.ssm_group_count; // 16
        let n_v = self.cfg.ssm_dt_rank; // 48
        let s_dim = self.cfg.ssm_state_size; // 128
        let conv_ch = d_inner + 2 * n_k * s_dim; // 10240
        let rep = n_v / n_k; // 3

        let n_heads = self.cfg.n_heads; // 24
        let n_kv_heads = self.cfg.n_kv_heads; // 4
        let head_dim = self.cfg.head_dim; // 256
        let q_dim = n_heads * head_dim; // 6144
        let kv_dim = n_kv_heads * head_dim; // 1024
        let gqa_ratio = n_heads / n_kv_heads; // 6
        let eps = self.cfg.rms_norm_eps;

        let conv_snap_stride4 = (self.conv_snap_stride_bytes / 16) as u32;
        let ssm_snap_stride4 = (self.ssm_snap_stride_bytes / 8) as u32;

        // 1) Batched embed of [anchor, d_1, ..., d_K] directly from GPU `mtp.draft_tokens_buf`
        enc.set_compute_pipeline_state(&self.p_embed_batch);
        enc.set_buffer(0, Some(&self.weights_buf), self.token_embd_off);
        enc.set_buffer(1, Some(&self.signs_hidden_buf), 0);
        enc.set_buffer(2, Some(&mtp.draft_tokens_buf), 0);
        enc.set_buffer(3, Some(&self.x_batch), 0);
        Self::set_u32(enc, 4, hidden as u32);
        enc.dispatch_thread_groups(
            MTLSize::new((hidden / 1024) as u64, batch as u64, 1),
            MTLSize::new(256, 1, 1),
        );

        // 2) 64 Hybrid Trunk Layers using small-batch `gemv_ptq1_0_verify` + ring-slot GDN snapshots
        for layer in &self.layers {
            match &layer.attn {
                AttnOffsets::Recurrent {
                    attn_qkv,
                    attn_gate,
                    ssm_alpha,
                    ssm_beta,
                    ssm_a,
                    ssm_dt_bias,
                    ssm_conv1d,
                    ssm_norm,
                    ssm_out,
                    recr_idx,
                } => {
                    self.encode_rmsnorm_hadamard_prep_batch(enc, layer.attn_norm, true, batch);
                    let qkvz_tgs = (conv_ch + d_inner).div_ceil(16);
                    let pipe = if batch == self.verify_b_spec && self.verify_b_spec >= 2 {
                        &self.p_gemv_gdn_qkvz_ab_verify
                    } else {
                        &self.p_gemv_gdn_qkvz_ab_verify_generic
                    };
                    enc.set_compute_pipeline_state(pipe);
                    enc.set_buffer(0, Some(&self.weights_buf), *attn_qkv);
                    enc.set_buffer(1, Some(&self.weights_buf), *attn_gate);
                    enc.set_buffer(2, Some(&self.act_batch), 0);
                    enc.set_buffer(3, Some(&self.qkv_batch), 0);
                    enc.set_buffer(4, Some(&self.z_batch), 0);
                    enc.set_buffer(5, Some(&self.x_norm_batch), 0);
                    enc.set_buffer(6, Some(&self.weights_buf), *ssm_alpha);
                    enc.set_buffer(7, Some(&self.weights_buf), *ssm_beta);
                    enc.set_buffer(8, Some(&self.weights_buf), *ssm_dt_bias);
                    enc.set_buffer(9, Some(&self.weights_buf), *ssm_a);
                    enc.set_buffer(10, Some(&self.decay_batch), 0);
                    enc.set_buffer(11, Some(&self.beta_batch), 0);
                    Self::set_u32(enc, 12, hidden as u32);
                    Self::set_u32(enc, 13, conv_ch as u32);
                    Self::set_u32(enc, 14, d_inner as u32);
                    Self::set_u32(enc, 15, n_v as u32);
                    Self::set_u32(enc, 16, qkvz_tgs as u32);
                    Self::set_u32(enc, 17, batch as u32);
                    enc.dispatch_thread_groups(
                        MTLSize::new((qkvz_tgs + n_v) as u64, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    // Ring-slot Conv1D snapshot verify
                    let conv_base = *recr_idx as u64 * self.conv_state_stride_bytes;
                    enc.set_compute_pipeline_state(&self.p_gdn_conv1d_l2_verify);
                    enc.set_buffer(0, Some(&self.qkv_batch), 0);
                    enc.set_buffer(1, Some(&self.weights_buf), *ssm_conv1d);
                    enc.set_buffer(2, Some(&self.conv_states_buf), conv_base);
                    enc.set_buffer(3, Some(&self.conv_silu_batch), 0);
                    Self::set_u32(enc, 4, (conv_ch / 4) as u32);
                    Self::set_u32(enc, 5, (2 * n_k) as u32);
                    Self::set_u32(enc, 6, batch as u32);
                    Self::set_f32(enc, 7, eps);
                    Self::set_u32(enc, 8, conv_snap_stride4);
                    Self::set_u32(enc, 9, self.gdn_active_slot as u32);
                    Self::set_u32(enc, 10, self.gdn_num_slots as u32);
                    enc.dispatch_thread_groups(
                        MTLSize::new((conv_ch / s_dim) as u64, 1, 1),
                        MTLSize::new(32, 1, 1),
                    );

                    // Ring-slot SSM state snapshot verify
                    let ssm_base = *recr_idx as u64 * self.ssm_state_stride_bytes;
                    enc.set_compute_pipeline_state(&self.p_gdn_step_verify);
                    enc.set_buffer(0, Some(&self.conv_silu_batch), 0);
                    enc.set_buffer(1, Some(&self.decay_batch), 0);
                    enc.set_buffer(2, Some(&self.beta_batch), 0);
                    enc.set_buffer(3, Some(&self.ssm_states_buf), ssm_base);
                    enc.set_buffer(4, Some(&self.gdn_out_batch), 0);
                    Self::set_u32(enc, 5, n_k as u32);
                    Self::set_u32(enc, 6, n_v as u32);
                    Self::set_u32(enc, 7, (conv_ch / 4) as u32);
                    Self::set_u32(enc, 8, batch as u32);
                    Self::set_u32(enc, 9, ssm_snap_stride4);
                    Self::set_u32(enc, 10, self.gdn_active_slot as u32);
                    Self::set_u32(enc, 11, self.gdn_num_slots as u32);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n_v as u64, 4, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    enc.set_compute_pipeline_state(&self.p_gdn_norm_gated_perm_batch);
                    enc.set_buffer(0, Some(&self.gdn_out_batch), 0);
                    enc.set_buffer(1, Some(&self.z_batch), 0);
                    enc.set_buffer(2, Some(&self.weights_buf), *ssm_norm);
                    enc.set_buffer(3, Some(&self.norm_gated_batch), 0);
                    Self::set_u32(enc, 4, n_k as u32);
                    Self::set_u32(enc, 5, n_v as u32);
                    Self::set_u32(enc, 6, rep as u32);
                    Self::set_f32(enc, 7, eps);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n_v as u64, batch as u64, 1),
                        MTLSize::new(32, 1, 1),
                    );

                    self.encode_hadamard_prep_batch(
                        enc,
                        &self.norm_gated_batch,
                        &self.signs_inner_buf,
                        d_inner,
                        batch,
                    );
                    self.encode_gemv_verify(enc, *ssm_out, &self.x_batch, d_inner, hidden, batch, true);
                }

                AttnOffsets::FullAttn {
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_q_norm,
                    attn_k_norm,
                    attn_output,
                    attn_idx,
                } => {
                    let q_full = q_dim * 2;
                    self.encode_rmsnorm_hadamard_prep_batch(enc, layer.attn_norm, false, batch);
                    let pipe = if batch == self.verify_b_spec && self.verify_b_spec >= 2 {
                        &self.p_gemv_full_qkv_verify
                    } else {
                        &self.p_gemv_full_qkv_verify_generic
                    };
                    enc.set_compute_pipeline_state(pipe);
                    enc.set_buffer(0, Some(&self.weights_buf), *attn_q);
                    enc.set_buffer(1, Some(&self.weights_buf), *attn_k);
                    enc.set_buffer(2, Some(&self.weights_buf), *attn_v);
                    enc.set_buffer(3, Some(&self.act_batch), 0);
                    enc.set_buffer(4, Some(&self.qkv_batch), 0);
                    enc.set_buffer(5, Some(&self.k_batch), 0);
                    enc.set_buffer(6, Some(&self.v_batch), 0);
                    Self::set_u32(enc, 7, hidden as u32);
                    Self::set_u32(enc, 8, q_full as u32);
                    Self::set_u32(enc, 9, kv_dim as u32);
                    Self::set_u32(enc, 10, batch as u32);
                    enc.dispatch_thread_groups(
                        MTLSize::new((q_full + 2 * kv_dim).div_ceil(16) as u64, 1, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    let kv_off = *attn_idx as u64 * self.layer_kv_stride_bytes;
                    let sc_off = *attn_idx as u64 * self.layer_scale_stride_bytes;
                    enc.set_compute_pipeline_state(&self.p_full_qk_rope_kv_batch);
                    enc.set_buffer(0, Some(&self.qkv_batch), 0);
                    enc.set_buffer(1, Some(&self.k_batch), 0);
                    enc.set_buffer(2, Some(&self.v_batch), 0);
                    enc.set_buffer(3, Some(&self.weights_buf), *attn_q_norm);
                    enc.set_buffer(4, Some(&self.weights_buf), *attn_k_norm);
                    enc.set_buffer(5, Some(&self.rope_freqs_buf), 0);
                    enc.set_buffer(6, Some(&self.z_batch), 0);
                    enc.set_buffer(7, Some(&self.gate_batch), 0);
                    enc.set_buffer(8, Some(&self.k_cache_buf), kv_off);
                    enc.set_buffer(9, Some(&self.v_cache_buf), kv_off);
                    enc.set_buffer(10, Some(&self.k_scales_buf), sc_off);
                    enc.set_buffer(11, Some(&self.v_scales_buf), sc_off);
                    Self::set_u32(enc, 12, start_pos as u32);
                    Self::set_u32(enc, 13, n_heads as u32);
                    Self::set_u32(enc, 14, n_kv_heads as u32);
                    Self::set_u32(enc, 15, kv_dim as u32);
                    Self::set_f32(enc, 16, eps);
                    enc.dispatch_thread_groups(
                        MTLSize::new((n_heads + n_kv_heads) as u64, batch as u64, 1),
                        MTLSize::new(64, 1, 1),
                    );

                    enc.set_compute_pipeline_state(&self.p_full_attn_prefill);
                    enc.set_buffer(0, Some(&self.z_batch), 0);
                    enc.set_buffer(1, Some(&self.gate_batch), 0);
                    enc.set_buffer(2, Some(&self.k_cache_buf), kv_off);
                    enc.set_buffer(3, Some(&self.v_cache_buf), kv_off);
                    enc.set_buffer(4, Some(&self.k_scales_buf), sc_off);
                    enc.set_buffer(5, Some(&self.v_scales_buf), sc_off);
                    enc.set_buffer(6, Some(&self.norm_gated_batch), 0);
                    Self::set_u32(enc, 7, start_pos as u32);
                    Self::set_u32(enc, 8, n_heads as u32);
                    Self::set_u32(enc, 9, n_kv_heads as u32);
                    Self::set_u32(enc, 10, (kv_dim / 4) as u32);
                    Self::set_u32(enc, 11, gqa_ratio as u32);
                    enc.dispatch_thread_groups(
                        MTLSize::new(n_heads as u64, batch as u64, 1),
                        MTLSize::new(128, 1, 1),
                    );

                    self.encode_hadamard_prep_batch(
                        enc,
                        &self.norm_gated_batch,
                        &self.signs_inner_buf,
                        q_dim,
                        batch,
                    );
                    self.encode_gemv_verify(enc, *attn_output, &self.x_batch, q_dim, hidden, batch, true);
                }
            }

            self.encode_rmsnorm_hadamard_prep_batch(enc, layer.post_attn_norm, false, batch);
            if batch == self.verify_b_spec && self.verify_b_spec >= 2 {
                enc.set_compute_pipeline_state(&self.p_gemv_swiglu_verify);
                enc.set_buffer(0, Some(&self.weights_buf), layer.ffn_gate);
                enc.set_buffer(1, Some(&self.weights_buf), layer.ffn_up);
                enc.set_buffer(2, Some(&self.act_batch), 0);
                enc.set_buffer(3, Some(&self.ffn_gate_batch), 0);
                Self::set_u32(enc, 4, hidden as u32);
                Self::set_u32(enc, 5, inter as u32);
                Self::set_u32(enc, 6, batch as u32);
                enc.dispatch_thread_groups(
                    MTLSize::new(inter.div_ceil(8) as u64, 1, 1),
                    MTLSize::new(128, 1, 1),
                );
            } else {
                self.encode_gemv_verify(enc, layer.ffn_gate, &self.ffn_gate_batch, hidden, inter, batch, false);
                self.encode_gemv_verify(enc, layer.ffn_up, &self.ffn_up_batch, hidden, inter, batch, false);

                let total_inter = batch * inter;
                enc.set_compute_pipeline_state(&self.p_swiglu_batch);
                enc.set_buffer(0, Some(&self.ffn_gate_batch), 0);
                enc.set_buffer(1, Some(&self.ffn_up_batch), 0);
                Self::set_u32(enc, 2, total_inter as u32);
                enc.dispatch_thread_groups(
                    MTLSize::new(total_inter.div_ceil(256) as u64, 1, 1),
                    MTLSize::new(256, 1, 1),
                );
            }

            self.encode_hadamard_prep_batch(
                enc,
                &self.ffn_gate_batch,
                &self.signs_inter_buf,
                inter,
                batch,
            );
            self.encode_gemv_verify(enc, layer.ffn_down, &self.x_batch, inter, hidden, batch, true);
        }

        // 3) Final RMSNorm (saves all B post-output_norm `h_nextn` rows in `x_norm_batch`!)
        //    + B-token LM Head (`gemv_ptq1_0_verify` reads `output.weight` ONCE -> `logits_verify_buf`)
        self.encode_rmsnorm_hadamard_prep_batch(enc, self.output_norm_off, true, batch);
        self.encode_gemv_verify(
            enc,
            self.output_weight_off,
            &mtp.logits_verify_buf,
            hidden,
            self.cfg.vocab_size,
            batch,
            false,
        );
    }

    pub fn forward(&mut self, token: u32, pos: usize) -> &[f32] {
        let hidden = self.cfg.hidden_size;
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        if let Some(mtp) = &self.mtp {
            if mtp.catchup_count > 0 {
                self.encode_mtp_kv_only(
                    enc,
                    mtp,
                    &mtp.catchup_tokens_buf,
                    &mtp.catchup_h_buf,
                    false,
                    mtp.catchup_count,
                    mtp.catchup_pos,
                );
            }
        }
        self.encode_token(enc, token, pos, true);
        if let Some(mtp) = &self.mtp {
            unsafe {
                *(self.token_ids_buf.contents() as *mut u32) = token;
            }
            self.encode_mtp_kv_only(
                enc,
                mtp,
                &self.token_ids_buf,
                &self.x_norm_buf,
                true,
                1,
                pos,
            );
        }
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        if let Some(mtp) = &mut self.mtp {
            mtp.catchup_count = 0;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.x_norm_buf.contents() as *const f32,
                    mtp.pending_h_buf.contents() as *mut f32,
                    hidden,
                );
            }
        }

        unsafe {
            std::slice::from_raw_parts(
                self.logits_buf.contents() as *const f32,
                self.cfg.vocab_size,
            )
        }
    }

    pub fn prefill_from(&mut self, tokens: &[u32], start_pos: usize) -> &[f32] {
        self.prefill_from_inner(tokens, start_pos, true);
        unsafe {
            std::slice::from_raw_parts(
                self.logits_buf.contents() as *const f32,
                self.cfg.vocab_size,
            )
        }
    }

    /// Prefill a prompt prefix without computing the final LM head logits (for checkpointing).
    pub fn prefill_prefix_no_logits(&mut self, tokens: &[u32], start_pos: usize) {
        if !tokens.is_empty() {
            self.prefill_from_inner(tokens, start_pos, false);
        }
    }

    fn prefill_from_inner(&mut self, tokens: &[u32], start_pos: usize, compute_final_logits: bool) {
        assert!(!tokens.is_empty());
        let hidden = self.cfg.hidden_size;

        if start_pos == 0 {
            if let Some(mtp) = &mut self.mtp {
                unsafe {
                    std::ptr::write_bytes(mtp.pending_h_buf.contents() as *mut u8, 0, hidden * 4);
                }
                mtp.catchup_count = 0;
            }
        } else if let Some(mtp) = &mut self.mtp {
            if mtp.catchup_count > 0 {
                let count = mtp.catchup_count;
                let cpos = mtp.catchup_pos;
                let cmd = self.queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                if let Some(m) = &self.mtp {
                    self.encode_mtp_kv_only(
                        enc,
                        m,
                        &m.catchup_tokens_buf,
                        &m.catchup_h_buf,
                        false,
                        count,
                        cpos,
                    );
                }
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                if let Some(m) = &mut self.mtp {
                    m.catchup_count = 0;
                }
            }
        }

        if tokens.len() == 1 && compute_final_logits {
            let _ = self.forward(tokens[0], start_pos);
            return;
        }

        let total = tokens.len();
        let mut idx = 0usize;
        while idx < total {
            let end = (idx + PREFILL_CHUNK).min(total);
            let chunk = &tokens[idx..end];
            let want_logits = compute_final_logits && end == total;
            let pos = start_pos + idx;

            if chunk.len() <= 14 {
                // Small tail/prompt fast path: avoid paying a full BN=64 MMA tile (~750 ms)
                // for <= 14 tokens (e.g. 6-token post-checkpoint `<think>` suffix or short chat turns).
                for (j, &tok) in chunk.iter().enumerate() {
                    let t_pos = pos + j;
                    let t_logits = want_logits && j + 1 == chunk.len();
                    let cmd = self.queue.new_command_buffer();
                    let enc = cmd.new_compute_command_encoder();
                    self.encode_token(enc, tok, t_pos, t_logits);
                    if let Some(mtp) = &self.mtp {
                        unsafe {
                            *(self.token_ids_buf.contents() as *mut u32) = tok;
                        }
                        self.encode_mtp_kv_only(
                            enc,
                            mtp,
                            &self.token_ids_buf,
                            &self.x_norm_buf,
                            true,
                            1,
                            t_pos,
                        );
                    }
                    enc.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                    if let Some(mtp) = &mut self.mtp {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                self.x_norm_buf.contents() as *const f32,
                                mtp.pending_h_buf.contents() as *mut f32,
                                hidden,
                            );
                        }
                    }
                }
            } else {
                let cmd = self.queue.new_command_buffer();
                let enc = cmd.new_compute_command_encoder();
                unsafe {
                    let dst = self.token_ids_buf.contents() as *mut u32;
                    std::ptr::copy_nonoverlapping(chunk.as_ptr(), dst, chunk.len());
                }
                self.encode_prefill_chunk(enc, chunk.len(), pos, want_logits);
                enc.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();

                // Update `mtp.pending_h_buf` to the last token's post-output_norm hidden state
                if let Some(mtp) = &mut self.mtp {
                    unsafe {
                        let src = (self.x_norm_batch.contents() as *const f32)
                            .add((chunk.len() - 1) * hidden);
                        std::ptr::copy_nonoverlapping(
                            src,
                            mtp.pending_h_buf.contents() as *mut f32,
                            hidden,
                        );
                    }
                }
            }

            idx = end;
        }
    }

    /// Execute one lossless MTP speculative decoding step in a SINGLE Metal command buffer:
    /// 1) Optional deferred KV-only catch-up for previously accepted draft tokens
    /// 2) Chained GPU MTP draft (`K` tokens, zero host syncs!)
    /// 3) 64-layer small-batch verify (`B = K + 1`) + ring-slot GDN snapshots + `B`-token LM head
    /// 4) CPU greedy / Leviathan rejection verification + 0 ms GDN ring-slot rollback
    pub fn speculative_step<F: Fn(u32) -> bool>(
        &mut self,
        anchor_tok: u32,
        pos: usize,
        sampler: &mut Sampler,
        history: &[u32],
        is_eos: F,
    ) -> SpecStepResult {
        let k = self
            .mtp
            .as_ref()
            .map_or(0, |m| m.draft_k)
            .min(self.max_ctx.saturating_sub(pos + 2));

        if k == 0 {
            let logits = self.forward(anchor_tok, pos);
            let next_tok = sampler.sample_with_history(logits, history);
            return SpecStepResult {
                tokens: vec![next_tok],
                drafted: 0,
                accepted: 0,
            };
        }

        let hidden = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let batch = k + 1;

        // Seed GPU draft chain with `anchor_tok` and `pending_h_buf`
        {
            let mtp = self.mtp.as_ref().unwrap();
            unsafe {
                *(mtp.draft_tokens_buf.contents() as *mut u32) = anchor_tok;
                std::ptr::copy_nonoverlapping(
                    mtp.pending_h_buf.contents() as *const f32,
                    mtp.h_curr_buf.contents() as *mut f32,
                    hidden,
                );
            }
        }

        // Single Metal command buffer: [optional catch-up] + [K MTP drafts] + [64L verify B=K+1] + [B LM heads]
        let cmd = self.queue.new_command_buffer();
        let enc = cmd.new_compute_command_encoder();
        {
            let mtp = self.mtp.as_ref().unwrap();
            self.encode_mtp_draft_chain(enc, mtp, k, pos);
            self.encode_verify_trunk(enc, mtp, batch, pos);
        }
        enc.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();

        // CPU verification & lossless acceptance sampling
        let mut drafted = [0u32; MAX_MTP_DRAFT];
        let mut emitted = Vec::with_capacity(batch);
        let mut hist_ext: Vec<u32> = history.to_vec();
        let mut n_acc = 0usize;

        {
            let mtp = self.mtp.as_ref().unwrap();
            let draft_ptr = mtp.draft_tokens_buf.contents() as *const u32;
            let logits_ptr = mtp.logits_verify_buf.contents() as *const f32;

            for i in 0..k {
                let d_tok = unsafe { *draft_ptr.add(i + 1) };
                drafted[i] = d_tok;
                let logits_i = unsafe { std::slice::from_raw_parts(logits_ptr.add(i * vocab), vocab) };
                let (accepted, tok) = sampler.verify_draft_token(logits_i, &hist_ext, d_tok);
                emitted.push(tok);
                hist_ext.push(tok);
                if is_eos(tok) {
                    break;
                }
                if accepted {
                    n_acc += 1;
                } else {
                    break;
                }
            }

            if n_acc == k && !emitted.last().copied().is_some_and(&is_eos) {
                let logits_last =
                    unsafe { std::slice::from_raw_parts(logits_ptr.add(k * vocab), vocab) };
                let bonus = sampler.sample_with_history(logits_last, &hist_ext);
                emitted.push(bonus);
            }
        }

        // 0.0 ms GDN ring-slot rollback: commit `n_acc + 1` trunk positions (anchor + accepted drafts)
        let committed = n_acc + 1;
        self.gdn_active_slot = (self.gdn_active_slot + committed) % self.gdn_num_slots;

        // Update MTP pending_h to trunk h_nextn[n_acc] and defer exact KV catch-up for accepted drafts
        if let Some(mtp) = &mut self.mtp {
            unsafe {
                let h_base = self.x_norm_batch.contents() as *const f32;
                std::ptr::copy_nonoverlapping(
                    h_base.add(n_acc * hidden),
                    mtp.pending_h_buf.contents() as *mut f32,
                    hidden,
                );
                if n_acc > 0 {
                    std::ptr::copy_nonoverlapping(
                        drafted.as_ptr(),
                        mtp.catchup_tokens_buf.contents() as *mut u32,
                        n_acc,
                    );
                    std::ptr::copy_nonoverlapping(
                        h_base,
                        mtp.catchup_h_buf.contents() as *mut f32,
                        n_acc * hidden,
                    );
                }
            }
            mtp.catchup_count = n_acc;
            mtp.catchup_pos = pos + 1;
        }

        SpecStepResult {
            tokens: emitted,
            drafted: k,
            accepted: n_acc,
        }
    }
}

impl InferenceEngine for Qwen35MetalEngine {
    fn model_id(&self) -> &str {
        "Ternary-Bonsai-2.5-27B"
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
        Qwen35MetalEngine::reset_state(self);
    }

    fn prefill_prefix_no_logits(&mut self, tokens: &[u32], start_pos: usize) {
        Qwen35MetalEngine::prefill_prefix_no_logits(self, tokens, start_pos);
    }

    fn save_checkpoint_slot(&self, tokens: &[u32], slot: &mut Option<RecurrentCheckpoint>) {
        if let Some(existing) = slot.as_mut() {
            self.save_checkpoint_into(tokens, existing);
        } else {
            *slot = Some(self.save_checkpoint(tokens));
        }
    }

    fn restore_checkpoint(&mut self, ckpt: &RecurrentCheckpoint) {
        Qwen35MetalEngine::restore_checkpoint(self, ckpt);
    }

    fn prefill_from(&mut self, tokens: &[u32], start_pos: usize) -> &[f32] {
        Qwen35MetalEngine::prefill_from(self, tokens, start_pos)
    }

    fn forward(&mut self, token: u32, pos: usize) -> &[f32] {
        Qwen35MetalEngine::forward(self, token, pos)
    }

    fn mtp_draft_k(&self) -> usize {
        Qwen35MetalEngine::mtp_draft_k(self)
    }

    fn speculative_step(
        &mut self,
        anchor_tok: u32,
        pos: usize,
        sampler: &mut Sampler,
        history: &[u32],
        is_eos: &dyn Fn(u32) -> bool,
    ) -> SpecStepResult {
        Qwen35MetalEngine::speculative_step(self, anchor_tok, pos, sampler, history, is_eos)
    }
}
