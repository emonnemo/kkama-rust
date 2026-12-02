use half::f16;
use kkama_core::engine::{InferenceEngine, RecurrentCheckpoint};
use kkama_core::gguf::{
    GgufFile, TensorInfo, dequantize_row, dot_row_f32, ggml_type_name, row_byte_size,
};
use rayon::prelude::*;
use std::collections::BTreeMap;

/// Configuration parsed from a `qwen35moe` GGUF (Qwen3.5-35B-A3B / Qwen3.6-35B-A3B).
#[derive(Debug, Clone)]
pub struct Qwen35MoEConfig {
    pub model_name: String,
    pub n_layers: usize,
    pub nextn_predict_layers: usize,
    pub hidden_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f32,
    pub full_attn_interval: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_dt_rank: usize,
    pub ssm_inner_size: usize,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_ffn_size: usize,
    pub shared_ffn_size: usize,
    pub vocab_size: usize,
    pub default_temp: f32,
    pub default_top_k: usize,
    pub default_top_p: f32,
}

impl Qwen35MoEConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let arch = gguf.meta_str("general.architecture")?;
        if arch != "qwen35moe" {
            return Err(format!(
                "expected 'qwen35moe' architecture, got '{arch}'"
            ));
        }

        let model_name = gguf
            .meta_str("general.name")
            .unwrap_or("Qwen3.6-35B-A3B")
            .to_string();

        let nextn_predict_layers = gguf
            .meta_u32("qwen35moe.nextn_predict_layers")
            .unwrap_or(0) as usize;
        let block_count = gguf.meta_u32("qwen35moe.block_count")? as usize;
        let n_layers = block_count.saturating_sub(nextn_predict_layers);
        let hidden_size = gguf.meta_u32("qwen35moe.embedding_length")? as usize;
        let n_heads = gguf.meta_u32("qwen35moe.attention.head_count")? as usize;
        let n_kv_heads = gguf.meta_u32("qwen35moe.attention.head_count_kv")? as usize;
        let head_dim = gguf.meta_u32("qwen35moe.attention.key_length")? as usize;
        let rope_dim = gguf
            .meta_u32("qwen35moe.rope.dimension_count")
            .unwrap_or(64) as usize;
        let rope_freq_base = gguf
            .meta_f32("qwen35moe.rope.freq_base")
            .unwrap_or(10_000_000.0);
        let rms_norm_eps = gguf.meta_f32("qwen35moe.attention.layer_norm_rms_epsilon")?;
        let full_attn_interval = gguf
            .meta_u32("qwen35moe.full_attention_interval")
            .unwrap_or(4) as usize;
        let ssm_conv_kernel = gguf.meta_u32("qwen35moe.ssm.conv_kernel")? as usize;
        let ssm_state_size = gguf.meta_u32("qwen35moe.ssm.state_size")? as usize;
        let ssm_group_count = gguf.meta_u32("qwen35moe.ssm.group_count")? as usize;
        let ssm_dt_rank = gguf.meta_u32("qwen35moe.ssm.time_step_rank")? as usize;
        let ssm_inner_size = gguf.meta_u32("qwen35moe.ssm.inner_size")? as usize;

        let expert_count = gguf.meta_u32("qwen35moe.expert_count")? as usize;
        let expert_used_count = gguf.meta_u32("qwen35moe.expert_used_count")? as usize;
        let expert_ffn_size = gguf.meta_u32("qwen35moe.expert_feed_forward_length")? as usize;
        let shared_ffn_size = gguf
            .meta_u32("qwen35moe.expert_shared_feed_forward_length")
            .unwrap_or(expert_ffn_size as u32) as usize;

        let embd = gguf.tensor_info("token_embd.weight")?;
        let vocab_size = embd.dims[1] as usize;

        let default_temp = gguf.meta_f32("general.sampling.temp").unwrap_or(0.6);
        let default_top_k = gguf
            .metadata
            .get("general.sampling.top_k")
            .and_then(|v| v.as_usize())
            .unwrap_or(20);
        let default_top_p = gguf.meta_f32("general.sampling.top_p").unwrap_or(0.95);

        Ok(Self {
            model_name,
            n_layers,
            nextn_predict_layers,
            hidden_size,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_freq_base,
            rms_norm_eps,
            full_attn_interval,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_dt_rank,
            ssm_inner_size,
            expert_count,
            expert_used_count,
            expert_ffn_size,
            shared_ffn_size,
            vocab_size,
            default_temp,
            default_top_k,
            default_top_p,
        })
    }

    #[inline]
    pub fn is_recurrent(&self, layer: usize) -> bool {
        (layer + 1) % self.full_attn_interval != 0
    }

    pub fn num_full_attn_layers(&self) -> usize {
        (0..self.n_layers).filter(|&l| !self.is_recurrent(l)).count()
    }

    pub fn num_recurrent_layers(&self) -> usize {
        (0..self.n_layers).filter(|&l| self.is_recurrent(l)).count()
    }

    pub fn conv_channels(&self) -> usize {
        self.ssm_inner_size + 2 * self.ssm_group_count * self.ssm_state_size
    }

    pub fn build_rope_freqs(&self) -> Vec<f32> {
        let half = self.rope_dim / 2;
        let base = self.rope_freq_base;
        (0..half)
            .map(|i| base.powf(-2.0 * (i as f32) / (self.rope_dim as f32)))
            .collect()
    }
}

/// Print a detailed GGUF tensor & RTX 4060 8 GB VRAM / 32 GB DDR5 placement report.
pub fn inspect_gguf(gguf: &GgufFile, max_ctx: usize, vram_budget_mb: usize) -> Result<(), String> {
    let cfg = Qwen35MoEConfig::from_gguf(gguf)?;
    let total_file_gb = gguf.file_bytes().len() as f64 / (1024.0 * 1024.0 * 1024.0);

    println!("=== kkama-cuda GGUF Inspection ===");
    println!("Model:       {} (arch=qwen35moe, GGUF v{})", cfg.model_name, gguf.version);
    println!("File size:   {:.2} GiB ({} tensors)", total_file_gb, gguf.tensors.len());
    println!(
        "Layers:      {} total ({} GDN recurrent + {} full gated attn, interval={}) | MTP={}",
        cfg.n_layers,
        cfg.num_recurrent_layers(),
        cfg.num_full_attn_layers(),
        cfg.full_attn_interval,
        cfg.nextn_predict_layers
    );
    println!(
        "Dims:        hidden={}, vocab={}, heads={}/{}, head_dim={}, rope_dim={}",
        cfg.hidden_size, cfg.vocab_size, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.rope_dim
    );
    println!(
        "GDN:         inner={}, n_k={}, n_v={}, state={}, conv_k={}, conv_ch={}",
        cfg.ssm_inner_size,
        cfg.ssm_group_count,
        cfg.ssm_dt_rank,
        cfg.ssm_state_size,
        cfg.ssm_conv_kernel,
        cfg.conv_channels()
    );
    println!(
        "MoE:         {} experts ({} active routed + 1 gated shared), expert_ffn={}, shared_ffn={}",
        cfg.expert_count, cfg.expert_used_count, cfg.expert_ffn_size, cfg.shared_ffn_size
    );

    // Categorize tensor bytes: GPU-resident trunk vs Routed Experts
    let mut trunk_bytes = 0usize;
    let mut embd_bytes = 0usize;
    let mut routed_bytes = 0usize;
    let mut other_bytes = 0usize;
    let mut by_type: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();

    for info in gguf.tensors.values() {
        let tname = ggml_type_name(info.ggml_type);
        let entry = by_type.entry(tname).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += info.byte_size;

        if info.name.contains("_exps.") {
            routed_bytes += info.byte_size;
        } else if info.name == "token_embd.weight" {
            embd_bytes += info.byte_size;
            trunk_bytes += info.byte_size;
        } else if info.name.starts_with(&format!("blk.{}.", cfg.n_layers)) {
            other_bytes += info.byte_size; // MTP layer if present
        } else {
            trunk_bytes += info.byte_size;
        }
    }

    println!("\nQuantization Breakdown:");
    for (tname, (count, bytes)) in &by_type {
        println!(
            "  {:10} {:4} tensors  {:7.2} MiB",
            tname,
            count,
            *bytes as f64 / (1024.0 * 1024.0)
        );
    }

    // Check sample layer tensor names & types (layer 0 = GDN, layer 3 = Full Attn)
    println!("\nSample Layer 0 (GDN) & Layer 3 (Full Attn) Tensors:");
    for prefix in ["blk.0.", "blk.3."] {
        let mut names: Vec<&TensorInfo> = gguf
            .tensors
            .values()
            .filter(|t| t.name.starts_with(prefix))
            .collect();
        names.sort_by(|a, b| a.name.cmp(&b.name));
        for info in names {
            println!(
                "  {:36} {:8} {:?} ({:.2} MiB)",
                info.name,
                ggml_type_name(info.ggml_type),
                info.dims,
                info.byte_size as f64 / (1024.0 * 1024.0)
            );
        }
    }

    // Memory plan for RTX 4060 8 GB + 32 GB DDR5
    let kv_bytes_q8 = cfg.num_full_attn_layers() * 2 * max_ctx * (cfg.n_kv_heads * cfg.head_dim);
    let conv_state_bytes =
        cfg.num_recurrent_layers() * (cfg.ssm_conv_kernel - 1) * cfg.conv_channels() * 4;
    let ssm_state_bytes = cfg.num_recurrent_layers()
        * cfg.ssm_dt_rank
        * cfg.ssm_state_size
        * cfg.ssm_state_size
        * 2; // FP16
    let cuda_overhead_mb = 384.0;

    let trunk_mb = trunk_bytes as f64 / (1024.0 * 1024.0);
    let embd_mb = embd_bytes as f64 / (1024.0 * 1024.0);
    let kv_mb = kv_bytes_q8 as f64 / (1024.0 * 1024.0);
    let gdn_mb = (conv_state_bytes + ssm_state_bytes) as f64 / (1024.0 * 1024.0);
    let routed_mb = routed_bytes as f64 / (1024.0 * 1024.0);
    let total_experts = cfg.n_layers * cfg.expert_count;
    let per_expert_mb = routed_mb / (total_experts.max(1) as f64);
    let active_routed_per_tok_mb =
        per_expert_mb * (cfg.n_layers * cfg.expert_used_count) as f64;

    let resident_vram_mb = trunk_mb + kv_mb + gdn_mb + cuda_overhead_mb;
    let cache_vram_mb = (vram_budget_mb as f64 - resident_vram_mb).max(0.0);
    let cached_experts = (cache_vram_mb / per_expert_mb.max(1e-6)) as usize;
    let cached_pct = 100.0 * (cached_experts.min(total_experts) as f64) / (total_experts as f64);

    println!(
        "\nRTX 4060 Hybrid Memory Plan (VRAM budget={} MiB, ctx={}):",
        vram_budget_mb, max_ctx
    );
    println!("  GPU Resident Trunk:       {:7.1} MiB (token_embd={:.1} MiB)", trunk_mb, embd_mb);
    println!("  GPU Q8_0 KV Cache:        {:7.1} MiB ({} full-attn layers)", kv_mb, cfg.num_full_attn_layers());
    println!("  GPU GDN Recurrent State:  {:7.1} MiB ({} GDN layers, FP16)", gdn_mb, cfg.num_recurrent_layers());
    println!("  CUDA Context + Scratch:   {:7.1} MiB", cuda_overhead_mb);
    println!("  ----------------------------------------");
    println!("  Total Resident VRAM:      {:7.1} MiB", resident_vram_mb);
    println!(
        "  Hot-Expert VRAM Cache:    {:7.1} MiB (~{} / {} experts = {:.1}% cached!)",
        cache_vram_mb,
        cached_experts.min(total_experts),
        total_experts,
        cached_pct
    );
    println!(
        "  Pinned DDR5 Experts:      {:7.1} MiB ({:.2} MiB/expert | {:.1} MiB active/tok)",
        routed_mb, per_expert_mb, active_routed_per_tok_mb
    );
    if other_bytes > 0 {
        println!(
            "  Extra (MTP / other):      {:7.1} MiB",
            other_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    Ok(())
}

/// A 2D quantized weight matrix `[cols, rows]` in GGML row-major layout.
#[derive(Clone, Copy)]
struct QuantMatrix<'a> {
    bytes: &'a [u8],
    ggml_type: u32,
    cols: usize,
    rows: usize,
    row_bytes: usize,
}

impl<'a> QuantMatrix<'a> {
    fn from_gguf(gguf: &'a GgufFile, name: &str) -> Result<Self, String> {
        let info = gguf.tensor_info(name)?;
        if info.dims.len() != 2 {
            return Err(format!(
                "tensor '{name}' expected 2D, got {:?}",
                info.dims
            ));
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let row_bytes = row_byte_size(cols, info.ggml_type)?;
        let bytes = gguf.tensor_bytes(name)?;
        Ok(Self {
            bytes,
            ggml_type: info.ggml_type,
            cols,
            rows,
            row_bytes,
        })
    }

    #[inline]
    fn row(&self, r: usize) -> &'a [u8] {
        let off = r * self.row_bytes;
        &self.bytes[off..off + self.row_bytes]
    }

    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        if self.rows >= 256 {
            out.par_iter_mut().enumerate().for_each(|(r, o)| {
                *o = dot_row_f32(self.ggml_type, self.row(r), x)
                    .expect("unsupported quant in matvec");
            });
        } else {
            for (r, o) in out.iter_mut().enumerate() {
                *o = dot_row_f32(self.ggml_type, self.row(r), x)
                    .expect("unsupported quant in matvec");
            }
        }
    }

    fn dequant_row(&self, r: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.cols);
        dequantize_row(self.ggml_type, self.row(r), out)
            .expect("unsupported quant in dequant_row");
    }
}

/// A 3D stacked MoE expert weight tensor `[cols, rows, n_experts]`.
#[derive(Clone, Copy)]
struct QuantExperts<'a> {
    bytes: &'a [u8],
    ggml_type: u32,
    cols: usize,
    rows: usize,
    n_experts: usize,
    row_bytes: usize,
    expert_bytes: usize,
}

impl<'a> QuantExperts<'a> {
    fn from_gguf(gguf: &'a GgufFile, name: &str) -> Result<Self, String> {
        let info = gguf.tensor_info(name)?;
        if info.dims.len() != 3 {
            return Err(format!(
                "tensor '{name}' expected 3D [cols, rows, n_experts], got {:?}",
                info.dims
            ));
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let n_experts = info.dims[2] as usize;
        let row_bytes = row_byte_size(cols, info.ggml_type)?;
        let expert_bytes = row_bytes * rows;
        let bytes = gguf.tensor_bytes(name)?;
        Ok(Self {
            bytes,
            ggml_type: info.ggml_type,
            cols,
            rows,
            n_experts,
            row_bytes,
            expert_bytes,
        })
    }

    #[inline]
    fn expert_slice(&self, exp_id: usize) -> QuantMatrix<'a> {
        debug_assert!(exp_id < self.n_experts);
        let off = exp_id * self.expert_bytes;
        QuantMatrix {
            bytes: &self.bytes[off..off + self.expert_bytes],
            ggml_type: self.ggml_type,
            cols: self.cols,
            rows: self.rows,
            row_bytes: self.row_bytes,
        }
    }
}

enum SsmAlphaBeta<'a> {
    Split {
        alpha: QuantMatrix<'a>,
        beta: QuantMatrix<'a>,
    },
    Fused {
        ba: QuantMatrix<'a>,
    },
}

enum AttnWeights<'a> {
    Recurrent {
        attn_qkv: QuantMatrix<'a>,
        attn_gate: QuantMatrix<'a>,
        alpha_beta: SsmAlphaBeta<'a>,
        ssm_a: Vec<f32>,
        ssm_dt_bias: Vec<f32>,
        ssm_conv1d: Vec<f32>,
        ssm_norm: Vec<f32>,
        ssm_out: QuantMatrix<'a>,
        recr_idx: usize,
    },
    FullAttn {
        attn_q: QuantMatrix<'a>,
        attn_k: QuantMatrix<'a>,
        attn_v: QuantMatrix<'a>,
        attn_q_norm: Vec<f32>,
        attn_k_norm: Vec<f32>,
        attn_output: QuantMatrix<'a>,
        attn_idx: usize,
    },
}

struct MoELayer<'a> {
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    attn: AttnWeights<'a>,
    // Sparse MoE
    router: QuantMatrix<'a>,          // ffn_gate_inp [hidden, n_experts]
    gate_exps: QuantExperts<'a>,      // ffn_gate_exps [hidden, expert_ffn, n_experts]
    up_exps: QuantExperts<'a>,        // ffn_up_exps   [hidden, expert_ffn, n_experts]
    down_exps: QuantExperts<'a>,      // ffn_down_exps [expert_ffn, hidden, n_experts]
    // Gated Shared Expert
    shexp_gate_inp: Option<Vec<f32>>, // ffn_gate_inp_shexp [hidden]
    gate_shexp: QuantMatrix<'a>,      // ffn_gate_shexp [hidden, shared_ffn]
    up_shexp: QuantMatrix<'a>,        // ffn_up_shexp   [hidden, shared_ffn]
    down_shexp: QuantMatrix<'a>,      // ffn_down_shexp [shared_ffn, hidden]
}

/// Pure-Rust CPU reference engine for `qwen35moe` (Qwen3.5-35B-A3B / Qwen3.6-35B-A3B).
/// Used for bit-exact parity testing against `llama.cpp` and as CPU fallback.
pub struct Qwen35MoECpuEngine<'a> {
    pub cfg: Qwen35MoEConfig,
    pub max_ctx: usize,
    pub device_name: String,
    pub state_ram_mb: f64,
    token_embd: QuantMatrix<'a>,
    output_norm: Vec<f32>,
    output_weight: QuantMatrix<'a>,
    layers: Vec<MoELayer<'a>>,
    rope_freqs: Vec<f32>,
    // Full-attention KV cache (10 layers * 2 KV heads * 256)
    k_cache: Vec<Vec<f16>>,
    v_cache: Vec<Vec<f16>>,
    // GDN recurrent state (30 layers)
    conv_states: Vec<Vec<f32>>,
    ssm_states: Vec<Vec<f32>>,
    // Scratch
    x: Vec<f32>,
    x_norm: Vec<f32>,
    logits: Vec<f32>,
    pub layer_trace: Option<Vec<(Vec<f32>, Vec<f32>, Vec<u32>)>>,
}

impl<'a> Qwen35MoECpuEngine<'a> {
    pub fn new(gguf: &'a GgufFile, cfg: Qwen35MoEConfig, max_ctx: usize) -> Result<Self, String> {
        let token_embd = QuantMatrix::from_gguf(gguf, "token_embd.weight")?;
        let output_norm = gguf.tensor_f32_any("output_norm.weight")?;
        let output_weight = if gguf.tensors.contains_key("output.weight") {
            QuantMatrix::from_gguf(gguf, "output.weight")?
        } else {
            token_embd
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut recr_idx = 0usize;
        let mut attn_idx = 0usize;

        for l in 0..cfg.n_layers {
            let attn_norm = gguf.tensor_f32_any(&format!("blk.{l}.attn_norm.weight"))?;
            let post_attn_norm =
                gguf.tensor_f32_any(&format!("blk.{l}.post_attention_norm.weight"))?;

            let attn = if cfg.is_recurrent(l) {
                let alpha_name = format!("blk.{l}.ssm_alpha.weight");
                let beta_name = format!("blk.{l}.ssm_beta.weight");
                let ba_name = format!("blk.{l}.ssm_ba.weight");
                let alpha_beta = if gguf.tensors.contains_key(&alpha_name)
                    && gguf.tensors.contains_key(&beta_name)
                {
                    SsmAlphaBeta::Split {
                        alpha: QuantMatrix::from_gguf(gguf, &alpha_name)?,
                        beta: QuantMatrix::from_gguf(gguf, &beta_name)?,
                    }
                } else if gguf.tensors.contains_key(&ba_name) {
                    SsmAlphaBeta::Fused {
                        ba: QuantMatrix::from_gguf(gguf, &ba_name)?,
                    }
                } else {
                    return Err(format!(
                        "layer {l}: missing both ssm_alpha/ssm_beta and ssm_ba"
                    ));
                };

                let w = AttnWeights::Recurrent {
                    attn_qkv: QuantMatrix::from_gguf(gguf, &format!("blk.{l}.attn_qkv.weight"))?,
                    attn_gate: QuantMatrix::from_gguf(gguf, &format!("blk.{l}.attn_gate.weight"))?,
                    alpha_beta,
                    ssm_a: gguf.tensor_f32_any(&format!("blk.{l}.ssm_a"))?,
                    ssm_dt_bias: gguf.tensor_f32_any(&format!("blk.{l}.ssm_dt.bias"))?,
                    ssm_conv1d: gguf.tensor_f32_any(&format!("blk.{l}.ssm_conv1d.weight"))?,
                    ssm_norm: gguf.tensor_f32_any(&format!("blk.{l}.ssm_norm.weight"))?,
                    ssm_out: QuantMatrix::from_gguf(gguf, &format!("blk.{l}.ssm_out.weight"))?,
                    recr_idx,
                };
                recr_idx += 1;
                w
            } else {
                let w = AttnWeights::FullAttn {
                    attn_q: QuantMatrix::from_gguf(gguf, &format!("blk.{l}.attn_q.weight"))?,
                    attn_k: QuantMatrix::from_gguf(gguf, &format!("blk.{l}.attn_k.weight"))?,
                    attn_v: QuantMatrix::from_gguf(gguf, &format!("blk.{l}.attn_v.weight"))?,
                    attn_q_norm: gguf.tensor_f32_any(&format!("blk.{l}.attn_q_norm.weight"))?,
                    attn_k_norm: gguf.tensor_f32_any(&format!("blk.{l}.attn_k_norm.weight"))?,
                    attn_output: QuantMatrix::from_gguf(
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
                Some(gguf.tensor_f32_any(&shexp_gate_name)?)
            } else {
                None
            };

            layers.push(MoELayer {
                attn_norm,
                post_attn_norm,
                attn,
                router: QuantMatrix::from_gguf(gguf, &format!("blk.{l}.ffn_gate_inp.weight"))?,
                gate_exps: QuantExperts::from_gguf(
                    gguf,
                    &format!("blk.{l}.ffn_gate_exps.weight"),
                )?,
                up_exps: QuantExperts::from_gguf(gguf, &format!("blk.{l}.ffn_up_exps.weight"))?,
                down_exps: QuantExperts::from_gguf(
                    gguf,
                    &format!("blk.{l}.ffn_down_exps.weight"),
                )?,
                shexp_gate_inp,
                gate_shexp: QuantMatrix::from_gguf(
                    gguf,
                    &format!("blk.{l}.ffn_gate_shexp.weight"),
                )?,
                up_shexp: QuantMatrix::from_gguf(gguf, &format!("blk.{l}.ffn_up_shexp.weight"))?,
                down_shexp: QuantMatrix::from_gguf(
                    gguf,
                    &format!("blk.{l}.ffn_down_shexp.weight"),
                )?,
            });
        }

        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let conv_channels = cfg.conv_channels();
        let ssm_state_len = cfg.ssm_dt_rank * cfg.ssm_state_size * cfg.ssm_state_size;

        let k_cache = vec![vec![f16::ZERO; max_ctx * kv_dim]; attn_idx];
        let v_cache = vec![vec![f16::ZERO; max_ctx * kv_dim]; attn_idx];
        let conv_states = vec![vec![0.0f32; (cfg.ssm_conv_kernel - 1) * conv_channels]; recr_idx];
        let ssm_states = vec![vec![0.0f32; ssm_state_len]; recr_idx];
        let rope_freqs = cfg.build_rope_freqs();

        let state_bytes = attn_idx * 2 * max_ctx * kv_dim * 2
            + recr_idx * (cfg.ssm_conv_kernel - 1) * conv_channels * 4
            + recr_idx * ssm_state_len * 4;
        let state_ram_mb = state_bytes as f64 / (1024.0 * 1024.0);

        let device_name = format!("CPU ({} threads)", rayon::current_num_threads());

        Ok(Self {
            x: vec![0.0; cfg.hidden_size],
            x_norm: vec![0.0; cfg.hidden_size],
            logits: vec![0.0; cfg.vocab_size],
            cfg,
            max_ctx,
            device_name,
            state_ram_mb,
            token_embd,
            output_norm,
            output_weight,
            layers,
            rope_freqs,
            k_cache,
            v_cache,
            conv_states,
            ssm_states,
            layer_trace: None,
        })
    }

    pub fn reset_state(&mut self) {
        for c in &mut self.conv_states {
            c.fill(0.0);
        }
        for s in &mut self.ssm_states {
            s.fill(0.0);
        }
    }

    pub fn forward_step(&mut self, token: u32, pos: usize, compute_logits: bool) -> &[f32] {
        assert!(
            pos < self.max_ctx,
            "position {pos} exceeds max_ctx {}",
            self.max_ctx
        );
        let hidden = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;

        // 1. Embedding lookup
        self.token_embd.dequant_row(token as usize, &mut self.x);

        // Precompute partial RoPE cos/sin for full-attention layers
        let half_rot = self.cfg.rope_dim / 2;
        let mut cos_buf = vec![0.0f32; half_rot];
        let mut sin_buf = vec![0.0f32; half_rot];
        for i in 0..half_rot {
            let angle = (pos as f32) * self.rope_freqs[i];
            cos_buf[i] = angle.cos();
            sin_buf[i] = angle.sin();
        }

        let mut attn_delta = vec![0.0f32; hidden];
        let mut router_logits = vec![0.0f32; self.cfg.expert_count];
        let mut sh_gate = vec![0.0f32; self.cfg.shared_ffn_size];
        let mut sh_up = vec![0.0f32; self.cfg.shared_ffn_size];
        let mut sh_down = vec![0.0f32; hidden];
        let mut moe_out = vec![0.0f32; hidden];

        for l in 0..self.cfg.n_layers {
            let layer = &self.layers[l];

            // Pre-attention RMSNorm
            rms_norm(&self.x, &layer.attn_norm, &mut self.x_norm, eps);

            match &layer.attn {
                AttnWeights::Recurrent {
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
                    let s_dim = self.cfg.ssm_state_size;
                    let n_k = self.cfg.ssm_group_count;
                    let n_v = self.cfg.ssm_dt_rank;
                    let d_inner = self.cfg.ssm_inner_size;
                    let conv_ch = self.cfg.conv_channels();
                    let k_sz = self.cfg.ssm_conv_kernel;

                    let mut qkv_mixed = vec![0.0f32; conv_ch];
                    let mut z = vec![0.0f32; d_inner];
                    attn_qkv.matvec(&self.x_norm, &mut qkv_mixed);
                    attn_gate.matvec(&self.x_norm, &mut z);

                    // Compute alpha & beta projections
                    let mut alpha_raw = vec![0.0f32; n_v];
                    let mut beta_raw = vec![0.0f32; n_v];
                    match alpha_beta {
                        SsmAlphaBeta::Split { alpha, beta } => {
                            alpha.matvec(&self.x_norm, &mut alpha_raw);
                            beta.matvec(&self.x_norm, &mut beta_raw);
                        }
                        SsmAlphaBeta::Fused { ba } => {
                            let mut ba_out = vec![0.0f32; 2 * n_v];
                            ba.matvec(&self.x_norm, &mut ba_out);
                            // llama.cpp ssm_ba interleaves per-group (n_v/n_k beta + n_v/n_k alpha)
                            let ratio = n_v / n_k;
                            for g in 0..n_k {
                                for r in 0..ratio {
                                    beta_raw[g * ratio + r] = ba_out[g * 2 * ratio + r];
                                    alpha_raw[g * ratio + r] = ba_out[g * 2 * ratio + ratio + r];
                                }
                            }
                        }
                    }

                    let mut beta = vec![0.0f32; n_v];
                    let mut gate = vec![0.0f32; n_v];
                    for h in 0..n_v {
                        beta[h] = 1.0 / (1.0 + (-beta_raw[h]).exp());
                        let ab = alpha_raw[h] + ssm_dt_bias[h];
                        let sp = if ab > 20.0 { ab } else { (1.0 + ab.exp()).ln() };
                        gate[h] = sp * ssm_a[h];
                    }

                    // Causal depthwise Conv1D + SiLU
                    let cstate = &mut self.conv_states[*recr_idx];
                    let mut conv_out = vec![0.0f32; conv_ch];
                    let hist = k_sz - 1;
                    for ch in 0..conv_ch {
                        let w = &ssm_conv1d[ch * k_sz..(ch + 1) * k_sz];
                        let mut y = 0.0f32;
                        for j in 0..hist {
                            y += cstate[j * conv_ch + ch] * w[j];
                        }
                        let cur = qkv_mixed[ch];
                        y += cur * w[hist];
                        for j in 0..hist - 1 {
                            cstate[j * conv_ch + ch] = cstate[(j + 1) * conv_ch + ch];
                        }
                        cstate[(hist - 1) * conv_ch + ch] = cur;
                        conv_out[ch] = y / (1.0 + (-y).exp());
                    }

                    // Split Q, K, V and L2-normalize Q and K per head
                    let qk_dim = n_k * s_dim;
                    for h in 0..(2 * n_k) {
                        let sl = &mut conv_out[h * s_dim..(h + 1) * s_dim];
                        let ss: f32 = sl.iter().map(|&v| v * v).sum();
                        let inv = 1.0 / ss.sqrt().max(eps);
                        for v in sl.iter_mut() {
                            *v *= inv;
                        }
                    }

                    let q_slice = &conv_out[0..qk_dim];
                    let k_slice = &conv_out[qk_dim..2 * qk_dim];
                    let v_slice = &conv_out[2 * qk_dim..2 * qk_dim + d_inner];

                    // Gated DeltaNet recurrent step (parallel across n_v heads)
                    let q_scale = 1.0 / (s_dim as f32).sqrt();
                    let state_all = &mut self.ssm_states[*recr_idx];
                    let mut gdn_out = vec![0.0f32; d_inner];

                    state_all
                        .par_chunks_mut(s_dim * s_dim)
                        .zip(gdn_out.par_chunks_mut(s_dim))
                        .enumerate()
                        .for_each(|(h, (s_h, o_h))| {
                            let kh_idx = h % n_k;
                            let qh = &q_slice[kh_idx * s_dim..(kh_idx + 1) * s_dim];
                            let kh = &k_slice[kh_idx * s_dim..(kh_idx + 1) * s_dim];
                            let vh = &v_slice[h * s_dim..(h + 1) * s_dim];
                            let decay = gate[h].exp();
                            let bh = beta[h];

                            for r in 0..s_dim {
                                let row = &mut s_h[r * s_dim..(r + 1) * s_dim];
                                let mut sk = 0.0f32;
                                for c in 0..s_dim {
                                    let val = row[c] * decay;
                                    row[c] = val;
                                    sk += val * kh[c];
                                }
                                let delta = (vh[r] - sk) * bh;
                                let mut oq = 0.0f32;
                                for c in 0..s_dim {
                                    let val = row[c] + kh[c] * delta;
                                    row[c] = val;
                                    oq += val * (qh[c] * q_scale);
                                }
                                o_h[r] = oq;
                            }
                        });

                    // Per-head gated RMSNorm: rms_norm(gdn_out[h], ssm_norm) * silu(z[h])
                    let mut norm_gated = vec![0.0f32; d_inner];
                    let mut tmp = vec![0.0f32; s_dim];
                    for h in 0..n_v {
                        let o_h = &gdn_out[h * s_dim..(h + 1) * s_dim];
                        let z_h = &z[h * s_dim..(h + 1) * s_dim];
                        rms_norm(o_h, ssm_norm, &mut tmp, eps);
                        let dst = &mut norm_gated[h * s_dim..(h + 1) * s_dim];
                        for d in 0..s_dim {
                            let zv = z_h[d];
                            dst[d] = (zv / (1.0 + (-zv).exp())) * tmp[d];
                        }
                    }

                    ssm_out.matvec(&norm_gated, &mut attn_delta);
                }

                AttnWeights::FullAttn {
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_q_norm,
                    attn_k_norm,
                    attn_output,
                    attn_idx,
                } => {
                    let n_h = self.cfg.n_heads;
                    let n_kv = self.cfg.n_kv_heads;
                    let hd = self.cfg.head_dim;
                    let q_dim = n_h * hd;
                    let kv_dim = n_kv * hd;
                    let gqa_ratio = n_h / n_kv;

                    let mut q_full = vec![0.0f32; q_dim * 2];
                    let mut k_cur = vec![0.0f32; kv_dim];
                    let mut v_cur = vec![0.0f32; kv_dim];
                    attn_q.matvec(&self.x_norm, &mut q_full);
                    attn_k.matvec(&self.x_norm, &mut k_cur);
                    attn_v.matvec(&self.x_norm, &mut v_cur);

                    // Split Q and Gate, apply QK-Norm + partial NeoX RoPE
                    let mut q_cur = vec![0.0f32; q_dim];
                    let mut q_gate = vec![0.0f32; q_dim];
                    for h in 0..n_h {
                        let q_src = &q_full[h * (2 * hd)..h * (2 * hd) + hd];
                        let g_src = &q_full[h * (2 * hd) + hd..(h + 1) * (2 * hd)];
                        let q_dst = &mut q_cur[h * hd..(h + 1) * hd];
                        rms_norm(q_src, attn_q_norm, q_dst, eps);
                        apply_rope_partial_neox(q_dst, &cos_buf, &sin_buf);
                        q_gate[h * hd..(h + 1) * hd].copy_from_slice(g_src);
                    }
                    for h in 0..n_kv {
                        let kh = &mut k_cur[h * hd..(h + 1) * hd];
                        rms_norm_inplace(kh, attn_k_norm, eps);
                        apply_rope_partial_neox(kh, &cos_buf, &sin_buf);
                    }

                    // Store K, V in cache
                    let cache_off = pos * kv_dim;
                    let kc = &mut self.k_cache[*attn_idx];
                    let vc = &mut self.v_cache[*attn_idx];
                    for i in 0..kv_dim {
                        kc[cache_off + i] = f16::from_f32(k_cur[i]);
                        vc[cache_off + i] = f16::from_f32(v_cur[i]);
                    }

                    // Causal GQA attention + sigmoid gate
                    let inv_sqrt_d = 1.0 / (hd as f32).sqrt();
                    let seq_len = pos + 1;
                    let mut attn_out = vec![0.0f32; q_dim];
                    let k_slice = &self.k_cache[*attn_idx];
                    let v_slice = &self.v_cache[*attn_idx];

                    attn_out
                        .par_chunks_mut(hd)
                        .enumerate()
                        .for_each(|(h, out_h)| {
                            let qh = &q_cur[h * hd..(h + 1) * hd];
                            let kv_h = h / gqa_ratio;
                            let mut scores = vec![0.0f32; seq_len];
                            let mut max_s = f32::NEG_INFINITY;
                            for t in 0..seq_len {
                                let k_off = t * kv_dim + kv_h * hd;
                                let mut dot = 0.0f32;
                                for d in 0..hd {
                                    dot += qh[d] * k_slice[k_off + d].to_f32();
                                }
                                let s = dot * inv_sqrt_d;
                                scores[t] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for s in &mut scores {
                                *s = (*s - max_s).exp();
                                sum_e += *s;
                            }
                            let inv = 1.0 / sum_e;
                            for s in &mut scores {
                                *s *= inv;
                            }
                            out_h.fill(0.0);
                            for t in 0..seq_len {
                                let p = scores[t];
                                let v_off = t * kv_dim + kv_h * hd;
                                for d in 0..hd {
                                    out_h[d] += p * v_slice[v_off + d].to_f32();
                                }
                            }
                        });

                    for i in 0..q_dim {
                        let g = 1.0 / (1.0 + (-q_gate[i]).exp());
                        attn_out[i] *= g;
                    }

                    attn_output.matvec(&attn_out, &mut attn_delta);
                }
            }

            // Attention residual add
            for i in 0..hidden {
                self.x[i] += attn_delta[i];
            }
            let after_attn_snap = if self.layer_trace.is_some() {
                Some(self.x.clone())
            } else {
                None
            };

            // Post-attention RMSNorm -> Sparse MoE + Gated Shared Expert
            rms_norm(&self.x, &layer.post_attn_norm, &mut self.x_norm, eps);

            // 1. Router top-k softmax with norm_topk_prob
            layer.router.matvec(&self.x_norm, &mut router_logits);
            let topk = select_topk_softmax(&router_logits, self.cfg.expert_used_count);

            // 2. Routed experts (parallel across the 8 active experts)
            let x_norm_ref = &self.x_norm;
            let exp_ffn = self.cfg.expert_ffn_size;
            let partial_outs: Vec<(f32, Vec<f32>)> = topk
                .par_iter()
                .map(|&(exp_id, weight)| {
                    let g_mat = layer.gate_exps.expert_slice(exp_id);
                    let u_mat = layer.up_exps.expert_slice(exp_id);
                    let d_mat = layer.down_exps.expert_slice(exp_id);
                    let mut g_buf = vec![0.0f32; exp_ffn];
                    for r in 0..exp_ffn {
                        let gv = dot_row_f32(g_mat.ggml_type, g_mat.row(r), x_norm_ref)
                            .expect("quant dot");
                        let uv = dot_row_f32(u_mat.ggml_type, u_mat.row(r), x_norm_ref)
                            .expect("quant dot");
                        g_buf[r] = (gv / (1.0 + (-gv).exp())) * uv;
                    }
                    let mut out_e = vec![0.0f32; hidden];
                    for r in 0..hidden {
                        out_e[r] = dot_row_f32(d_mat.ggml_type, d_mat.row(r), &g_buf)
                            .expect("quant dot");
                    }
                    (weight, out_e)
                })
                .collect();

            moe_out.fill(0.0);
            for (weight, out_e) in &partial_outs {
                for i in 0..hidden {
                    moe_out[i] += weight * out_e[i];
                }
            }

            // 3. Gated Shared Expert
            layer.gate_shexp.matvec(&self.x_norm, &mut sh_gate);
            layer.up_shexp.matvec(&self.x_norm, &mut sh_up);
            for i in 0..self.cfg.shared_ffn_size {
                let gv = sh_gate[i];
                sh_gate[i] = (gv / (1.0 + (-gv).exp())) * sh_up[i];
            }
            layer.down_shexp.matvec(&sh_gate, &mut sh_down);

            let sh_scale = if let Some(ref gate_w) = layer.shexp_gate_inp {
                let dot: f32 = gate_w
                    .iter()
                    .zip(self.x_norm.iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
                1.0 / (1.0 + (-dot).exp())
            } else {
                1.0
            };

            for i in 0..hidden {
                self.x[i] += moe_out[i] + sh_scale * sh_down[i];
            }
            if let (Some(trace), Some(attn_x)) = (self.layer_trace.as_mut(), after_attn_snap) {
                let ids: Vec<u32> = topk.iter().map(|&(id, _)| id as u32).collect();
                trace.push((attn_x, self.x.clone(), ids));
            }
        }

        if compute_logits {
            rms_norm(&self.x, &self.output_norm, &mut self.x_norm, eps);
            self.output_weight.matvec(&self.x_norm, &mut self.logits);
        }

        &self.logits
    }

    fn save_checkpoint_into(&self, tokens: &[u32], dst: &mut RecurrentCheckpoint) {
        dst.tokens.clear();
        dst.tokens.extend_from_slice(tokens);
        dst.conv_bytes.clear();
        for c in &self.conv_states {
            for &v in c {
                dst.conv_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        dst.ssm_bytes.clear();
        for s in &self.ssm_states {
            for &v in s {
                dst.ssm_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        dst.mtp_pending_h.clear();
    }

    fn restore_checkpoint(&mut self, ckpt: &RecurrentCheckpoint) {
        let mut off = 0usize;
        for c in &mut self.conv_states {
            for v in c.iter_mut() {
                *v = f32::from_le_bytes(ckpt.conv_bytes[off..off + 4].try_into().unwrap());
                off += 4;
            }
        }
        off = 0;
        for s in &mut self.ssm_states {
            for v in s.iter_mut() {
                *v = f32::from_le_bytes(ckpt.ssm_bytes[off..off + 4].try_into().unwrap());
                off += 4;
            }
        }
    }
}

impl<'a> InferenceEngine for Qwen35MoECpuEngine<'a> {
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
        Qwen35MoECpuEngine::reset_state(self);
    }

    fn prefill_prefix_no_logits(&mut self, tokens: &[u32], start_pos: usize) {
        for (i, &tok) in tokens.iter().enumerate() {
            let _ = self.forward_step(tok, start_pos + i, false);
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
        Qwen35MoECpuEngine::restore_checkpoint(self, ckpt);
    }

    fn prefill_from(&mut self, tokens: &[u32], start_pos: usize) -> &[f32] {
        assert!(!tokens.is_empty());
        let last = tokens.len() - 1;
        for (i, &tok) in tokens.iter().enumerate() {
            let _ = self.forward_step(tok, start_pos + i, i == last);
        }
        &self.logits
    }

    fn forward(&mut self, token: u32, pos: usize) -> &[f32] {
        self.forward_step(token, pos, true)
    }
}

/// Softmax over all expert logits, pick top-k, and renormalize their probabilities (`norm_topk_prob`).
fn select_topk_softmax(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, (v - max_v).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    let inv = 1.0 / sum.max(1e-12);
    for (_, p) in &mut probs {
        *p *= inv;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1));
    probs.truncate(k);
    let top_sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    let top_inv = 1.0 / top_sum.max(1e-12);
    for (_, p) in &mut probs {
        *p *= top_inv;
    }
    probs
}

#[inline]
fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * scale * w[i];
    }
}

#[inline]
fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * scale * w[i];
    }
}

/// Partial NeoX RoPE on the first `2 * cos.len()` dimensions of `head` (`0..64` out of `256`).
#[inline]
fn apply_rope_partial_neox(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for i in 0..half {
        let x0 = head[i];
        let x1 = head[i + half];
        let c = cos[i];
        let s = sin[i];
        head[i] = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_topk_softmax_renormalizes() {
        let logits = vec![0.1, 2.5, -1.0, 3.0, 1.2, 0.5];
        let top = select_topk_softmax(&logits, 2);
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].0, 3);
        assert_eq!(top[1].0, 1);
        let sum: f32 = top.iter().map(|(_, p)| *p).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(top[0].1 > top[1].1);
    }
}
