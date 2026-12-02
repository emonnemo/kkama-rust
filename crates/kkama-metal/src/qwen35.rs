use kkama_core::gguf::{
    BLOCK_PTQ1_0_BYTES, GgufFile, GgufValue, QK_PTQ1_0, dequantize_row_ptq1_0, dot_ptq1_0_f32,
};
use half::f16;
use rayon::prelude::*;
use std::collections::HashMap;

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub n_layers: usize,
    pub nextn_predict_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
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
    pub vocab_size: usize,
    pub hadamard_block_size: usize,
    pub hadamard_gdn_v_grouped: bool,
    pub hadamard_signs: HashMap<usize, Vec<f32>>,
    pub default_temp: f32,
    pub default_top_k: usize,
    pub default_top_p: f32,
}

impl Qwen35Config {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let arch = gguf.meta_str("general.architecture")?;
        if arch != "qwen35" {
            return Err(format!("expected 'qwen35' architecture, got '{arch}'"));
        }

        let nextn_predict_layers = gguf
            .meta_u32("qwen35.nextn_predict_layers")
            .unwrap_or(0) as usize;
        let block_count = gguf.meta_u32("qwen35.block_count")? as usize;
        let n_layers = block_count.saturating_sub(nextn_predict_layers);
        let hidden_size = gguf.meta_u32("qwen35.embedding_length")? as usize;
        let intermediate_size = gguf.meta_u32("qwen35.feed_forward_length")? as usize;
        let n_heads = gguf.meta_u32("qwen35.attention.head_count")? as usize;
        let n_kv_heads = gguf.meta_u32("qwen35.attention.head_count_kv")? as usize;
        let head_dim = gguf.meta_u32("qwen35.attention.key_length")? as usize;
        let rope_dim = gguf.meta_u32("qwen35.rope.dimension_count")? as usize;
        let rope_freq_base = gguf.meta_f32("qwen35.rope.freq_base").unwrap_or(10_000_000.0);
        let rms_norm_eps = gguf.meta_f32("qwen35.attention.layer_norm_rms_epsilon")?;
        let full_attn_interval = gguf.meta_u32("qwen35.full_attention_interval").unwrap_or(4) as usize;
        let ssm_conv_kernel = gguf.meta_u32("qwen35.ssm.conv_kernel")? as usize;
        let ssm_state_size = gguf.meta_u32("qwen35.ssm.state_size")? as usize;
        let ssm_group_count = gguf.meta_u32("qwen35.ssm.group_count")? as usize;
        let ssm_dt_rank = gguf.meta_u32("qwen35.ssm.time_step_rank")? as usize;
        let ssm_inner_size = gguf.meta_u32("qwen35.ssm.inner_size")? as usize;

        let embd = gguf.tensor_info("token_embd.weight")?;
        let vocab_size = embd.dims[1] as usize;

        let hadamard_block_size = gguf
            .meta_u32("prism.hadamard.block_size")
            .unwrap_or(1024) as usize;
        let hadamard_gdn_v_grouped = gguf
            .metadata
            .get("prism.hadamard.gdn_v_grouped")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let mut hadamard_signs = HashMap::new();
        if let (Some(widths_val), Some(values_val)) = (
            gguf.metadata.get("prism.hadamard.sign_widths").and_then(|v| v.as_array()),
            gguf.metadata.get("prism.hadamard.sign_values").and_then(|v| v.as_array()),
        ) {
            let mut off = 0usize;
            for wv in widths_val {
                let w = wv.as_usize().ok_or("invalid prism.hadamard.sign_widths entry")?;
                let mut vec = Vec::with_capacity(w);
                for sv in &values_val[off..off + w] {
                    let sign = match *sv {
                        GgufValue::I32(x) => x as f32,
                        GgufValue::U32(x) => x as f32,
                        GgufValue::F32(x) => x,
                        _ => return Err("invalid prism.hadamard.sign_values entry".into()),
                    };
                    vec.push(sign);
                }
                hadamard_signs.insert(w, vec);
                off += w;
            }
        }

        let default_temp = gguf.meta_f32("general.sampling.temp").unwrap_or(0.6);
        let default_top_k = gguf
            .metadata
            .get("general.sampling.top_k")
            .and_then(|v| v.as_usize())
            .unwrap_or(20);
        let default_top_p = gguf.meta_f32("general.sampling.top_p").unwrap_or(0.95);

        Ok(Self {
            n_layers,
            nextn_predict_layers,
            hidden_size,
            intermediate_size,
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
            vocab_size,
            hadamard_block_size,
            hadamard_gdn_v_grouped,
            hadamard_signs,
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

    pub fn build_rope_freqs(&self) -> Vec<f32> {
        let half = self.rope_dim / 2;
        let base = self.rope_freq_base;
        (0..half)
            .map(|i| base.powf(-2.0 * (i as f32) / (self.rope_dim as f32)))
            .collect()
    }
}

enum AttnLayerWeights<'a> {
    Recurrent {
        attn_qkv: &'a [u8],   // (5120, 10240) PTQ1_0
        attn_gate: &'a [u8],  // (5120, 6144)  PTQ1_0
        ssm_alpha: Vec<f32>,  // (5120, 48)    F32
        ssm_beta: Vec<f32>,   // (5120, 48)    F32
        ssm_a: Vec<f32>,      // (48)          F32
        ssm_dt_bias: Vec<f32>,// (48)          F32
        ssm_conv1d: Vec<f32>, // (4, 10240)    F32
        ssm_norm: Vec<f32>,   // (128)         F32
        ssm_out: &'a [u8],    // (6144, 5120)  PTQ1_0
        recr_idx: usize,
    },
    FullAttn {
        attn_q: &'a [u8],      // (5120, 12288) PTQ1_0 (interleaved Q + Gate per head)
        attn_k: &'a [u8],      // (5120, 1024)  PTQ1_0
        attn_v: &'a [u8],      // (5120, 1024)  PTQ1_0
        attn_q_norm: Vec<f32>, // (256)         F32
        attn_k_norm: Vec<f32>, // (256)         F32
        attn_output: &'a [u8], // (6144, 5120)  PTQ1_0
        attn_idx: usize,
    },
}

struct Qwen35Layer<'a> {
    attn_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    attn: AttnLayerWeights<'a>,
    ffn_gate: &'a [u8],
    ffn_up: &'a [u8],
    ffn_down: &'a [u8],
}

pub struct Qwen35CpuEngine<'a> {
    pub cfg: Qwen35Config,
    pub max_ctx: usize,
    token_embd: &'a [u8],
    output_norm: Vec<f32>,
    output_weight: &'a [u8],
    layers: Vec<Qwen35Layer<'a>>,
    rope_freqs: Vec<f32>,
    // Full attention KV cache (only 16 layers * 4 KV heads * 256 = tiny!)
    k_cache: Vec<Vec<f16>>,
    v_cache: Vec<Vec<f16>>,
    // Recurrent GDN state (48 layers):
    // conv_state: [3 * conv_channels] (oldest..newest)
    // ssm_state:  [num_v_heads * state_size * state_size] (row = v_dim, col = k_dim)
    conv_states: Vec<Vec<f32>>,
    ssm_states: Vec<Vec<f32>>,
    // Scratch
    x: Vec<f32>,
    x_norm: Vec<f32>,
    x_hdmd: Vec<f32>,
    logits: Vec<f32>,
}

impl<'a> Qwen35CpuEngine<'a> {
    pub fn new(gguf: &'a GgufFile, cfg: Qwen35Config, max_ctx: usize) -> Result<Self, String> {
        let token_embd = gguf.tensor_bytes("token_embd.weight")?;
        let output_norm = gguf.tensor_f32("output_norm.weight")?;
        let output_weight = gguf.tensor_bytes("output.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut recr_idx = 0usize;
        let mut attn_idx = 0usize;

        for l in 0..cfg.n_layers {
            let attn_norm = gguf.tensor_f32(&format!("blk.{l}.attn_norm.weight"))?;
            let post_attn_norm = gguf.tensor_f32(&format!("blk.{l}.post_attention_norm.weight"))?;
            let attn = if cfg.is_recurrent(l) {
                let w = AttnLayerWeights::Recurrent {
                    attn_qkv: gguf.tensor_bytes(&format!("blk.{l}.attn_qkv.weight"))?,
                    attn_gate: gguf.tensor_bytes(&format!("blk.{l}.attn_gate.weight"))?,
                    ssm_alpha: gguf.tensor_f32(&format!("blk.{l}.ssm_alpha.weight"))?,
                    ssm_beta: gguf.tensor_f32(&format!("blk.{l}.ssm_beta.weight"))?,
                    ssm_a: gguf.tensor_f32(&format!("blk.{l}.ssm_a"))?,
                    ssm_dt_bias: gguf.tensor_f32(&format!("blk.{l}.ssm_dt.bias"))?,
                    ssm_conv1d: gguf.tensor_f32(&format!("blk.{l}.ssm_conv1d.weight"))?,
                    ssm_norm: gguf.tensor_f32(&format!("blk.{l}.ssm_norm.weight"))?,
                    ssm_out: gguf.tensor_bytes(&format!("blk.{l}.ssm_out.weight"))?,
                    recr_idx,
                };
                recr_idx += 1;
                w
            } else {
                let w = AttnLayerWeights::FullAttn {
                    attn_q: gguf.tensor_bytes(&format!("blk.{l}.attn_q.weight"))?,
                    attn_k: gguf.tensor_bytes(&format!("blk.{l}.attn_k.weight"))?,
                    attn_v: gguf.tensor_bytes(&format!("blk.{l}.attn_v.weight"))?,
                    attn_q_norm: gguf.tensor_f32(&format!("blk.{l}.attn_q_norm.weight"))?,
                    attn_k_norm: gguf.tensor_f32(&format!("blk.{l}.attn_k_norm.weight"))?,
                    attn_output: gguf.tensor_bytes(&format!("blk.{l}.attn_output.weight"))?,
                    attn_idx,
                };
                attn_idx += 1;
                w
            };

            layers.push(Qwen35Layer {
                attn_norm,
                post_attn_norm,
                attn,
                ffn_gate: gguf.tensor_bytes(&format!("blk.{l}.ffn_gate.weight"))?,
                ffn_up: gguf.tensor_bytes(&format!("blk.{l}.ffn_up.weight"))?,
                ffn_down: gguf.tensor_bytes(&format!("blk.{l}.ffn_down.weight"))?,
            });
        }

        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let conv_channels =
            cfg.ssm_inner_size + 2 * cfg.ssm_group_count * cfg.ssm_state_size;
        let ssm_state_len = cfg.ssm_dt_rank * cfg.ssm_state_size * cfg.ssm_state_size;

        let k_cache = vec![vec![f16::ZERO; max_ctx * kv_dim]; attn_idx];
        let v_cache = vec![vec![f16::ZERO; max_ctx * kv_dim]; attn_idx];
        let conv_states = vec![vec![0.0f32; (cfg.ssm_conv_kernel - 1) * conv_channels]; recr_idx];
        let ssm_states = vec![vec![0.0f32; ssm_state_len]; recr_idx];
        let rope_freqs = cfg.build_rope_freqs();

        Ok(Self {
            x: vec![0.0; cfg.hidden_size],
            x_norm: vec![0.0; cfg.hidden_size],
            x_hdmd: vec![0.0; cfg.hidden_size],
            logits: vec![0.0; cfg.vocab_size],
            cfg,
            max_ctx,
            token_embd,
            output_norm,
            output_weight,
            layers,
            rope_freqs,
            k_cache,
            v_cache,
            conv_states,
            ssm_states,
        })
    }

    pub fn forward(&mut self, token: u32, pos: usize, compute_logits: bool) -> &[f32] {
        assert!(pos < self.max_ctx);
        let hidden = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let blk_sz = self.cfg.hadamard_block_size;

        // 1. Embedding lookup (PTQ1_0) + inverse Hadamard: h = D * (H * z)
        let embd_row_bytes = (hidden / QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES;
        let off = (token as usize) * embd_row_bytes;
        dequantize_row_ptq1_0(&self.token_embd[off..off + embd_row_bytes], &mut self.x);
        fwht_blocks_inplace(&mut self.x, blk_sz);
        if let Some(signs) = self.cfg.hadamard_signs.get(&hidden) {
            for i in 0..hidden {
                self.x[i] *= signs[i];
            }
        }

        // Precompute partial RoPE cos/sin for full-attention layers (first rope_dim = 64 dims)
        let half_rot = self.cfg.rope_dim / 2;
        let mut cos_buf = vec![0.0f32; half_rot];
        let mut sin_buf = vec![0.0f32; half_rot];
        for i in 0..half_rot {
            let angle = (pos as f32) * self.rope_freqs[i];
            cos_buf[i] = angle.cos();
            sin_buf[i] = angle.sin();
        }

        let signs_hidden = self.cfg.hadamard_signs.get(&hidden);
        let signs_inner = self.cfg.hadamard_signs.get(&self.cfg.ssm_inner_size);
        let signs_inter = self.cfg.hadamard_signs.get(&self.cfg.intermediate_size);

        let mut attn_delta = vec![0.0f32; hidden];
        let mut ffn_gate = vec![0.0f32; self.cfg.intermediate_size];
        let mut ffn_up = vec![0.0f32; self.cfg.intermediate_size];
        let mut ffn_down = vec![0.0f32; hidden];

        for l in 0..self.cfg.n_layers {
            let layer = &self.layers[l];

            // Pre-attention RMSNorm
            rms_norm(&self.x, &layer.attn_norm, &mut self.x_norm, eps);
            // Forward Hadamard on x_norm: H * (D * x_norm)
            apply_hadamard_fwd(&self.x_norm, signs_hidden, blk_sz, &mut self.x_hdmd);

            match &layer.attn {
                AttnLayerWeights::Recurrent {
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
                    let s_dim = self.cfg.ssm_state_size; // 128
                    let n_k = self.cfg.ssm_group_count;  // 16
                    let n_v = self.cfg.ssm_dt_rank;      // 48
                    let d_inner = self.cfg.ssm_inner_size; // 6144
                    let conv_ch = d_inner + 2 * n_k * s_dim; // 10240
                    let k_sz = self.cfg.ssm_conv_kernel; // 4

                    let mut qkv_mixed = vec![0.0f32; conv_ch];
                    let mut z = vec![0.0f32; d_inner];
                    matvec_ptq1_0(attn_qkv, &self.x_hdmd, &mut qkv_mixed, hidden);
                    matvec_ptq1_0(attn_gate, &self.x_hdmd, &mut z, hidden);

                    // beta = sigmoid(ssm_beta @ x_norm), gate = softplus(ssm_alpha @ x_norm + dt_bias) * ssm_a
                    let mut beta = vec![0.0f32; n_v];
                    let mut gate = vec![0.0f32; n_v];
                    for h in 0..n_v {
                        let a_row = &ssm_alpha[h * hidden..(h + 1) * hidden];
                        let b_row = &ssm_beta[h * hidden..(h + 1) * hidden];
                        let mut av = 0.0f32;
                        let mut bv = 0.0f32;
                        for i in 0..hidden {
                            let xi = self.x_norm[i];
                            av += a_row[i] * xi;
                            bv += b_row[i] * xi;
                        }
                        beta[h] = 1.0 / (1.0 + (-bv).exp());
                        let ab = av + ssm_dt_bias[h];
                        let sp = if ab > 20.0 { ab } else { (1.0 + ab.exp()).ln() };
                        gate[h] = sp * ssm_a[h];
                    }

                    // Causal depthwise Conv1D + SiLU
                    let cstate = &mut self.conv_states[*recr_idx];
                    let mut conv_out = vec![0.0f32; conv_ch];
                    for ch in 0..conv_ch {
                        let w = &ssm_conv1d[ch * k_sz..(ch + 1) * k_sz];
                        let c0 = cstate[ch];
                        let c1 = cstate[conv_ch + ch];
                        let c2 = cstate[2 * conv_ch + ch];
                        let cur = qkv_mixed[ch];
                        let y = c0 * w[0] + c1 * w[1] + c2 * w[2] + cur * w[3];
                        cstate[ch] = c1;
                        cstate[conv_ch + ch] = c2;
                        cstate[2 * conv_ch + ch] = cur;
                        conv_out[ch] = y / (1.0 + (-y).exp());
                    }

                    // Split Q (16*128), K (16*128), V (48*128) and L2-normalize Q and K per head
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

                    // Gated DeltaNet recurrent update (parallel across 48 v-heads!)
                    let q_scale = 1.0 / (s_dim as f32).sqrt();
                    let state_all = &mut self.ssm_states[*recr_idx];
                    let mut gdn_out = vec![0.0f32; d_inner];

                    state_all
                        .par_chunks_mut(s_dim * s_dim)
                        .zip(gdn_out.par_chunks_mut(s_dim))
                        .enumerate()
                        .for_each(|(h, (s_h, o_h))| {
                            let kh_idx = h % n_k; // tiled repeat order!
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
                    for h in 0..n_v {
                        let o_h = &gdn_out[h * s_dim..(h + 1) * s_dim];
                        let z_h = &z[h * s_dim..(h + 1) * s_dim];
                        let mut tmp = vec![0.0f32; s_dim];
                        rms_norm(o_h, ssm_norm, &mut tmp, eps);
                        let dst_h = if self.cfg.hadamard_gdn_v_grouped {
                            // Permute tiled [hd=128, nk=16, rep=3] -> grouped [hd=128, rep=3, nk=16]
                            let rep = n_v / n_k;
                            let r = h / n_k;
                            let k = h % n_k;
                            k * rep + r
                        } else {
                            h
                        };
                        let dst = &mut norm_gated[dst_h * s_dim..(dst_h + 1) * s_dim];
                        for d in 0..s_dim {
                            let zv = z_h[d];
                            dst[d] = (zv / (1.0 + (-zv).exp())) * tmp[d];
                        }
                    }

                    // Hadamard on 6144 + ssm_out PTQ1_0 projection
                    let mut ssm_in_hdmd = vec![0.0f32; d_inner];
                    apply_hadamard_fwd(&norm_gated, signs_inner, blk_sz, &mut ssm_in_hdmd);
                    matvec_ptq1_0(ssm_out, &ssm_in_hdmd, &mut attn_delta, d_inner);
                }

                AttnLayerWeights::FullAttn {
                    attn_q,
                    attn_k,
                    attn_v,
                    attn_q_norm,
                    attn_k_norm,
                    attn_output,
                    attn_idx,
                } => {
                    let n_h = self.cfg.n_heads;      // 24
                    let n_kv = self.cfg.n_kv_heads;  // 4
                    let hd = self.cfg.head_dim;      // 256
                    let q_dim = n_h * hd;            // 6144
                    let kv_dim = n_kv * hd;          // 1024
                    let gqa_ratio = n_h / n_kv;      // 6

                    let mut q_full = vec![0.0f32; q_dim * 2]; // 12288
                    let mut k_cur = vec![0.0f32; kv_dim];
                    let mut v_cur = vec![0.0f32; kv_dim];
                    matvec_ptq1_0(attn_q, &self.x_hdmd, &mut q_full, hidden);
                    matvec_ptq1_0(attn_k, &self.x_hdmd, &mut k_cur, hidden);
                    matvec_ptq1_0(attn_v, &self.x_hdmd, &mut v_cur, hidden);

                    // Split Q and Gate from interleaved q_full, apply QK-Norm + partial NeoX RoPE (0..64)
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

                    // Causal GQA attention (24:4, hd=256)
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
                                let w = scores[t];
                                let v_off = t * kv_dim + kv_h * hd;
                                for d in 0..hd {
                                    out_h[d] += w * v_slice[v_off + d].to_f32();
                                }
                            }
                        });

                    // Output gating: attn_out *= sigmoid(q_gate)
                    for i in 0..q_dim {
                        attn_out[i] *= 1.0 / (1.0 + (-q_gate[i]).exp());
                    }

                    // Hadamard on 6144 + attn_output PTQ1_0 projection
                    let mut attn_in_hdmd = vec![0.0f32; q_dim];
                    apply_hadamard_fwd(&attn_out, signs_inner, blk_sz, &mut attn_in_hdmd);
                    matvec_ptq1_0(attn_output, &attn_in_hdmd, &mut attn_delta, q_dim);
                }
            }

            // Residual add after attention
            for i in 0..hidden {
                self.x[i] += attn_delta[i];
            }

            // Post-attention RMSNorm + Hadamard + SwiGLU FFN + residual add
            rms_norm(&self.x, &layer.post_attn_norm, &mut self.x_norm, eps);
            apply_hadamard_fwd(&self.x_norm, signs_hidden, blk_sz, &mut self.x_hdmd);

            matvec_ptq1_0(layer.ffn_gate, &self.x_hdmd, &mut ffn_gate, hidden);
            matvec_ptq1_0(layer.ffn_up, &self.x_hdmd, &mut ffn_up, hidden);
            for i in 0..self.cfg.intermediate_size {
                let g = ffn_gate[i];
                ffn_gate[i] = (g / (1.0 + (-g).exp())) * ffn_up[i];
            }

            let mut ffn_in_hdmd = vec![0.0f32; self.cfg.intermediate_size];
            apply_hadamard_fwd(&ffn_gate, signs_inter, blk_sz, &mut ffn_in_hdmd);
            matvec_ptq1_0(
                layer.ffn_down,
                &ffn_in_hdmd,
                &mut ffn_down,
                self.cfg.intermediate_size,
            );

            for i in 0..hidden {
                self.x[i] += ffn_down[i];
            }
        }

        // 3. Final RMSNorm + Hadamard + LM Head
        if compute_logits {
            rms_norm(&self.x, &self.output_norm, &mut self.x_norm, eps);
            apply_hadamard_fwd(&self.x_norm, signs_hidden, blk_sz, &mut self.x_hdmd);
            matvec_ptq1_0(self.output_weight, &self.x_hdmd, &mut self.logits, hidden);
        }

        &self.logits
    }
}

#[inline]
fn fwht_blocks_inplace(x: &mut [f32], block_size: usize) {
    let scale = 1.0 / (block_size as f32).sqrt();
    for chunk in x.chunks_exact_mut(block_size) {
        let mut len = 1usize;
        while len < block_size {
            let step = len * 2;
            let mut i = 0;
            while i < block_size {
                for j in 0..len {
                    let u = chunk[i + j];
                    let v = chunk[i + j + len];
                    chunk[i + j] = u + v;
                    chunk[i + j + len] = u - v;
                }
                i += step;
            }
            len = step;
        }
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
}

#[inline]
fn apply_hadamard_fwd(x: &[f32], signs: Option<&Vec<f32>>, block_size: usize, out: &mut [f32]) {
    if let Some(s) = signs {
        for i in 0..x.len() {
            out[i] = x[i] * s[i];
        }
    } else {
        out.copy_from_slice(x);
    }
    fwht_blocks_inplace(out, block_size);
}

#[inline]
fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32], eps: f32) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv_rms = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * w[i];
    }
}

#[inline]
fn rms_norm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv_rms = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv_rms * w[i];
    }
}

#[inline]
fn apply_rope_partial_neox(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len(); // 32 (for rope_dim = 64; dims 64..256 stay unchanged)
    for i in 0..half {
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * cos[i] - x1 * sin[i];
        head[i + half] = x0 * sin[i] + x1 * cos[i];
    }
}

fn matvec_ptq1_0(weights: &[u8], x: &[f32], out: &mut [f32], in_dim: usize) {
    let row_bytes = (in_dim / QK_PTQ1_0) * BLOCK_PTQ1_0_BYTES;
    out.par_iter_mut().enumerate().for_each(|(row, y)| {
        let start = row * row_bytes;
        *y = dot_ptq1_0_f32(&weights[start..start + row_bytes], x);
    });
}
