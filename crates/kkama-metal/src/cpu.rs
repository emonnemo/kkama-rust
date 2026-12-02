use crate::config::ModelConfig;
use kkama_core::gguf::{
    BLOCK_Q2_0_BYTES, GgufFile, Q2Layout, QK2_0, dequantize_row_q2_0, dot_q2_0_f32,
};
use half::f16;
use rayon::prelude::*;

struct LayerWeights<'a> {
    attn_norm: Vec<f32>,
    attn_q: &'a [u8],
    attn_k: &'a [u8],
    attn_v: &'a [u8],
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    attn_output: &'a [u8],
    ffn_norm: Vec<f32>,
    ffn_gate: &'a [u8],
    ffn_up: &'a [u8],
    ffn_down: &'a [u8],
}

pub struct CpuEngine<'a> {
    pub cfg: ModelConfig,
    pub max_ctx: usize,
    pub layout: Q2Layout,
    token_embd: &'a [u8],
    output_norm: Vec<f32>,
    output_weight: &'a [u8],
    layers: Vec<LayerWeights<'a>>,
    rope_freqs: Vec<f32>,
    rope_mscale: f32,
    // KV cache stored in f16: [layer][pos * kv_dim + ...]
    k_cache: Vec<Vec<f16>>,
    v_cache: Vec<Vec<f16>>,
    // Reusable scratch buffers
    x: Vec<f32>,
    x_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    logits: Vec<f32>,
}

impl<'a> CpuEngine<'a> {
    pub fn new(
        gguf: &'a GgufFile,
        cfg: ModelConfig,
        max_ctx: usize,
        layout: Q2Layout,
    ) -> Result<Self, String> {
        let token_embd = gguf.tensor_bytes("token_embd.weight")?;
        let output_norm = gguf.tensor_f32("output_norm.weight")?;
        let output_weight = gguf.tensor_bytes("output.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            layers.push(LayerWeights {
                attn_norm: gguf.tensor_f32(&format!("blk.{l}.attn_norm.weight"))?,
                attn_q: gguf.tensor_bytes(&format!("blk.{l}.attn_q.weight"))?,
                attn_k: gguf.tensor_bytes(&format!("blk.{l}.attn_k.weight"))?,
                attn_v: gguf.tensor_bytes(&format!("blk.{l}.attn_v.weight"))?,
                attn_q_norm: gguf.tensor_f32(&format!("blk.{l}.attn_q_norm.weight"))?,
                attn_k_norm: gguf.tensor_f32(&format!("blk.{l}.attn_k_norm.weight"))?,
                attn_output: gguf.tensor_bytes(&format!("blk.{l}.attn_output.weight"))?,
                ffn_norm: gguf.tensor_f32(&format!("blk.{l}.ffn_norm.weight"))?,
                ffn_gate: gguf.tensor_bytes(&format!("blk.{l}.ffn_gate.weight"))?,
                ffn_up: gguf.tensor_bytes(&format!("blk.{l}.ffn_up.weight"))?,
                ffn_down: gguf.tensor_bytes(&format!("blk.{l}.ffn_down.weight"))?,
            });
        }

        let (rope_freqs, rope_mscale) = cfg.build_rope_params();
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let q_dim = cfg.n_heads * cfg.head_dim;

        let k_cache = vec![vec![f16::ZERO; max_ctx * kv_dim]; cfg.n_layers];
        let v_cache = vec![vec![f16::ZERO; max_ctx * kv_dim]; cfg.n_layers];

        Ok(Self {
            x: vec![0.0; cfg.hidden_size],
            x_norm: vec![0.0; cfg.hidden_size],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_out: vec![0.0; q_dim],
            proj: vec![0.0; cfg.hidden_size],
            gate: vec![0.0; cfg.intermediate_size],
            up: vec![0.0; cfg.intermediate_size],
            logits: vec![0.0; cfg.vocab_size],
            cfg,
            max_ctx,
            layout,
            token_embd,
            output_norm,
            output_weight,
            layers,
            rope_freqs,
            rope_mscale,
            k_cache,
            v_cache,
        })
    }

    pub fn forward(&mut self, token: u32, pos: usize, compute_logits: bool) -> &[f32] {
        assert!(pos < self.max_ctx, "position {pos} exceeds max_ctx {}", self.max_ctx);

        let hidden = self.cfg.hidden_size;
        let q_dim = self.cfg.n_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let head_dim = self.cfg.head_dim;
        let n_heads = self.cfg.n_heads;
        let n_kv_heads = self.cfg.n_kv_heads;
        let gqa_ratio = n_heads / n_kv_heads;
        let eps = self.cfg.rms_norm_eps;
        let layout = self.layout;

        // 1. Embedding lookup (dequantize Q2_0 row)
        let row_bytes = (hidden / QK2_0) * BLOCK_Q2_0_BYTES;
        let tok_off = (token as usize) * row_bytes;
        dequantize_row_q2_0(&self.token_embd[tok_off..tok_off + row_bytes], &mut self.x, layout);

        // Precompute cos/sin for this position
        let half_dim = head_dim / 2;
        let mut cos_buf = vec![0.0f32; half_dim];
        let mut sin_buf = vec![0.0f32; half_dim];
        let p = pos as f32;
        for i in 0..half_dim {
            let angle = p * self.rope_freqs[i];
            cos_buf[i] = angle.cos() * self.rope_mscale;
            sin_buf[i] = angle.sin() * self.rope_mscale;
        }

        // 2. Transformer layers
        for l in 0..self.cfg.n_layers {
            let layer = &self.layers[l];

            // Pre-attention RMSNorm
            rms_norm(&self.x, &layer.attn_norm, &mut self.x_norm, eps);

            // Q, K, V projections
            matvec_q2_0(layer.attn_q, &self.x_norm, &mut self.q, hidden, layout);
            matvec_q2_0(layer.attn_k, &self.x_norm, &mut self.k, hidden, layout);
            matvec_q2_0(layer.attn_v, &self.x_norm, &mut self.v, hidden, layout);

            // Qwen3 QK-Norm (per head) + NeoX split-half RoPE
            for h in 0..n_heads {
                let qh = &mut self.q[h * head_dim..(h + 1) * head_dim];
                rms_norm_inplace(qh, &layer.attn_q_norm, eps);
                apply_rope_neox(qh, &cos_buf, &sin_buf);
            }
            for h in 0..n_kv_heads {
                let kh = &mut self.k[h * head_dim..(h + 1) * head_dim];
                rms_norm_inplace(kh, &layer.attn_k_norm, eps);
                apply_rope_neox(kh, &cos_buf, &sin_buf);
            }

            // Append K, V to cache
            let cache_off = pos * kv_dim;
            let kc = &mut self.k_cache[l];
            let vc = &mut self.v_cache[l];
            for i in 0..kv_dim {
                kc[cache_off + i] = f16::from_f32(self.k[i]);
                vc[cache_off + i] = f16::from_f32(self.v[i]);
            }

            // Grouped-Query Attention (parallelized across Q heads)
            let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
            let seq_len = pos + 1;
            let q_slice = &self.q;
            let k_slice = &self.k_cache[l];
            let v_slice = &self.v_cache[l];

            self.attn_out
                .par_chunks_mut(head_dim)
                .enumerate()
                .for_each(|(h, out_h)| {
                    let qh = &q_slice[h * head_dim..(h + 1) * head_dim];
                    let kv_h = h / gqa_ratio;
                    let mut scores = vec![0.0f32; seq_len];
                    let mut max_s = f32::NEG_INFINITY;

                    for t in 0..seq_len {
                        let k_off = t * kv_dim + kv_h * head_dim;
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += qh[d] * k_slice[k_off + d].to_f32();
                        }
                        let s = dot * inv_sqrt_d;
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }

                    let mut sum_exp = 0.0f32;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        sum_exp += *s;
                    }
                    let inv_sum = 1.0 / sum_exp;
                    for s in &mut scores {
                        *s *= inv_sum;
                    }

                    out_h.fill(0.0);
                    for t in 0..seq_len {
                        let w = scores[t];
                        let v_off = t * kv_dim + kv_h * head_dim;
                        for d in 0..head_dim {
                            out_h[d] += w * v_slice[v_off + d].to_f32();
                        }
                    }
                });

            // Attention output projection + residual add
            matvec_q2_0(layer.attn_output, &self.attn_out, &mut self.proj, q_dim, layout);
            for i in 0..hidden {
                self.x[i] += self.proj[i];
            }

            // Post-attention RMSNorm
            rms_norm(&self.x, &layer.ffn_norm, &mut self.x_norm, eps);

            // SwiGLU MLP: gate, up, silu(gate) * up, down
            matvec_q2_0(layer.ffn_gate, &self.x_norm, &mut self.gate, hidden, layout);
            matvec_q2_0(layer.ffn_up, &self.x_norm, &mut self.up, hidden, layout);
            for i in 0..self.cfg.intermediate_size {
                let g = self.gate[i];
                let silu = g / (1.0 + (-g).exp());
                self.gate[i] = silu * self.up[i];
            }
            matvec_q2_0(
                layer.ffn_down,
                &self.gate,
                &mut self.proj,
                self.cfg.intermediate_size,
                layout,
            );
            for i in 0..hidden {
                self.x[i] += self.proj[i];
            }
        }

        // 3. Final RMSNorm + LM Head (skip during prompt prefill until last token!)
        if compute_logits {
            rms_norm(&self.x, &self.output_norm, &mut self.x_norm, eps);
            matvec_q2_0(
                self.output_weight,
                &self.x_norm,
                &mut self.logits,
                hidden,
                layout,
            );
        }

        &self.logits
    }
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
fn apply_rope_neox(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = head.len() / 2;
    for i in 0..half {
        let x0 = head[i];
        let x1 = head[i + half];
        head[i] = x0 * cos[i] - x1 * sin[i];
        head[i + half] = x0 * sin[i] + x1 * cos[i];
    }
}

fn matvec_q2_0(weights: &[u8], x: &[f32], out: &mut [f32], in_dim: usize, layout: Q2Layout) {
    let row_bytes = (in_dim / QK2_0) * BLOCK_Q2_0_BYTES;
    out.par_iter_mut().enumerate().for_each(|(row, y)| {
        let start = row * row_bytes;
        *y = dot_q2_0_f32(&weights[start..start + row_bytes], x, layout);
    });
}
