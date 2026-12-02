use kkama_core::gguf::GgufFile;

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub n_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_context_len: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_scaling_type: String,
    pub rope_scaling_factor: f32,
    pub rope_orig_ctx_len: usize,
    pub default_temp: f32,
    pub default_top_k: usize,
    pub default_top_p: f32,
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let arch = gguf.meta_str("general.architecture")?;
        if arch != "qwen3" {
            return Err(format!(
                "kkama-rust only supports 'qwen3' architecture, got '{arch}'"
            ));
        }

        let n_layers = gguf.meta_u32("qwen3.block_count")? as usize;
        let hidden_size = gguf.meta_u32("qwen3.embedding_length")? as usize;
        let intermediate_size = gguf.meta_u32("qwen3.feed_forward_length")? as usize;
        let n_heads = gguf.meta_u32("qwen3.attention.head_count")? as usize;
        let n_kv_heads = gguf.meta_u32("qwen3.attention.head_count_kv")? as usize;
        let head_dim = gguf
            .meta_u32("qwen3.attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(hidden_size / n_heads);
        let max_context_len = gguf.meta_u32("qwen3.context_length")? as usize;
        let rms_norm_eps = gguf.meta_f32("qwen3.attention.layer_norm_rms_epsilon")?;
        let rope_freq_base = gguf.meta_f32("qwen3.rope.freq_base").unwrap_or(1_000_000.0);
        let rope_scaling_type = gguf
            .meta_str("qwen3.rope.scaling.type")
            .unwrap_or("none")
            .to_string();
        let rope_scaling_factor = gguf.meta_f32("qwen3.rope.scaling.factor").unwrap_or(1.0);
        let rope_orig_ctx_len = gguf
            .meta_u32("qwen3.rope.scaling.original_context_length")
            .map(|v| v as usize)
            .unwrap_or(max_context_len);

        let embd = gguf.tensor_info("token_embd.weight")?;
        let vocab_size = embd.dims[1] as usize;

        let default_temp = gguf.meta_f32("general.sampling.temp").unwrap_or(0.5);
        let default_top_k = gguf
            .metadata
            .get("general.sampling.top_k")
            .and_then(|v| v.as_usize())
            .unwrap_or(20);
        let default_top_p = gguf.meta_f32("general.sampling.top_p").unwrap_or(0.85);

        Ok(Self {
            n_layers,
            hidden_size,
            intermediate_size,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_context_len,
            rms_norm_eps,
            rope_freq_base,
            rope_scaling_type,
            rope_scaling_factor,
            rope_orig_ctx_len,
            default_temp,
            default_top_k,
            default_top_p,
        })
    }

    /// Precompute per-pair RoPE inverse frequencies (`head_dim / 2`) and YaRN `mscale`.
    /// Matches `llama.cpp` YaRN RoPE implementation.
    pub fn build_rope_params(&self) -> (Vec<f32>, f32) {
        let half_dim = self.head_dim / 2;
        let base = self.rope_freq_base;

        if self.rope_scaling_type == "yarn" && self.rope_scaling_factor > 1.0 {
            let freq_scale = 1.0 / self.rope_scaling_factor;
            let beta_fast = 32.0f32;
            let beta_slow = 1.0f32;
            let orig_ctx = self.rope_orig_ctx_len as f32;
            let n_dims = self.head_dim as f32;

            let find_corr_dim = |n_rot: f32| -> f32 {
                n_dims * (orig_ctx / (n_rot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln())
            };

            let low = find_corr_dim(beta_fast).floor().max(0.0);
            let mut high = find_corr_dim(beta_slow).ceil().min((half_dim - 1) as f32);
            if (low - high).abs() < 1e-6 {
                high += 0.001;
            }

            let mscale = 1.0 + 0.1 * (1.0 / freq_scale).ln();

            let mut freqs = Vec::with_capacity(half_dim);
            for i in 0..half_dim {
                let theta_extrap = base.powf(-2.0 * (i as f32) / n_dims);
                let theta_interp = freq_scale * theta_extrap;
                let ramp = ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
                let extrap_factor = 1.0 - ramp;
                let theta = theta_interp * (1.0 - extrap_factor) + theta_extrap * extrap_factor;
                freqs.push(theta);
            }
            (freqs, mscale)
        } else {
            let mut freqs = Vec::with_capacity(half_dim);
            for i in 0..half_dim {
                freqs.push(base.powf(-2.0 * (i as f32) / (self.head_dim as f32)));
            }
            (freqs, 1.0)
        }
    }
}
