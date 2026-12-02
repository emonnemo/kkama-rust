use crate::sampler::Sampler;

/// Result of one speculative decoding step (`1..=(draft_k + 1)` tokens).
pub struct SpecStepResult {
    /// Newly produced tokens: `[accepted_draft_1, ..., accepted_draft_m, next_token]`.
    /// All tokens except the last have already been committed into engine state along
    /// with the input `anchor_tok`; the last token is the uncommitted next anchor token.
    pub tokens: Vec<u32>,
    pub drafted: usize,
    pub accepted: usize,
}

/// Snapshot of a hybrid recurrent engine's state (GDN conv/ssm states + optional MTP state)
/// at a prompt prefix boundary. Append-only full-attention KV caches need no copying.
#[derive(Debug, Clone)]
pub struct RecurrentCheckpoint {
    pub tokens: Vec<u32>,
    pub conv_bytes: Vec<u8>,
    pub ssm_bytes: Vec<u8>,
    pub mtp_pending_h: Vec<f32>,
}

/// Backend-agnostic inference engine interface consumed by `kkama_core::server::serve`.
pub trait InferenceEngine {
    fn model_id(&self) -> &str;
    fn device_name(&self) -> &str;
    fn state_ram_mb(&self) -> f64;

    fn is_recurrent(&self) -> bool {
        false
    }

    fn reset_state(&mut self) {}

    fn prefill_prefix_no_logits(&mut self, _tokens: &[u32], _start_pos: usize) {}

    fn save_checkpoint_slot(&self, _tokens: &[u32], _slot: &mut Option<RecurrentCheckpoint>) {}

    fn restore_checkpoint(&mut self, _ckpt: &RecurrentCheckpoint) {}

    fn prefill_from(&mut self, tokens: &[u32], start_pos: usize) -> &[f32];

    fn forward(&mut self, token: u32, pos: usize) -> &[f32];

    fn mtp_draft_k(&self) -> usize {
        0
    }

    fn mtp_enabled(&self) -> bool {
        self.mtp_draft_k() > 0
    }

    fn speculative_step(
        &mut self,
        anchor_tok: u32,
        pos: usize,
        sampler: &mut Sampler,
        history: &[u32],
        _is_eos: &dyn Fn(u32) -> bool,
    ) -> SpecStepResult {
        let logits = self.forward(anchor_tok, pos);
        let next_tok = sampler.sample_with_history(logits, history);
        SpecStepResult {
            tokens: vec![next_tok],
            drafted: 0,
            accepted: 0,
        }
    }
}
