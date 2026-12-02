use std::collections::HashSet;

pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    rng_state: u64,
}

impl Sampler {
    pub fn new(
        temp: f32,
        top_k: usize,
        top_p: f32,
        repeat_penalty: f32,
        repeat_last_n: usize,
        seed: u64,
    ) -> Self {
        Self {
            temp,
            top_k,
            top_p,
            repeat_penalty,
            repeat_last_n,
            rng_state: if seed == 0 { 0x9e3779b97f4a7c15 } else { seed },
        }
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545F4914F6CDD1D);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn compute_distribution(&self, logits: &[f32], history: &[u32]) -> Vec<(u32, f32)> {
        let use_rep = (self.repeat_penalty - 1.0).abs() > 1e-6
            && self.repeat_last_n > 0
            && !history.is_empty();

        let mut pairs: Vec<(u32, f32)> = if use_rep {
            let start = history.len().saturating_sub(self.repeat_last_n);
            let mut seen = HashSet::with_capacity(history.len() - start);
            for &tok in &history[start..] {
                seen.insert(tok);
            }
            let p = self.repeat_penalty;
            logits
                .iter()
                .enumerate()
                .map(|(i, &raw)| {
                    let v = if raw.is_finite() { raw } else { -1e30 };
                    let id = i as u32;
                    let adj = if seen.contains(&id) {
                        if v > 0.0 { v / p } else { v * p }
                    } else {
                        v
                    };
                    (id, adj / self.temp)
                })
                .collect()
        } else {
            logits
                .iter()
                .enumerate()
                .map(|(i, &raw)| {
                    let v = if raw.is_finite() { raw } else { -1e30 };
                    (i as u32, v / self.temp)
                })
                .collect()
        };

        let k = if self.top_k > 0 && self.top_k < pairs.len() {
            self.top_k
        } else {
            pairs.len()
        };

        if k < pairs.len() {
            pairs.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            pairs.truncate(k);
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_v = pairs[0].1;
        let mut sum = 0.0f32;
        for p in &mut pairs {
            p.1 = (p.1 - max_v).exp();
            sum += p.1;
        }
        for p in &mut pairs {
            p.1 /= sum;
        }

        if self.top_p > 0.0 && self.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut cutoff = pairs.len();
            for (i, p) in pairs.iter().enumerate() {
                cum += p.1;
                if cum >= self.top_p {
                    cutoff = i + 1;
                    break;
                }
            }
            pairs.truncate(cutoff);
            let new_sum: f32 = pairs.iter().map(|p| p.1).sum();
            for p in &mut pairs {
                p.1 /= new_sum;
            }
        }
        pairs
    }

    /// Verify a deterministically proposed draft token `draft_tok` against target `logits`.
    /// Returns `(accepted, emitted_token)`:
    /// - When `temp <= 0`: exact greedy argmax comparison (100% bit-identical to non-speculative).
    /// - When `temp > 0`: exact Leviathan et al. rejection sampling for a deterministic draft
    ///   (`q(d) = 1`, accept with prob `p(d)`, else sample from `p` with `d` removed), preserving
    ///   the exact target distribution `p(y)` for every token `y`.
    #[allow(dead_code)]
    pub fn verify_draft_token(
        &mut self,
        logits: &[f32],
        history: &[u32],
        draft_tok: u32,
    ) -> (bool, u32) {
        if self.temp <= 0.0 {
            let best = self.sample_with_history(logits, history);
            return (best == draft_tok, best);
        }

        let pairs = self.compute_distribution(logits, history);
        let p_d = pairs
            .iter()
            .find(|&&(id, _)| id == draft_tok)
            .map_or(0.0f32, |&(_, p)| p);

        let u = self.next_f32();
        if u < p_d {
            return (true, draft_tok);
        }

        let rem = 1.0f32 - p_d;
        if rem <= 1e-7 {
            return (true, draft_tok);
        }

        let r = self.next_f32() * rem;
        let mut acc = 0.0f32;
        let mut fallback = pairs[0].0;
        for &(id, prob) in &pairs {
            if id == draft_tok {
                continue;
            }
            fallback = id;
            acc += prob;
            if r <= acc {
                return (false, id);
            }
        }
        (false, fallback)
    }

    pub fn sample_with_history(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let use_rep =
            (self.repeat_penalty - 1.0).abs() > 1e-6 && self.repeat_last_n > 0 && !history.is_empty();

        if !use_rep {
            return self.sample(logits);
        }

        let start = history.len().saturating_sub(self.repeat_last_n);
        let mut penalized: Vec<f32> = logits.to_vec();
        let mut seen = HashSet::with_capacity(history.len() - start);
        let p = self.repeat_penalty;
        for &tok in &history[start..] {
            let idx = tok as usize;
            if idx < penalized.len() && seen.insert(tok) {
                let v = penalized[idx];
                penalized[idx] = if v > 0.0 { v / p } else { v * p };
            }
        }
        self.sample(&penalized)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temp <= 0.0 {
            return argmax(logits);
        }

        let mut non_finite = 0usize;
        let mut pairs: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &raw)| {
                let v = if raw.is_finite() {
                    raw
                } else {
                    non_finite += 1;
                    -1e30
                };
                (i as u32, v / self.temp)
            })
            .collect();
        if non_finite > 0 {
            eprintln!(
                "[sampler] WARNING: {non_finite}/{} non-finite logits detected (NaN/Inf)",
                logits.len()
            );
        }

        let k = if self.top_k > 0 && self.top_k < pairs.len() {
            self.top_k
        } else {
            pairs.len()
        };

        if k < pairs.len() {
            pairs.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            pairs.truncate(k);
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_v = pairs[0].1;
        let mut sum = 0.0f32;
        for p in &mut pairs {
            p.1 = (p.1 - max_v).exp();
            sum += p.1;
        }
        for p in &mut pairs {
            p.1 /= sum;
        }

        if self.top_p > 0.0 && self.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut cutoff = pairs.len();
            for (i, p) in pairs.iter().enumerate() {
                cum += p.1;
                if cum >= self.top_p {
                    cutoff = i + 1;
                    break;
                }
            }
            pairs.truncate(cutoff);
            let new_sum: f32 = pairs.iter().map(|p| p.1).sum();
            for p in &mut pairs {
                p.1 /= new_sum;
            }
        }

        let r = self.next_f32();
        let mut acc = 0.0f32;
        for &(id, prob) in &pairs {
            acc += prob;
            if r <= acc {
                return id;
            }
        }
        pairs[0].0
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = i;
        }
    }
    best_id as u32
}

/// Streaming stop-sequence filter: buffers only enough trailing text to avoid emitting
/// a partial stop string before we know whether it completes.
pub struct StopFilter {
    stops: Vec<String>,
    max_stop_len: usize,
    pending: String,
    stopped: bool,
}

impl StopFilter {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops,
            max_stop_len,
            pending: String::new(),
            stopped: false,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Push a newly decoded UTF-8 piece and return any safe-to-emit prefix.
    pub fn push(&mut self, piece: &str) -> String {
        if self.stopped {
            return String::new();
        }
        if self.stops.is_empty() {
            return piece.to_string();
        }

        self.pending.push_str(piece);

        // Check if any stop string appears completely in `pending`.
        let mut earliest: Option<usize> = None;
        for stop in &self.stops {
            if let Some(pos) = self.pending.find(stop.as_str()) {
                earliest = Some(earliest.map_or(pos, |e| e.min(pos)));
            }
        }
        if let Some(pos) = earliest {
            self.stopped = true;
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            return emit;
        }

        // Otherwise hold back at most `max_stop_len - 1` bytes (respecting UTF-8 char boundaries).
        let keep = self.max_stop_len.saturating_sub(1);
        if self.pending.len() <= keep {
            return String::new();
        }
        let mut split = self.pending.len() - keep;
        while split > 0 && !self.pending.is_char_boundary(split) {
            split -= 1;
        }
        let emit = self.pending[..split].to_string();
        self.pending.drain(..split);
        emit
    }

    /// Flush any remaining buffered text when generation ends naturally (EOS or max_tokens).
    pub fn finish(&mut self) -> String {
        if self.stopped {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}
