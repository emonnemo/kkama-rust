# Plan (Step 2): Multi-Token Prediction (MTP) Self-Speculative Decoding for Ternary-Bonsai-2.5-27B

> **Prerequisite:** Complete [PLAN_QWEN35_PREFILL.md](file:///Users/andika/Documents/Self/Projects/kkama-rust/PLAN_QWEN35_PREFILL.md) (Step 1: Batched `PTQ1_0` GEMM prefill) first. MTP verification reuses the exact batched `PTQ1_0` GEMM pipeline from Step 1.

## Goal & Expected Speedup
- **Current decode:** `20.43 tok/s` (~49 ms/token on M2 Pro, 122.5 GB/s).
- **Target decode with MTP (`K = 3` draft tokens):** **`~32–42 tok/s`** (1.6×–2.0× faster) with **100% mathematically lossless** output (identical greedy tokens and exact speculative rejection sampling when `temp > 0`).
- **Why it works on M2 Pro:** `gemm_ptq1_0_batch` verifying `B = K + 1 = 4` tokens reads the 5.71 GB of weights **once** (~55–65 ms total, nearly identical to 1-token GEMV's 49 ms), while the 1-layer MTP draft head (`blk.64`) is only ~1/64th the size (~3–5 ms for 3 draft tokens). At ~2.3–2.8 accepted tokens/step on coding workloads, throughput jumps to ~35–42 tok/s.

---

## Step 1 — Obtain & Inspect the MTP GGUF Variant

PrismML publishes `*-mtp.gguf` variants of Ternary-Bonsai-2.5-27B on Hugging Face (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`) with the extra MTP layer (`blk.64.*`) bundled directly inside the GGUF.

1. Check whether our current GGUF has `blk.64.*` tensors (likely not; `n_layers = 64` had 851 tensors) and download the `-mtp` GGUF variant via `./scripts/download_model.sh`.
2. Inspect exact tensor names, types (`PTQ1_0` vs `Q2_0`/`F16`/`F32`), and metadata keys (`qwen35.nextn_predict_layers`, `prism.hadamard.sign_widths` — check if `10240` is present for `eh_proj`!).
3. Reference implementation is already cloned locally at `/tmp/prism-llama.cpp/src/models/qwen35.cpp` (lines `99–140` for loading, `706–955` for single-step MTP, `967–1315` for chained `K`-step MTP).

---

## Step 2 — MTP Draft Layer Architecture (`blk.64`)

From `/tmp/prism-llama.cpp/src/models/qwen35.cpp`:
- **Tensors in `blk.64`:**
  - Fusion projection: `blk.64.nextn.hnorm.weight` (`5120`), `blk.64.nextn.enorm.weight` (`5120`), `blk.64.nextn.eh_proj.weight` (`10240 -> 5120`).
  - Standard Full Gated Attention layer: `attn_norm`, `attn_q` (`5120 -> 12288`), `attn_k` (`5120 -> 1024`), `attn_v` (`5120 -> 1024`), `attn_q_norm`, `attn_k_norm`, `attn_output` (`6144 -> 5120`).
  - Standard SwiGLU FFN: `post_attention_norm`, `ffn_gate`, `ffn_up`, `ffn_down`.
  - Head: `blk.64.nextn.shared_head_norm.weight` (falls back to `output_norm.weight`), plus optional pruned `blk.64.nextn.draft_head.weight` + `blk.64.nextn.draft_head_ids` (tiny vocab subset for ultra-fast drafting!) or fallback to main `output.weight`.
- **Forward pass for 1 draft step `(token_id, h_in, pos)`:**
  1. `e = embed(token_id)` (same `embed_ptq1_0_inv_hadamard` as main model).
  2. `e_norm = RMSNorm(e, enorm)`, `h_norm = RMSNorm(h_in, hnorm)`.
  3. `concat = [e_norm, h_norm]` (`10240`-dim; note `e_norm` FIRST, `h_norm` SECOND).
  4. `cur = eh_proj * concat` (check whether `eh_proj` is `PTQ1_0`+Hadamard or `F16`/`Q8_0` in the GGUF!).
  5. Run 1 Full Gated Attention block (using its own 1-layer Q8_0 KV cache, ~16 MB at `ctx=8192`) + 1 SwiGLU FFN block → `h_out`.
  6. `logits_draft = draft_head(RMSNorm(h_out, shared_head_norm))` → `argmax` (mapped through `draft_head_ids` if present) → next draft token `d_i`.
  7. Feed `(d_i, h_out, pos + 1)` back into step 1 to chain `K = 3` (configurable via `--mtp-draft K`) draft tokens in **one** Metal command buffer.

---

## Step 3 — Hybrid State Rollback for Speculative Verification

Verification feeds `B = K + 1` tokens `[t_0, d_1, ..., d_K]` through the 64-layer main model in one batched pass (`gemm_ptq1_0_batch`) and outputs logits for **all `K + 1` positions** (`logits_batch[(K + 1) * vocab]`) plus `h_batch[(K + 1) * hidden]` (pre-`output_norm` hidden states for MTP).

- **Full-Attention KV Cache (16 layers + 1 MTP layer):** Rollback is **free** — just set `pos = start_pos + n_accepted` (rejected slots get overwritten on the next step).
- **GDN Recurrent State (48 layers: `conv_states` 5.9 MB + `ssm_states` 72 MB = 78 MB):**
  - Allocate a **`K + 1`-slot state buffer** (`4 × 78 MB ≈ 312 MB` total — comfortably fits inside 16 GB alongside 6.1 GB weights).
  - During the verification pass (`gdn_conv1d_silu_l2_batch` & `gdn_step_batch` with `save_snapshots = true`), write each step `t ∈ 0..K` state to slot `t` (only ~78 MB/step, or even cheaper: copy only on rejection!).
  - **Alternative zero-overhead option (faster when acceptance rate is high):**
    1. Keep 1 backup buffer (`78 MB`, GPU blit copy `<0.4 ms` before verification).
    2. Run `B = K + 1` verification updating states in-place.
    3. If **all `K + 1` accepted** → zero rollback cost!
    4. If **`a < K + 1` accepted** → restore the 78 MB backup (`<0.4 ms`) and replay ONLY `gdn_conv1d` + `gdn_step` for `t = 0..a-1` (no `PTQ1_0` matmuls needed if `qkv_batch` / `decay_batch` / `beta_batch` are kept per layer, or just use the `K + 1`-slot snapshot array so rollback is a **0.0 ms index swap**!).
    - Recommended: **`K + 1`-slot snapshot array for `conv_states` (~24 MB) + `ssm_states` (~288 MB)** → simplest code, **0.0 ms** rollback regardless of acceptance index!

---

## Step 4 — Verification & Acceptance Sampling

1. **Greedy (`temp == 0`):**
   - For `i = 0..K-1`: if `argmax(logits_batch[i]) == d_{i+1}`, accept `d_{i+1}`; else emit `argmax(logits_batch[i])` as the corrected token and stop.
   - If all `K` drafts accepted, also emit bonus token `argmax(logits_batch[K])` (`K + 1` tokens in 1 step!).
2. **Stochastic (`temp > 0`):**
   - Standard Leviathan et al. speculative rejection sampling using draft & target probabilities (exact target distribution preserved), or greedy-verify mode flag if desired.
3. **MTP KV Cache Catch-Up:**
   - During prompt prefill, run the MTP KV-only catch-up pass over prompt tokens (just `eh_proj` + `K`/`V` projection + Q8_0 cache append for `blk.64`, skipping Q/attention/FFN/head — matches `LLAMA_MTP_KV_ONLY` in `qwen35.cpp`!).
   - After each verify step accepting `a` tokens, sync `blk.64`'s KV cache to `pos + a` and seed the next draft chain with `(last_accepted_token, h_batch[a - 1])`.

---

## Step 5 — CLI, Server & Benchmarks

1. Auto-detect MTP in `Qwen35Config::from_gguf` (enable automatically when `blk.64.nextn.eh_proj.weight` exists; add `--no-mtp` and `--mtp-draft K` CLI flags).
2. Wire `forward_speculative(...)` into `run_qwen35` (single-shot + `--chat`) and `server.rs` (`--serve` SSE streaming).
3. **Verification:**
   - **Exact parity:** Run with `--temp 0` both with `--no-mtp` and with MTP enabled on `"What is 2+2?"` and the 120-token Python binary search prompt → outputs must be **100% character-for-character identical**!
   - **Speed benchmark:** Measure `tok/s` and mean accepted tokens/step (`accept_rate`) on coding prompts (binary search, Django views/models, `kkama-agent` multi-turn session). Target: **`~32–42 tok/s`** decode + **`~120–180 tok/s`** prefill on M2 Pro.
