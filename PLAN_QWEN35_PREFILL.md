# Plan: Batched `PTQ1_0` GEMM Prefill for Ternary-Bonsai-2.5-27B (`qwen35`)

## Context & Current Baseline
- **Repo:** `/Users/andika/Documents/Self/Projects/kkama-rust`
- **Model:** `./models/Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`
  - Architecture `qwen35`: 64 layers (48 Gated DeltaNet + 16 Full Gated Attention at `(l + 1) % 4 == 0`), `hidden=5120`, `inter=17408`, `d_inner=6144`, `conv_ch=10240`, `n_k=16`, `n_v=48`, `s_dim=128`, `n_heads=24`, `n_kv_heads=4`, `head_dim=256`, `rope_dim=64`, `vocab=248320`, `hadamard=1024`, `gdn_v_grouped=true`, `PTQ1_0` (28 bytes per 128 weights).
- **Verified baseline on Mac M2 Pro (16 GB Unified RAM, 200 GB/s):**
  - **Decode:** `20.43 tok/s` (~122.5 GB/s, 142 MB state RAM at `ctx=2048`) — **do not regress**.
  - **Prefill:** `~20.7 tok/s` (currently single-token GEMV loop, so ~600-token `kkama-agent` turn 1 takes ~30 s).
- **Goal:** Add batched `PREFILL_CHUNK = 32` Metal kernels to reach **`~120–180+ tok/s` prefill** (~3–5 s for 600 tokens) with 100% greedy token parity and zero decode regression.
- **Build & run notes:**
  - Build sandboxed with: `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer /Users/andika/.cargo/bin/cargo build --release --offline --bins`
  - Running Metal GPU binaries requires GPU access outside the sandbox.

---

## Step 1 — Add Batched Kernels to `src/shaders/bonsai_qwen35.metal`

Keep all existing single-token decode kernels untouched. Add batched (`B <= 32`) kernels:

1. **`embed_ptq1_0_inv_hadamard_batch`**
   - 2D grid `(hidden / 1024, B)`, 256 threads/TG.
   - Reads `token_ids[t]`, writes `x_batch[t * hidden ..]`.

2. **`rmsnorm_hadamard_prep_ptq1_batch`** & **`hadamard_prep_ptq1_batch`**
   - 2D grid `(dim / 1024, B)`, 256 threads/TG.
   - Writes `act_batch[t * act_stride ..]` (where `act_stride = (dim / 128) * 8` `Ptq1LaneAct` entries) and optionally `x_norm_batch[t * dim ..]` when `write_norm != 0` (needed on GDN layers for `alpha`/`beta`).

3. **`gemm_ptq1_0_batch`** *(core speedup)*
   - Reuse the proven **2.5 KB pre-converted FP16 threadgroup LUT** (`threadgroup half4 lut_lo[256]` + `threadgroup half lut_hi[256]`) and **coalesced `uint qhd`** load from `gemv_ptq1_0`.
   - Tile shape: **`NSG = 4` (128 threads/TG), `NR = 1` row × `BT = 16` tokens per simdgroup** (`4 rows × 16 tokens` per TG; 2D grid `(out_dim.div_ceil(4), B.div_ceil(16))`).
   - Per `PTQ1_0` block (`blk = ix; blk < n_blocks; blk += 4`):
     - Load and LUT-decode `half4 w0, w1, w2, w3` + `half d` **once** for the weight row.
     - Loop `t = 0..bt` (`bt = min(16, B - t_base)`) accumulating `float s[16]` against `act_batch[(t_base + t) * act_stride + blk * 8 + it]` → **16× fewer weight reads & LUT lookups**.
   - Support `add_res` flag (for `ssm_out`, `attn_output`, `ffn_down` residual adds into `x_batch`).
   - **MSL gotcha:** When `tgp_id` is `uint2 [[threadgroup_position_in_grid]]`, use `uint tid [[thread_index_in_threadgroup]]` (not `[[thread_position_in_threadgroup]]`).

4. **`swiglu_inplace_batch`**
   - 1D grid `((B * inter + 255) / 256)`, 256 threads/TG: `gate[i] = (gate[i] / (1.0f + exp(-gate[i]))) * up[i]`.

5. **Batched GDN kernels (register-resident state across all `B` tokens)**
   - **`gdn_alpha_beta_batch`**: 2D grid `(48, B)`, 128 threads/TG → `decay_batch[t * 48 + h]`, `beta_batch[t * 48 + h]`.
   - **`gdn_conv1d_silu_l2_batch`**: 1D grid `80` TGs (1 per head: 16 Q + 16 K + 48 V), 32 threads/TG. Load `c0, c1, c2` once into registers, loop `t = 0..B-1` computing Conv1D + SiLU + Q/K L2-norm into `conv_silu_batch[t * conv_ch ..]`, then write final `c0, c1, c2` back to `conv_state` once.
   - **`gdn_step_batch`**: 1D grid `48` TGs (1 per v-head), 128 threads/TG (4 simdgroups × 32 rows of `S[h]`). For each row `r`, load `float4 sv = float4(ssm_state4[...])` **once**, loop `t = 0..B-1` updating `sv` in registers and writing `gdn_out_batch[t * d_inner + h * 128 + r]`, then store `half4(sv)` back **once** (**32× less `ssm_state` DRAM traffic during prefill**).
   - **`gdn_norm_gated_perm_batch`**: 2D grid `(48, B)`, 32 threads/TG (1 simdgroup = 32 × `float4` = 128 dims). Per-head RMSNorm + `silu(z_batch)` + tiled→grouped head permutation into `norm_gated_batch`.

6. **Batched Full-Attention kernels**
   - **`full_qk_norm_rope_kv_q8_batch`**: 2D grid `(n_heads + n_kv_heads = 28, B)`, 64 threads/TG. Computes Q-split, QK-Norm, partial NeoX RoPE (`0..64`) at `pos = start_pos + t`, and writes Q8_0 K/V cache at `pos`.
   - **`full_attn_gqa_prefill_q8`**: 2D grid `(n_heads = 24, B)`, 128 threads/TG. Causal online-softmax attention over `0 .. start_pos + t` using Q8_0 KV cache + sigmoid gate into `norm_gated_batch[t * q_dim ..]`.

---

## Step 2 — Wire Batched Prefill into `src/qwen35_metal.rs`

1. Add `const PREFILL_CHUNK: usize = 32;` and allocate batch scratch buffers (~12 MB total):
   - `token_ids_buf` (`32 * 4 B`)
   - `x_batch` (`32 * 5120 * 4 B`)
   - `x_norm_batch` (`32 * 5120 * 4 B`)
   - `act_batch` (`32 * (17408 / 128) * 8 * 32 B` = ~1.1 MB)
   - `qkv_batch` (`32 * 12288 * 4 B`)
   - `z_batch`, `gate_batch`, `norm_gated_batch`, `gdn_out_batch` (`4 * 32 * 6144 * 4 B`)
   - `k_batch`, `v_batch` (`2 * 32 * 1024 * 4 B`)
   - `conv_silu_batch` (`32 * 10240 * 4 B`)
   - `decay_batch`, `beta_batch` (`2 * 32 * 48 * 4 B`)
   - `ffn_gate_batch`, `ffn_up_batch` (`2 * 32 * 17408 * 4 B`)
2. Compile the new batched pipelines in `Qwen35MetalEngine::new`.
3. Update `prefill_from(&mut self, tokens: &[u32], start_pos: usize)`:
   - If `tokens.len() == 1`, keep the existing single-token `encode_token` path.
   - Otherwise loop in chunks of up to `PREFILL_CHUNK = 32` tokens:
     - Copy chunk token IDs into `token_ids_buf`.
     - Encode all 64 layers with `encode_prefill_chunk(enc, chunk.len(), pos)`.
     - On the **last chunk only**, run the LM head on the final token `x_batch[(chunk.len() - 1) * hidden ..]` using the existing `rmsnorm_hadamard_prep_ptq1` + `gemv_ptq1_0` (with buffer offset into `x_batch`) into `logits_buf`.
     - Commit & `wait_until_completed()` per 32-token chunk.

---

## Step 3 — UX Polish in `src/server.rs` (and optional `src/bin/kkama-agent.rs`)

- In `src/server.rs`, log immediately when a request starts prefilling (before `engine.prefill_from`):
  `eprintln!("[server] #{req_id} prefilling {} tok ({} cached)...", new_prompt.len(), common);`
- Optional in `src/bin/kkama-agent.rs`: print a lightweight waiting indicator (e.g., `...` flushed to stderr) while awaiting the first SSE chunk, and clear it when streaming begins.

---

## Step 4 — Verification & Benchmarks

1. **Build cleanly (0 warnings):**
   ```bash
   DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer /Users/andika/.cargo/bin/cargo build --release --offline --bins
   ```
2. **Greedy CPU/Metal parity check:**
   ```bash
   ./target/release/kkama-rust -m ./models/Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf -p "What is 2+2?" --temp 0 -n 16 -c 512
   ```
   - Must output exact: `2 + 2 = **4**`
3. **Coding parity + decode regression check:**
   ```bash
   ./target/release/kkama-rust -m ./models/Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf -p "Write a concise Python function implementing binary search with type annotations and a short docstring." --temp 0 -n 128 -c 2048
   ```
   - Must match exact binary search output and stay around **`~20.4 tok/s` decode**.
4. **Long-prompt prefill benchmark (~600–1000 tokens):**
   - Feed a ~600-token prompt (e.g., `src/main.rs` excerpt or tool schema text) with `--temp 0 -n 32 -c 4096`.
   - Target: **`~120–180+ tok/s` prefill** (~3–5 s for 600 tokens, vs ~30 s previously).
5. **End-to-end `kkama-agent` test:**
   - Start `./target/release/kkama-rust --serve -m ./models/Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf -c 16384 --port 8080`
   - Run `./target/release/kkama-agent -p "check the django-test folder and tell me whats inside" -y` and verify snappy response + tool calling.
