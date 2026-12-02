# Plan: `kkama-cuda` — Hybrid CUDA + DDR5 MoE Engine for `Qwen3.6-35B-A3B`

> **Target Machine:** Ubuntu Linux PC — **RTX 4060 (8 GB GDDR6, `sm_89`, 272 GB/s, 24 MB L2)** + **32 GB Dual-Channel DDR5 (XMP enabled, ~65–80 GB/s sustained CPU read)**.
> **Primary Model:** **`Qwen3.6-35B-A3B`** (and drop-in **`Qwen3.5-35B-A3B`**) in standard GGUF (`Q4_K_M` ~20.8 GB or `IQ4_XS` / `UD-Q4_K_XL` ~18.5–21.3 GB).
> **Workspace Goal:** Cleanly split the workspace into 3 installable CLI binaries sharing one pure-Rust core (`crates/kkama-core`):
> 1. **`kkama-agent`** — cross-platform TUI coding agent (`crates/kkama-agent`)
> 2. **`kkama-metal`** — macOS Apple Silicon Metal engine (`crates/kkama-metal`, replacing/aliasing `kkama-rust`)
> 3. **`kkama-cuda`** — Linux/Ubuntu NVIDIA CUDA + DDR5 hybrid MoE engine (`crates/kkama-cuda`)

---

## 1. Why `Qwen3.6-35B-A3B` + Hardware Memory Budget

### Model Architecture (`qwen35moe`)
- **40 layers** in `3:1` hybrid blocks: `10 × (3 × Gated DeltaNet + 1 × Gated Full Attention)` — exact same attention/GDN backbone as `Ternary-Bonsai-2.5-27B`, without Hadamard rotation or `PTQ1_0`.
- **Dimensions:** `hidden = 2048`, `vocab = 248320`, `rope_dim = 64`.
- **Gated Full Attention (10 layers):** `n_heads = 16`, `n_kv_heads = 2`, `head_dim = 256` (`kv_dim = 512`).
- **Gated DeltaNet (30 layers):** `n_k_heads = 16`, `n_v_heads = 32`, `head_dim = 128`, `conv_kernel = 4`.
- **Sparse MoE (all 40 layers):**
  - **256 routed experts** (`expert_ffn = 512`, top-`8` selected per token via softmax + `norm_topk_prob`).
  - **1 gated shared expert** (`shared_ffn = 512`, scaled by `sigmoid(dot(x, ffn_gate_inp_shexp))`).
- **Active routed bytes per token:** `40 × 8 × (3 × 2048 × 512) = 1.007B params` ≈ **`~566 MB/tok`** at `Q4_K_M` (**~535 MB/tok** at `IQ4_XS`).
- **Coding benchmarks:** **73.4% SWE-bench Verified**, **80.4% LiveCodeBench v6**, **51.5% Terminal-Bench 2.0**, dual thinking/non-thinking modes.

### RTX 4060 (8 GB) + 32 GB DDR5 Memory Plan (Ubuntu Linux)
On Ubuntu Linux, ~**7.5–7.7 GB VRAM** is cleanly available (especially headless or with display on iGPU).

| Component | Resident In | Size (`Q4_K_M`, 32k ctx) | Notes |
| --- | --- | ---: | --- |
| `token_embd` + `output` (LM head) | **VRAM** *(optional `--cpu-embd` saves ~280 MB)* | ~0.65 GB | Always active on every token |
| 40× GDN & Full-Attn projections + norms | **VRAM** | ~0.85 GB | 100% GPU compute @ 272 GB/s |
| 40× Shared Experts + Router Gates | **VRAM** | ~0.12 GB | Runs in parallel with CPU routed experts |
| Q8_0 KV Cache (10 layers, `ctx=32768`) | **VRAM** | **~0.32 GB** | Only 10 full-attn layers × 512 dims! (`~0.64 GB` at 64k ctx) |
| GDN Recurrent States (30 layers) + Scratch | **VRAM** | ~0.40 GB | Includes prefix-cache checkpoints & CUDA scratch |
| CUDA Context + Workspace | **VRAM** | ~0.35 GB | Runtime overhead |
| **Subtotal — Always-Resident Trunk** | **VRAM** | **~2.69 GB** | Leaves **~4.8 GB VRAM free**! |
| **Hot-Expert VRAM Cache (~25% of experts)** | **VRAM** | **~4.50 GB** | ~2,560 expert slots cached across all 40 layers |
| **All 40×256 Routed Experts (master copy)** | **Pinned 32 GB DDR5** | **~18.5–19.5 GB** | Zero-copy mmap / `cudaHostRegister` pinned pages |

### Speed Targets (vs. Mac M2 Pro ~30 tok/s Baseline)
- **Step 3 (GPU trunk + basic CPU experts):** `~22–32 tok/s` decode (matches stock `llama-server --n-cpu-moe`).
- **Step 4 (SIMD AVX2/AVX-512 + GPU/CPU stream overlap + Hot-Expert VRAM cache):** **`~40–55 tok/s`** decode.
- **Step 5 (+ Batched prefill & coding speculative decoding):** **`~350–550+ tok/s` prefill**, **`~60–80+ tok/s` effective coding decode**.

---

## 2. Workspace Architecture

Refactor into a clean virtual Cargo workspace producing the 3 binaries (`kkama-agent`, `kkama-metal`, `kkama-cuda`) on top of one shared `kkama-core` library:

```text
kkama-rust/
├── Cargo.toml                       # Virtual workspace root: members = ["crates/*"]
├── crates/
│   ├── kkama-core/                  # Shared pure-Rust library (macOS + Linux + Windows)
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── gguf.rs              # GGUF v2/v3 parser + tensor metadata
│   │       ├── quant.rs             # F32, F16, BF16, Q8_0, Q4_0, Q2_0_g128, PTQ1_0,
│   │       │                        #   + NEW: Q4_K, Q5_K, Q6_K, IQ4_XS
│   │       ├── tokenizer.rs         # BPE tokenizer + Qwen chat template + tool-call parser
│   │       ├── sampler.rs           # Top-k / top-p / min-p / repeat penalty / StopFilter
│   │       ├── engine.rs            # Backend-agnostic InferenceEngine trait + RecurrentCheckpoint
│   │       └── server.rs            # OpenAI HTTP/SSE server + prefix cache (moved from src/server.rs)
│   ├── kkama-metal/                 # Existing macOS Metal engine (Bonsai Qwen3 & Qwen3.5 + MTP)
│   │   ├── Cargo.toml               # Binary: `kkama-metal` (macOS Apple Silicon)
│   │   └── src/                     # Existing metal_backend, qwen35_metal, shaders/*.metal
│   ├── kkama-cuda/                  # NEW: Linux CUDA + x86_64 SIMD hybrid MoE engine
│   │   ├── Cargo.toml               # Binary: `kkama-cuda` (cudarc, rayon, kkama-core)
│   │   ├── build.rs                 # Invokes `nvcc -arch=sm_89 -O3 --ptx` on src/kernels/*.cu
│   │   └── src/
│   │       ├── main.rs              # CLI (`--serve`, `--chat`, `--vram-mb`, `--threads`, `--spec`)
│   │       ├── qwen35_moe.rs        # Qwen35MoEConfig + GGUF tensor map + CPU reference engine
│   │       ├── cuda_ctx.rs          # cudarc Device, dual streams, pinned host buffers, CUDA Graphs
│   │       ├── cuda_engine.rs       # GPU-resident trunk + hybrid layer orchestration
│   │       ├── expert_cache.rs      # Static + LFU/LRU Hot-Expert VRAM cache (async H2D promotion)
│   │       ├── cpu_moe.rs           # x86_64 AVX2/FMA (+ runtime AVX-512) Q4_K/Q6_K/IQ4_XS matvec
│   │       └── kernels/
│   │           ├── quant_gemv.cu    # Q4_K, Q5_K, Q6_K, Q8_0, BF16/F16 warp-level GEMV & GEMM
│   │           ├── gdn.cu           # Gated DeltaNet conv1d+SiLU+L2, recurrent step, norm-gated
│   │           ├── attention.cu     # QK-norm + partial RoPE + Q8_0 FlashAttention (decode & prefill)
│   │           └── moe_ops.cu       # Router top-8 softmax, SwiGLU, shared-expert sigmoid gate, reduce
│   └── kkama-agent/                 # Existing cross-platform TUI coding agent (`kkama-agent`)
├── scripts/
│   ├── download_qwen36_moe.sh       # Download Qwen3.6-35B-A3B GGUF (Unsloth / community Q4_K_M / IQ4_XS)
│   └── serve_cuda.sh                # Launch kkama-cuda on Ubuntu (local or 0.0.0.0 LAN for Mac)
└── install.sh                       # Installs kkama-agent + platform engine (kkama-metal / kkama-cuda)
```

### `./install.sh` Behavior (3 Programs: `kkama-agent`, `kkama-metal`, `kkama-cuda`)
Because Metal only compiles on macOS and CUDA only compiles on Linux/Windows with `nvcc`, `./install.sh` supports all 3 explicitly and auto-detects on default run:
- **`./install.sh`** *(default / `all`)*:
  - Always installs **`kkama-agent`**.
  - On **macOS (`Darwin`)**: installs **`kkama-metal`** (and optionally symlinks `kkama-rust -> kkama-metal` for backwards compatibility).
  - On **Linux**: installs **`kkama-cuda`** (auto-detects `nvcc` for CUDA `sm_89`, or builds CPU-only `--no-default-features` if `nvcc` is missing).
- **Explicit targets:**
  - `./install.sh agent` → installs **`kkama-agent`**
  - `./install.sh metal` → installs **`kkama-metal`**
  - `./install.sh cuda` → installs **`kkama-cuda`**
  - `./install.sh all` → installs **`kkama-agent`** + every GPU engine supported on the current OS (macOS: `kkama-agent` + `kkama-metal`; Linux: `kkama-agent` + `kkama-cuda`).

---

## 3. Exact `qwen35moe` Tensor & Metadata Contract

Verified against `llama.cpp`'s `qwen35moe` GGUF schema:

- **Metadata keys:**
  - `general.architecture == "qwen35moe"`
  - `qwen35moe.block_count` (`40`), `qwen35moe.embedding_length` (`2048`)
  - `qwen35moe.attention.head_count` (`16`), `qwen35moe.attention.head_count_kv` (`2`), `qwen35moe.attention.key_length` (`256`), `qwen35moe.rope.dimension_count` (`64`), `qwen35moe.rope.freq_base`
  - `qwen35moe.full_attention_interval` (`4`)
  - `qwen35moe.ssm.conv_kernel` (`4`), `qwen35moe.ssm.state_size` (`128`), `qwen35moe.ssm.group_count` (`16`), `qwen35moe.ssm.time_step_rank` (`32`), `qwen35moe.ssm.inner_size` (`4096`)
  - `qwen35moe.expert_count` (`256`), `qwen35moe.expert_used_count` (`8`), `qwen35moe.expert_feed_forward_length` (`512`), `qwen35moe.expert_shared_feed_forward_length` (`512`)
  - Optional: `qwen35moe.nextn_predict_layers` (if MTP layer `blk.40.*` is present)
- **Per-layer MoE tensors (`blk.{l}.*`):**
  - `ffn_gate_inp.weight` (`[2048, 256]`, usually `F32`/`BF16`) — router logits
  - `ffn_gate_exps.weight`, `ffn_up_exps.weight` (`[2048, 512, 256]`), `ffn_down_exps.weight` (`[512, 2048, 256]`) — 3D stacked routed experts (`Q4_K` / `IQ4_XS` / `Q6_K`)
  - `ffn_gate_inp_shexp.weight` (`[2048]`, `F32`) — scalar gate for shared expert: `g = sigmoid(dot(x_norm, ffn_gate_inp_shexp))`
  - `ffn_gate_shexp.weight`, `ffn_up_shexp.weight`, `ffn_down_shexp.weight` — shared expert SwiGLU FFN
- **Per-layer Attention / GDN tensors:** Same layout as `qwen35` (`attn_norm`, `post_attention_norm`, GDN: `attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`, `ssm_a`, `ssm_dt_bias`, `ssm_conv1d`, `ssm_norm`, `ssm_out`; Full Attn: `attn_q`, `attn_k`, `attn_v`, `attn_q_norm`, `attn_k_norm`, `attn_output`). Note: check whether `qwen35moe` uses `ssm_alpha`/`ssm_beta` fused (`ssm_ba`) or split in the exact downloaded GGUF and support both cleanly.

---

## 4. Phased Implementation Plan

### Step 1 — Extract `crates/kkama-core` + Add K-Quant Support *(Build & verify on Mac)*
1. Create `crates/kkama-core` and move `gguf.rs`, `tokenizer.rs`, `sampler.rs`, and `server.rs` into it.
2. Define a clean `InferenceEngine` trait in `kkama-core::engine`:
   - `model_id()`, `device_name()`, `max_ctx()`, `state_ram_mb()`, `is_recurrent()`
   - `reset_state()`, `prefill_from(&mut self, tokens, start_pos) -> Vec<f32>`, `prefill_prefix_no_logits(...)`
   - `forward_token(&mut self, token, pos) -> Vec<f32>`
   - Optional `forward_speculative(...)` + `save_checkpoint_slot(...)` / `restore_checkpoint(...)`.
3. Implement exact GGML block layouts & reference dequant/dot functions in `kkama-core::quant`:
   - `GGML_TYPE_F16 (1)`, `GGML_TYPE_BF16 (30)`, `GGML_TYPE_Q8_0 (8)`, `GGML_TYPE_Q4_K (12)`, `GGML_TYPE_Q5_K (13)`, `GGML_TYPE_Q6_K (14)`, `GGML_TYPE_IQ4_XS (23)`.
   - Add unit tests verifying dequantization accuracy against known bit-packed reference vectors.
4. Move existing macOS Metal code into `crates/kkama-metal` (binary `kkama-metal`) depending on `kkama-core`, and verify Mac Metal builds & greedy output on `Ternary-Bonsai-2.5-27B` is **100% unchanged**.

---

### Step 2 — Pure-Rust `qwen35moe` CPU Reference Engine *(Build on Mac, verify parity on Ubuntu)*
1. Create `crates/kkama-cuda` with a feature flag `cuda` (enabled automatically on Linux with `nvcc`, optional so `--no-default-features` compiles & tests on Mac too!).
2. Implement `Qwen35MoEConfig::from_gguf` and `Qwen35MoECpuEngine`:
   - Full 40-layer forward pass (GDN + Full Gated Attn + top-8 softmax MoE + sigmoid-gated shared expert).
   - Multi-threaded `rayon` dot products for `Q4_K`/`Q6_K`/`IQ4_XS`.
3. **Parity check on Ubuntu PC:**
   - Download `Qwen3.6-35B-A3B` (`Q4_K_M` or `IQ4_XS`) via `./scripts/download_qwen36_moe.sh`.
   - Inspect exact GGUF tensor names & types via a `--inspect` flag on `kkama-cuda`.
   - Compare greedy (`--temp 0`) output over 32 tokens against upstream `llama-server` on `"What is 2+2?"` and a Python binary search prompt → must match token-for-token before moving to CUDA.

---

### Step 3 — CUDA `sm_89` Resident Trunk (`crates/kkama-cuda`)
1. Add `build.rs` invoking `nvcc -arch=sm_89 -O3 --use_fast_math --ptx` (configurable via `KKAMA_CUDA_ARCH=89`) and `cudarc` driver bindings.
2. Implement `CudaMemoryPlanner`:
   - Inspects free VRAM (`cuMemGetInfo`), reserves headroom (`--vram-reserve-mb 400`), loads all non-routed-expert tensors + Q8_0 KV cache + GDN states to VRAM.
   - Pins the mmap'd routed-expert slices in DDR5 via `cuMemHostRegister` (or copies into `cudaHostAlloc` pinned buffers) for low-latency DMA & CPU access.
3. Implement core `.cu` kernels (`sm_89`):
   - `quant_gemv.cu`: warp-per-row `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`, `F16` GEMV (using `Q8_1` on-the-fly quantized activation + `__dp4a` integer dot products for massive Ada throughput).
   - `gdn.cu`: exact CUDA port of our proven `gdn_conv1d_silu_l2`, `gdn_step_norm_gated`, and batched prefill variants.
   - `attention.cu`: QK-norm, partial NeoX RoPE, Q8_0 KV cache write, online-softmax GQA FlashAttention + sigmoid gate.
   - `moe_ops.cu`: router GEMV → warp-level top-8 softmax + `norm_topk_prob`, shared expert SwiGLU + `sigmoid(gate)` scaling.
4. Wire synchronous CPU routed-expert pass per layer: GPU copies `x_norm` (8 KB) + 8 expert IDs/weights (64 bytes) to pinned RAM → CPU computes 8 experts → copies 8 KB result back to VRAM → residual add.
5. **Milestone check:** Greedy parity identical to Step 2 + baseline decode around **`~22–32 tok/s`** on RTX 4060 + DDR5.

---

### Step 4 — Hybrid RTX 4060 + 32 GB DDR5 Performance Engineering *(Target: `~40–55 tok/s`)*
1. **x86_64 SIMD Expert Matvec (`cpu_moe.rs`):**
   - Hand-tuned `std::arch::x86_64` **AVX2 + FMA** (`_mm256_maddubs_epi16` / `_mm256_fmadd_ps`) and runtime-detected **AVX-512** (`is_x86_feature_detected!("avx512f")`) kernels for `Q4_K` / `Q6_K` / `IQ4_XS` against a `Q8_K`-quantized activation vector `x_norm`.
   - Fuse `gate` + `up` projections into one pass over `x_norm`, compute SiLU×up in L1 cache, then `down` projection directly into thread-local accumulator (zero heap allocations per token!).
   - Pin worker threads to **physical CPU cores** (`--threads`) with spin-wait barriers (`std::hint::spin_loop`) to eliminate OS wake latency across 40 layers (~40 barriers/token!).
2. **GPU/CPU Stream Overlap:**
   - Immediately after router top-8 finishes on GPU, signal pinned atomic flag so CPU starts cold DDR5 experts **at the exact same microsecond** CUDA launches the layer's **shared expert** + any **VRAM-cached routed experts**!
3. **Hot-Expert VRAM Cache (`expert_cache.rs`) — the 8 GB VRAM Killer Feature:**
   - Allocate the remaining **~4.3–4.6 GB of VRAM** as a flat slab of `~2,500` expert slots (each slot = 1 complete expert `gate + up + down` ≈ `1.77 MB` at `Q4_K_M`, ~25% of all `40 × 256 = 10,240` experts).
   - **Startup warm fill:** Pre-populate slots evenly across layers (or from a saved `.hot_experts` profile from previous coding sessions!).
   - **Online LFU/LRU promotion:** Track hit counts per `(layer, expert_id)`. When a DDR5 expert becomes hot, copy it into an evicted cold slot **asynchronously on a dedicated H2D copy stream** during attention/GDN compute so promotion never stalls decode!
   - During MoE step, partition the 8 chosen experts into `gpu_hits` (run on RTX 4060 @ 272 GB/s) and `cpu_misses` (run on DDR5 CPU in parallel). On coding workloads, 25% cache capacity typically absorbs **45–60% of expert reads**.
4. **CUDA Graphs:** Capture the per-layer GDN/Attention + router subgraphs to eliminate host launch overhead.

---

### Step 5 — Fast Batched Prefill, Prefix Caching & Coding Speculative Decoding
1. **Batched Prefill (`PREFILL_CHUNK = 64` or `128`):**
   - Batched `Q4_K`/`Q6_K` GPU GEMM for Attention/GDN/Shared experts + batched GDN register-resident state update (same technique as [PLAN_QWEN35_PREFILL.md](file:///Users/andika/Documents/Self/Projects/kkama-rust/PLAN_QWEN35_PREFILL.md)).
   - For prefill routed experts: **group tokens by `expert_id` per layer** so each activated expert's weights are streamed from DDR5 **once** for all tokens routed to it (turns memory-bound GEMV into compute-efficient micro-GEMM!).
2. **GDN Recurrent Prefix Checkpoints:** Reuse the exact `RecurrentCheckpoint` mechanism from `kkama-rust` so `kkama-agent` system prompts and multi-turn histories skip redundant prefill (0 ms GDN rollback + append-only Q8_0 KV cache).
3. **Speculative Decoding for Coding (`--spec`):**
   - **Phase 5a (Works on EVERY GGUF, zero extra VRAM):** **Prompt-Lookup / N-gram Speculative Decoding** — drafts 3–5 tokens from matching code substrings in the prompt/file buffer. On `kkama-agent` file edits and refactors, verifying 4 tokens at once amortizes DDR5 expert reads (`~1.5–2×` effective tok/s with 100% lossless output!).
   - **Phase 5b (Optional if GGUF bundles `blk.40` MTP):** Port our `Qwen35` MTP self-speculative path for general reasoning + coding speedup (**~60–80+ tok/s**).

---

### Step 6 — Verification, Ubuntu Helpers & Benchmarks
1. **Parity Tests:**
   - Greedy (`--temp 0`) output of `kkama-cuda` (CPU vs CUDA-only vs CUDA+Hot-Cache vs CUDA+Speculative) matches `llama-server` **100% token-for-token**.
   - Mac `kkama-metal` regression test: `Ternary-Bonsai-2.5-27B` greedy output & `~30 tok/s` speed unchanged after `kkama-core` extraction.
2. **Benchmarks on Ubuntu PC (head-to-head vs `llama-server --n-cpu-moe`):**
   - Measure: VRAM used (`nvidia-smi`), DDR5 used, prompt prefill tok/s (512 / 4k / 16k), decode tok/s, hot-expert VRAM cache hit rate (%), and end-to-end wall-clock time on a real `kkama-agent` multi-file edit in `django-test/`.
3. **Ergonomics, `./install.sh` & LAN Serving:**
   - Add `scripts/serve_cuda.sh` (`--host 0.0.0.0 --port 8080 -c 32768`) so you can run `kkama-agent` directly on Ubuntu **or** from your Mac over LAN (`kkama-agent --url http://<ubuntu-ip>:8080/v1`).
   - Update `install.sh` to support `./install.sh [all|agent|metal|cuda]` — installing `kkama-agent` + `kkama-metal` on macOS (with optional `kkama-rust` symlink alias) and `kkama-agent` + `kkama-cuda` on Linux.

---

## Open Questions Before Starting Step 1
1. **CPU model on the Ubuntu PC:** Let's check `lscpu` once you're on the PC (AVX2 vs AVX-512 + physical core count) to tune Step 4's SIMD path.
2. **Exact GGUF quant to target first:** `Q4_K_M` (~20.8 GB, easiest & cleanest block math) vs `IQ4_XS` (~18.5 GB, ~10% less DDR5 traffic). Plan supports `Q4_K` + `Q6_K` + `Q8_0` first (covers standard `Q4_K_M` and Unsloth `UD-Q4_K_XL`), then adds `IQ4_XS` as a fast follow-up.
