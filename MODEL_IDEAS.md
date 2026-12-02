# Local Coding Model Ideas & Comparison (Mac M2 Pro 16 GB)

**Hardware ceiling:** 16 GB Unified RAM (~12–13 GB usable after macOS) and **200 GB/s** memory bandwidth.
> Decode speed rule of thumb: `tok/s ≈ ~120–150 GB/s ÷ active weights read per token (GB)`.

---

## Side-by-Side Comparison

| Model | Architecture & Quant | Disk / RAM | Active Weights / tok | M2 Pro Decode | SWE-bench Verified | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Ternary-Bonsai-2.5-27B** *(current)* | Dense 27B hybrid (`qwen35`, `PTQ1_0` ~1.76 bpw) | ~6.1 GB | ~5.7 GB | **20.4 tok/s** *(measured in `kkama-rust`)* | **~75.6%** | Best intelligence-per-GB on 16 GB; huge headroom for long context + apps; 82% tool-calling. |
| **Bonsai-27B (1-bit / older Bonsai-2)** | Dense 27B (`Q1_0_g128` 1-bit or older `PTQ1_0`) | ~3.9–5.9 GB | ~3.9–5.7 GB | ~20–35 tok/s | ~60.8% *(or lower on 1-bit)* | Faster if 1-bit (~3.9 GB), but big drop in multi-step agent reliability vs 2.5. |
| **`gpt-oss-20b`** *(OpenAI)* | **MoE** 21B total / **3.6B active** (native MXFP4) | ~12–13 GB *(tight)* | **~1.8–2.0 GB** | **~30–45 tok/s** | ~61% | ~2× faster tok/s than 27B dense, strong reasoning; tight on 16 GB (close heavy apps/tabs) and verbose CoT reduces wall-clock advantage. |
| **`Qwen3-Coder-30B-A3B` / `Qwen3.5-35B-A3B`** | **MoE** 30–35B total / **3B active** | 18–22 GB (`Q4`) / 10–13 GB (`Q2_K`/`IQ2_XXS`) | ~1.2–1.5 GB | ~50–70 tok/s *(only if no swap)* | High at Q4; degraded at 2-bit | Q4 doesn't fit 16 GB; post-training 2-bit hurts MoE routing/syntax quality. Better suited for 32 GB+ Macs. |

---

## Ideas to Try Later

### 1. Test `gpt-oss-20b` (MXFP4) for Speed Feel
Worth trying via `llama-server` (or Ollama) with `kkama-agent` to compare real-world feel (`~30–45 tok/s` MoE vs `20.4 tok/s` Bonsai-2.5-27B) before writing any custom Metal kernels:
- Keep context modest (`-c 8192` + `-ctk q8_0 -ctv q8_0`) so total RAM stays under 14 GB and avoids SSD swap.
- Point `kkama-agent` straight at it:
  ```bash
  ./target/release/kkama-agent --url http://127.0.0.1:8080/v1 -m gpt-oss-20b
  ```
- Compare:
  1. Time-to-first-token & total wall-clock time (including reasoning tokens).
  2. Memory pressure in Activity Monitor while running a dev server + browser.
  3. Coding & tool-call reliability on a real multi-file task (like the Django test project).

### 2. Test 1-bit `Bonsai-27B` (`Q1_0_g128`, ~3.9 GB)
- Download from PrismML's Hugging Face org (`prism-ml`) and test with `./tools/prism-llama/llama-server` first.
- Expected speed: **~30–35 tok/s** in a custom Metal kernel (3.9 GB vs 5.99 GB), with ~10 GB free RAM.
- Trade-off to evaluate: check if the coding quality drop from Ternary-2.5 (`PTQ1_0`) to 1-bit (`Q1_0_g128`) is acceptable for daily coding tasks.

### 3. Speed Up `Ternary-Bonsai-2.5-27B` Without Losing Quality (Best Long-Term Path)
Two upgrades inside `kkama-rust` keep Bonsai-2.5-27B's ~75.6% SWE-bench quality and 6.1 GB footprint:
1. **Batched `PTQ1_0` GEMM Prefill** (see [PLAN_QWEN35_PREFILL.md](file:///Users/andika/Documents/Self/Projects/kkama-rust/PLAN_QWEN35_PREFILL.md)): cuts ~600-token `kkama-agent` prefill from ~30 s down to **~3–5 s** (`~120–180+ tok/s`).
2. **Multi-Token Prediction (MTP) Self-Speculative Decoding** *(after batched GEMM is done)*:
   - PrismML provides an MTP draft head for Bonsai-2.5-27B.
   - Because batched GEMM verifies 2–4 draft tokens in almost the same time as 1 token (bandwidth-bound!), MTP can boost decode from **`20.4 tok/s` → `~30–36 tok/s`** with **exact same output quality** and minimal extra RAM.
