# kkama-rust & kkama-agent

A fast, zero-bloat Rust workspace combining:

1. **`kkama-rust`** — Native Rust + Apple Metal inference engine and OpenAI-compatible HTTP server for ternary-quantized Bonsai models (**Qwen3-8B `Q2_0_g128`** and **Qwen3.5-27B `PTQ1_0`** with GDN + Q8_0 KV cache, MTP speculative decoding, and prefix caching).
2. **`kkama-agent`** — Full-screen Rust TUI coding agent modeled after Claude Code / `agy`, designed to feel snappy and reliable with local 8B/27B models (`kkama-rust`, `llama-server`, Ollama) as well as remote HTTPS OpenAI-compatible APIs.

---

## Global Installation

Requires Rust (`rustup`). On macOS, Apple Silicon Metal acceleration is enabled automatically.

### Option 1: One-liner (`install.sh`)

Install **both** `kkama-agent` and `kkama-rust` globally (automatically symlinks into `~/.local/bin` if `~/.cargo/bin` isn't in your `PATH`):

```bash
curl -fsSL https://raw.githubusercontent.com/emonnemo/kkama-rust/main/install.sh | bash
```

Install only one binary:

```bash
# Agent only
curl -fsSL https://raw.githubusercontent.com/emonnemo/kkama-rust/main/install.sh | bash -s -- agent

# Inference engine / server only
curl -fsSL https://raw.githubusercontent.com/emonnemo/kkama-rust/main/install.sh | bash -s -- engine
```

### Option 2: Direct `cargo install --git`

```bash
# Install kkama-agent globally
cargo install --git https://github.com/emonnemo/kkama-rust kkama-agent

# Install kkama-rust globally
cargo install --git https://github.com/emonnemo/kkama-rust kkama-rust
```

### Option 3: From a local clone

```bash
git clone https://github.com/emonnemo/kkama-rust.git
cd kkama-rust
./install.sh          # or: ./install.sh agent / ./install.sh engine
```

Or manually via Cargo:

```bash
cargo install --path crates/kkama-agent --force
cargo install --path . --force
```

Make sure `~/.cargo/bin` (or `~/.local/bin`) is on your `PATH`:

```zsh
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
```

---

## Quick Start

### 1. Download a model & start the local server (`kkama-rust`)

```bash
# Download Ternary-Bonsai-8B (or pass another HF repo/file as args)
./scripts/download_model.sh

# Start the OpenAI-compatible server on http://127.0.0.1:8080/v1
kkama-rust -m ./models/Ternary-Bonsai-8B-gguf/Ternary-Bonsai-8B-Q2_0.gguf --serve -c 16384
```

`kkama-rust` also supports Qwen3.5-27B (`Ternary-Bonsai-2.5-27B-PTQ1_0*.gguf`) with MTP speculative decoding (`--mtp-draft 2`) and interactive CLI chat (`--chat`).

### 2. Launch `kkama-agent` in any project directory

```bash
cd /path/to/your/project
kkama-agent
```

No flags are required for a local server on `http://127.0.0.1:8080/v1`—`kkama-agent` automatically probes `/health` and `/v1/models` to detect the active model and context size, and auto-loads `KKAMA.md`, `CLAUDE.md`, or `AGENTS.md` if present.

Point it at any other OpenAI-compatible server (Ollama, `llama-server`, OpenRouter, etc.):

```bash
kkama-agent --url https://openrouter.ai/api/v1 -m anthropic/claude-sonnet-4 --api-key "$OPENROUTER_API_KEY"
```

---

## `kkama-agent` Features & Shortcuts

### TUI & Workflow
- **Full-screen scrollable TUI** with mouse wheel / `PageUp` / `PageDown`, syntax-highlighted fenced code blocks, dimmed `<think>` reasoning blocks, and live token/cache/tok-s status bar.
- **Lean 5-tool set** (`list_files`, `read_file`, `grep`, `edit_file`, `run_command`) tuned for 8B/27B local models, with `.gitignore`-aware search, colored `similar` unified diffs, whitespace-tolerant edit fallback, and live-streaming command output.
- **Permission modes (`Shift+Tab`)**: `ASK` · `AUTO-EDIT` · `PLAN` (read-only) · `YOLO`. Interactive approval bar supports prefix-scoped session allow and `Deny w/ note (d)` feedback.
- **Instant shell escape (`!<cmd>`)**: Run shell commands directly (zero LLM tokens) and inject output into conversation context for immediate follow-ups.
- **Prompt queueing**: Press `Enter` while the agent is busy to queue your next prompt (`Alt+↑` to pull it back into the editor).
- **Session persistence & compaction**: Saved per-workspace as JSONL under `~/.local/share/kkama-agent/sessions/`, with `-c`/`--continue`, `--resume <id>`, exit resume hint, `/compact`, and automatic compaction at 85% context.
- **Git awareness & checkpoints**: Live branch/dirty status bar (`⎇ main*`), colored `/diff`, and per-edit file checkpoints with `/undo`.

### Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `Enter` | Send prompt (or queue follow-up while busy) |
| `Shift+Enter` / `\`+`Enter` / `Ctrl+J` | Insert newline (auto-growing composer) |
| `/` | Open slash-command palette |
| `@` | Fuzzy-search and attach workspace files |
| `!<cmd>` | Run shell command directly & share output with model |
| `Shift+Tab` | Cycle permission mode (`ASK` / `AUTO-EDIT` / `PLAN` / `YOLO`) |
| `Ctrl+O` | Expand / collapse `<think>` reasoning & full tool outputs |
| `Alt+↑` | Pull last queued prompt back into editor |
| `PageUp` / `PageDown` / Mouse Wheel | Scroll conversation history |
| `Esc` / `Ctrl+C` | Cancel active generation, compaction, or shell command |
| `Ctrl+C` twice / `Ctrl+D` | Quit cleanly (prints `kkama-agent --resume <id>`) |

### Slash Commands

| Command | Description |
|---|---|
| `/model [name]` | Open interactive model picker (via `/v1/models`) or switch model |
| `/think` | Toggle `<think>` reasoning mode |
| `/mode [ask\|auto\|plan\|yolo]` | Switch permission mode |
| `/compact [focus]` | Summarize older turns to free context space |
| `/autocompact` | Toggle automatic compaction at 85% context usage |
| `/resume [id]` | Open saved session picker or resume by ID prefix |
| `/diff [path]` | Show colored `git diff` of workspace changes |
| `/undo [last]` | Revert recent agent file edits via session checkpoints |
| `/stats` | Show token counts, KV/prefix cache hits, and tok/s |
| `/clear` | Clear conversation history |
| `/help` | Show commands and shortcuts |
| `/exit` | Quit `kkama-agent` |

---

## Workspace Layout

```text
kkama-rust/
├── Cargo.toml                 # Workspace root + kkama-rust Metal/CPU inference engine
├── src/                       # Qwen3 & Qwen3.5 GGUF loader, Metal shaders, OpenAI server
├── crates/
│   └── kkama-agent/           # Standalone TUI coding agent crate
├── scripts/                   # Model download and server launch helpers
└── install.sh                 # Global installer for kkama-agent and kkama-rust
```
