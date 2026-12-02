#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-./models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX="${CTX:-32768}"
THREADS="${THREADS:-12}"

exec ./target/release/kkama-cuda \
  -m "$MODEL" \
  --serve \
  --host "$HOST" \
  --port "$PORT" \
  -c "$CTX" \
  -t "$THREADS" \
  "$@"
