#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-./models/Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf}"
PORT="${2:-8080}"
CTX="${3:-16384}"

exec ./tools/prism-llama/llama-server \
  -m "$MODEL" \
  --port "$PORT" \
  -ngl 99 \
  -fa on \
  -np 1 \
  -c "$CTX" \
  --jinja \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --temp 0.6 \
  --top-p 0.95 \
  --top-k 20 \
  --min-p 0.0
