#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-./models/Ternary-Bonsai-2.5-27B-GGUF/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf}"
PORT="${PORT:-8080}"
CTX="${CTX:-16384}"

exec ./target/release/kkama-metal \
  -m "$MODEL" \
  --serve \
  -c "$CTX" \
  --port "$PORT" \
  "$@"
