#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-./models/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
# Friendly model name advertised via /health and /v1/models (defaults to GGUF general.name)
NAME="${NAME:-}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX="${CTX:-32768}"
THREADS="${THREADS:-12}"

BIN=""
if [ -x "./target/release/kkama-cuda" ]; then
  BIN="./target/release/kkama-cuda"
fi
if command -v kkama-cuda >/dev/null 2>&1; then
  INSTALLED="$(command -v kkama-cuda)"
  if [ -z "$BIN" ] || [ "$INSTALLED" -nt "$BIN" ]; then
    BIN="$INSTALLED"
  fi
fi
: "${BIN:=./target/release/kkama-cuda}"

ARGS=(
  -m "$MODEL"
  --serve
  --host "$HOST"
  --port "$PORT"
  -c "$CTX"
  -t "$THREADS"
)
if [ -n "$NAME" ]; then
  ARGS+=(--name "$NAME")
fi

exec "$BIN" "${ARGS[@]}" "$@"
