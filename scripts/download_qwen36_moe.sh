#!/usr/bin/env bash
set -euo pipefail

# Download Qwen3.6-35B-A3B GGUF from Hugging Face (default: Unsloth Q4_K_M)
# Usage:
#   ./scripts/download_qwen36_moe.sh
#   ./scripts/download_qwen36_moe.sh unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-IQ4_XS.gguf
REPO="${1:-unsloth/Qwen3.6-35B-A3B-GGUF}"
FILE="${2:-Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
OUT_DIR="./models/Qwen3.6-35B-A3B-GGUF"

mkdir -p "$OUT_DIR"
URL="https://huggingface.co/${REPO}/resolve/main/${FILE}"
DEST="${OUT_DIR}/${FILE}"

echo "==> Downloading ${REPO}/${FILE} -> ${DEST}"
curl -fL --retry 5 -C - -o "$DEST" "$URL"
echo "==> Done: $(ls -lh "$DEST")"
