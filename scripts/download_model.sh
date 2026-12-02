#!/usr/bin/env bash
set -euo pipefail

REPO_ID="${1:-prism-ml/Ternary-Bonsai-8B-gguf}"
FILENAME="${2:-Ternary-Bonsai-8B-Q2_0.gguf}"
OUT_DIR="${3:-./models/Ternary-Bonsai-8B-gguf}"

mkdir -p "$OUT_DIR"

if command -v hf >/dev/null 2>&1; then
    echo "Downloading $FILENAME from $REPO_ID into $OUT_DIR using hf..."
    hf download "$REPO_ID" "$FILENAME" --local-dir "$OUT_DIR"
elif command -v huggingface-cli >/dev/null 2>&1; then
    echo "Downloading $FILENAME from $REPO_ID into $OUT_DIR using huggingface-cli..."
    huggingface-cli download "$REPO_ID" "$FILENAME" --local-dir "$OUT_DIR"
else
    echo "Error: neither 'hf' nor 'huggingface-cli' was found in PATH." >&2
    echo "Install with: pip install -U huggingface_hub" >&2
    exit 1
fi

echo ""
echo "Done! Downloaded file:"
ls -lh "$OUT_DIR/$FILENAME"
