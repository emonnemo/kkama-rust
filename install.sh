#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${KKAMA_REPO_URL:-https://github.com/emonnemo/kkama-rust}"
TARGET="${1:-all}" # all | agent | metal | cuda
OS_NAME="$(uname -s)"

find_cargo() {
    if command -v cargo >/dev/null 2>&1; then
        command -v cargo
    elif [ -x "$HOME/.cargo/bin/cargo" ]; then
        echo "$HOME/.cargo/bin/cargo"
    else
        echo "Error: Rust/Cargo not found. Install Rust from https://rustup.rs first." >&2
        exit 1
    fi
}

CARGO_BIN="$(find_cargo)"
CARGO_BIN_DIR="${CARGO_HOME:-$HOME/.cargo}/bin"
LOCAL_BIN_DIR="$HOME/.local/bin"

# Detect whether we are running from inside a local checkout of kkama-rust
SCRIPT_DIR=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

LOCAL_CHECKOUT=false
if [ -n "$SCRIPT_DIR" ] && [ -f "$SCRIPT_DIR/Cargo.toml" ] && [ -f "$SCRIPT_DIR/crates/kkama-agent/Cargo.toml" ]; then
    LOCAL_CHECKOUT=true
fi

link_bin() {
    local name="$1"
    local target_bin="$2"
    if [ -d "$LOCAL_BIN_DIR" ] || [[ ":$PATH:" != *":$CARGO_BIN_DIR:"* ]]; then
        mkdir -p "$LOCAL_BIN_DIR"
        ln -sf "$target_bin" "$LOCAL_BIN_DIR/$name"
        echo "    Linked $LOCAL_BIN_DIR/$name -> $target_bin"
    fi
}

install_pkg() {
    local pkg="$1"
    local rel_path="$2"
    shift 2
    local extra_args=("$@")

    echo "==> Installing $pkg..."
    if [ "$LOCAL_CHECKOUT" = true ]; then
        "$CARGO_BIN" install --path "$SCRIPT_DIR/$rel_path" --force ${extra_args[@]+"${extra_args[@]}"}
    else
        "$CARGO_BIN" install --git "$REPO_URL" "$pkg" --force ${extra_args[@]+"${extra_args[@]}"}
    fi

    link_bin "$pkg" "$CARGO_BIN_DIR/$pkg"
}

install_metal() {
    if [ "$OS_NAME" != "Darwin" ]; then
        echo "Warning: kkama-metal targets macOS Apple Silicon (Metal); building CPU-only on $OS_NAME."
    fi
    install_pkg "kkama-metal" "crates/kkama-metal"
    # Backwards-compatible alias for scripts still invoking `kkama-rust`
    ln -sf "$CARGO_BIN_DIR/kkama-metal" "$CARGO_BIN_DIR/kkama-rust"
    link_bin "kkama-rust" "$CARGO_BIN_DIR/kkama-metal"
}

install_cuda() {
    if [ "$LOCAL_CHECKOUT" = true ] && [ ! -f "$SCRIPT_DIR/crates/kkama-cuda/Cargo.toml" ]; then
        echo "Error: crates/kkama-cuda is not present yet in this checkout (see PLAN_KKAMA_NVIDIA.md Step 2+)." >&2
        exit 1
    fi
    if command -v nvcc >/dev/null 2>&1; then
        install_pkg "kkama-cuda" "crates/kkama-cuda" --features cuda
    else
        echo "Warning: nvcc not found; installing kkama-cuda in CPU-only mode."
        install_pkg "kkama-cuda" "crates/kkama-cuda"
    fi
    # Convenience alias so `kkama-rust` invokes the active platform engine on Linux too
    ln -sf "$CARGO_BIN_DIR/kkama-cuda" "$CARGO_BIN_DIR/kkama-rust"
    link_bin "kkama-rust" "$CARGO_BIN_DIR/kkama-cuda"
}

case "$TARGET" in
    all)
        install_pkg "kkama-agent" "crates/kkama-agent"
        if [ "$OS_NAME" = "Darwin" ]; then
            install_metal
        else
            if [ "$LOCAL_CHECKOUT" = true ] && [ ! -f "$SCRIPT_DIR/crates/kkama-cuda/Cargo.toml" ]; then
                echo "Note: crates/kkama-cuda not yet added; skipped GPU engine install on $OS_NAME."
            else
                install_cuda
            fi
        fi
        ;;
    agent|kkama-agent)
        install_pkg "kkama-agent" "crates/kkama-agent"
        ;;
    metal|kkama-metal)
        install_metal
        ;;
    cuda|kkama-cuda|nvidia)
        install_cuda
        ;;
    engine|server|kkama-rust)
        if [ "$OS_NAME" = "Darwin" ]; then
            install_metal
        else
            install_cuda
        fi
        ;;
    -h|--help)
        echo "Usage: ./install.sh [all|agent|metal|cuda]"
        echo "  all    Install kkama-agent + platform engine (kkama-metal on macOS, kkama-cuda on Linux)"
        echo "  agent  Install only kkama-agent (cross-platform TUI coding agent)"
        echo "  metal  Install only kkama-metal (macOS Apple Silicon Metal engine + server)"
        echo "  cuda   Install only kkama-cuda  (Linux NVIDIA CUDA + DDR5 MoE engine + server)"
        exit 0
        ;;
    *)
        echo "Unknown target '$TARGET'. Use: all, agent, metal, or cuda." >&2
        exit 1
        ;;
esac

echo ""
echo "Done!"
if [[ ":$PATH:" != *":$CARGO_BIN_DIR:"* ]] && [[ ":$PATH:" != *":$LOCAL_BIN_DIR:"* ]]; then
    echo "Add one of these to your ~/.zshrc or ~/.bashrc:"
    echo "  export PATH=\"\$HOME/.cargo/bin:\$HOME/.local/bin:\$PATH\""
fi
