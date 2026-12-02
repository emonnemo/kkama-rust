#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${KKAMA_REPO_URL:-https://github.com/emonnemo/kkama-rust}"
TARGET="${1:-all}" # all | agent | engine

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

install_pkg() {
    local pkg="$1"
    local rel_path="$2"

    echo "==> Installing $pkg..."
    if [ "$LOCAL_CHECKOUT" = true ]; then
        "$CARGO_BIN" install --path "$SCRIPT_DIR/$rel_path" --force
    else
        "$CARGO_BIN" install --git "$REPO_URL" "$pkg" --force
    fi

    # Symlink into ~/.local/bin when ~/.local/bin exists or ~/.cargo/bin is not in PATH
    if [ -d "$LOCAL_BIN_DIR" ] || [[ ":$PATH:" != *":$CARGO_BIN_DIR:"* ]]; then
        mkdir -p "$LOCAL_BIN_DIR"
        ln -sf "$CARGO_BIN_DIR/$pkg" "$LOCAL_BIN_DIR/$pkg"
        echo "    Linked $LOCAL_BIN_DIR/$pkg -> $CARGO_BIN_DIR/$pkg"
    fi
}

case "$TARGET" in
    all)
        install_pkg "kkama-agent" "crates/kkama-agent"
        install_pkg "kkama-rust" "."
        ;;
    agent|kkama-agent)
        install_pkg "kkama-agent" "crates/kkama-agent"
        ;;
    engine|server|kkama-rust)
        install_pkg "kkama-rust" "."
        ;;
    -h|--help)
        echo "Usage: ./install.sh [all|agent|engine]"
        echo "  all     Install both kkama-agent and kkama-rust (default)"
        echo "  agent   Install only kkama-agent (TUI coding agent)"
        echo "  engine  Install only kkama-rust (Metal/CPU inference engine + server)"
        exit 0
        ;;
    *)
        echo "Unknown target '$TARGET'. Use: all, agent, or engine." >&2
        exit 1
        ;;
esac

echo ""
echo "Done!"
if [[ ":$PATH:" != *":$CARGO_BIN_DIR:"* ]] && [[ ":$PATH:" != *":$LOCAL_BIN_DIR:"* ]]; then
    echo "Add one of these to your ~/.zshrc or ~/.bashrc:"
    echo "  export PATH=\"\$HOME/.cargo/bin:\$HOME/.local/bin:\$PATH\""
fi
