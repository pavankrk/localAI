#!/usr/bin/env bash
set -euo pipefail

workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
web_dir="$workspace/web"

case "${1:-}" in
    serve|list|openai|help|-h|--help) ;;
    *) set -- serve "$@" ;;
esac

if ! command -v cargo >/dev/null 2>&1 && [[ -x "${CARGO_HOME:-$HOME/.cargo}/bin/cargo" ]]; then
    export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
fi

if ! command -v cargo >/dev/null 2>&1; then
    printf 'Cargo is required. Install Rust with rustup or add Cargo to PATH.\n' >&2
    exit 1
fi

if [[ -z "${MLX_PYTHON:-}" || -z "${MLX_HF:-}" ]]; then
    for environment in "$HOME/AI/MLX/.venv312" "$workspace/.venv" "$workspace/../.venv"; do
        if [[ -z "${MLX_PYTHON:-}" && -x "$environment/bin/python" ]] && "$environment/bin/python" -c "import mlx_lm" >/dev/null 2>&1; then
            export MLX_PYTHON="$environment/bin/python"
        fi
        if [[ -z "${MLX_HF:-}" && -x "$environment/bin/hf" ]]; then
            export MLX_HF="$environment/bin/hf"
        fi
    done
fi

build_ui=false
if [[ "$1" == serve ]]; then
    build_ui=true
    for argument in "$@"; do
        case "$argument" in
            --api-only|--web|--web=*|-h|--help) build_ui=false ;;
        esac
    done
fi

if "$build_ui"; then
    index="$web_dir/dist/index.html"
    rebuild=false
    for source in "$web_dir/index.html" "$web_dir/package.json" "$web_dir/package-lock.json" "$web_dir"/*.js "$web_dir"/*.css "$web_dir"/public/*.js; do
        if [[ -f "$source" && ( ! -f "$index" || "$source" -nt "$index" ) ]]; then
            rebuild=true
            break
        fi
    done
    if "$rebuild"; then
        if ! command -v npm >/dev/null 2>&1; then
            printf 'npm is required to build the A2UI client. Install Node.js 22.12 or later.\n' >&2
            exit 1
        fi
        installed_lock="$web_dir/node_modules/.package-lock.json"
        if [[ ! -x "$web_dir/node_modules/.bin/vite" || "$web_dir/package.json" -nt "$installed_lock" || "$web_dir/package-lock.json" -nt "$installed_lock" ]]; then
            if [[ -f "$web_dir/package-lock.json" && ! "$web_dir/package.json" -nt "$web_dir/package-lock.json" ]]; then
                npm --prefix "$web_dir" ci
            else
                npm --prefix "$web_dir" install
            fi
        fi
        npm --prefix "$web_dir" run build
    fi
fi

exec cargo run --manifest-path "$workspace/Cargo.toml" -- "$@"
