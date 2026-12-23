# Local MLX in Rust with A2UI

The Rust service handles model discovery, downloads, streaming, and project file operations. It sends A2UI 1.0 surfaces to the official Lit renderer, which renders the model controls, chat composer, and workspace editor. Inference runs through MLX LM or MLX VLM in a managed local process on the Mac. Existing MLX checkpoints work in their Safetensors format. [A2UI client integration](https://a2ui.org/guides/client-integration/)

## Run locally

Use current stable Rust and Node.js 22.12 or later. Local inference also needs an Apple Silicon Mac and a Python environment with MLX LM installed. Install MLX VLM in that environment for vision-language checkpoints. The Hugging Face CLI is needed for downloads.

From the repository root, launch chat:

```sh
./rust-a2ui/run.sh
```

The launcher builds the A2UI client on first run and after source changes. It uses the existing MLX environment on the Mac when available. Explicit `MLX_PYTHON` and `MLX_HF` values take priority. Pass flags such as `--port 8766` directly to the launcher.

Open http://127.0.0.1:8765. Use **Refresh models** after adding checkpoints externally, **Use selected model** to switch models, and **Unload** to free the managed model's memory. Press Ctrl+C in the terminal to stop the service. A fresh environment can be set up from the repository root:

```sh
python3.12 -m venv rust-a2ui/.venv
rust-a2ui/.venv/bin/python -m pip install mlx-lm 'mlx-vlm>=0.7.9' huggingface_hub
export MLX_PYTHON="$PWD/rust-a2ui/.venv/bin/python"
export MLX_HF="$PWD/rust-a2ui/.venv/bin/hf"
```

| Setting | Default |
| --- | --- |
| `MLX_MODEL_DIR` or `--models` | `/Volumes/kioxia_1tb/Open_llm_models` |
| `--existing-models` | Optional second directory to scan |
| `MLX_PYTHON` or `--python` | `python3` |
| `MLX_HF` or `serve --hf` | `hf` |
| `serve --host` / `--wifi` | Loopback IPv4 / use the Mac's Wi-Fi IPv4 |
| `serve --port` | 8765 for chat, 8767 for workspace |
| `serve --web` | Built `web/dist` in this port's source directory |

## Coding workspace

```sh
./rust-a2ui/run.sh --project /path/to/project
```

Open http://127.0.0.1:8767, choose a file, and open it. Select related files for context as needed. **Analyze** streams findings. **Propose edit** streams a replacement for review. **Use proposal** copies it into the editor. **Save file** writes the current editor contents after checking the on-disk revision.

For LAN access to the workspace, supply `MLX_WORKSPACE_PASSWORD` and bind to a specific IPv4 address or use `--wifi` on macOS. Sign in as `mlx` using that password. Use a trusted network for HTTP access.

### Workspace on Windows with inference on the Mac

On the Mac, start the Rust service in API-only mode and leave it running. The original Python API-only server also supports this workspace.

```sh
./rust-a2ui/run.sh --wifi --api-only
```

On Windows, build the browser assets using the same npm commands, then run this from the repository root. Substitute the address printed by the Mac.

```powershell
cargo run --manifest-path rust-a2ui/Cargo.toml -- serve --project "C:\Projects\my-project" --model-server http://192.168.1.2:8765
```

The Windows process edits local files and sends selected file contents and context to the Mac for inference. Building or running the workspace in remote mode requires no local MLX or Python installation.

## OpenAI-compatible API

```sh
./rust-a2ui/run.sh list
./rust-a2ui/run.sh openai Llama-3.2-3B-Instruct-4bit
```

Use the printed base URL, normally `http://127.0.0.1:8080/v1`, and the printed absolute model path as the model ID. This command exposes the runtime's OpenAI-compatible transport and supports `--backend auto|lm|vlm`. The `serve --api-only` command instead exposes the Local MLX model discovery and NDJSON chat API used by the workspace.

## Build macOS Installer (`.app` / `.dmg` / `.pkg`)

On macOS, build a self-contained Apple Silicon application bundle, compressed `.dmg` disk image, installable `.pkg`, and `SHA256SUMS.txt` into `./dist/`:

```sh
./scripts/build-installer.sh
```

Useful options:

```sh
./scripts/build-installer.sh --dmg-only
./scripts/build-installer.sh --pkg-only
./scripts/build-installer.sh --sign "Developer ID Application: Your Name" --pkg-sign "Developer ID Installer: Your Name"
```

The installer places `Local AI.app` into `/Applications` (and the `.pkg` post-install script symlinks `/usr/local/bin/local-ai` when writable). Double-clicking `Local AI.app` starts the local server in the background (logs in `~/Library/Logs/Local AI/server.log`) and opens `http://127.0.0.1:8765`.

## Landing Page

A self-contained, offline-friendly marketing landing page lives in `landing/`:

- `landing/index.html`
- `landing/style.css`
- `landing/main.js`

Preview it locally by opening `landing/index.html` in any browser or serving `landing/` from any static host.

## Source and tests

The CLI and HTTP routes start in `src/main.rs`. A2UI surface definitions live in `src/a2ui.rs`. Browser assets and transport live in `web/`. Add Rust unit tests to `src/tests.rs` and browser transport tests as `web/*.test.js`.

From the repository root, run the suites without loading a model.

```sh
cargo test --manifest-path rust-a2ui/Cargo.toml
npm --prefix rust-a2ui/web test
```

To run an individual test in either suite:

```sh
cargo test --manifest-path rust-a2ui/Cargo.toml save_preserves_external_changes_on_revision_conflict
npm --prefix rust-a2ui/web test -- --test-name-pattern="split across chunks"
```
