# Local AI — Private AI on your Mac

[![Latest Release](https://img.shields.io/github/v/release/pavankrk/localAI?label=Release&color=10b981)](https://github.com/pavankrk/localAI/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/pavankrk/localAI/total?label=Downloads&color=10b981)](https://github.com/pavankrk/localAI/releases)
[![GitHub Stars](https://img.shields.io/github/stars/pavankrk/localAI?style=flat&label=Stars)](https://github.com/pavankrk/localAI/stargazers)
[![Platform](https://img.shields.io/badge/macOS-Apple%20Silicon%20M1--M4-18181b)](https://ailocal.co.in)

**Website:** [ailocal.co.in](https://ailocal.co.in) · **Releases:** [GitHub Releases](https://github.com/pavankrk/localAI/releases) · **Release Notes:** [RELEASE_NOTES.md](RELEASE_NOTES.md) · **Issues:** [Report a bug](https://github.com/pavankrk/localAI/issues)

Open-source local AI workspace for Apple Silicon Macs built in **Rust** and **Google A2UI v1.0** (`@a2ui/lit` with a custom v1.0 catalog at `https://localai.dev/a2ui/v1/catalog.json`). Run **MLX LM**, **MLX VLM**, custom **Hugging Face PyTorch** models, and **Ollama** side-by-side — prompts, images, PDFs, and chat history never leave your Mac.

---

## Features

- **Private macOS Chat Workspace** — Edge-to-edge monochrome light/dark UI with a collapsible sidebar, searchable conversation history (inline rename/delete), floating pill composer, text/code & image attachments, optional voice dictation, quick `Think: Auto/On/Off` toggle, and automatic collapsible folding for `<think>` blocks and OpenAI Harmony (`<|channel|>`) reasoning tokens.
- **Unified Multi-Engine Runtime** — Run MLX LM, MLX VLM (`mlx-vlm>=0.8.4`), custom Hugging Face PyTorch LM/VLM checkpoints (including `bharatgenai/Patram1.5-7B` and `bharatgenai/AgriParam`), and local Ollama models (`ollama:<tag>`) from one interface.
- **Document Parser (PDF & Vision)** — Drop multi-page PDFs or scans to extract **Markdown**, **Plain Text / OCR**, **Structured JSON**, **Semantic HTML**, **Tables**, or **Key-Value JSON**, with automatic Granite Docling DocLang/OTSL → Markdown table conversion and streaming preview.
- **Models Hub & Hardware Fit** — Automatically measures Apple Silicon unified RAM, flags tight fits before loading, checks Python/MLX/HF/Ollama environments, reports skipped folders, runs live `tok/s` smoke tests, and includes Hugging Face read-token sign-in for gated downloads.
- **Built-In OpenAI-Compatible API (`/v1`)** — Any model loaded in the UI is immediately callable via `GET /v1/models` and `POST /v1/chat/completions` (JSON + SSE streaming) on `http://127.0.0.1:8765/v1`, reusing warm runtimes in unified memory. Configurable from **Settings → Local & API**.
- **Google A2UI v1.0 Custom Catalog** — Native v1.0 custom catalog (`web/catalog.js`) derived from the official `basicCatalog`, verified with `STRICT_VALIDATION` and `AgentToRendererMessageSchema`. Also supports `--project` **Coding Workspace** mode for local or remote file analysis and editing.

---

## Quick Start (From Source)

### Requirements

- **macOS 13+** on **Apple Silicon** (M1–M4)
- Current stable **Rust** (`cargo`)
- **Node.js 22.12+** (`npm`)
- **Python 3.12** with MLX (`mlx-lm`, `mlx-vlm>=0.8.4`, `huggingface_hub`)
- *(Optional)* Dedicated HF PyTorch venv for custom Transformers LM/VLM checkpoints (e.g., `Patram1.5-7B`, `AgriParam`)

### Run

```sh
git clone https://github.com/pavankrk/localAI.git
cd localAI
./run.sh
```

The launcher builds the A2UI web client (`web/dist/`) automatically on first run and after source changes, detects your existing MLX Python environment when available, and starts the server at **http://127.0.0.1:8765**. Press `Ctrl+C` to stop.

### Optional Fresh Python Environments

```sh
# MLX LM / VLM + Hugging Face Hub
python3.12 -m venv .venv
.venv/bin/python -m pip install mlx-lm 'mlx-vlm>=0.8.4' huggingface_hub
export MLX_PYTHON="$PWD/.venv/bin/python"
export MLX_HF="$PWD/.venv/bin/hf"

# Optional: Custom Hugging Face PyTorch LM / VLM checkpoints
python3.12 -m venv .venv-hf
.venv-hf/bin/python -m pip install torch torchvision transformers==4.57.6 accelerate einops pillow
export MLX_HF_PYTHON="$PWD/.venv-hf/bin/python"
```

---

## Configuration

Most settings can be edited and persisted directly inside the app via **Settings → Local & API** (saved to `~/Library/Application Support/local-mlx-a2ui/config.json`). CLI flags and environment variables take precedence:

| Setting / Env | Flag | Default |
| --- | --- | --- |
| `MLX_MODEL_DIR` | `--models` | `/Volumes/kioxia_1tb/Open_llm_models` |
| — | `--existing-models` | Optional second read-only directory to scan |
| `MLX_PYTHON` | `--python` | `python3` |
| `MLX_HF_PYTHON` | `--hf-python` | Auto-detected HF PyTorch interpreter |
| `MLX_HF` | `serve --hf` | `hf` |
| — | `--ollama-url` | `http://127.0.0.1:11434` |
| — | `serve --host` / `--wifi` | Loopback IPv4 / Mac's Wi-Fi IPv4 |
| — | `serve --port` | `8765` for chat, `8767` for workspace |
| — | `serve --web` | Built `web/dist` in this directory |

Chat sessions persist locally in `~/Library/Application Support/local-mlx-a2ui/sessions.json`.

---

## Built-In OpenAI-Compatible API (`/v1`)

With the app running, send OpenAI-compatible requests directly to `http://127.0.0.1:8765/v1` (MLX, HF PyTorch, and Ollama `ollama:<tag>` models are all supported):

```sh
curl http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma-4-12b-coder-fable5","messages":[{"role":"user","content":"Hello!"}]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")
resp = client.chat.completions.create(
    model="gemma-4-12b-coder-fable5",
    messages=[{"role": "user", "content": "Summarize Apple Silicon unified memory."}],
)
print(resp.choices[0].message.content)
```

For the standalone runtime CLI server (default `http://127.0.0.1:8080/v1`, supports `--backend auto|lm|vlm`):

```sh
./run.sh list
./run.sh openai Llama-3.2-3B-Instruct-4bit
```

---

## Build macOS Installer (`.app` / `.dmg` / `.pkg`)

Build a self-contained Apple Silicon application bundle, compressed `.dmg`, installable `.pkg`, and `SHA256SUMS.txt` into `./dist/`:

```sh
./scripts/build-installer.sh
```

Useful flags:

```sh
./scripts/build-installer.sh --dmg-only
./scripts/build-installer.sh --pkg-only
./scripts/build-installer.sh --sign "Developer ID Application: Your Name" --pkg-sign "Developer ID Installer: Your Name"
```

The installer places **`Local AI.app`** in `/Applications` (and the `.pkg` post-install script symlinks `/usr/local/bin/local-ai` when writable). Double-clicking `Local AI.app` starts the server in the background (logs in `~/Library/Logs/Local AI/server.log`) and opens `http://127.0.0.1:8765`.

---

## Coding Workspace (`--project`)

```sh
./run.sh --project /path/to/project
```

Open **http://127.0.0.1:8767**, select a file, and add up to 12 context files. **Analyze** streams findings, **Propose edit** streams a replacement for review, **Use proposal** copies it into the editor, and **Save file** writes to disk with revision-conflict protection.

For LAN access, set `MLX_WORKSPACE_PASSWORD` and bind with `--wifi` or a specific IPv4 address (sign in as `mlx`).

### Workspace on Windows with Inference on the Mac

On the Mac, start API-only mode:

```sh
./run.sh --wifi --api-only
```

On Windows (after building `web/` assets), point at the Mac's printed address:

```powershell
cargo run -- serve --project "C:\Projects\my-project" --model-server http://192.168.1.2:8765
```

---

## Landing Page

The public marketing site is live at **[https://ailocal.co.in](https://ailocal.co.in)** and auto-deploys from `landing/` via GitHub Pages (`.github/workflows/deploy-pages.yml`) on every push to `main` touching `landing/**`.

You can also preview it locally whenever the Rust app is running at **`http://127.0.0.1:8765/landing/`**.

---

## Architecture & Testing

| Path | Responsibility |
| --- | --- |
| `src/main.rs` | Axum server, routes, streaming chat, document parser, model checks, OpenAI `/v1` API |
| `src/a2ui.rs` | A2UI v1.0 surface & patch generation (Chat custom catalog + Workspace basic catalog) |
| `src/models.rs` | Local checkpoint inspection, quantization, vision detection, Apple Silicon RAM fit |
| `src/sessions.rs` | Persistent multi-chat sessions, presets, Harmony/thinking tag stripping |
| `src/config.rs` | Persisted local configuration (`config.json`) |
| `src/ollama.rs` | Local Ollama discovery, running-model status, and proxy support |
| `web/catalog.js` | Custom A2UI v1.0 catalog (`LocalTopbar`, `LocalChatHistory`, `LocalSidebarFooter`, `LocalChatEmpty`, `LocalChatComposer`) |
| `web/src.js` | A2UI `MessageProcessor` lifecycle, NDJSON streaming, Document Parser, Models Hub, Settings |
| `landing/` | Static landing page deployed to `https://ailocal.co.in` |

Run the full test and build suite without loading a model:

```sh
cargo test
npm --prefix web test
npm --prefix web run build
```

Run an individual test:

```sh
cargo test save_preserves_external_changes_on_revision_conflict
npm --prefix web test -- --test-name-pattern="STRICT_VALIDATION"
```
