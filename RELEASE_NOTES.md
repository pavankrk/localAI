# Release Notes

## v0.1.0 — Initial Apple Silicon Release (December 2026)

Open-source local AI app for Apple Silicon Macs built in Rust. Everything runs on-device on `127.0.0.1` — nothing leaves your Mac.

**Repository:** https://github.com/pavankrk/localAI  
**Releases:** https://github.com/pavankrk/localAI/releases

### Highlights

#### macOS UI & Chat
- Edge-to-edge monochrome macOS workspace with light/dark theme support and collapsible sidebar.
- Searchable conversation history with inline rename, delete, and live auto-titling.
- Floating pill composer with file/image attachments, optional browser voice dictation, and quick `Think: Auto / On / Off` toggle.
- Automatic collapsible folding for `<think>` reasoning blocks and OpenAI Harmony (`<|channel|>`) tokens.
- Native keyboard shortcuts: `⌘\` (sidebar), `⌘,` (Settings), `⌘⇧O` (new chat), `Esc` (stop streaming).

#### Unified Local Engines & Model Hub
- Supports **MLX LM**, **MLX VLM** (`mlx-vlm >= 0.8.4`), custom **Hugging Face PyTorch** checkpoints (including `bharatgenai/Patram1.5-7B` and `bharatgenai/AgriParam`), and local **Ollama** models (`ollama:<tag>`).
- Hardware-aware Models Hub showing Apple Silicon unified RAM fit badges, environment health checks, skipped-folder diagnostics, and live `tok/s` / TTFT smoke tests.
- Built-in Hugging Face read-token sign-in and catalog downloads matched to your Mac's memory.

#### Document Parser
- Multi-page PDF and image upload/drop/paste support.
- Output modes: Markdown, Plain Text / OCR, Structured JSON, Semantic HTML, Extract Tables, Key-Value JSON, and custom prompts.
- Automatic DocLang / OTSL table-to-Markdown conversion for Granite Docling checkpoints.

#### Local Configuration & Built-In OpenAI API
- Persisted **Settings → Local & API** (`~/Library/Application Support/local-mlx-a2ui/config.json`) for model directories, Python interpreters, Ollama URL, and API enable/disable toggle.
- Built-in OpenAI-compatible API served on the same port (`http://127.0.0.1:8765/v1`):
  - `GET /v1/models`
  - `POST /v1/chat/completions` (JSON + SSE streaming, reusing warm loaded runtimes)

#### macOS Installer & Landing Page
- Self-contained `./scripts/build-installer.sh` producing:
  - `Local AI.app`
  - `Local-AI-0.1.0-arm64.dmg`
  - `Local-AI-0.1.0-arm64.pkg` (symlinks `/usr/local/bin/local-ai` when writable)
  - `SHA256SUMS.txt`
- Offline-friendly landing page mounted directly at `http://127.0.0.1:8765/landing/`.

### Quick Start

```sh
git clone https://github.com/pavankrk/localAI.git
cd localAI
./run.sh
```

Build macOS installers:

```sh
./scripts/build-installer.sh
```

Test the local OpenAI-compatible API:

```sh
curl http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"gemma-4-12b-coder-fable5","messages":[{"role":"user","content":"Hello!"}]}'
```
