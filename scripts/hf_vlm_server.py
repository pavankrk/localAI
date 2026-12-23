#!/usr/bin/env python3
"""OpenAI-compatible Hugging Face Transformers VLM server (PyTorch MPS / CUDA / CPU).

Fallback inference server for custom `trust_remote_code=True` vision-language
checkpoints such as `bharatgenai/Patram1.5-7B` that are not yet implemented in
`mlx_vlm`.
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
import os
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any


def _eprint(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _check_dependencies():
    missing: list[str] = []
    for mod in ("torch", "transformers", "PIL"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        _eprint(
            "Missing Python dependencies for Hugging Face Transformers VLM server: "
            + ", ".join(missing)
            + ". Create a HF venv (e.g. `~/AI/MLX/.venv-hf`) with:\n"
            + "  pip install torch torchvision transformers==4.57.6 accelerate einops pillow\n"
            + "and start Local MLX with `--hf-python <venv>/bin/python` or `MLX_HF_PYTHON=<venv>/bin/python`."
        )
        sys.exit(2)


def _verify_auto_map_files(model_dir: Path) -> None:
    missing: list[str] = []
    for cfg_name in ("config.json", "processor_config.json"):
        cfg_path = model_dir / cfg_name
        if not cfg_path.is_file():
            continue
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        auto_map = data.get("auto_map")
        if not isinstance(auto_map, dict):
            continue
        for entry in auto_map.values():
            if not isinstance(entry, str) or "." not in entry:
                continue
            # Entries are typically "module_name.ClassName" (or "repo--module.Class")
            mod_part = entry.rsplit(".", 1)[0]
            if "--" in mod_part:
                mod_part = mod_part.split("--", 1)[1]
            py_file = model_dir / f"{mod_part}.py"
            if not py_file.is_file():
                missing.append(py_file.name)
    if missing:
        unique_missing = ", ".join(sorted(set(missing)))
        _eprint(
            f"Missing custom Hugging Face Python modules in {model_dir}: {unique_missing}. "
            f"Re-download them with:\n"
            f"  hf download <owner/repo> --include \"*.py\" --local-dir \"{model_dir}\""
        )
        sys.exit(2)


def _decode_data_url_image(url: str):
    from PIL import Image

    if not url.startswith("data:image/"):
        raise ValueError("Only base64 data:image/* URLs are supported.")
    _, sep, encoded = url.partition(",")
    if not sep or not encoded:
        raise ValueError("Invalid base64 image data URL.")
    raw = base64.b64decode(encoded, validate=True)
    return Image.open(BytesIO(raw)).convert("RGB")


def _convert_messages(raw_messages: list[dict[str, Any]]):
    images = []
    hf_messages = []
    for msg in raw_messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            parts = []
            text_chunks = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "image_url":
                    img_obj = part.get("image_url")
                    url = img_obj.get("url") if isinstance(img_obj, dict) else img_obj
                    if url:
                        images.append(_decode_data_url_image(str(url)))
                        parts.append({"type": "image"})
                elif ptype == "text":
                    txt = str(part.get("text", ""))
                    if txt:
                        text_chunks.append(txt)
            joined = "\n".join(text_chunks)
            if joined:
                parts.append({"type": "text", "text": joined})
            if not parts:
                parts.append({"type": "text", "text": ""})
            hf_messages.append({"role": role, "content": parts})
        else:
            hf_messages.append({"role": role, "content": str(content)})
    return hf_messages, images


def _content_as_text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and part.get("text")
        )
    return str(content or "")


def _format_parambharatgen_prompt(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    system_chunks: list[str] = []
    saw_user = False
    for msg in messages:
        role = msg.get("role", "user")
        txt = _content_as_text(msg.get("content", "")).strip()
        if not txt:
            continue
        if role == "system":
            system_chunks.append(txt)
        elif role == "user":
            saw_user = True
            if system_chunks:
                parts.append(f"<system_prompt> {' '.join(system_chunks)}")
                system_chunks.clear()
            parts.append(f"<user> {txt} <assistant>")
        elif role == "assistant":
            parts.append(txt)
    if not saw_user and system_chunks:
        return f"<system_prompt> {' '.join(system_chunks)} <user>  <assistant>"
    return " ".join(parts) if parts else "<user>  <assistant>"


class LoadedModel:
    def __init__(self, model_dir: Path):
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoProcessor,
            AutoTokenizer,
        )

        self.torch = torch
        self.model_dir = model_dir
        self.lock = threading.Lock()

        cfg: dict[str, Any] = {}
        cfg_path = model_dir / "config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception:
                cfg = {}
        self.model_type = str(cfg.get("model_type") or "").lower()
        raw_ctx = cfg.get("max_position_embeddings") or (cfg.get("text_config") or {}).get(
            "max_position_embeddings"
        )
        self.max_position_embeddings = int(raw_ctx) if isinstance(raw_ctx, int) and raw_ctx > 0 else None
        auto_map = cfg.get("auto_map") if isinstance(cfg.get("auto_map"), dict) else {}
        self.is_vision = bool(cfg.get("vision_config")) or any(
            k in auto_map for k in ("AutoModelForImageTextToText", "AutoModelForVision2Seq")
        )

        if torch.backends.mps.is_available():
            self.device = "mps"
            candidate_dtypes = [torch.bfloat16, torch.float16, torch.float32]
        elif torch.cuda.is_available():
            self.device = "cuda"
            candidate_dtypes = [torch.bfloat16, torch.float16, torch.float32]
        else:
            self.device = "cpu"
            candidate_dtypes = [torch.float32]

        self.processor = None
        if self.is_vision:
            _eprint(f"Loading HF VLM processor from {model_dir} (device={self.device})...")
            self.processor = AutoProcessor.from_pretrained(
                str(model_dir), trust_remote_code=True
            )
            self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
            loaders = [AutoModelForImageTextToText]
            try:
                from transformers import AutoModelForVision2Seq

                loaders.append(AutoModelForVision2Seq)
            except Exception:
                pass
        else:
            _eprint(f"Loading HF LM tokenizer from {model_dir} (device={self.device})...")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    str(model_dir), trust_remote_code=True
                )
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    str(model_dir), trust_remote_code=False
                )
            loaders = [AutoModelForCausalLM]

        last_err: Exception | None = None
        self.model = None
        self.dtype = candidate_dtypes[0]
        kind_label = "VLM" if self.is_vision else "LM"
        for dtype in candidate_dtypes:
            for loader_cls in loaders:
                try:
                    _eprint(f"Loading HF {kind_label} weights with dtype={dtype}...")
                    try:
                        self.model = loader_cls.from_pretrained(
                            str(model_dir),
                            trust_remote_code=True,
                            dtype=dtype,
                        )
                    except TypeError:
                        self.model = loader_cls.from_pretrained(
                            str(model_dir),
                            trust_remote_code=True,
                            torch_dtype=dtype,
                        )
                    self.dtype = dtype
                    break
                except Exception as exc:
                    last_err = exc
            if self.model is not None:
                break

        if self.model is None:
            raise RuntimeError(f"Failed to load HF {kind_label} model: {last_err}")

        self.model.to(self.device)
        self.model.eval()
        self.max_crops: int | None = None
        img_proc = getattr(self.processor, "image_processor", None) if self.processor else None
        if img_proc is not None and hasattr(img_proc, "max_crops"):
            env_crops = os.environ.get("HF_VLM_MAX_CROPS", "").strip()
            if env_crops:
                try:
                    parsed_crops = int(env_crops)
                    if parsed_crops > 0:
                        self.max_crops = parsed_crops
                except ValueError:
                    pass
            elif self.device == "mps":
                try:
                    recommended = torch.mps.recommended_max_memory()
                    allocated = torch.mps.current_allocated_memory()
                    headroom_gb = max(0.0, (recommended - allocated) / 1e9)
                    if headroom_gb < 6.0:
                        self.max_crops = 6
                    elif headroom_gb < 10.0:
                        self.max_crops = 10
                    elif headroom_gb < 16.0:
                        self.max_crops = 16
                    _eprint(
                        f"MPS memory: {allocated / 1e9:.2f} GB allocated / "
                        f"{recommended / 1e9:.2f} GB recommended "
                        f"(headroom {headroom_gb:.2f} GB, max_crops={self.max_crops})."
                    )
                except Exception:
                    pass
            if self.max_crops is not None and env_crops:
                _eprint(f"Using HF_VLM_MAX_CROPS={self.max_crops}.")
        _eprint(f"HF {kind_label} ready on {self.device} ({self.dtype}).")

    def release_memory(self) -> None:
        gc.collect()
        try:
            if self.device == "mps":
                self.torch.mps.empty_cache()
            elif self.device == "cuda":
                self.torch.cuda.empty_cache()
        except Exception:
            pass

    def prepare_inputs(self, raw_messages: list[dict[str, Any]]):
        hf_messages, images = _convert_messages(raw_messages)
        if not self.is_vision:
            if images:
                raise ValueError(
                    "This Hugging Face checkpoint is text-only (LM). Switch to a vision checkpoint for images."
                )
            text_messages = [
                {"role": m.get("role", "user"), "content": _content_as_text(m.get("content", ""))}
                for m in hf_messages
            ]
            if self.model_type == "parambharatgen":
                prompt = _format_parambharatgen_prompt(text_messages)
            elif getattr(self.tokenizer, "chat_template", None):
                try:
                    prompt = self.tokenizer.apply_chat_template(
                        text_messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except Exception:
                    lines = [
                        f"{m['role'].capitalize()}: {m['content']}"
                        for m in text_messages
                        if m["content"]
                    ]
                    prompt = "\n".join(lines) + "\nAssistant:"
            else:
                lines = [
                    f"{m['role'].capitalize()}: {m['content']}"
                    for m in text_messages
                    if m["content"]
                ]
                prompt = "\n".join(lines) + "\nAssistant:"
            inputs = self.tokenizer([prompt], return_tensors="pt")
        else:
            prompt = self.processor.apply_chat_template(
                hf_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            proc_kwargs: dict[str, Any] = {"text": [prompt], "return_tensors": "pt"}
            if images:
                proc_kwargs["images"] = images
                if self.max_crops is not None:
                    proc_kwargs["max_crops"] = self.max_crops
            inputs = self.processor(**proc_kwargs)

        moved = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                moved[k] = v.to(device=self.device)
            else:
                moved[k] = v
        input_ids = moved.get("input_ids")
        prompt_tokens = int(input_ids.shape[1]) if input_ids is not None else 0
        return moved, prompt_tokens

    def generate_kwargs(self, inputs: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
        max_tokens = int(body.get("max_tokens") or 2048)
        temperature = float(body.get("temperature") or 0.0)
        top_p = body.get("top_p")
        rep_penalty = body.get("repetition_penalty")
        seed = body.get("seed")
        if seed is not None:
            self.torch.manual_seed(int(seed))

        input_ids = inputs.get("input_ids")
        prompt_tokens = int(input_ids.shape[1]) if input_ids is not None else 0
        effective_max = max(1, min(max_tokens, 16384))
        if self.max_position_embeddings is not None:
            if prompt_tokens >= self.max_position_embeddings:
                raise ValueError(
                    f"Prompt ({prompt_tokens} tokens) exceeds this model's context limit "
                    f"({self.max_position_embeddings} tokens). Start a shorter chat or clear old turns."
                )
            effective_max = min(effective_max, self.max_position_embeddings - prompt_tokens)

        gen_kw: dict[str, Any] = {
            **inputs,
            "max_new_tokens": effective_max,
        }
        if self.model_type == "parambharatgen":
            gen_kw["use_cache"] = False
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            if eos_id is not None:
                gen_kw["pad_token_id"] = eos_id
        if temperature > 0.0:
            gen_kw["do_sample"] = True
            gen_kw["temperature"] = temperature
            if top_p is not None and float(top_p) < 1.0:
                gen_kw["top_p"] = float(top_p)
        else:
            gen_kw["do_sample"] = False
        if rep_penalty is not None and float(rep_penalty) > 1.0:
            gen_kw["repetition_penalty"] = float(rep_penalty)
        return gen_kw


def _make_handler(engine: LoadedModel, model_id: str):
    from transformers import TextIteratorStreamer

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [{"id": model_id, "object": "model"}],
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": "Not found"}})

        def do_POST(self) -> None:
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": "Not found"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": {"message": "Invalid Content-Length header"}},
                )
                return
            try:
                raw_body = self.rfile.read(length)
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": {"message": f"Invalid JSON request: {exc}"}},
                )
                return

            raw_messages = body.get("messages") or []
            stream = bool(body.get("stream", False))
            req_id = f"hfvlm-{uuid.uuid4().hex[:12]}"
            created = int(time.time())

            if not stream:
                try:
                    with engine.lock:
                        inputs = None
                        gen_kw = None
                        output_ids = None
                        new_ids = None
                        try:
                            inputs, prompt_tokens = engine.prepare_inputs(raw_messages)
                            gen_kw = engine.generate_kwargs(inputs, body)
                            with engine.torch.inference_mode():
                                output_ids = engine.model.generate(**gen_kw)
                            new_ids = output_ids[:, prompt_tokens:]
                            completion_tokens = int(new_ids.shape[1])
                            text = engine.tokenizer.batch_decode(
                                new_ids, skip_special_tokens=True
                            )[0]
                        finally:
                            del inputs, gen_kw, output_ids, new_ids
                            engine.release_memory()
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "id": req_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": text},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                            },
                        },
                    )
                except Exception as exc:
                    err_msg = str(exc)
                    if "OutOfMemory" in err_msg or "Insufficient Memory" in err_msg:
                        err_msg += " (Try a smaller image or set HF_VLM_MAX_CROPS=4.)"
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": {"message": err_msg}},
                    )
                return

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def send_sse(obj: dict[str, Any] | str) -> None:
                payload = obj if isinstance(obj, str) else json.dumps(obj)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()

            try:
                with engine.lock:
                    inputs = None
                    gen_kw = None
                    try:
                        inputs, prompt_tokens = engine.prepare_inputs(raw_messages)
                        gen_kw = engine.generate_kwargs(inputs, body)
                        streamer = TextIteratorStreamer(
                            engine.tokenizer,
                            skip_prompt=True,
                            skip_special_tokens=True,
                        )
                        gen_kw["streamer"] = streamer
                        worker_error: list[Exception] = []

                        def run_generate() -> None:
                            try:
                                with engine.torch.inference_mode():
                                    engine.model.generate(**gen_kw)
                            except Exception as exc:
                                worker_error.append(exc)
                            finally:
                                streamer.end()

                        thread = threading.Thread(target=run_generate, daemon=True)
                        thread.start()

                        emitted_text = ""
                        for chunk in streamer:
                            if not chunk:
                                continue
                            emitted_text += chunk
                            send_sse(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": chunk},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                            )
                        thread.join()

                        if worker_error:
                            err_msg = str(worker_error[0])
                            if "OutOfMemory" in err_msg or "Insufficient Memory" in err_msg:
                                err_msg += " (Try a smaller image or set HF_VLM_MAX_CROPS=4.)"
                            send_sse({"error": {"message": err_msg}})
                        else:
                            completion_tokens = len(
                                engine.tokenizer.encode(
                                    emitted_text, add_special_tokens=False
                                )
                            )
                            send_sse(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {},
                                            "finish_reason": "stop",
                                        }
                                    ],
                                    "usage": {
                                        "prompt_tokens": prompt_tokens,
                                        "completion_tokens": completion_tokens,
                                        "total_tokens": prompt_tokens + completion_tokens,
                                    },
                                }
                            )
                            send_sse("[DONE]")
                    finally:
                        del inputs, gen_kw
                        engine.release_memory()
            except BrokenPipeError:
                pass
            except Exception as exc:
                try:
                    send_sse({"error": {"message": str(exc)}})
                except Exception:
                    pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local HF Transformers VLM OpenAI server")
    parser.add_argument("--model", required=True, help="Local model directory path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    _check_dependencies()
    model_dir = Path(args.model).resolve()
    _verify_auto_map_files(model_dir)

    engine = LoadedModel(model_dir)
    handler = _make_handler(engine, str(model_dir))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    _eprint(f"HF VLM server listening on http://{args.host}:{args.port}/v1")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
