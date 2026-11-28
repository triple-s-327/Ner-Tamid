"""Stateless OpenAI-compatible server for RKLLM (ODROID-M2 NPU), built for ISA.

Why not the stock demo (rknn-llm examples/rkllm_server_demo/flask_server.py)?
It forwards only the *newest* user message to the model and ignores the system
prompt unless tools are passed. ISA sends independent conversations (agent,
judge, refiner) with a system prompt and multi-turn tool observations, so the
stock server would silently drop the protocol and the history.

This shim reuses the demo's ctypes bindings but, per request:
  - disables RKLLM's built-in template (system/prefix/postfix = "")
  - renders the FULL conversation in ChatML (Qwen family) itself
  - runs with keep_history = 0, so requests never leak into each other

Deploy next to the demo (needs its flask_server.py and lib/librkllmrt.so):
    cd <workshop>/rkllm_server
    cp /path/to/isa/platforms/odroid/rkllm_isa_server.py .
    python3 rkllm_isa_server.py --model /path/qwen2.5-3b-instruct_w8a8_rk3588.rkllm --port 8080
Untested on hardware (written against rknn-llm v1.3.1).
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import threading
import time
import uuid

sys.path.insert(0, os.getcwd())
import flask_server as fs  # noqa: E402  (rknn-llm demo module: ctypes bindings, loads lib/librkllmrt.so)
from flask import Flask, jsonify, request  # noqa: E402

app = Flask("rkllm_isa")
_lock = threading.Lock()
_model = None
_model_name = "rkllm"


def render_chatml(messages: list[dict]) -> str:
    """Qwen ChatML. Unknown roles (e.g. 'tool') are passed as 'user'."""
    parts = []
    for m in messages:
        role = m.get("role", "user")
        if role not in ("system", "user", "assistant"):
            role = "user"
        content = m.get("content") or ""
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if p.get("type") == "text")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _clean(text: str) -> str:
    for tok in ("<|im_end|>", "<|endoftext|>"):
        text = text.split(tok, 1)[0]
    return text.strip()


@app.route("/v1/models", methods=["GET"])
def models():
    return jsonify({"object": "list", "data": [{"id": _model_name, "object": "model"}]})


@app.route("/v1/chat/completions", methods=["POST"])
def chat():
    data = request.get_json(force=True, silent=True) or {}
    msgs = data.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return jsonify({"error": {"message": "messages required", "type": "invalid_request_error"}}), 400
    if data.get("stream"):
        return jsonify({"error": {"message": "stream not supported by rkllm_isa_server",
                                  "type": "invalid_request_error"}}), 400
    sp = fs.RKLLMSamplingParam()
    sp.top_k = int(data.get("top_k", 1))
    sp.top_p = float(data.get("top_p", 0.9))
    sp.temperature = float(data.get("temperature", 0.2))
    sp.repeat_penalty = float(data.get("repeat_penalty", 1.1))
    sp.frequency_penalty = 0.0
    sp.presence_penalty = 0.0
    sp.mirostat = 0
    sp.mirostat_tau = 5.0
    sp.mirostat_eta = 0.1
    prompt = render_chatml(msgs)
    t0 = time.time()
    with _lock:
        _model.rkllm_infer_params.keep_history = 0
        out = fs.run_inference(_model, prompt, "user", False, sp, int(data.get("max_tokens", 1024)))
    text = _clean(out)
    return jsonify({
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion",
        "created": int(t0), "model": _model_name,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": len(text.split()),
                  "total_tokens": len(prompt.split()) + len(text.split())},
    })


def main() -> None:
    global _model, _model_name
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="absolute path to the .rkllm file")
    ap.add_argument("--platform", default="rk3588")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    if not os.path.isfile(a.model):
        sys.exit(f"model not found: {a.model}")
    _model = fs.RKLLM(a.model, None, None, a.platform)
    _model_name = os.path.basename(a.model).rsplit(".", 1)[0]
    # Disable the built-in chat template: we send fully rendered ChatML.
    set_tpl = fs.rkllm_lib.rkllm_set_chat_template
    set_tpl.argtypes = [fs.RKLLM_Handle_t, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
    set_tpl.restype = ctypes.c_int
    if set_tpl(_model.handle, b"", b"", b"") != 0:
        sys.exit("rkllm_set_chat_template failed")
    print(f"rkllm_isa_server: {_model_name} on http://{a.host}:{a.port}/v1", flush=True)
    try:
        app.run(host=a.host, port=a.port, threaded=True)
    finally:
        _model.release()


if __name__ == "__main__":
    main()
