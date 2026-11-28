"""In-process llama-cpp-python backend (Android APK; optional elsewhere)."""

from __future__ import annotations

import os
import threading

from .base import Backend, BackendError, call_seed


class LlamaInProcessBackend(Backend):
    name = "llama_inprocess"

    def __init__(self, model_path: str, context_length: int = 4096, n_threads: int = 6,
                 n_gpu_layers: int = 0, temperature: float = 0.2, top_p: float = 0.9,
                 max_tokens: int = 1024, seed=7, log_fn=None, **_ignored):
        if not model_path or not os.path.exists(model_path):
            raise BackendError(f"Model file not found: {model_path}")
        self._log = log_fn or print
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self._lock = threading.Lock()  # llama.cpp contexts are not thread-safe
        self.seed = seed
        self._per_call_seed = isinstance(seed, str)   # "random": new seed every call
        try:
            from llama_cpp import Llama  # imported lazily: heavy native module
        except ImportError as e:
            raise BackendError("llama-cpp-python is not installed") from e
        self._log(f"[backend] loading {os.path.basename(model_path)} ...")
        self.llm = Llama(model_path=model_path, n_ctx=context_length, n_threads=n_threads,
                         n_gpu_layers=n_gpu_layers,
                         seed=call_seed(seed) if seed is not None else 0xFFFFFFFF,   # llama.cpp: 0xFFFFFFFF = random
                         verbose=False)
        self._log("[backend] model loaded")

    def chat(self, messages, *, schema=None, max_tokens=None, temperature=None) -> str:
        kwargs = dict(
            messages=messages,
            temperature=self.temperature if temperature is None else temperature,
            top_p=self.top_p,
            max_tokens=max_tokens or self.max_tokens,
        )
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object", "schema": schema}
        if self._per_call_seed:
            kwargs["seed"] = call_seed(self.seed)
        with self._lock:
            out = self.llm.create_chat_completion(**kwargs)
        try:
            return out["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise BackendError(f"Unexpected reply shape: {str(out)[:300]}") from e

    def health(self) -> str:
        return "loaded"
