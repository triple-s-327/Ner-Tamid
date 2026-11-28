"""Inference backends. All speak one contract: Backend.chat(messages, schema=...) -> str."""

from __future__ import annotations

from .base import Backend, BackendError, GenerationAborted


def make_backend(backend_cfg: dict, log_fn=None) -> Backend:
    kind = backend_cfg.get("type")
    if kind == "openai_compat":
        from .openai_compat import OpenAICompatBackend
        return OpenAICompatBackend(**{k: v for k, v in backend_cfg.items() if k != "type"})
    if kind == "llama_inprocess":
        from .llama_inprocess import LlamaInProcessBackend
        return LlamaInProcessBackend(log_fn=log_fn,
                                     **{k: v for k, v in backend_cfg.items() if k != "type"})
    raise BackendError(f"Unknown backend type: {kind!r} (expected openai_compat | llama_inprocess)")


__all__ = ["Backend", "BackendError", "GenerationAborted", "make_backend"]
