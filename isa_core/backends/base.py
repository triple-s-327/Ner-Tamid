"""Backend contract shared by every platform."""

from __future__ import annotations

import random
from typing import Optional, Union

_RNG = random.SystemRandom()


class BackendError(RuntimeError):
    pass


class GenerationAborted(BackendError):
    """v2.5.2: the server aborted ONE generation because the model's output degenerated (Ollama:
    HTTP 500 "prediction aborted, token repeat limit reached"). The backend is healthy; the reply
    is a failed answer: OpenAICompatBackend.chat turns it into an empty reply (last_finish "aborted"),
    so it is scored as a failed step, not an outage (runs 003-005 on 2026-10-20 each halted
    phase 2 on a single such abort)."""


ABORT_MARKERS = ("token repeat limit",)


def is_generation_abort(detail: str) -> bool:
    d = (detail or "").lower()
    return any(m in d for m in ABORT_MARKERS)


def call_seed(seed: Union[int, str, None]) -> Optional[int]:
    """Seed to send with one request. v2.3.11: "random" draws a fresh seed per call, so repeated
    evaluations are independent samples (a fixed seed replays the same trajectory: export
    20261016_190212 showed v27's re-scores identical run after run, which the binomial gate then
    counted as independent passes). None = send no seed (server default); an int = fixed."""
    if isinstance(seed, str):
        if seed.strip().lower() == "random":
            return _RNG.randrange(1, 2**31 - 1)
        raise BackendError(f"backend.seed must be an integer, null or 'random' (got {seed!r})")
    return None if seed is None else int(seed)


class Backend:
    """Minimal chat interface.

    messages: OpenAI-style [{"role": "system"|"user"|"assistant", "content": str}, ...]
    schema:   optional JSON Schema; backends that support constrained decoding enforce it,
              others ignore it (callers always parse leniently anyway).
    """

    name = "base"

    def chat(self, messages: list[dict], *, schema: Optional[dict] = None,
             max_tokens: Optional[int] = None,
             temperature: Optional[float] = None) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def health(self) -> str:
        """Return a short status string; raise BackendError if unusable."""
        return "ok"
