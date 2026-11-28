"""OpenAI-compatible HTTP backend (stdlib only).

Works with:
  - Ollama            http://localhost:11434/v1   (Windows, ODroid)
  - llama.cpp server  http://localhost:8080/v1    (ODroid M1S/M2 CPU)
  - RKLLM Flask demo  http://<board>:8080/v1      (ODroid M2 NPU; rknn-llm examples/rkllm_server_demo)

structured:
  "json_schema" -> response_format {"type":"json_schema","json_schema":{"name","schema"}}
                   (accepted by Ollama and llama.cpp server)
  "json_object_schema" -> response_format {"type":"json_object","schema":...}
                   (llama-cpp-python's server; also accepted by llama.cpp server)
  "json_object" -> response_format {"type":"json_object"}
  "none"        -> no response_format (RKLLM has no constrained decoding)
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Optional

from .base import Backend, BackendError, GenerationAborted, call_seed, is_generation_abort

STRUCTURED_MODES = ("json_schema", "json_object_schema", "json_object", "none")


class OpenAICompatBackend(Backend):
    name = "openai_compat"

    def __init__(self, base_url: str, model: str, structured: str = "json_schema",
                 temperature: float = 0.2, top_p: float = 0.9, max_tokens: int = 1024,
                 timeout_s: float = 300.0, retries: int = 2, seed=7,
                 api_key: Optional[str] = None, **_ignored):
        if structured not in STRUCTURED_MODES:
            raise BackendError(f"structured must be one of {', '.join(STRUCTURED_MODES)}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.structured = structured
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.retries = retries
        self.seed = seed
        call_seed(seed)                          # validate early
        self.last_seed: Optional[int] = None
        self.api_key = api_key
        # Local/LAN inference servers: never route through system proxies.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.last_usage: Optional[dict] = None
        self.last_finish: Optional[str] = None   # finish_reason of the last chat (e.g. "length" = truncated)
        self.aborts = 0                          # v2.5.2: generations the server aborted (repeat limit)

    # -- HTTP -------------------------------------------------------------
    def _request(self, method: str, path: str, body: Optional[dict] = None) -> dict:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        last_err: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            try:
                with self._opener.open(req, timeout=self.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:500]
                # 4xx = our fault; do not retry.
                if 400 <= e.code < 500:
                    raise BackendError(f"HTTP {e.code} from {url}: {detail}") from e
                # v2.5.2: a degenerate-output abort is an answer, not an outage; retrying the same
                # request (same seed) would only repeat it.
                if is_generation_abort(detail):
                    raise GenerationAborted(f"HTTP {e.code} from {url}: {detail}") from e
                last_err = BackendError(f"HTTP {e.code} from {url}: {detail}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last_err = BackendError(f"Cannot reach {url}: {e}")
            except json.JSONDecodeError as e:
                last_err = BackendError(f"Non-JSON reply from {url}: {e}")
            if attempt < self.retries:
                time.sleep(1.5 * (attempt + 1))
        raise last_err or BackendError(f"Request to {url} failed")

    # -- Contract ---------------------------------------------------------
    def chat(self, messages, *, schema=None, max_tokens=None, temperature=None) -> str:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "top_p": self.top_p,
            "max_tokens": max_tokens or self.max_tokens,
            "stream": False,
        }
        self.last_seed = call_seed(self.seed)
        if self.last_seed is not None:
            body["seed"] = self.last_seed
        if schema is not None and self.structured == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "isa_output", "schema": schema},
            }
        elif schema is not None and self.structured == "json_object_schema":
            body["response_format"] = {"type": "json_object", "schema": schema}
        elif schema is not None and self.structured == "json_object":
            body["response_format"] = {"type": "json_object"}
        try:
            reply = self._request("POST", "/chat/completions", body)
        except GenerationAborted:
            # v2.5.2: the server aborted this one generation (degenerate, repeating output). That
            # is a failed reply, not an outage: return an empty reply so every caller handles it
            # the way it handles any unusable reply (agent: unparsable step, the model gets another
            # try with a fresh seed; refiner / meta-optimizer: no candidate; judge: 0). Before,
            # it raised BackendError and halted the loop (runs 003-005, 2026-10-20: 3/3 phase-2
            # meta steps halted on one abort each). agent.py / evaluator.py are untouched, so the
            # history keys do not change.
            self.aborts += 1
            self.last_usage, self.last_finish = None, "aborted"
            return ""
        self.last_usage = reply.get("usage") if isinstance(reply, dict) else None
        try:
            self.last_finish = reply["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError, AttributeError):
            self.last_finish = None
        try:
            return reply["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise BackendError(f"Unexpected reply shape: {str(reply)[:300]}") from e

    def health(self) -> str:
        info = self._request("GET", "/models")
        ids = [m.get("id") for m in info.get("data", []) if isinstance(m, dict)]
        if ids and self.model not in ids:
            return f"reachable; model '{self.model}' not listed (have: {', '.join(map(str, ids[:5]))})"
        ver = self.server_version()
        return "reachable" + (f" ({ver})" if ver else "") + self.context_note()

    def _get_json(self, url: str, timeout: float = 5.0) -> dict:
        with self._opener.open(urllib.request.Request(url, method="GET"), timeout=timeout) as r:
            out = json.loads(r.read().decode("utf-8"))
        return out if isinstance(out, dict) else {}

    def server_version(self) -> str:
        """v2.5.4: 'ollama 0.12.6' (GET /api/version) or 'llama.cpp b1234-...' (GET /props build_info),
        else ''. Printed by `health` and logged at runtime start: a server upgrade changes sampling
        defaults (Ollama 0.32.10 turned repeat_penalty off), which the pooled history cannot see."""
        if not self.base_url.endswith("/v1"):
            return ""
        root = self.base_url[:-3]
        try:
            v = self._get_json(root + "/api/version").get("version")
            if v:
                return f"ollama {v}"
        except Exception:   # noqa: BLE001 - diagnostics only
            pass
        try:
            b = self._get_json(root + "/props").get("build_info")
            if b:
                return f"llama.cpp {b}"
        except Exception:   # noqa: BLE001
            pass
        return ""

    def context_note(self) -> str:
        """v2.3.21: Ollama only -- the model's pinned num_ctx (Modelfile PARAMETER) and the context
        length of the loaded instance (/api/ps), so a run's context size is on record. The
        OpenAI-compatible endpoint cannot set num_ctx per request; without a pinned model tag the
        size comes from Ollama's global OLLAMA_CONTEXT_LENGTH. "" for other servers or on any error."""
        if not self.base_url.endswith("/v1"):
            return ""
        root = self.base_url[:-3]
        out = []
        try:
            show = self._opener.open(urllib.request.Request(
                f"{root}/api/show", data=json.dumps({"model": self.model}).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST"), timeout=10)
            info = json.loads(show.read().decode("utf-8"))
            # v2.3.22: base models have no "parameters" key; any real /api/show reply has details/modelfile
            if not isinstance(info, dict) or not ({"parameters", "details", "modelfile"} & info.keys()):
                return ""                                    # answers, but not like Ollama's /api/show
            params = str(info.get("parameters") or "")
            m = [ln.split()[-1] for ln in params.splitlines() if ln.strip().startswith("num_ctx")]
            out.append(f"num_ctx={m[-1]} (pinned)" if m else "num_ctx not pinned (Ollama default/OLLAMA_CONTEXT_LENGTH)")
            ps = self._opener.open(urllib.request.Request(f"{root}/api/ps", method="GET"), timeout=10)
            for mdl in json.loads(ps.read().decode("utf-8")).get("models", []):
                if isinstance(mdl, dict) and mdl.get("name") in (self.model, self.model + ":latest"):
                    out.append(f"loaded context_length={mdl.get('context_length')}")
        except Exception:   # noqa: BLE001 - a health note must never fail the health check
            if not out:
                return ""
        return "; " + "; ".join(out)
