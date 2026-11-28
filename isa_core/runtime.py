"""Wire config -> backend, tools, stores, evaluator, engine. Shared by CLI and Android UI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .agent import Agent, RunResult
from .backends import Backend, make_backend
from .config import deep_merge, state_paths
from .evaluator import Evaluator
from .log import ISALogger
from .loop import IterationEngine
from .prompts import PromptStore
from .tools import ToolRegistry


@dataclass
class Runtime:
    cfg: dict
    paths: dict
    backend: Backend
    tools: ToolRegistry
    logger: ISALogger
    task_store: PromptStore
    meta_store: PromptStore
    evaluator: Evaluator
    refiner: Backend | None = None     # v2.6.0: reflection model (None = task model)

    def engine(self, echo=print) -> IterationEngine:
        return IterationEngine(self.cfg, self.backend, self.evaluator, self.task_store,
                               self.meta_store, self.paths["root"], logger=self.logger, echo=echo,
                               refiner_backend=self.refiner)

    def run_task(self, task: str) -> RunResult:
        a = self.cfg["agent"]
        agent = Agent(self.backend, self.tools, self.task_store.load(),
                      max_steps=int(a["max_steps"]),
                      max_history_turns=int(a.get("max_history_turns", 12)),
                      max_obs_chars=int(a.get("max_obs_chars", 3000)), logger=self.logger)
        return agent.run(task)


def refiner_config(cfg: dict) -> dict | None:
    """v2.6.0: the reflection model's backend config = `backend` with the `refiner.backend` overlay
    (model, max_tokens, timeout_s, ...). None when the overlay is empty (same model as the agent)."""
    overlay = (cfg.get("refiner") or {}).get("backend") or {}
    if not isinstance(overlay, dict) or not overlay:
        return None
    return deep_merge(cfg["backend"], overlay)


def build_runtime(cfg: dict, backend: Backend | None = None, echo=None, log_fn=None,
                  refiner: Backend | None = None) -> Runtime:
    paths = state_paths(cfg)
    logger = ISALogger(paths["logs"], platform=cfg["platform"], echo=echo)
    if backend is None:
        backend = make_backend(cfg["backend"], log_fn=log_fn)
    rcfg = refiner_config(cfg)
    if refiner is None and rcfg is not None and cfg["backend"] != rcfg:
        refiner = make_backend(rcfg, log_fn=log_fn)
    tools = ToolRegistry(workspace=paths["workspace"] / "scratch", policy=cfg["tools"])
    keep = int(cfg.get("prompts", {}).get("keep", 30))
    task_store = PromptStore(paths["prompts"], "task", keep=keep)
    meta_store = PromptStore(paths["prompts"], "meta", keep=keep)
    evaluator = Evaluator(backend, tools, paths["workspace"],
                          judge_weight=float(cfg["evaluator"]["judge_weight"]),
                          max_steps=int(cfg["agent"]["max_steps"]), logger=logger)
    server = getattr(backend, "server_version", lambda: "")
    try:
        server = server() or ""                 # v2.5.4: inference server version on record per session
    except Exception:   # noqa: BLE001
        server = ""
    logger.info("runtime_ready", backend=cfg["backend"]["type"], tools=",".join(tools.names()),
                task_prompt=task_store.active_version, meta_prompt=meta_store.active_version,
                model=str(cfg["backend"].get("model", "")), server=server,
                refiner_model=str((rcfg or {}).get("model", "")) if refiner is not None else "")
    return Runtime(cfg, paths, backend, tools, logger, task_store, meta_store, evaluator, refiner)


def export_bundle(rt: Runtime) -> Path:
    from datetime import datetime
    out = rt.paths["exports"] / f"isa_export_{datetime.now():%Y%m%d_%H%M%S}.zip"
    return rt.logger.export_zip(out, state_root=rt.paths["root"])
