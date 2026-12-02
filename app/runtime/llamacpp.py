"""Managed llama.cpp runtime: instances, MoE-offload args, lifecycle.

Design notes (BUILD_PLAN §2a):
- MoE-first: experts go to system RAM (`--n-cpu-moe`), KV cache quantized
  (`--cache-type-k q8_0`), so a 12 GB card runs 30B-class MoE models.
- One llama-server process per model. The story model and the embedding
  model are separate instances (llama-server serves one model).
- Instances persist across restarts as config; processes do NOT auto-resume
  (honest state: `stopped` after a server restart, one click to bring up).
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

DEFAULT_PORT_STORY = 8400
DEFAULT_PORT_EMBED = 8401


@dataclass
class LlamaInstance:
    id: str
    name: str
    model_ref: str  # models:root-relative path — resolved by the caller
    port: int
    embedding: bool = False
    args: dict[str, Any] = field(default_factory=dict)
    state: str = "stopped"  # stopped | starting | ready | error
    pid: int | None = None
    last_error: str | None = None

    def to_public(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "model_ref": self.model_ref,
            "port": self.port,
            "embedding": self.embedding,
            "args": self.args,
            "state": self.state,
            "pid": self.pid,
            "last_error": self.last_error,
            "base_url": f"http://127.0.0.1:{self.port}/v1",
        }


def build_args(inst: LlamaInstance, model_path: Path) -> list[str]:
    """Pure arg builder — unit-tested without touching the GPU."""
    args: list[str] = [
        "--model",
        str(model_path),
        "--port",
        str(inst.port),
        "--host",
        "127.0.0.1",
        "--alias",
        inst.name,
    ]
    a = dict(inst.args)
    ctx = a.pop("ctx_size", None) or 8192
    args += ["--ctx-size", str(ctx)]
    n_gpu = a.pop("n_gpu_layers", None)
    if n_gpu is not None:
        args += ["--n-gpu-layers", str(n_gpu)]
    n_cpu_moe = a.pop("n_cpu_moe", None)
    if n_cpu_moe:
        args += ["--n-cpu-moe", str(n_cpu_moe)]
    offload = a.pop("override_tensor", None)
    if offload:
        args += ["--override-tensor", str(offload)]
    cache_type = a.pop("cache_type_k", None)
    if cache_type:
        args += ["--cache-type-k", str(cache_type)]
    if a.pop("flash_attn", False):
        # Explicit value: newer llama.cpp builds require on|off|auto.
        args += ["--flash-attn", "on"]
    if a.pop("reasoning_off", False):
        # Thinking models (Qwen3-style) otherwise spend the whole output
        # budget on reasoning tokens and the story contract sees empty content.
        args += ["--reasoning", "off"]
    threads = a.pop("threads", None)
    if threads:
        args += ["--threads", str(threads)]
    if inst.embedding:
        args += ["--embedding"]
    # Anything left goes through as extra_args (advanced escape hatch).
    extra = a.pop("extra_args", None)
    if extra:
        args += shlex.split(extra) if isinstance(extra, str) else list(extra)
    return args


class LlamaCppManager:
    """Owns llama-server child processes and their persisted configs."""

    def __init__(self, data_dir: Path, persist_path: Path) -> None:
        self.data_dir = data_dir
        self.persist_path = persist_path
        self._lock = threading.Lock()
        self._processes: dict[str, subprocess.Popen] = {}
        self.instances: dict[str, LlamaInstance] = {}
        self.binary: str | None = None  # resolved by the app (env or managed dir)
        self._load()

    # -- persistence ----------------------------------------------------

    def _load(self) -> None:
        if not self.persist_path.exists():
            return
        raw = json.loads(self.persist_path.read_text())
        for row in raw.get("instances", []):
            inst = LlamaInstance(**row)
            # After a Server restart nothing is running — state is honest.
            inst.state = "stopped"
            inst.pid = None
            self.instances[inst.id] = inst

    def _save(self) -> None:
        data = {
            "instances": [
                {
                    "id": i.id,
                    "name": i.name,
                    "model_ref": i.model_ref,
                    "port": i.port,
                    "embedding": i.embedding,
                    "args": i.args,
                }
                for i in self.instances.values()
            ]
        }
        tmp = self.persist_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, self.persist_path)

    # -- lifecycle ------------------------------------------------------

    def create(self, inst: LlamaInstance) -> LlamaInstance:
        with self._lock:
            if inst.id in self.instances:
                raise ValueError(f"instance '{inst.id}' already exists")
            self.instances[inst.id] = inst
            self._save()
            return inst

    def delete(self, instance_id: str) -> None:
        self.stop(instance_id)
        with self._lock:
            self.instances.pop(instance_id, None)
            self._save()

    def start(
        self, instance_id: str, model_path: Path, resolve_binary=None
    ) -> LlamaInstance:
        inst = self.instances[instance_id]
        with self._lock:
            proc = self._processes.get(instance_id)
            if proc and proc.poll() is None:
                inst.state = "ready"
                return inst
            binary = (resolve_binary or self._default_binary)()
            if not binary:
                inst.state = "error"
                inst.last_error = "llama.cpp runtime not installed — install it from Admin → Runtime"
                return inst
            if not model_path.exists():
                inst.state = "error"
                inst.last_error = f"Model file missing: {inst.model_ref}"
                return inst
            cmd = list(binary) + build_args(inst, model_path)
            log_path = self.data_dir / "logs" / f"llama-{inst.id}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            logf = open(log_path, "ab")
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=logf,
                    stderr=logf,
                    start_new_session=True,
                )
            except OSError as exc:
                inst.state = "error"
                inst.last_error = f"Failed to launch: {exc}"
                return inst
            self._processes[instance_id] = proc
            inst.pid = proc.pid
            inst.state = "starting"
            inst.last_error = None
            return inst

    def stop(self, instance_id: str) -> LlamaInstance:
        inst = self.instances.get(instance_id)
        with self._lock:
            proc = self._processes.pop(instance_id, None)
        if proc and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=10)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except OSError:
                    pass
        if inst is not None:
            inst.state = "stopped"
            inst.pid = None
        return inst

    def shutdown_all(self) -> None:
        for inst_id in list(self._processes):
            self.stop(inst_id)

    # -- status ----------------------------------------------------------

    async def health(self, instance_id: str) -> dict:
        inst = self.instances[instance_id]
        proc = self._processes.get(instance_id)
        if proc is None or proc.poll() is not None:
            if inst.state in ("starting", "ready"):
                inst.state = "error"
                inst.last_error = "process exited"
            return {"ok": False, "state": inst.state}
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                res = await client.get(f"http://127.0.0.1:{inst.port}/health")
                if res.status_code == 200:
                    inst.state = "ready"
                elif res.status_code == 503:
                    inst.state = "starting"
                else:
                    inst.state = "error"
        except httpx.HTTPError:
            inst.state = "starting"  # not listening yet
        return {"ok": inst.state == "ready", "state": inst.state}

    def _default_binary(self) -> list[str] | None:
        if not self.binary:
            return None
        p = Path(self.binary)
        if p.suffix == ".py":  # test seam / scripted launcher
            return [sys.executable, str(p)]
        if p.exists():
            return [str(p)]
        return None
