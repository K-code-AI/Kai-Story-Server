"""Preflight probe — 'Checking your PC' (wizard step 1).

Returns a structured, plain-language report. Every probe is defensive: a
missing tool is a warn/fail row, never an exception.
"""

from __future__ import annotations

import os
import platform
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

OK, WARN, FAIL = "ok", "warn", "fail"


def _row(id_: str, label: str, status_: str, detail: str, data: dict | None = None) -> dict:
    return {"id": id_, "label": label, "status": status_, "detail": detail, "data": data or {}}


def _mib(raw: str) -> float | None:
    """MiB as a number, or None when the driver answered with something else."""
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def probe_gpu() -> dict:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return _row("gpu", "GPU (CUDA)", WARN, "nvidia-smi not found — local inference may fall back to CPU")
    try:
        out = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,driver_version,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode != 0:
            return _row("gpu", "GPU (CUDA)", FAIL, f"nvidia-smi failed: {out.stderr.strip()[:200]}")
        gpus = []
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                gpus.append(
                    {
                        "name": parts[0],
                        "memory_total_mib": float(parts[1]),
                        "driver": parts[2] if len(parts) > 2 else None,
                        # Live, not capacity. A scheduler page has to say what is
                        # on the card *now*, and a driver that will not answer
                        # (MIG, some APUs) should read as unknown, not as zero.
                        "memory_used_mib": _mib(parts[3]) if len(parts) > 3 else None,
                    }
                )
        if not gpus:
            return _row("gpu", "GPU (CUDA)", WARN, "No CUDA GPU reported")
        best = max(gpus, key=lambda g: g["memory_total_mib"])
        tier = (
            "MoE tiers available"
            if best["memory_total_mib"] >= 10_000
            else "Dense tier recommended"
        )
        return _row(
            "gpu",
            "GPU (CUDA)",
            OK,
            f"{best['name']} — {best['memory_total_mib'] / 1024:.1f} GB VRAM ({tier})",
            {"gpus": gpus},
        )
    except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
        return _row("gpu", "GPU (CUDA)", FAIL, f"GPU probe failed: {exc}")


def probe_ram() -> dict:
    total_gb: float | None = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                total_gb = int(line.split()[1]) / (1024 * 1024)
                break
    except OSError:
        pass
    if total_gb is None:
        return _row("ram", "System RAM", WARN, "Could not read total RAM")
    if total_gb >= 60:
        note = "MoE model tiers available"
        status_ = OK
    elif total_gb >= 30:
        note = "Dense tier recommended (MoE tiers want ≥64 GB)"
        status_ = OK if total_gb >= 32 else WARN
    else:
        note = "Tight — expect the Light tier only"
        status_ = WARN
    return _row("ram", "System RAM", status_, f"{total_gb:.0f} GB — {note}", {"total_gb": total_gb})


def probe_cpu() -> dict:
    count = None
    try:
        count = os.cpu_count()
    except Exception:
        pass
    name = platform.processor() or "unknown"
    return _row(
        "cpu",
        "CPU",
        OK if (count or 0) >= 4 else WARN,
        f"{count} cores ({name})",
        {"cores": count},
    )


def probe_disk(path: Path) -> dict:
    try:
        target = path if path.exists() else path.parent
        usage = shutil.disk_usage(target)
    except OSError as exc:
        return _row("disk", "Disk space", FAIL, f"Cannot read disk for {path}: {exc.strerror}")
    free_gb = usage.free / (1024**3)
    if free_gb >= 80:
        status_, note = OK, "plenty for models + images"
    elif free_gb >= 40:
        status_, note = OK, "enough for one MoE tier + images"
    elif free_gb >= 15:
        status_, note = WARN, "limited — pick one tier and image model"
    else:
        status_, note = FAIL, "Kai-Story needs at least ~15 GB free"
    return _row(
        "disk",
        "Disk space",
        status_,
        f"{free_gb:.0f} GB free on {target} — {note}",
        {"path": str(target), "free_bytes": usage.free, "total_bytes": usage.total},
    )


def probe_python() -> dict:
    version = sys.version_info
    status_ = OK if version >= (3, 12) else FAIL
    return _row(
        "python",
        "Python",
        status_,
        f"{platform.python_version()} ({'supported' if status_ == OK else '3.12+ required'})",
        {"version": platform.python_version()},
    )


def probe_sqlite() -> dict:
    ver = sqlite3.sqlite_version
    parts = tuple(int(p) for p in ver.split(".")[:3])
    status_ = OK if parts >= (3, 35) else WARN
    return _row("sqlite", "SQLite", status_, f"{ver}", {"version": ver})


def run_preflight(data_dir: Path) -> dict[str, Any]:
    checks = [
        probe_gpu(),
        probe_cpu(),
        probe_ram(),
        probe_disk(data_dir),
        probe_python(),
        probe_sqlite(),
    ]
    overall = FAIL if any(c["status"] == FAIL for c in checks) else (
        WARN if any(c["status"] == WARN for c in checks) else OK
    )
    return {"overall": overall, "checks": checks}
