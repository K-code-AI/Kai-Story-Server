"""Storage roots — user-chosen, relocatable storage locations.

Three named roots (BUILD_PLAN §2c):
  data     — uploads, generated images, backups, generic app data
  models   — the central model library (GGUF, checkpoints, LoRAs, ...)
  comfyui  — managed ComfyUI installation and its assets

Stored in `<KAI_HOME>/storage.json`. Defaults live under KAI_HOME and are
flagged `chosen: false` until the user picks them in setup (wizard step 2).

THE PATH RULE: the database never stores absolute paths. Records reference
`<root>:<relative/path>`; resolve() turns that into a real path and refuses
anything that escapes the root (path traversal is treated as corruption).
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from app.core.errors import ApiError

ROOT_NAMES: tuple[str, ...] = ("data", "models", "comfyui")


class StorageError(ApiError):
    def __init__(self, code: str, message: str, http_status: int = 400) -> None:
        super().__init__(code, message, http_status)


@dataclass
class RootSpec:
    path: Path
    chosen: bool = False


@dataclass
class StorageRoots:
    """Resolved storage roots + the config file they persist to."""

    config_path: Path
    roots: dict[str, RootSpec] = field(default_factory=dict)

    # -- persistence -------------------------------------------------------

    @classmethod
    def load(cls, config_path: Path, home: Path) -> "StorageRoots":
        defaults = {name: RootSpec(home / name) for name in ROOT_NAMES}
        if config_path.exists():
            raw = json.loads(config_path.read_text())
            for name, spec in raw.get("roots", {}).items():
                if name in defaults:
                    defaults[name] = RootSpec(Path(spec["path"]), bool(spec.get("chosen", False)))
        return cls(config_path=config_path, roots=defaults)

    def save(self) -> None:
        payload = {
            "version": 1,
            "roots": {
                name: {"path": str(spec.path), "chosen": spec.chosen}
                for name, spec in self.roots.items()
            },
        }
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        os.replace(tmp, self.config_path)

    # -- access ------------------------------------------------------------

    def root_path(self, root: str) -> Path:
        try:
            return self.roots[root].path
        except KeyError:
            raise StorageError("unknown_root", f"Unknown storage root '{root}'") from None

    def resolve(self, ref: str) -> Path:
        """Resolve a `<root>:<relative/path>` reference. Enforced path rule."""
        root, sep, rel = ref.partition(":")
        if not sep or root not in self.roots:
            raise StorageError(
                "invalid_path_ref",
                f"Path reference '{ref}' must look like '<root>:<relative/path>'",
                400,
            )
        pure = PurePosixPath(rel.replace("\\", "/"))
        if pure.is_absolute() or ".." in pure.parts or not pure.parts:
            raise StorageError(
                "path_escape",
                f"Relative path '{rel}' is invalid or escapes root '{root}'",
                400,
            )
        return self.root_path(root) / Path(*pure.parts)

    def relativize(self, root: str, absolute: Path) -> str:
        """Turn a real path under `root` into a `<root>:<relative>` ref."""
        base = self.root_path(root).resolve()
        target = Path(absolute).resolve()
        try:
            rel = target.relative_to(base)
        except ValueError:
            raise StorageError(
                "outside_root", f"{target} is not inside {root} root ({base})", 500
            ) from None
        return f"{root}:{rel.as_posix()}"

    # -- validation & reporting -------------------------------------------

    def ensure_dirs(self) -> None:
        for spec in self.roots.values():
            spec.path.mkdir(parents=True, exist_ok=True)

    def validate_root_path(self, root: str, path: Path) -> None:
        """Fail with plain-language errors if `path` cannot host `root`."""
        if root not in ROOT_NAMES:
            raise StorageError("unknown_root", f"Unknown storage root '{root}'")
        p = Path(path).expanduser()
        if not p.is_absolute():
            raise StorageError("not_absolute", f"Path for '{root}' must be absolute: {p}")
        try:
            p.mkdir(parents=True, exist_ok=True)
            probe = p / ".kai-write-test"
            probe.write_text("ok")
            probe.unlink()
        except OSError as exc:
            raise StorageError(
                "not_writable",
                f"Cannot write to '{root}' location {p}: {exc.strerror or exc}",
            ) from None

    def disk_info(self, root: str) -> dict:
        spec = self.roots[root]
        exists = spec.path.exists()
        usage = shutil.disk_usage(spec.path if exists else spec.path.parent)
        return {
            "path": str(spec.path),
            "chosen": spec.chosen,
            "exists": exists,
            "free_bytes": usage.free,
            "total_bytes": usage.total,
        }

    def report(self) -> dict:
        return {"roots": {name: self.disk_info(name) for name in ROOT_NAMES}}
