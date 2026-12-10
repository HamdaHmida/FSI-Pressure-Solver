"""Config loading with inheritance, CLI overrides and provenance logging.

Every experiment is driven by a YAML file. A config may list parent configs under
``defaults:`` (paths relative to the config file); parents are deep-merged first, the
child overrides them. The fully resolved config plus run metadata (git commit, dirty
flag, host, package versions, time) is written into the run directory so every result
can be traced back to the exact settings that produced it.
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
import platform
import socket
import subprocess
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base`` (override wins)."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_scalar(text: str) -> Any:
    return yaml.safe_load(text)


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """Apply CLI overrides of the form ``a.b.c=value`` (value parsed as YAML)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.path=value, got {item!r}")
        key, val = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise ValueError(f"cannot descend into non-dict at {p!r} for {key!r}")
        node[parts[-1]] = _parse_scalar(val)
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load a YAML config, resolving ``defaults:`` inheritance, then apply overrides."""
    path = Path(path).resolve()
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    parents = raw.pop("defaults", []) or []
    merged: dict = {}
    for parent in parents:
        merged = deep_merge(merged, load_config(path.parent / parent))
    merged = deep_merge(merged, raw)
    return apply_overrides(merged, overrides)


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def run_metadata() -> dict:
    """Collect provenance information for the current process."""
    versions = {}
    for mod in ("numpy", "scipy", "pyamg", "torch", "dolfinx", "petsc4py", "gmsh"):
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "unknown")
        except Exception:
            versions[mod] = None
    status = _git("status", "--porcelain")
    return {
        "time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "versions": versions,
    }


def save_run_config(cfg: dict, run_dir: str | Path) -> Path:
    """Write resolved config and metadata to ``run_dir``; returns the run dir."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.resolved.yaml", "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    with open(run_dir / "metadata.json", "w") as fh:
        json.dump(run_metadata(), fh, indent=2)
    return run_dir
