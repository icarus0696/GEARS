"""Run signature helpers.

Goal: make experiments reproducible/comparable by logging a stable signature
of the invoked command + resolved configuration + dataset artifacts.
"""

from __future__ import annotations

import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional


def format_cmd(argv: Optional[list[str]] = None) -> str:
    """Return a shell-escaped command string for logs."""
    if argv is None:
        argv = sys.argv
    try:
        return shlex.join(argv)
    except AttributeError:
        # Python <3.8 fallback
        return " ".join(shlex.quote(a) for a in argv)


def try_git_head_sha(repo_dir: Optional[Path] = None) -> Optional[str]:
    """Best-effort git HEAD sha for the current repo (if any)."""
    if repo_dir is None:
        repo_dir = Path.cwd()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def json_compact(obj: Any) -> str:
    """Deterministic-ish JSON for logging configs."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def log_run_signature(
    log_fn: Callable[[str], Any],
    title: str,
    items: Dict[str, Any],
    *,
    include_env: bool = True,
    include_git: bool = True,
    repo_dir: Optional[Path] = None,
) -> None:
    """Write a stable, greppable signature block to logs."""
    log_fn(f"[SIGNATURE] --- BEGIN {title} ---")

    if include_env:
        log_fn(f"[SIGNATURE] cmd: {format_cmd()}")
        log_fn(f"[SIGNATURE] cwd: {os.getcwd()}")
        log_fn(f"[SIGNATURE] python: {sys.version.splitlines()[0]}")
        log_fn(f"[SIGNATURE] platform: {platform.platform()}")

    if include_git:
        sha = try_git_head_sha(repo_dir=repo_dir)
        log_fn(f"[SIGNATURE] git_head_sha: {sha if sha is not None else 'N/A'}")

    for k in sorted(items.keys()):
        v = items[k]
        if isinstance(v, (dict, list, tuple)):
            v_str = json_compact(v)
        else:
            v_str = str(v)
        log_fn(f"[SIGNATURE] {k}: {v_str}")

    log_fn(f"[SIGNATURE] --- END {title} ---")
