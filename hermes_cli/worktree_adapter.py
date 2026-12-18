"""Opt-in isolation for ``hermes -w`` outside a Git repository: a trusted workspace adapter.

Only the user's own ``config.yaml`` (``worktrees.adapter``) can name the adapter commands; a project
file never can, so opening an untrusted folder never runs its code. Hermes never initializes Git in
the folder. The adapter's ``create`` command prints ``{"path": ..., "handle": ...}``; Hermes checks
the path is a fresh directory that is not a user root, and records it as Hermes-owned in a record
outside the project. Cleanup only ever runs the adapter's ``remove`` command, only for a path that
record names (same inode), and Hermes itself deletes nothing. Any adapter failure is an error:
never a silent fallback to running in the unisolated folder.
"""
import hashlib
import json
import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

from hermes_constants import get_hermes_home
from utils import atomic_json_write

logger = logging.getLogger(__name__)

_CTIME_SLACK_S = 2.0


class AdapterError(Exception):
    """The adapter failed, or what it returned/asked for is not something Hermes may own."""


def adapter_settings(config: Optional[dict] = None) -> Optional[dict]:
    """``{create, remove, timeout_s}`` from the user's config, or None when no adapter is set."""
    if config is None:
        from hermes_cli.config import load_config
        config = load_config()
    raw = ((config.get("worktrees") or {}).get("adapter") or {}) if isinstance(config, dict) else {}
    create = raw.get("create") if isinstance(raw, dict) else None
    if not create:
        return None
    def argv(v) -> list[str]:
        return [str(a) for a in v] if isinstance(v, (list, tuple)) else ([str(v)] if v else [])
    return {"create": argv(create), "remove": argv(raw.get("remove")),
            "timeout_s": float(raw.get("timeout_s") or 60)}


def _records_dir() -> Path:
    return get_hermes_home() / "worktree_adapter"


def _record_path(path: str) -> Path:
    return _records_dir() / (hashlib.sha256(path.encode("utf-8")).hexdigest()[:24] + ".json")


def _protected_roots(source: str) -> list[str]:
    """Directories an adapter workspace may never be: the filesystem root, the home and Hermes
    homes, the project itself, and every ancestor of those."""
    roots = {os.path.abspath(os.sep)}
    for anchor in (str(Path.home()), str(get_hermes_home()), source):
        p = Path(os.path.realpath(anchor))
        roots.add(str(p))
        roots.update(str(a) for a in p.parents)
    return sorted(roots)


def _check_ownable(path: str, source: str) -> None:
    if path in _protected_roots(source):
        raise AdapterError(f"refusing {path}: it is a user root, not a workspace Hermes can own")


def _run(argv: list[str], env_extra: dict, cwd: str, timeout_s: float) -> subprocess.CompletedProcess:
    env = {**os.environ, **env_extra}
    try:
        return subprocess.run(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=timeout_s, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise AdapterError(f"workspace adapter could not run: {exc}") from exc


def create_workspace(source: str, name: str, settings: dict) -> dict:
    """Run the adapter's ``create`` for *source* -> ``{path, handle, source, adapter: True}``.
    Raises AdapterError on any failure; nothing is recorded then."""
    source = os.path.realpath(source)
    started = time.time()
    proc = _run(settings["create"], {"HERMES_WORKSPACE_SOURCE": source, "HERMES_WORKSPACE_NAME": name},
                source, settings["timeout_s"])
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or [""]
        raise AdapterError(f"workspace adapter failed (exit {proc.returncode}) {detail[0]}".rstrip())
    try:
        reply = json.loads(proc.stdout.strip().splitlines()[-1])
        raw_path, handle = reply["path"], str(reply.get("handle") or "")
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        raise AdapterError('workspace adapter must print {"path": "<absolute dir>"} as JSON') from exc
    if not isinstance(raw_path, str) or not os.path.isabs(raw_path):
        raise AdapterError("workspace adapter returned a path that is not absolute")
    path = os.path.realpath(raw_path)
    if not os.path.isdir(path):
        raise AdapterError(f"workspace adapter returned {path}, which is not a directory")
    _check_ownable(path, source)
    st = os.stat(path)
    if st.st_ctime < started - _CTIME_SLACK_S:
        raise AdapterError(f"refusing {path}: it existed before the adapter ran, so Hermes does not own it")
    record = {"path": path, "handle": handle, "source": source, "dev": st.st_dev, "ino": st.st_ino,
              "created_at": started}
    _records_dir().mkdir(parents=True, exist_ok=True)
    atomic_json_write(_record_path(path), record)
    return {"path": path, "handle": handle, "source": source, "adapter": True}


def remove_workspace(path: str, settings: Optional[dict]) -> str:
    """Run the adapter's ``remove`` for a Hermes-owned *path* -> ``"removed"`` or ``"kept"``.
    Raises AdapterError for a path Hermes does not own or a failed removal (record kept)."""
    real = os.path.realpath(path)
    rec_file = _record_path(real)
    try:
        record = json.loads(rec_file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise AdapterError(f"refusing to clean up {real}: Hermes did not create it") from None
    if record.get("path") != real:
        raise AdapterError(f"refusing to clean up {real}: Hermes did not create it")
    _check_ownable(real, record.get("source") or real)
    if not os.path.isdir(real):
        rec_file.unlink(missing_ok=True)
        return "removed"
    st = os.stat(real)
    if (st.st_dev, st.st_ino) != (record.get("dev"), record.get("ino")):
        raise AdapterError(f"refusing to clean up {real}: it was replaced since Hermes created it")
    if not settings or not settings.get("remove"):
        return "kept"
    source = record.get("source") or ""
    proc = _run(settings["remove"], {"HERMES_WORKSPACE_PATH": real, "HERMES_WORKSPACE_HANDLE": record.get("handle", ""),
                                     "HERMES_WORKSPACE_SOURCE": source},
                source if os.path.isdir(source) else os.path.dirname(real), settings["timeout_s"])
    if proc.returncode != 0:
        raise AdapterError(f"workspace adapter did not remove {real} (exit {proc.returncode}); kept")
    if os.path.exists(real):
        return "kept"  # the adapter chose to keep it (for example, unsaved work)
    rec_file.unlink(missing_ok=True)
    return "removed"


def cleanup_message(path: str) -> str:
    """Clean up an adapter workspace at session exit -> the coloured line to print."""
    try:
        outcome = remove_workspace(path, adapter_settings())
    except AdapterError as exc:
        return f"\n\033[33m{exc}\033[0m"
    if outcome == "removed":
        return f"\033[32m✓ Workspace removed by adapter: {path}\033[0m"
    return f"\n\033[33mWorkspace kept: {path}\033[0m"
