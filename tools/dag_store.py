"""Persistent storage for Hermes DAG runs and child scope bindings.

Storage half of the oh-my-hermes dag-ulw port (MIT, pin
1a7c861182e8e377a1ce1b8a6e18afd08914682e, 2026-11-21): run records live under
``$HERMES_HOME/dag/runs/<owner_session>/<run>.json``, handoff reports under
``$HERMES_HOME/dag/handoffs/...``, and every delegated child bound to a node
gets ``$HERMES_HOME/dag/bindings/<child_session>.json`` so the write-scope
guard (``tools/dag_scope_guard.py``) can judge that child's file writes.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from hermes_constants import get_hermes_home

LOCK_STALE_S = 30.0
LOCK_RETRY_S = 1.0


def dag_root() -> Path:
    return Path(get_hermes_home()) / "dag"


def _safe(value: Any) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(value))[:120]


def runs_dir(owner_session: str) -> Path:
    return dag_root() / "runs" / _safe(owner_session)


def record_path(owner_session: str, run: str) -> Path:
    return runs_dir(owner_session) / (_safe(run) + ".json")


def handoff_path(owner_session: str, run: str, node: str) -> Path:
    return dag_root() / "handoffs" / _safe(owner_session) / _safe(run) / (_safe(node) + ".md")


def binding_path(session_id: str) -> Path:
    return dag_root() / "bindings" / (_safe(session_id) + ".json")


@contextmanager
def locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    deadline = time.monotonic() + LOCK_RETRY_S
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lock) > LOCK_STALE_S:
                    os.unlink(lock)
                    continue
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"dag lock busy: {lock}")
            time.sleep(0.02)
    try:
        yield
    finally:
        try:
            os.unlink(lock)
        except OSError:
            pass


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Optional[dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def read_run(owner_session: str, run: str) -> Optional[dict[str, Any]]:
    return read_json(record_path(owner_session, run))


def write_run(owner_session: str, run: str, record: dict[str, Any]) -> None:
    path = record_path(owner_session, run)
    with locked(path):
        write_json(path, record)


def list_runs(owner_session: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    d = runs_dir(owner_session)
    if d.is_dir():
        for p in sorted(d.glob("*.json")):
            rec = read_json(p)
            if rec:
                out.append(rec)
    return out


def active_run(owner_session: str) -> Optional[dict[str, Any]]:
    """The session's single non-cancelled, non-complete run, if there is exactly one."""
    live = [r for r in list_runs(owner_session)
            if not r.get("cancelled_at") and r.get("state") not in ("complete", "blocked")]
    return live[0] if len(live) == 1 else None


def bind_child(session_id: str, run: str, node: str, owner_session: str, workspace_root: str) -> None:
    if not session_id:
        return
    write_json(binding_path(session_id), {
        "session_id": session_id,
        "run": run,
        "node": node,
        "owner_session": owner_session,
        "workspace_root": workspace_root,
        "bound_at": time.time(),
    })


def child_binding(session_id: Any) -> Optional[dict[str, Any]]:
    if not session_id:
        return None
    return read_json(binding_path(str(session_id)))


def unbind(session_id: str) -> None:
    try:
        os.unlink(binding_path(session_id))
    except OSError:
        pass
