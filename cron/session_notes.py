"""One-shot notes for a chat's next turn about its jobs: what the user answered on the turn-end card,
and a job they removed with Undo.

The model learns about these at the next turn boundary, on the user-message channel
(``agent/turn_context.py::_merge_gateway_notes``), so no past message is rewritten and the cached
prefix never moves. The store sits beside ``jobs.json`` (``<cron dir>/session_notes.json``) and is
keyed by session id, because Undo runs in whichever process serves the dashboard API while the chat's
agent may live in another one.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from cron.jobs import _current_cron_store, _jobs_lock

_MAX_PER_SESSION = 20


def _path() -> Path:
    return _current_cron_store().cron_dir / "session_notes.json"


def _read(path: Path) -> dict[str, list[str]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return {str(k): [str(n) for n in v] for k, v in data.items() if isinstance(v, list)} if isinstance(data, dict) else {}


def _write(path: Path, data: dict[str, list[str]]) -> None:
    if not data:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def add_session_note(session_id: str, note: str) -> None:
    """Queue ``note`` for ``session_id``'s next turn (the newest ``_MAX_PER_SESSION`` are kept)."""
    if not session_id or not note:
        return
    with _jobs_lock():
        path = _path()
        data = _read(path)
        data[session_id] = [*data.get(session_id, []), note][-_MAX_PER_SESSION:]
        _write(path, data)


def pop_session_notes(session_id: str) -> str:
    """Every note queued for ``session_id``, oldest first, removed from the store; "" when none."""
    if not session_id or not _path().exists():
        return ""
    with _jobs_lock():
        path = _path()
        data = _read(path)
        notes = data.pop(session_id, [])
        if notes:
            _write(path, data)
    return "\n".join(notes)
