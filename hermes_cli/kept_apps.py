"""Kept apps: generated HTML previews the user chose to keep as personal apps, per profile.

A preview lives only in its chat's transcript. Keeping it copies the page into the profile's home,
so it reopens from the Library after a restart, and its saved entries outlive the chat.

Layout under ``<HERMES_HOME>/apps/<id>/``:

- ``index.html``: the current source, plain HTML the user may edit by hand.
- ``revisions/<n>.html``: every kept revision, oldest first (``n`` starts at 1).
- ``app.json``: title, upkeep, network consent, the preview it came from, revision, timestamps.
- ``data.json``: the entries a ``stateful`` app saved. A new revision never touches it, so a
  cosmetic update keeps the user's entries.

Upkeep is what the app is allowed to keep between opens: ``static`` keeps nothing (each open
starts from the page as kept), ``stateful`` keeps entries in ``data.json``. Neither runs anything
in the background or calls a model. ``network`` records the user's consent for the page to reach
the internet; the client enforces it when it renders the page.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, get_args

from hermes_constants import get_hermes_home
from utils.files import atomic_json_write, atomic_write_text, read_json_or_empty

Upkeep = Literal["static", "stateful"]
UPKEEPS: tuple[str, ...] = get_args(Upkeep)

MAX_HTML_CHARS = 8 * 1024 * 1024
MAX_DATA_CHARS = 1024 * 1024
MAX_TITLE_CHARS = 120
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,79}$")


class AppNotFound(LookupError):
    """No kept app has this id in the active profile."""


def apps_root() -> Path:
    return get_hermes_home() / "apps"


_locks: dict[str, tuple[threading.RLock, threading.local]] = {}
_locks_guard = threading.Lock()


def _lock_for(root: Path) -> tuple[threading.RLock, threading.local]:
    with _locks_guard:
        return _locks.setdefault(str(root.resolve()), (threading.RLock(), threading.local()))


@contextmanager
def _apps_lock():
    """One writer at a time per profile, across threads and processes (each WebSocket has its own
    request lane, and the CLI or another window may write too). Held over the whole source lookup
    and revision write, so two updates never pick the same revision number and the published page
    always matches the ``app.json`` written with it. Keyed by the profile's apps directory, so a
    save waiting on one agent's disk lock never holds up another agent's apps."""
    from hermes_cli.auth import _file_lock
    root = apps_root()
    thread_lock, holder = _lock_for(root)
    with thread_lock, _file_lock(root / ".lock", holder, 10.0,
                                 "Timed out waiting for another save of a kept app"):
        yield


def _app_dir(app_id: str) -> Path:
    if not _ID_RE.match(app_id or ""):
        raise AppNotFound(app_id)
    path = apps_root() / app_id
    if not (path / "app.json").is_file():
        raise AppNotFound(app_id)
    return path


def _slug(title: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40].strip("-")
    return f"{base or 'app'}-{uuid.uuid4().hex[:6]}"


def _meta(path: Path) -> dict:
    meta = read_json_or_empty(path / "app.json")
    meta["source_path"] = str(path / "index.html")
    return meta


def _clean_title(title: str) -> str:
    cleaned = " ".join(str(title or "").split())[:MAX_TITLE_CHARS]
    if not cleaned:
        raise ValueError("an app needs a title")
    return cleaned


def list_apps() -> list[dict]:
    """Every kept app of the active profile, most recently kept first."""
    root = apps_root()
    if not root.is_dir():
        return []
    apps = [_meta(path) for path in root.iterdir() if (path / "app.json").is_file()]
    return sorted(apps, key=lambda app: app.get("updated_at", 0), reverse=True)


def _find_by_source(source: str) -> Path | None:
    for app in list_apps():
        if source and app.get("source") == source:
            return Path(app["source_path"]).parent
    return None


def keep_app(*, title: str, html: str, upkeep: str, network: bool, source: str | None = None) -> dict:
    """Keep *html* as an app, or as the next revision of the app already kept from *source*.

    A new revision replaces ``index.html`` and the consents the user just confirmed; the saved
    entries in ``data.json`` stay as they were.
    """
    if upkeep not in UPKEEPS:
        raise ValueError(f"upkeep must be one of {', '.join(UPKEEPS)}")
    if not html.strip():
        raise ValueError("an app needs a page to keep")
    if len(html) > MAX_HTML_CHARS:
        raise ValueError("this page is too large to keep as an app")
    title = _clean_title(title)
    with _apps_lock():
        return _keep_locked(title=title, html=html, upkeep=upkeep, network=network, source=source)


def _keep_locked(*, title: str, html: str, upkeep: str, network: bool, source: str | None) -> dict:
    now = int(time.time() * 1000)
    path = _find_by_source(source or "")
    if path is None:
        path = apps_root() / _slug(title)
        meta: dict[str, Any] = {"id": path.name, "created_at": now, "revision": 0}
    else:
        meta = read_json_or_empty(path / "app.json")
    meta.update(title=title, upkeep=upkeep, network=bool(network), source=source or None,
                revision=int(meta.get("revision", 0)) + 1, updated_at=now)
    (path / "revisions").mkdir(parents=True, exist_ok=True)
    atomic_write_text(path / "revisions" / f"{meta['revision']}.html", html)
    atomic_write_text(path / "index.html", html)
    atomic_json_write(path / "app.json", meta)
    return _meta(path)


def get_app(app_id: str) -> dict:
    """One kept app with its current source and saved entries."""
    _app_dir(app_id)  # an unknown id is refused before anything is created on disk
    with _apps_lock():
        path = _app_dir(app_id)
        return {"app": _meta(path), "html": (path / "index.html").read_text(encoding="utf-8-sig"),
                "data": read_data(app_id)}


def read_data(app_id: str) -> dict[str, str]:
    data = read_json_or_empty(_app_dir(app_id) / "data.json")
    return {str(key): value for key, value in data.items() if isinstance(value, str)}


def write_data(app_id: str, entries: dict[str, str]) -> None:
    """Replace a stateful app's saved entries. A static app keeps nothing between opens."""
    _app_dir(app_id)
    with _apps_lock():
        _write_data_locked(_app_dir(app_id), entries)


def _write_data_locked(path: Path, entries: dict[str, str]) -> None:
    if _meta(path).get("upkeep") != "stateful":
        raise ValueError("this app was kept without saved entries")
    if not all(isinstance(value, str) for value in entries.values()):
        raise ValueError("saved entries are text values")
    if len(json.dumps(entries)) > MAX_DATA_CHARS:
        raise ValueError("this app's saved entries are over the 1 MB limit")
    atomic_json_write(path / "data.json", entries)


def remove_app(app_id: str) -> None:
    _app_dir(app_id)
    with _apps_lock():
        shutil.rmtree(_app_dir(app_id))
