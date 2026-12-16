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


# -- Approved actions (DEV-060) ---------------------------------------------------------------
#
# A button the HOST renders beside a kept app, never inside its page. The owner approves each
# action once (label + the list it adds to); running it needs that approval, a typed text value
# and a request id. The page's frame has no path here: its only channel is the saved-entries
# message, and actions write ``proposals.json``, which that channel never reads or writes.

MAX_ACTIONS = 8
MAX_VALUE_CHARS = 280
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,80}$")


def _profile_name() -> str:
    from hermes_cli.profiles import get_active_profile_name
    return get_active_profile_name()


def approve_action(app_id: str, *, label: str, target: str) -> dict:
    """Approve one host-rendered action: each run proposes one item on the *target* list."""
    label = _clean_title(label)[:60]
    target = " ".join(str(target or "").split())[:60]
    if not target:
        raise ValueError("an action needs the list it adds to")
    _app_dir(app_id)
    with _apps_lock():
        path = _app_dir(app_id)
        meta = read_json_or_empty(path / "app.json")
        actions = [a for a in meta.get("actions") or [] if isinstance(a, dict)]
        if len(actions) >= MAX_ACTIONS:
            raise ValueError(f"an app keeps at most {MAX_ACTIONS} approved actions")
        action_id = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:30] or "action"
        if any(a.get("id") == action_id for a in actions):
            action_id = f"{action_id}-{uuid.uuid4().hex[:4]}"
        action = {"id": action_id, "kind": "propose_item", "label": label, "target": target,
                  "approved_at": int(time.time() * 1000)}
        meta["actions"] = [*actions, action]
        atomic_json_write(path / "app.json", meta)
        return action


def revoke_action(app_id: str, action_id: str) -> None:
    _app_dir(app_id)
    with _apps_lock():
        path = _app_dir(app_id)
        meta = read_json_or_empty(path / "app.json")
        meta["actions"] = [a for a in meta.get("actions") or [] if a.get("id") != action_id]
        atomic_json_write(path / "app.json", meta)


def run_action(app_id: str, action_id: str, *, value: str, request_id: str) -> dict:
    """Run an approved action once per *request_id*: a repeat returns the first receipt and
    writes nothing, so a double click or a resent request proposes at most one item."""
    if not _REQUEST_ID_RE.match(str(request_id or "")):
        raise ValueError("an action run needs a request id")
    value = " ".join(str(value or "").split())
    if not value or len(value) > MAX_VALUE_CHARS:
        raise ValueError(f"the proposed item is 1-{MAX_VALUE_CHARS} characters of text")
    _app_dir(app_id)
    with _apps_lock():
        path = _app_dir(app_id)
        action = next((a for a in _meta(path).get("actions") or [] if a.get("id") == action_id), None)
        if action is None:
            raise ValueError("this action is not approved for this app")
        store = read_json_or_empty(path / "proposals.json")
        raw = store.get("receipts")
        receipts: dict[str, dict] = raw if isinstance(raw, dict) else {}
        if request_id in receipts:
            return {**receipts[request_id], "repeated": True}
        items = [i for i in store.get("items") or [] if isinstance(i, dict)]
        receipt = {"id": uuid.uuid4().hex[:12], "action": action_id, "label": action["label"],
                   "target": action["target"], "value": value, "at": int(time.time() * 1000),
                   "profile": _profile_name()}
        items.append(receipt)
        receipts[request_id] = receipt
        atomic_json_write(path / "proposals.json", {"items": items, "receipts": receipts})
        return {**receipt, "repeated": False}


def list_proposals(app_id: str) -> list[dict]:
    store = read_json_or_empty(_app_dir(app_id) / "proposals.json")
    return [i for i in store.get("items") or [] if isinstance(i, dict)]


# -- Snapshots (DEV-059) -----------------------------------------------------------------------
#
# A snapshot is what a kept app showed at one moment, frozen for someone else to open: the page,
# its saved entries inlined, no network, no actions, and a visible banner naming the source,
# the profile it was taken from and when. Nothing the author's profile can authorize rides
# along (approved actions, proposals), so opening a snapshot never acts or fetches as its author.

_SNAPSHOT_POLICY = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                    "img-src data:; font-src data:; media-src data:; connect-src 'none'; "
                    "form-action 'none'")


def _script_json(value: Any) -> str:
    return json.dumps(value).replace("<", "\\u003c")


def export_snapshot(app_id: str) -> dict:
    """The app as one offline HTML file plus what it carries (``panels``: source, identity,
    taken-at), for the user to share. Entries are copied read-only into the file."""
    import html as _html
    got = get_app(app_id)
    app, entries = got["app"], got["data"]
    taken = int(time.time() * 1000)
    identity = _profile_name()
    stamp = {"source": app.get("title"), "revision": app.get("revision"), "identity": identity,
             "taken_at": taken, "live": False}
    shim = ("<script>(function(){var d=" + _script_json(entries) + ";var s={getItem:function(k)"
            "{return Object.prototype.hasOwnProperty.call(d,k)?d[k]:null},setItem:function(){},"
            "removeItem:function(){},clear:function(){},key:function(i){return Object.keys(d)[i]"
            "||null},get length(){return Object.keys(d).length}};Object.defineProperty(window,"
            "'localStorage',{configurable:true,get:function(){return s}});})();</script>")
    banner = (f'<div data-hermes-snapshot style="font:12px system-ui;padding:6px 10px;'
              f'background:#fef3c7;color:#713f12">Snapshot of {_html.escape(str(app.get("title")))}'
              f' (revision {app.get("revision")}) from profile {_html.escape(identity)}. '
              f'Read-only: saved entries as of <time data-taken-at="{taken}"></time>; no live data, '
              f'no actions.</div><script>document.querySelector("[data-taken-at]").textContent='
              f'new Date({taken}).toLocaleString()</script>')
    doc = (f'<!doctype html><html><head><meta charset="utf-8"><meta http-equiv='
           f'"Content-Security-Policy" content="{_SNAPSHOT_POLICY}">'
           f'<meta name="hermes-snapshot" content="{_html.escape(json.dumps(stamp))}">{shim}'
           f'</head><body>{banner}{got["html"]}</body></html>')
    return {"html": doc, "snapshot": stamp,
            "panels": [{"panel": "entries", **stamp, "keys": sorted(entries)}]}


def remove_app(app_id: str) -> None:
    _app_dir(app_id)
    with _apps_lock():
        shutil.rmtree(_app_dir(app_id))
