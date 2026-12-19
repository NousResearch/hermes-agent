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

import http.client
import json
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from html.parser import HTMLParser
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
        # A confirmation belongs to this grant, never to a later reuse of its label.
        action_id = uuid.uuid4().hex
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
# A snapshot is what a kept app showed at one moment, frozen for someone else to open. The file
# is inert: nothing in it runs, fetches or navigates, and nothing the page's author wrote can
# touch the provenance header (source, revision, profile, time taken). The page appears as its
# markup and styles only, in a frame sandboxed with no permissions (no scripts, forms, popups,
# top navigation or automatic refresh) under a policy that loads nothing off the file; the saved
# entries are written out by Hermes as readable text beside it, never handed to the page's code.
# Nothing the author's profile can authorize rides along (approved actions, proposals).

_SNAPSHOT_POLICY = ("default-src 'none'; style-src 'unsafe-inline'; img-src data:; "
                    "font-src data:; media-src data:; connect-src 'none'; form-action 'none'; "
                    "base-uri 'none'")
_SNAPSHOT_STYLE = (
    "body{margin:0;font:14px/1.45 system-ui,sans-serif;color:#1c1917;background:#fafaf9}"
    "header,section{padding:12px 16px}header{background:#fef3c7;color:#713f12}"
    "h1{font-size:16px;margin:0 0 4px}h2{font-size:14px;margin:0 0 6px}h3{font-size:13px;"
    "margin:12px 0 4px;font-family:ui-monospace,monospace}p{margin:4px 0}"
    "iframe{display:block;width:100%;height:100%;border:0;background:#fff}"
    ".frame{height:60vh;min-height:120px;resize:vertical;overflow:hidden;border:1px solid #a8a29e}"
    "pre{margin:0;padding:8px;background:#fff;border:1px solid #e7e5e4;white-space:pre-wrap;"
    "overflow-wrap:anywhere}")


# Resource hints (preconnect, dns-prefetch, prerender) reach the network outside the policy
# above. Remove whole tags so the preview doesn't print their URLs. Keep the literal
# guard as a backstop when the browser and HTMLParser disagree on malformed markup.
_LINK_TAG = re.compile(r"<(?=link(?:[\t\n\f\r />]|$))", re.IGNORECASE)


class _SnapshotLinks(HTMLParser):
    """Cut only link start tags, leaving other markup (including raw text) as written."""

    def __init__(self, source: str):
        super().__init__(convert_charrefs=False)
        self.starts = [0, *(m.end() for m in re.finditer("\n", source))]
        self.spans: list[tuple[int, int]] = []

    def handle_starttag(self, tag, attrs):
        if tag == "link":
            line, column = self.getpos()
            start = self.starts[line - 1] + column
            self.spans.append((start, start + len(self.get_starttag_text() or "")))


def _snapshot_page(source: str) -> str:
    if not _LINK_TAG.search(source):
        return source
    parser = _SnapshotLinks(source)
    try:
        # HTMLParser decodes numeric references inside attributes even with
        # convert_charrefs=False. We only need tag offsets: mask the introducer
        # at equal width for parsing, then slice the untouched original below.
        parser.feed(source.replace("&#", "__"))
        parser.close()
    except (ValueError, AssertionError):
        # Never use a partial set of spans from a malformed declaration.
        return _LINK_TAG.sub("&lt;", source)
    pieces = []
    cursor = 0
    for start, end in parser.spans:
        pieces.append(source[cursor:start])
        cursor = end
    pieces.append(source[cursor:])
    return _LINK_TAG.sub("&lt;", "".join(pieces))


def _entry_text(value: str) -> str:
    """An entry as a person reads it: structured JSON indented, anything else verbatim."""
    try:
        parsed = json.loads(value)
    except ValueError:
        return value
    return json.dumps(parsed, indent=2, ensure_ascii=False) if isinstance(parsed, (dict, list)) else value


def _entries_section(entries: dict[str, str]) -> str:
    import html as _html
    if not entries:
        return "<p>This app had no saved entries.</p>"
    return "".join(f"<h3>{_html.escape(key)}</h3><pre>{_html.escape(_entry_text(entries[key]))}</pre>"
                   for key in sorted(entries))


def export_snapshot(app_id: str) -> dict:
    """The app as one inert offline HTML file plus what it carries (``panels``: source,
    identity, taken-at), for the user to share. Entries are copied read-only into the file."""
    import html as _html
    from datetime import UTC, datetime
    got = get_app(app_id)
    app, entries = got["app"], got["data"]
    taken = int(time.time() * 1000)
    identity = _profile_name()
    stamp = {"source": app.get("title"), "revision": app.get("revision"), "identity": identity,
             "taken_at": taken, "live": False}
    title = _html.escape(str(app.get("title")))
    when = datetime.fromtimestamp(taken / 1000, tz=UTC)
    count = f"{len(entries)} saved {'entry' if len(entries) == 1 else 'entries'}"
    header = (f'<header data-hermes-snapshot><h1>Snapshot of {title}</h1>'
              f'<p>Revision {app.get("revision")} from Hermes profile {_html.escape(identity)}, '
              f'taken <time datetime="{when.isoformat()}">{when:%Y-%m-%d %H:%M} UTC</time>. '
              f'Read-only copy with {count}. Changes aren’t saved and app actions can’t run.</p></header>')
    page = (f'<section><h2>The page, as kept</h2><p>Shown with its layout and styles. Scripts do not '
            f'run, so anything the app draws or fills in while running (including from '
            f'its saved entries) is missing here; the entries are listed in full below.</p>'
            f'<div class="frame"><iframe sandbox title="{title}" referrerpolicy="no-referrer" '
            f'srcdoc="{_html.escape(_snapshot_page(got["html"]))}"></iframe></div></section>')
    data = f'<section><h2>Saved entries ({count})</h2>{_entries_section(entries)}</section>'
    doc = (f'<!doctype html><html><head><meta charset="utf-8"><meta http-equiv='
           f'"Content-Security-Policy" content="{_SNAPSHOT_POLICY}">'
           f'<meta name="referrer" content="no-referrer">'
           f'<meta name="hermes-snapshot" content="{_html.escape(json.dumps(stamp))}">'
           f'<title>Snapshot of {title}</title><style>{_SNAPSHOT_STYLE}</style></head>'
           f'<body>{header}{page}{data}</body></html>')
    return {"html": doc, "snapshot": stamp,
            "panels": [{"panel": "entries", **stamp, "keys": sorted(entries)}]}


# -- Routine buttons (DEV-060) ----------------------------------------------------------------
#
# A host-rendered button that runs one of the profile's EXISTING routines (a cron job), never a
# connector call, a page script or a new job. The owner approves it against what they were shown:
# the routine's exact definition (``fingerprint`` over cron's authored fields), its destination,
# the agent (profile home) and the app revision. A run re-checks every pin under the cron store
# lock and refuses a changed, deleted or paused routine; its only effect is the scheduler's own
# run-now of that job, without an extra prompt or any other caller-supplied value. Callers are
# authorized by the gateway (``gateway/session_app_routines.py``); nothing here reads a client
# claim of who is asking. Bindings live in ``routines.json``, which the page frame never reaches.

MAX_ROUTINE_BINDINGS = 4
MAX_ROUTINE_RECEIPTS = 50
ROUTINE_RUN_COOLDOWN_MS = 60_000


class RoutineRefused(ValueError):
    """A routine binding or run the pins refuse; ``reason`` is the bounded wire code."""

    def __init__(self, reason: str, detail: str):
        self.reason = reason
        super().__init__(detail)


def routine_fingerprint(job: dict) -> str:
    """Digest of what the routine does and where it delivers: cron's authored fields plus its id.
    Scheduler bookkeeping (next run, counters, pause state) is outside it."""
    import hashlib

    from cron.job_definition import JOB_DEFINITION_FIELDS
    body = {key: job[key] for key in sorted(JOB_DEFINITION_FIELDS) if key in job}
    body["id"] = job.get("id")
    raw = json.dumps(body, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _routine(job_id: str) -> dict:
    from cron.jobs import get_job
    job = get_job(str(job_id or "")) if job_id else None
    if job is None:
        raise RoutineRefused("routine_deleted", "this routine no longer exists")
    return job


def _routine_view(job: dict) -> dict:
    return {"id": job["id"], "name": str(job.get("name") or job["id"]),
            "schedule": str(job.get("schedule_display") or ""),
            "destination": job.get("deliver"), "prompt": str(job.get("prompt") or ""),
            "script": bool(job.get("script")), "skills": list(job.get("skills") or []),
            "model": job.get("model")}


def _require_runnable(job: dict) -> None:
    from cron.jobs import is_job_runnable, is_terminal_job
    # A run-now on a paused job would resume its schedule too: refuse instead of widening the effect.
    if is_terminal_job(job) or not is_job_runnable(job):
        raise RoutineRefused("routine_paused", "this routine is paused or finished")


def preview_routine(app_id: str, job_id: str, *, agent: str) -> dict:
    """What the owner approves: the routine as it is now, its fingerprint and the pins it binds to."""
    app = _meta(_app_dir(app_id))
    job = _routine(job_id)
    return {"routine": _routine_view(job), "fingerprint": routine_fingerprint(job), "agent": agent,
            "app_revision": int(app.get("revision", 0))}


def _routines_store(path: Path) -> tuple[list[dict], dict[str, dict]]:
    store = read_json_or_empty(path / "routines.json")
    bindings = [b for b in store.get("bindings") or [] if isinstance(b, dict)]
    receipts = store.get("receipts")
    return bindings, (receipts if isinstance(receipts, dict) else {})


def _save_routines(path: Path, bindings: list[dict], receipts: dict[str, dict]) -> None:
    kept = dict(sorted(receipts.items(), key=lambda kv: kv[1].get("at", 0))[-MAX_ROUTINE_RECEIPTS:])
    atomic_json_write(path / "routines.json", {"bindings": bindings, "receipts": kept})


def bind_routine(app_id: str, job_id: str, *, label: str, fingerprint: str, app_revision: int,
                 agent: str) -> dict:
    """Approve a button for routine *job_id* exactly as previewed; approving the same routine
    again replaces its pins (the owner re-approved a changed routine)."""
    from cron.jobs import _jobs_lock
    label = _clean_title(label)[:60]
    _app_dir(app_id)
    with _apps_lock(), _jobs_lock():
        path = _app_dir(app_id)
        if int(_meta(path).get("revision", 0)) != int(app_revision):
            raise RoutineRefused("app_changed", "the app changed after this was previewed")
        job = _routine(job_id)
        if routine_fingerprint(job) != fingerprint:
            raise RoutineRefused("routine_changed", "the routine changed after this was previewed")
        _require_runnable(job)
        bindings, receipts = _routines_store(path)
        others = [b for b in bindings if b.get("routine") != job["id"]]
        if len(others) >= MAX_ROUTINE_BINDINGS:
            raise ValueError(f"an app keeps at most {MAX_ROUTINE_BINDINGS} routine buttons")
        binding = {"id": f"r-{uuid.uuid4().hex[:10]}", "label": label, "routine": job["id"],
                   "routine_name": str(job.get("name") or job["id"]), "fingerprint": fingerprint,
                   "destination": job.get("deliver"), "agent": agent, "app_revision": int(app_revision),
                   "approved_at": int(time.time() * 1000)}
        _save_routines(path, [*others, binding], receipts)
        return binding


def unbind_routine(app_id: str, binding_id: str) -> None:
    _app_dir(app_id)
    with _apps_lock():
        path = _app_dir(app_id)
        bindings, receipts = _routines_store(path)
        _save_routines(path, [b for b in bindings if b.get("id") != binding_id], receipts)


def _binding_problem(binding: dict, job: dict | None, app: dict, agent: str) -> RoutineRefused | None:
    """The first pin that no longer holds, checked in the order the owner would read them."""
    if job is None:
        return RoutineRefused("routine_deleted", "this routine no longer exists")
    checks = (
        (binding.get("agent") == agent, "agent_changed", "this button was approved for another agent"),
        (int(app.get("revision", 0)) == binding.get("app_revision"), "app_changed",
         "the app changed since this button was approved"),
        (routine_fingerprint(job) == binding.get("fingerprint"), "routine_changed",
         "the routine changed since this button was approved"),
        (job.get("deliver") == binding.get("destination"), "routine_changed",
         "the routine's destination changed since this button was approved"),
    )
    for held, reason, detail in checks:
        if not held:
            return RoutineRefused(reason, detail)
    try:
        _require_runnable(job)
    except RoutineRefused as refused:
        return refused
    return None


def list_routine_bindings(app_id: str, *, agent: str) -> list[dict]:
    """Each button with ``status``: ``ready``, or the refusal a run would get now."""
    from cron.jobs import get_job
    path = _app_dir(app_id)
    app, (bindings, _) = _meta(path), _routines_store(path)
    out = []
    for binding in bindings:
        problem = _binding_problem(binding, get_job(str(binding.get("routine") or "")), app, agent)
        out.append({**binding, "status": problem.reason if problem else "ready"})
    return out


def run_routine(app_id: str, binding_id: str, *, request_id: str, agent: str) -> dict:
    """Run an approved routine button once per *request_id*. Every pin is re-checked under the cron
    store lock, so an edit can never slip in between the check and the run-now; a repeated request
    id returns its first receipt and runs nothing."""
    from cron.jobs import _jobs_lock, get_job, trigger_job
    if not _REQUEST_ID_RE.match(str(request_id or "")):
        raise ValueError("a routine run needs a request id")
    _app_dir(app_id)
    with _apps_lock(), _jobs_lock():
        path = _app_dir(app_id)
        bindings, receipts = _routines_store(path)
        if request_id in receipts:
            if receipts[request_id].get("binding") != binding_id:
                raise RoutineRefused("request_reused", "this request id belongs to another button")
            return {**receipts[request_id], "repeated": True}
        binding = next((b for b in bindings if b.get("id") == binding_id), None)
        if binding is None:
            raise RoutineRefused("not_approved", "this routine button is not approved for this app")
        job = get_job(str(binding.get("routine") or ""))
        if (problem := _binding_problem(binding, job, _meta(path), agent)) or job is None:
            raise problem or RoutineRefused("routine_deleted", "this routine no longer exists")
        now = int(time.time() * 1000)
        last = max((r.get("at", 0) for r in receipts.values() if r.get("binding") == binding_id), default=0)
        if job.get("manual_run_at") or now - last < ROUTINE_RUN_COOLDOWN_MS:
            raise RoutineRefused("run_pending", "this routine was just asked to run")
        if trigger_job(job["id"]) is None:
            raise RoutineRefused("routine_deleted", "this routine no longer exists")
        receipt = {"id": uuid.uuid4().hex[:12], "binding": binding_id, "routine": job["id"],
                   "routine_name": binding["routine_name"], "destination": binding["destination"],
                   "agent": agent, "at": now}
        receipts[request_id] = receipt
        _save_routines(path, bindings, receipts)
        return {**receipt, "repeated": False}


# -- Issue buttons (DEV-060) -------------------------------------------------------------------
#
# A narrowly typed connector: the owner binds one repository outside the page, and each confirmed
# run files at most one issue there with a title and body typed in the host dialog. Authorized like
# routine buttons (owner on this machine only); the page has no channel here. Issues go to GitHub
# with the owner's token. A synthetic rig may name ONE loopback receiver through
# ``HERMES_KEPT_APPS_TEST_ISSUE_API``; that receiver never gets a token, and nothing else is
# reachable, so a binding cannot become a way to post the token anywhere.
#
# Each request id is recorded as ``pending`` on disk before anything is sent. A reply with an issue
# number makes it ``filed``; a refusal the receiver answered (HTTP 4xx) or a connection that never
# opened removes it; anything else (timeout, dropped reply, 5xx) leaves it ``unknown``. A repeat of
# the same request id returns that receipt and sends nothing, so an ambiguous failure can never
# file the same confirmation twice.

ISSUE_API_GITHUB = "https://api.github.com"
TEST_ISSUE_API_ENV = "HERMES_KEPT_APPS_TEST_ISSUE_API"
_LOOPBACK_API_RE = re.compile(r"^http://127\.0\.0\.1:\d{2,5}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
_ISSUE_URL_RE = re.compile(r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/issues/\d+$")
MAX_ISSUE_BUTTONS = 4
MAX_ISSUE_TITLE_CHARS = 256
MAX_ISSUE_BODY_CHARS = 4000


def issue_api() -> str:
    """Where issue buttons file: GitHub, or the synthetic rig's single loopback receiver."""
    test = os.environ.get(TEST_ISSUE_API_ENV, "").strip().rstrip("/")
    return test if _LOOPBACK_API_RE.match(test) else ISSUE_API_GITHUB


def _issue_repo(repo: str) -> str:
    repo = str(repo or "").strip()
    if not _REPO_RE.match(repo) or ".." in repo:
        raise RoutineRefused("destination_refused", "the repository is owner/name")
    return repo


def _issues_store(path: Path) -> tuple[list[dict], dict[str, dict]]:
    store = read_json_or_empty(path / "issues.json")
    bindings = [b for b in store.get("bindings") or [] if isinstance(b, dict)]
    receipts = store.get("receipts")
    return bindings, (receipts if isinstance(receipts, dict) else {})


def _save_issues(path: Path, bindings: list[dict], receipts: dict[str, dict]) -> None:
    kept = dict(sorted(receipts.items(), key=lambda kv: kv[1].get("at", 0))[-MAX_ROUTINE_RECEIPTS:])
    atomic_json_write(path / "issues.json", {"bindings": bindings, "receipts": kept})


def bind_issue_button(app_id: str, *, label: str, repo: str, app_revision: int, agent: str) -> dict:
    """Approve a button that files one issue per confirmation in *repo*."""
    label = _clean_title(label)[:60]
    repo = _issue_repo(repo)
    _app_dir(app_id)
    with _apps_lock():
        path = _app_dir(app_id)
        if int(_meta(path).get("revision", 0)) != int(app_revision):
            raise RoutineRefused("app_changed", "the app changed after this was previewed")
        bindings, receipts = _issues_store(path)
        if len(bindings) >= MAX_ISSUE_BUTTONS:
            raise ValueError(f"an app keeps at most {MAX_ISSUE_BUTTONS} issue buttons")
        binding = {"id": f"i-{uuid.uuid4().hex[:10]}", "label": label, "api": issue_api(), "repo": repo,
                   "agent": agent, "app_revision": int(app_revision),
                   "approved_at": int(time.time() * 1000)}
        _save_issues(path, [*bindings, binding], receipts)
        return binding


def unbind_issue_button(app_id: str, binding_id: str) -> None:
    _app_dir(app_id)
    with _apps_lock():
        path = _app_dir(app_id)
        bindings, receipts = _issues_store(path)
        _save_issues(path, [b for b in bindings if b.get("id") != binding_id], receipts)


def _issue_problem(binding: dict, app: dict, agent: str) -> RoutineRefused | None:
    if binding.get("agent") != agent:
        return RoutineRefused("agent_changed", "this button was approved for another agent")
    if int(app.get("revision", 0)) != binding.get("app_revision"):
        return RoutineRefused("app_changed", "the app changed since this button was approved")
    if binding.get("api") != issue_api():
        return RoutineRefused("destination_changed", "this button files somewhere no longer allowed")
    return None


def list_issue_buttons(app_id: str, *, agent: str) -> dict:
    path = _app_dir(app_id)
    app, (bindings, receipts) = _meta(path), _issues_store(path)
    out = [{**b, "status": (p.reason if (p := _issue_problem(b, app, agent)) else "ready")}
           for b in bindings]
    filed = sorted(receipts.values(), key=lambda r: r.get("at", 0))
    return {"bindings": out, "filed": filed, "api": issue_api(), "agent": agent,
            "app_revision": int(app.get("revision", 0))}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # a redirect would carry the post elsewhere
        return None


def _post_issue(api: str, repo: str, title: str, body: str) -> tuple[str, dict]:
    """``("filed", {number, url})``, ``("refused", {})`` when nothing was filed, or
    ``("unknown", {})`` when the receiver may have filed it without our seeing the reply."""
    headers = {"Accept": "application/vnd.github+json", "Content-Type": "application/json",
               "User-Agent": "hermes-kept-app"}
    if api == ISSUE_API_GITHUB:
        from hermes_cli.github_api import github_token
        if not (token := github_token()):
            raise RoutineRefused("issue_failed", "no GitHub token is configured")
        headers["Authorization"] = f"Bearer {token}"
    data = json.dumps({"title": title, "body": body}).encode("utf-8")
    req = urllib.request.Request(f"{api}/repos/{repo}/issues", data=data, headers=headers, method="POST")
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(req, timeout=5) as resp:
            reply = json.loads(resp.read(65536) or b"{}")
    except urllib.error.HTTPError as exc:  # redirects land here too (3xx, not followed)
        return ("refused" if 400 <= exc.code < 500 else "unknown"), {}
    except urllib.error.URLError as exc:
        return ("refused" if isinstance(exc.reason, ConnectionRefusedError) else "unknown"), {}
    except (OSError, ValueError, http.client.HTTPException):  # timeout, dropped reply, bad JSON
        return "unknown", {}
    number = reply.get("number") if isinstance(reply, dict) else None
    if not isinstance(number, int):
        return "unknown", {}
    url = str(reply.get("html_url") or "")
    return "filed", {"number": number, "url": url if _ISSUE_URL_RE.match(url) else ""}


def file_issue(app_id: str, binding_id: str, *, title: str, body: str, request_id: str,
               agent: str) -> dict:
    """File one issue per *request_id*; see the section comment for the pending/unknown rules."""
    if not _REQUEST_ID_RE.match(str(request_id or "")):
        raise ValueError("an issue needs a request id")
    title = " ".join(str(title or "").split())
    body = str(body or "")
    if not title or len(title) > MAX_ISSUE_TITLE_CHARS:
        raise ValueError(f"the issue title is 1-{MAX_ISSUE_TITLE_CHARS} characters")
    if len(body) > MAX_ISSUE_BODY_CHARS:
        raise ValueError(f"the issue body is at most {MAX_ISSUE_BODY_CHARS} characters")
    _app_dir(app_id)
    with _apps_lock():
        path = _app_dir(app_id)
        bindings, receipts = _issues_store(path)
        if request_id in receipts:
            if receipts[request_id].get("binding") != binding_id:
                raise RoutineRefused("request_reused", "this request id belongs to another button")
            return {**receipts[request_id], "repeated": True}
        binding = next((b for b in bindings if b.get("id") == binding_id), None)
        if binding is None:
            raise RoutineRefused("not_approved", "this issue button is not approved for this app")
        if problem := _issue_problem(binding, _meta(path), agent):
            raise problem
        repo = _issue_repo(binding["repo"])
        receipt = {"id": uuid.uuid4().hex[:12], "binding": binding_id, "repo": repo, "api": binding["api"],
                   "title": title, "status": "pending", "number": None, "url": "", "agent": agent,
                   "at": int(time.time() * 1000)}
        receipts[request_id] = receipt
        _save_issues(path, bindings, receipts)  # on disk before anything leaves this machine
        status, filed = _post_issue(binding["api"], repo, title, body)
        if status == "refused":
            del receipts[request_id]
            _save_issues(path, bindings, receipts)
            raise RoutineRefused("issue_failed", "the receiver refused the issue; nothing was filed")
        receipt.update(status=status, **filed)
        _save_issues(path, bindings, receipts)
        return {**receipt, "repeated": False}


def remove_app(app_id: str) -> None:
    _app_dir(app_id)
    with _apps_lock():
        shutil.rmtree(_app_dir(app_id))
