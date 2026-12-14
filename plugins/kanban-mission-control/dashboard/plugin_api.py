"""Read-only backend API for the ``kanban-mission-control`` desktop plugin.

Bundled with Hermes (``plugins/kanban-mission-control/``): one copy, mounted at
``/api/plugins/kanban-mission-control/`` for every profile — the desktop half
lives in the app-level ``desktop-plugins/kanban-mission-control/`` and can only
call its own namespace (``ctx.rest`` is namespace-scoped by construction), so
the backend must be bundled rather than duplicated per profile. No
``plugins.enabled`` entry is needed; hot-mounted on first request.

Every endpoint is a GET over the canonical ``hermes_cli.kanban_db`` read paths —
the same functions the CLI, the MCP ``kanban_*`` tools and the bundled Kanban
dashboard use — so the pane can never show data the official surfaces don't.
``/bots``, ``/hist`` and ``/ro-inbox`` also read a few whitelisted columns with
direct SQL (``task_runs``, ``task_events``, ``task_comments``) for aggregates the
kernel does not expose.

This module contains no write call at all: no create/update/complete/block, no
board switching, no event emission. Connections use ``connect_closing`` and an
unknown or archived board is refused (400/404) *before* any connection is opened,
so a malformed slug can neither mutate a board nor create a new one. Run rows
carry worker metadata (paths, diffs) through a two-key whitelist; ``summary``
and ``error`` are bounded and redacted before leaving this module (free text
written by the worker, rendered as text by the pane, never as HTML). No metadata
blob, no token, no credential ever leaves this file.

Routes: ``GET /boards`` (list + counts), ``GET /board?board=<slug>`` (one board's
lanes), ``GET /boards/aggregate`` (every non-archived board's lanes in one read,
each card tagged with its board, per-board errors isolated) and
``GET /tasks/{id}?board=<slug>`` (card detail answered from the card's own board).

v1.1 (effective model): every ``running`` card also carries ``effective_model``,
``effective_provider`` and ``model_source`` — the model the run actually uses,
never a guess. The canonical priority mirrors the dispatcher's own preflight
(``hermes_cli.kanban_worker_preflight``): the card's ``model_override`` /
``provider_override`` (the worker is spawned pinned to it), then an effective
model explicitly traced on the current run's metadata, then the assignee
profile's own configured model (read through the canonical profile path — the
same file ``hermes -p <profil> config get model.default`` reads). When no signal
is reliable the card says ``model_source='unavailable'``: the pane shows
« modèle non tracé » instead of an invented model. Only two short strings per
source ever leave this file — no API key, no base_url, no credential of any
kind, and never another profile's values copied onto a card.

v1.1 (activity): every ``running`` card also carries its worker's heartbeat —
``last_heartbeat_at`` taken from the kernel's canonical columns (the current
run's, then the task's), validated as a positive epoch int and omitted when
absent, never invented and never read from the run's metadata blob — plus an
explicit ``activity_detail_available`` boolean (``False`` until a finer
source such as the latest event or comment exists).

v1.2 (``GET /bots``): read-only bot telemetry for the WHOLE real profile
roster (``hermes_cli.profiles.list_profiles`` — the same source the CLI's
``hermes profile list`` renders), not just running workers. Per profile:
configured model/provider (whitelisted strings only), gateway
running/stopped (``ProfileInfo.gateway_running``, ``None`` when the source
is unavailable), the current running task's bounded state (board, id, short
title, priority, run id, started_at, server-computed elapsed_s,
heartbeat age, progress vs max_runtime_seconds, last event as kind+epoch —
never the event payload), the run's effective model in the K3 priority
order or an explicit ``unavailable``, run counters by outcome over a
recent window and over all available history, worked-seconds totals and a
median, the last issue, and up to 20 recent executions each carrying a
sanitised, CLASSIFIED failure reason (``failure_class`` from
``wall_clock_timeout`` / ``iteration_budget`` / ``provider_degraded`` /
``rate_limited_quota`` / ``crashed`` / ``blocked_manual`` / ``spawn_failed``
/ ``reclaimed`` / ``unknown``). A run's ``error`` text is read server-side
(bounded excerpt) purely to pick the class and NEVER forwarded: no raw
error text, no log line, no tool argument, no secret, no base_url can ever
leave this file. Reads stay canonical (``hermes_cli.kanban_db`` over every
non-archived board), one bounded connection per board, per-board errors
isolated, a server-side read deadline skips the boards that would blow the
request budget, and nothing here writes a single byte to any database.

v1.4 (``GET /hist``, ``GET /hist/profiles``, ``GET /ro-inbox``): whitelisted
historical aggregates over a closed window (24h/7d/30d, bucket-aligned) and the
read-only "À décider" queue. The queue classifies from STRUCTURED columns only
(``block_kind``, the card's lane, a live ``scheduled_until``) — never from
free text: a blocked card with a NULL ``block_kind`` lands in the explicit
``other`` bucket. ``gave_up`` (the kernel's failure breaker) is reported as
``crashed``, not as the agent's iteration budget.

"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Query

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

router = APIRouter()

# Lanes mirror ``hermes_cli.kanban_workflow.DEFAULT_WORKFLOW`` one-for-one, so the
# pane's columns read exactly like the CLI icons and the bundled board.
LANES: tuple[tuple[str, str, str], ...] = (
    ("triage", "Triage", "◇"),
    ("todo", "Todo", "◻"),
    ("scheduled", "Scheduled", "⏱"),
    ("ready", "Ready", "▶"),
    ("running", "Running", "●"),
    ("blocked", "Blocked", "⊘"),
    ("review", "Review", "◎"),
    ("done", "Done", "✓"),
)

# The exact field set the official CLI emits with ``--json``
# (hermes_cli/kanban_output.py::_TASK_DICT_FIELDS). Claim-lock / heartbeat columns
# are internal plumbing and are deliberately not exposed.
_TASK_FIELDS = (
    "id", "title", "body", "assignee", "status", "priority", "tenant",
    "workspace_kind", "workspace_path", "branch_name", "project_id",
    "created_by", "created_at", "started_at", "completed_at", "result",
    "skills", "max_runtime_seconds", "max_retries", "model_override", "provider_override",
    "session_id", "workflow_template_id", "current_step_key", "completion_contract",
    "last_failure_error", "scheduled_until",
)

# Run metadata keys surfaced as "diff / rollback" links. Everything else in a
# run's metadata blob stays server-side.
_RUN_LINK_KEYS = ("diff_path", "rollback_path")

# Run metadata keys that may carry an EXPLICIT effective-model trace (a worker
# recording the model its run actually resolved — e.g. after a provider
# fallback). Nothing in the kernel writes these today; they stay a dormant,
# strictly validated whitelist so a traced run outranks the static profile
# value, and anything else in the blob never leaves this file.
_RUN_MODEL_KEYS = ("effective_model", "effective_provider")

# Model/provider strings are short catalog ids; the cap keeps a pathological
# value from bloating any payload.
_MODEL_MAX_LEN = 120


def _bounded_model_str(value: Any) -> Optional[str]:
    """A trimmed, length-capped model/provider string, or None when absent."""
    if isinstance(value, str) and value.strip():
        return value.strip()[:_MODEL_MAX_LEN]
    return None


# Per-profile model resolution cache: profile -> ((mtime_ns, size), (model, provider)).
_PROFILE_MODEL_CACHE: dict[str, tuple[tuple[int, int], tuple[Optional[str], Optional[str]]]] = {}


def _profile_model(profile: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """``(model, provider)`` configured for a named profile — the canonical
    cross-profile read: the profile's own directory (``profiles.get_profile_dir``,
    the same resolver ``hermes -p <profile>`` uses) and its ``model`` block,
    exactly the keys ``hermes_cli.profiles._read_config_model`` extracts for the
    profile roster and ``hermes -p <profile> config get model.default`` /
    ``model.provider`` answers. Only those two strings ever leave this function:
    no API key, no base_url, no credential of any kind.

    Cached per profile on the config file's ``(mtime_ns, size)``: one ``stat``
    per running card per read, a YAML parse only when the file actually changed,
    so a board of workers costs no repeated disk parse.
    """
    if not profile:
        return None, None
    try:
        from hermes_cli.config import read_user_config_raw
        from hermes_cli.profiles import get_profile_dir, normalize_profile_name
        config_path = Path(get_profile_dir(normalize_profile_name(profile))) / "config.yaml"
        st = config_path.stat()  # one stat() call: mtime+size read from one snapshot
        signature = (st.st_mtime_ns, st.st_size)
    except Exception:  # health: allow BLE001 — unknown/missing profile: no model to show
        return None, None
    cached = _PROFILE_MODEL_CACHE.get(profile)
    if cached is not None and cached[0] == signature:
        return cached[1]
    model = provider = None
    try:
        block = read_user_config_raw(config_path).get("model")
        if isinstance(block, str):
            model = _bounded_model_str(block)
        elif isinstance(block, dict):
            model = _bounded_model_str(block.get("default") or block.get("model"))
            provider = _bounded_model_str(block.get("provider"))
    except Exception:  # health: allow BLE001 — unreadable config: no model to show
        return None, None  # a transient read failure is never cached as a negative
    result = (model, provider)
    _PROFILE_MODEL_CACHE[profile] = (signature, result)
    return result


def _run_model_trace(run: Optional[kb.Run]) -> tuple[Optional[str], Optional[str]]:
    """The effective model explicitly traced on a run's metadata, if any.

    Only the two whitelisted keys are read, each validated as a bounded string;
    a run whose metadata carries no trace (every kernel-written run today)
    yields ``(None, None)`` and falls through to the profile config.
    """
    if run is None:
        return None, None
    metadata = run.metadata if isinstance(run.metadata, dict) else {}
    values = {key: _bounded_model_str(metadata.get(key)) for key in _RUN_MODEL_KEYS}
    return values["effective_model"], values["effective_provider"]


def _epoch_int(value: Any) -> Optional[int]:
    """A strictly validated epoch-second integer (bools excluded), or None.

    Only a positive ``int`` qualifies — ``isinstance(True, int)`` is why bools
    are rejected explicitly, and a string/dict/float epoch never passes. This
    is the same validate-or-drop discipline as ``_bounded_model_str``: junk is
    omitted, never forwarded.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _run_activity_trace(run: Optional[kb.Run], task: Optional[kb.Task]) -> dict[str, Any]:
    """Activity fields for a RUNNING card, from the kernel's canonical columns.

    The heartbeat comes from the current run's ``last_heartbeat_at`` column
    (``kanban_db.py`` ``Run.last_heartbeat_at``, written by ``heartbeat_claim``),
    falling back to the task's own column — the run's metadata blob is never
    trusted for these fields. Absent or invalid means the field is omitted,
    never invented. ``activity_detail_available`` stays an explicit ``False``
    until a finer source (latest event / comment) exists, per the K2 contract.
    """
    heartbeat = None
    if run is not None:
        heartbeat = _epoch_int(getattr(run, "last_heartbeat_at", None))
    if heartbeat is None and task is not None:
        heartbeat = _epoch_int(getattr(task, "last_heartbeat_at", None))
    fields: dict[str, Any] = {"activity_detail_available": False}
    if heartbeat is not None:
        fields["last_heartbeat_at"] = heartbeat
    return fields


def _effective_model_block(task: kb.Task, current_run: Optional[kb.Run]) -> dict[str, Any]:
    """The whitelisted model fields for one card, in the dispatcher's own
    priority order: the card's pin (``hermes kanban set-model`` — the worker
    spawns with ``-m``), then an effective model traced on the current run,
    then the assignee profile's configured model. An override that bounds to
    nothing (e.g. whitespace-only) is not a pin: it falls through to the next
    tier. No reliable signal means ``unavailable``: the pane must say
    « modèle non tracé », never invent one — and never copy another profile's
    values onto this card.
    """
    model = provider = None
    source = "unavailable"
    override_model = _bounded_model_str(task.model_override)
    override_provider = _bounded_model_str(task.provider_override)
    if override_model or override_provider:
        model, provider, source = override_model, override_provider, "task_override"
    else:
        run_model, run_provider = _run_model_trace(current_run)
        if run_model:
            model, provider, source = run_model, run_provider, "run_metadata"
        else:
            profile_model, profile_provider = _profile_model(task.assignee)
            if profile_model:
                model, provider, source = profile_model, profile_provider, "profile_config"
    return {"effective_model": model, "effective_provider": provider, "model_source": source}


def _resolve_board(board: Optional[str]) -> str:
    """Validate a requested board slug before any connection is opened.

    ``None``/empty falls back to the active board (same resolution the CLI uses).
    A malformed slug is a 400; an unknown or archived board is a 404 — never a
    silent create.
    """
    if board is None or board == "":
        board = kb.get_current_board()
    else:
        try:
            board = kb._normalize_board_slug(board)  # canonical validator, same as the bundled plugin
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"invalid board slug: {exc}") from exc
    if board and board != kb.DEFAULT_BOARD:
        if not kb.board_exists(board):
            raise HTTPException(status_code=404, detail=f"board {board!r} does not exist")
        if (kb.read_board_metadata(board) or {}).get("archived"):
            raise HTTPException(status_code=404, detail=f"board {board!r} is archived")
    if not kb.kanban_db_path(board).exists():
        raise HTTPException(status_code=404, detail=f"board {board!r} has no database yet")
    return board


def _card(task: kb.Task, latest_summary: Optional[str] = None,
          current_run_started_at: Optional[int] = None,
          link_counts: Optional[dict] = None,
          board: Optional[str] = None,
          current_run: Optional[kb.Run] = None) -> dict[str, Any]:
    """One card, shaped like the official CLI's task dict plus the age metrics
    the bundled dashboard derives (created/started/completed ages, run clock,
    latest handoff summary, parent/child counts).

    ``board`` tags the board the card was read from — mandatory in the
    all-boards aggregate view, where a lane mixes cards from several boards.
    ``current_run`` is the card's open run row (running cards only): it carries
    the effective-model trace when one exists.

    v1.1: a ``running`` card also gets ``effective_model`` /
    ``effective_provider`` / ``model_source``. A card in any other lane keeps
    no model fields at all — the pane shows the model of a working bot, not a
    reconstruction of a finished one (a traced past run still shows in the
    card's run list, via ``_run_row``)."""
    d: dict[str, Any] = {field: getattr(task, field, None) for field in _TASK_FIELDS}
    d["skills"] = list(task.skills) if task.skills else []
    try:
        d["age"] = kb.task_age(task)
    except Exception:  # health: allow BLE001 — age is derived, never fatal
        d["age"] = {"created_age_seconds": None, "started_age_seconds": None,
                    "time_to_complete_seconds": None}
    d["latest_summary"] = latest_summary
    # The run clock ticks from the CURRENT run, not the task's first-ever start.
    d["current_run_started_at"] = current_run_started_at
    d["link_counts"] = link_counts or {"parents": 0, "children": 0}
    d["board"] = board
    if task.status == "running":
        d.update(_effective_model_block(task, current_run))
        d.update(_run_activity_trace(current_run, task))
    return d


# Free text written by a worker can carry more than the diagnosis: a traceback
# may quote a key or a token. The pane only needs a readable excerpt, so cap it
# and redact the common credential shapes before it leaves this module.
_RUN_TEXT_MAX_LEN = 600
_RUN_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{8,}", re.IGNORECASE),
    re.compile(r"Bearer\s+[A-Za-z0-9._+/=-]{8,}", re.IGNORECASE),
    re.compile(r"\b(api[_-]?key|token|secret|password|base_url)\b\s*[:=]\s*[\"']?[^\s\"',;}]+", re.IGNORECASE),
)


def _public_run_text(value: Any) -> Optional[str]:
    """A bounded, redacted excerpt of worker-written text, or None when absent."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()[:_RUN_TEXT_MAX_LEN]
    for pattern in _RUN_SECRET_PATTERNS:
        text = pattern.sub(
            lambda m: f"{m.group(1)}=[redacted]" if m.lastindex else "[redacted]", text)
    return text


def _run_row(run: kb.Run) -> dict[str, Any]:
    """One run row for the detail pane, with diff/rollback paths pulled out of
    its metadata by whitelist (the raw blob is never forwarded).

    v1.1: when this run's metadata carries an explicit effective-model trace,
    the whitelisted ``effective_model`` / ``effective_provider`` ride along with
    ``model_source='run_metadata'``. A run with no trace keeps no model fields —
    a past run's model is never reconstructed from card or profile state."""
    links: dict[str, str] = {}
    metadata = run.metadata if isinstance(run.metadata, dict) else {}
    for key in _RUN_LINK_KEYS:
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            links[key] = value
    row: dict[str, Any] = {
        "id": run.id,
        "profile": run.profile,
        "step_key": run.step_key,
        "status": run.status,
        "outcome": run.outcome,
        "started_at": run.started_at,
        "ended_at": run.ended_at,
        "worker_pid": run.worker_pid,
        "summary": _public_run_text(run.summary),
        "error": _public_run_text(run.error),
        "links": links,
    }
    traced_model, traced_provider = _run_model_trace(run)
    if traced_model:
        row["effective_model"] = traced_model
        row["effective_provider"] = traced_provider
        row["model_source"] = "run_metadata"
    return row


def _link_counts(conn) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for row in conn.execute("SELECT parent_id, child_id FROM task_links").fetchall():
        counts.setdefault(row["parent_id"], {"parents": 0, "children": 0})["children"] += 1
        counts.setdefault(row["child_id"], {"parents": 0, "children": 0})["parents"] += 1
    return counts


def _board_counts(slug: str) -> dict[str, int]:
    with kbc.connect_closing(board=slug) as conn:
        return _status_counts(conn)


def _status_counts(conn) -> dict[str, int]:
    return {row["status"]: row["n"] for row in
            conn.execute("SELECT status, COUNT(*) AS n FROM tasks GROUP BY status").fetchall()}


def _short_error(exc: BaseException) -> str:
    """A one-line, bounded, secret-free reason for a per-board failure.

    Exception messages here come from the canonical read paths (SQLite errors,
    the 400/404 details of ``_resolve_board``) and never carry credentials; the
    cap keeps a pathological message from bloating the payload.
    """
    text = str(exc) or exc.__class__.__name__
    return " ".join(text.split())[:300]


def _board_snapshot(slug: str, meta: dict[str, Any], current: str) -> dict[str, Any]:
    """One non-archived board: the exact ``GET /board`` payload (lanes of
    ``_card`` rows, each tagged with its board) plus per-status counters.

    Raises whatever the canonical reads raise (``HTTPException`` from
    ``_resolve_board``, SQLite errors) — the aggregate caller turns that into a
    per-board error entry instead of failing the whole response.
    """
    resolved = _resolve_board(slug)
    with kbc.connect_closing(board=resolved) as conn:
        payload = _board_payload(resolved, conn)
        counts = _status_counts(conn)
    return {
        "slug": resolved,
        "name": meta.get("name") or resolved,
        "description": meta.get("description") or "",
        "is_current": resolved == current,
        "counts": counts,
        "total": sum(n for status, n in counts.items() if status != "archived"),
        "latest_event_id": payload["latest_event_id"],
        "assignees": payload["assignees"],
        "tenants": payload["tenants"],
        "lanes": payload["lanes"],
    }


def _current_runs(conn, tasks: list[kb.Task]) -> dict[str, kb.Run]:
    """The open run row of each ``running`` card, by task id — the canonical
    ``get_run`` lookup on the card's own ``current_run_id``. Only running cards
    are resolved (a card in any other lane has no live run to read), and a
    missing row is simply absent: no model field is invented for it."""
    runs: dict[str, kb.Run] = {}
    for task in tasks:
        if task.status != "running" or task.current_run_id is None:
            continue
        try:
            run = kb.get_run(conn, task.current_run_id)
        except Exception:  # health: allow BLE001 — an unreadable run row must not fail the board
            run = None
        if run is not None:
            runs[task.id] = run
    return runs


def _board_payload(slug: str, conn) -> dict[str, Any]:
    """The ``GET /board`` body for an already-open connection — shared by the
    single-board route and the all-boards aggregate, so both can never drift."""
    tasks = kb.list_tasks(conn)
    summaries = kb.latest_summaries(conn, [t.id for t in tasks])
    run_starts = kb.current_run_started_ats(conn, [t.id for t in tasks])
    link_counts = _link_counts(conn)
    current_runs = _current_runs(conn, tasks)
    latest_event_id = conn.execute(
        "SELECT COALESCE(MAX(id), 0) AS m FROM task_events").fetchone()["m"]
    assignees = [entry["name"] for entry in kb.known_assignees(conn)]
    tenants = [row["tenant"] for row in conn.execute(
        "SELECT DISTINCT tenant FROM tasks WHERE tenant IS NOT NULL ORDER BY tenant").fetchall()]
    lanes = [
        {"key": key, "label": label, "icon": icon,
         "tasks": [_card(t, summaries.get(t.id), run_starts.get(t.id), link_counts.get(t.id),
                         board=slug, current_run=current_runs.get(t.id))
                   for t in tasks if t.status == key]}
        for key, label, icon in LANES
    ]
    return {"board": slug, "now": int(time.time()), "latest_event_id": int(latest_event_id),
            "lanes": lanes, "assignees": assignees, "tenants": tenants}


def _find_task_on_other_boards(task_id: str, *, exclude: Optional[str] = None) -> Optional[dict[str, Any]]:
    """A parent/child that lives on another board: resolved by id across the
    non-archived boards. One bounded read-only lookup per board, so a slow or
    unreadable board never breaks the graph of the board being displayed."""
    for meta in kb.list_boards(include_archived=False):
        slug = meta.get("slug") or kb.DEFAULT_BOARD
        if not slug or slug == exclude or not kb.kanban_db_path(slug).exists():
            continue
        try:
            with kbc.connect_closing(board=slug) as conn:
                task = kb.get_task(conn, task_id)
        except Exception:  # health: allow BLE001 — one bad board must not hide the graph
            continue
        if task:
            return {"id": task.id, "title": task.title, "status": task.status, "board": slug}
    return None


def _link_task_rows(conn, ids: list[str], *, origin: Optional[str] = None) -> list[dict[str, Any]]:
    """Parent/child rows for one card, in the caller's order.

    A link that does not resolve on ``origin`` (a cross-board parent or child)
    is looked up on the other non-archived boards and returned with its own
    board; if it resolves nowhere it is simply absent — never invented.
    """
    ordered = list(dict.fromkeys(ids))
    rows: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for task_id in ordered:
        task = kb.get_task(conn, task_id)
        if task:
            rows[task_id] = {"id": task.id, "title": task.title,
                             "status": task.status, "board": origin}
        else:
            missing.append(task_id)
    for task_id in missing:
        found = _find_task_on_other_boards(task_id, exclude=origin)
        if found:
            rows[task_id] = found
    return [rows[task_id] for task_id in ordered if task_id in rows]


# --- GET /boards ---------------------------------------------------------------


@router.get("/boards")
def list_boards_endpoint(include_archived: bool = Query(False)):
    """Every readable board on disk with per-status counts and the active slug.

    A board whose counts cannot be read is named in ``errors`` and skipped: the
    switcher keeps working with the others, exactly as ``/boards/aggregate``
    does. ``boards`` and ``current`` keep their original shape for the pane.
    """
    current = kb.get_current_board()
    boards = []
    errors = []
    for meta in kb.list_boards(include_archived=include_archived):
        slug = meta.get("slug") or kb.DEFAULT_BOARD
        try:
            counts = _board_counts(slug)
        except Exception as exc:  # health: allow BLE001 — one bad board must not kill the selector
            errors.append({"slug": slug, "detail_court": _short_error(exc)})
            continue
        boards.append({
            "slug": slug,
            "name": meta.get("name") or slug,
            "description": meta.get("description") or "",
            "is_current": slug == current,
            "counts": counts,
            "total": sum(n for status, n in counts.items() if status != "archived"),
        })
    return {"boards": boards, "current": current, "errors": errors}


# --- GET /board ----------------------------------------------------------------


@router.get("/board")
def get_board_endpoint(board: Optional[str] = Query(None)):
    """The full board grouped by lane — the pane's single-board primary read.

    Live (non-archived) tasks only, in the dispatcher's own order per lane.
    """
    slug = _resolve_board(board)
    with kbc.connect_closing(board=slug) as conn:
        return _board_payload(slug, conn)


# --- GET /boards/aggregate -----------------------------------------------------


@router.get("/boards/aggregate")
def get_all_boards_endpoint():
    """Every non-archived board in one read — the pane's "all boards" view.

    Boards come back sorted by slug (deterministic), each with its lanes of
    ``_card`` rows (every card tagged with its ``board``), per-status counters,
    assignees and tenants. A board that cannot be read is reported in
    ``errors`` and skipped: it never fails the others. ``all_failed`` is true
    only when no board could be read at all.

    Still strictly read-only: the same canonical reads as ``/board``, one
    bounded connection per board, no write call, no secret.
    """
    current = kb.get_current_board()
    boards: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for meta in sorted(
        kb.list_boards(include_archived=False),
        key=lambda m: (m.get("slug") or kb.DEFAULT_BOARD).lower(),
    ):
        slug = meta.get("slug") or kb.DEFAULT_BOARD
        if slug == kb.DEFAULT_BOARD:
            meta = dict(meta)
            meta.setdefault("name", kb.DEFAULT_BOARD)
        try:
            boards.append(_board_snapshot(slug, meta, current))
        except Exception as exc:  # health: allow BLE001 — one board must not fail the aggregate
            errors.append({"slug": slug, "detail": _short_error(exc)})
    return {"now": int(time.time()), "current": current, "boards": boards,
            "errors": errors, "all_failed": bool(errors) and not boards}


# --- GET /tasks/:id ------------------------------------------------------------


@router.get("/tasks/{task_id}")
def get_task_endpoint(task_id: str, board: Optional[str] = Query(None)):
    """One card's detail: full task, graph neighbours, handoff summary, run history.

    ``board`` is the card's OWN board (never the pane's current selection):
    the detail of a card read in the all-boards view is answered from the board
    that card lives on, and its parents/children keep their own board tag so a
    cross-board neighbour stays readable where it lives.
    """
    slug = _resolve_board(board)
    with kbc.connect_closing(board=slug) as conn:
        task = kb.get_task(conn, task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"no such task: {task_id}")
        # The card's own open run — the effective-model trace source when the
        # worker recorded one; absent on any lane that is not running.
        current_run = (kb.get_run(conn, task.current_run_id)
                       if task.current_run_id is not None else None)
        return {
            "task": _card(
                task,
                latest_summary=kb.latest_summary(conn, task_id),
                current_run_started_at=kb.current_run_started_ats(conn, [task_id]).get(task_id),
                link_counts=_link_counts(conn).get(task_id),
                board=slug,
                current_run=current_run,
            ),
            "parents": _link_task_rows(conn, kb.parent_ids(conn, task_id), origin=slug),
            "children": _link_task_rows(conn, kb.child_ids(conn, task_id), origin=slug),
            "runs": [_run_row(run) for run in kb.list_runs(conn, task_id)],
        }


# --- v1.2 — GET /bots : read-only telemetry for the whole profile roster -------


# Bounded title (cards' titles are free text; a pathological one must not bloat
# the payload — the same spirit as _MODEL_MAX_LEN).
_BOT_TITLE_MAX_LEN = 140

# The last event's kind is a short enum-like string; the cap keeps a
# pathological value out while a normal kind passes untouched.
_EVENT_KIND_MAX_LEN = 60

# Failure classes (``failure_class``). The set the M4 card asked for plus the
# kernel's own real outcomes (spawn_failed, reclaimed) that carry no better
# bucket; ``unknown`` is explicit, never guessed.
_FAILURE_CLASSES = frozenset({
    "wall_clock_timeout", "iteration_budget", "provider_degraded",
    "rate_limited_quota", "crashed", "blocked_manual", "spawn_failed",
    "reclaimed", "changes_requested", "unknown",
})

# Keyword → class. Matched against a SERVER-SIDE ONLY bounded excerpt of the
# run's ``error`` column (the column is free text, so the class is picked from
# a few low-risk needles and anything unmatched stays ``unknown``). The
# excerpt itself never leaves this function.
_FAILURE_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("429", "rate limit", "ratelimit", "quota", "fairshare", "too many requests"),
     "rate_limited_quota"),
    (("iteration", "max turns", "turn budget", "budget exhausted", "stop hook", "goal-turn"),
     "iteration_budget"),
    (("fallback", "degraded", "provider", "unavailable", "503", "overloaded",
      "credential", "api key", "auth"), "provider_degraded"),
    (("timed out", "timeout", "deadline", "max_runtime", "elapsed",
      "> limit"), "wall_clock_timeout"),
)

# A "worked seconds" duration only feeds total/median when it is plausible:
# non-negative and not above a month (a corrupt clock pair must not skew the
# median — such a row is simply excluded from the duration aggregates).
_WORKED_DURATION_MAX_S = 30 * 86400

# Recent window for the per-profile counters (days) — the endpoint accepts a
# client-tunable ``window_days`` within these hard bounds.
_BOT_WINDOW_DAYS_MIN, _BOT_WINDOW_DAYS_MAX, _BOT_WINDOW_DAYS_DEFAULT = 1, 90, 7

# Recent executions returned per profile.
_BOT_RECENT_RUNS_LIMIT = 20

# Server-side read deadline for the whole /bots collection: a board that
# cannot be read inside the budget is reported in ``errors`` and skipped
# instead of hanging the request.
_BOTS_READ_DEADLINE_S = 30.0

# Roster cache TTL: profile configs change rarely; /bots is polled by the UI.
_BOTS_ROSTER_CACHE_TTL_S = 30.0


def _bounded_title(value: Any) -> Optional[str]:
    """A trimmed, length-capped task title, or None when absent."""
    if isinstance(value, str) and value.strip():
        return value.strip()[:_BOT_TITLE_MAX_LEN]
    return None


def _classify_failure(outcome: Any, error_excerpt: Any) -> Optional[str]:
    """A sanitised, CLASSIFIED failure reason — never the raw error text.

    The kernel's own structured ``outcome`` ranks first; the free-text
    ``error`` excerpt is only searched for a few low-risk needles to pick a
    class, and anything unmatched stays the explicit ``unknown``. ``None``
    means "not a failure" (a completed run, or a run with no outcome and no
    error — e.g. still in flight). The excerpt is read server-side only and
    never forwarded.
    """
    o = outcome.strip() if isinstance(outcome, str) and outcome.strip() else None
    if o == "completed":
        return None
    if o == "review_requested":
        # Not a failure: the run ended by handing its work to review.
        return None
    if o == "changes_requested":
        # A real, sanitised issue class of its own — the reviewer asked for
        # rework; nothing about the error text is needed or forwarded.
        return "changes_requested"
    if o == "timed_out":
        return "wall_clock_timeout"
    if o == "crashed":
        return "crashed"
    if o == "blocked":
        return "blocked_manual"
    if o == "spawn_failed":
        return "spawn_failed"
    if o == "reclaimed":
        return "reclaimed"
    if o == "rate_limited":
        # A structured kernel outcome (the run was requeued on a quota wall)
        # — classified directly, no error-text mining needed.
        return "rate_limited_quota"
    text = (error_excerpt if isinstance(error_excerpt, str) else "").lower()
    for needles, failure_class in _FAILURE_HINTS:
        if any(needle in text for needle in needles):
            return failure_class
    if o == "gave_up":
        # The kernel's failure breaker tripped after repeated failures — the
        # retry budget is spent, not the agent's turn budget (``gave_up`` is
        # written by ``_record_task_failure``, not by a goal loop running out).
        return "crashed"
    if o is not None:
        return "unknown"
    return "unknown" if text else None


def _median_int(values: list[int]) -> Optional[int]:
    """The median of non-negative durations (integer seconds), or None."""
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    if n % 2:
        return ordered[n // 2]
    return (ordered[n // 2 - 1] + ordered[n // 2]) // 2


_BOTS_ROSTER_CACHE: tuple[float, dict[str, dict[str, Any]], list[str]] | None = None


def _bots_roster() -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The real profile roster — the same source ``hermes profile list`` renders.

    ``hermes_cli.profiles.list_profiles(lazy_skill_count=True)`` (the polled
    callers' own path) provides the names, the configured model/provider and
    the gateway running flag (``ProfileInfo.gateway_running`` — the exact
    column the CLI prints as running/stopped). A profile whose config model
    cannot be read falls back to the cached ``_profile_model`` read; the
    gateway flag stays ``None`` (omitted) unless it is a real bool — no
    invented status. If the roster source itself fails, the cheap
    ``list_profile_names()`` read keeps names + configured models, with the
    gateway flag unavailable. Nothing but name/model/provider/gateway-bool
    ever leaves this function.
    """
    global _BOTS_ROSTER_CACHE
    now = time.monotonic()
    cached = _BOTS_ROSTER_CACHE
    if cached is not None and now - cached[0] < _BOTS_ROSTER_CACHE_TTL_S:
        return cached[1], cached[2]
    roster: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    infos: Any = None
    try:
        from hermes_cli.profiles import list_profiles
        infos = list_profiles(lazy_skill_count=True)
    except Exception:  # health: allow BLE001 — roster read failure falls back below
        infos = None
    if infos is not None:
        for info in infos:
            name = getattr(info, "name", None)
            if not isinstance(name, str) or not name.strip():
                continue
            name = name.strip()
            model, provider = _bounded_model_str(getattr(info, "model", None)), \
                _bounded_model_str(getattr(info, "provider", None))
            if model is None:
                profile_model, profile_provider = _profile_model(name)
                model, provider = profile_model, profile_provider
            gateway = getattr(info, "gateway_running", None)
            roster[name] = {
                "model": model,
                "provider": provider,
                "gateway_running": gateway if isinstance(gateway, bool) else None,
            }
            order.append(name)
    else:
        try:
            from hermes_cli.profiles import list_profile_names
            for name in list_profile_names():
                model, provider = _profile_model(name)
                roster[name] = {"model": model, "provider": provider,
                                "gateway_running": None}
                order.append(name)
        except Exception:  # health: allow BLE001 — an empty roster still yields a valid response
            pass
    _BOTS_ROSTER_CACHE = (now, roster, order)
    return roster, order


def _new_bot_stats() -> dict[str, Any]:
    """The per-profile accumulator every board merges into."""
    return {
        "recent_outcomes": [],
        "recent_durations": [],
        "history_outcomes": [],
        "worked_seconds_total": 0,
        "tasks_by_status": {},
        "recent_runs": [],
        "last_issue": None,
    }


def _last_event_safe(conn, task_id: str) -> Optional[dict[str, Any]]:
    """The task's last event as kind + epoch — never the payload."""
    try:
        row = conn.execute(
            "SELECT kind, created_at FROM task_events WHERE task_id = ? "
            "ORDER BY id DESC LIMIT 1", (task_id,)).fetchone()
    except Exception:  # health: allow BLE001 — an unreadable event must not fail the profile
        return None
    if row is None:
        return None
    kind = row["kind"]
    if not isinstance(kind, str) or not kind.strip():
        return None
    return {"kind": kind.strip()[:_EVENT_KIND_MAX_LEN],
            "epoch": _epoch_int(row["created_at"])}


def _current_task_block(task: kb.Task, run: Optional[kb.Run], slug: str,
                        conn, now: int) -> dict[str, Any]:
    """The bounded current-task block for one running task — whitelist only.

    elapsed_s is computed SERVER-SIDE (now - run start), progress_pct only
    when a positive max_runtime_seconds bounds the run, the heartbeat comes
    from ``_run_activity_trace`` (canonical columns), the effective model
    follows the K3 priority order (override > run trace > profile config)
    with an explicit ``unavailable`` — and the last event is kind+epoch only.
    """
    run_started = _epoch_int(getattr(run, "started_at", None)) if run is not None else None
    started_at = run_started or _epoch_int(getattr(task, "started_at", None))
    elapsed_s = max(0, now - started_at) if started_at is not None else None
    max_runtime = None
    if run is not None:
        max_runtime = getattr(run, "max_runtime_seconds", None)
    if not isinstance(max_runtime, int) or max_runtime <= 0:
        max_runtime = task.max_runtime_seconds if (
            isinstance(task.max_runtime_seconds, int) and task.max_runtime_seconds > 0) else None
    block: dict[str, Any] = {
        "board": slug,
        "id": task.id,
        "title": _bounded_title(task.title),
        "status": task.status,
        "priority": task.priority,
        "run_id": run.id if run is not None else task.current_run_id,
        "started_at": started_at,
        "elapsed_s": elapsed_s,
        "max_runtime_seconds": max_runtime,
        "progress_pct": (round(100.0 * elapsed_s / max_runtime, 1)
                         if elapsed_s is not None and max_runtime else None),
        "last_event": _last_event_safe(conn, task.id),
    }
    block.update(_run_activity_trace(run, task))
    heartbeat = block.get("last_heartbeat_at")
    block["heartbeat_age_s"] = max(0, now - heartbeat) if heartbeat is not None else None
    block.update(_effective_model_block(task, run))
    return block


def _merge_board_into_bots(conn, slug: str,
                           stats: dict[str, dict[str, Any]],
                           current: dict[str, dict[str, Any]],
                           now: int, since: int) -> None:
    """Merge ONE board's read-only telemetry into the per-profile accumulators.

    Everything is a canonical read (``kb.list_tasks`` plus bounded SQL over
    ``task_runs`` / ``task_events``); the run ``error`` excerpt stays here and
    only the classified failure class survives. A board whose rows reference
    a profile outside the roster still accumulates counters keyed by its name
    (honest telemetry), and the response layer decides what to expose.
    """
    tasks = kb.list_tasks(conn)
    titles = {t.id: t.title for t in tasks}
    for task in tasks:
        assignee = task.assignee
        if task.status != "running" or not isinstance(assignee, str) or not assignee:
            continue
        run = None
        if task.current_run_id is not None:
            try:
                run = kb.get_run(conn, task.current_run_id)
            except Exception:  # health: allow BLE001 — an unreadable run must not fail the board
                run = None
        block = _current_task_block(task, run, slug, conn, now)
        previous = current.get(assignee)
        if previous is None or (block.get("started_at") or 0) > (previous.get("started_at") or 0):
            current[assignee] = block

    # Task counters by CURRENT status (the lanes) — the "tâches" half of the
    # per-profile counters; ``review`` is the workflow's review-requested state.
    for row in conn.execute(
            "SELECT assignee, status, COUNT(*) AS n FROM tasks "
            "WHERE status != 'archived' GROUP BY assignee, status").fetchall():
        assignee = row["assignee"]
        if not isinstance(assignee, str) or not assignee:
            continue
        stats.setdefault(assignee, _new_bot_stats())
        stats[assignee]["tasks_by_status"][row["status"]] = \
            stats[assignee]["tasks_by_status"].get(row["status"], 0) + int(row["n"] or 0)

    # History: every run grouped by outcome, plus the total worked seconds.
    for row in conn.execute(
            "SELECT profile, outcome, (status = 'running') AS running, COUNT(*) AS n "
            "FROM task_runs WHERE profile IS NOT NULL "
            "GROUP BY profile, outcome, running").fetchall():
        assignee = row["profile"]
        if not isinstance(assignee, str) or not assignee:
            continue
        stats.setdefault(assignee, _new_bot_stats())
        stats[assignee]["history_outcomes"].append(
            (row["outcome"], bool(row["running"]), int(row["n"] or 0)))
    for row in conn.execute(
            "SELECT profile, SUM(ended_at - started_at) AS worked FROM task_runs "
            "WHERE profile IS NOT NULL AND ended_at IS NOT NULL "
            "AND ended_at >= started_at GROUP BY profile").fetchall():
        assignee = row["profile"]
        if isinstance(assignee, str) and assignee and row["worked"]:
            stats.setdefault(assignee, _new_bot_stats())
            stats[assignee]["worked_seconds_total"] += int(row["worked"])

    # Recent window: runs started inside the window (counters + durations).
    for row in conn.execute(
            "SELECT profile, outcome, (status = 'running') AS running, "
            "(ended_at - started_at) AS dur FROM task_runs "
            "WHERE profile IS NOT NULL AND started_at >= ?", (since,)).fetchall():
        assignee = row["profile"]
        if not isinstance(assignee, str) or not assignee:
            continue
        stats.setdefault(assignee, _new_bot_stats())
        stats[assignee]["recent_outcomes"].append(
            (row["outcome"], bool(row["running"]), 1))
        duration = row["dur"]
        if isinstance(duration, int) and 0 <= duration <= _WORKED_DURATION_MAX_S:
            stats[assignee]["recent_durations"].append(duration)

    # Recent executions: the 20 newest runs per profile on THIS board (SQL
    # window function, so a chatty profile cannot starve the others), the
    # failure class picked server-side from a bounded error excerpt.
    for row in conn.execute(
            "SELECT id AS run_id, task_id, profile, status, outcome, started_at, ended_at, "
            "substr(error, 1, 400) AS error_excerpt FROM "
            "(SELECT task_runs.*, ROW_NUMBER() OVER "
            "(PARTITION BY profile ORDER BY started_at DESC, id DESC) AS rn "
            "FROM task_runs) WHERE rn <= ? AND profile IS NOT NULL",
            (_BOT_RECENT_RUNS_LIMIT,)).fetchall():
        assignee = row["profile"]
        if not isinstance(assignee, str) or not assignee:
            continue
        stats.setdefault(assignee, _new_bot_stats())
        ended_at = _epoch_int(row["ended_at"])
        started_at = _epoch_int(row["started_at"])
        outcome = row["outcome"]
        failure_class = _classify_failure(outcome, row["error_excerpt"])
        title = _bounded_title(titles.get(row["task_id"]))
        stats[assignee]["recent_runs"].append({
            "run_id": row["run_id"],
            "task_id": row["task_id"], "title": title, "board": slug,
            "status": row["status"], "outcome": outcome,
            "started_at": started_at, "ended_at": ended_at,
            "duration_s": (ended_at - started_at
                           if started_at is not None and ended_at is not None
                           and ended_at >= started_at else None),
            "failure_class": failure_class,
        })
        # The last issue: the most recent ended, non-completed run.
        if failure_class is not None and ended_at is not None and row["status"] != "running":
            issue = {"task_id": row["task_id"], "title": title, "board": slug,
                     "outcome": outcome, "failure_class": failure_class,
                     "ended_at": ended_at}
            previous = stats[assignee]["last_issue"]
            if previous is None or ended_at > previous["ended_at"]:
                stats[assignee]["last_issue"] = issue


def _outcome_counter_from_pairs(pairs: list[tuple[Any, bool, int]]) -> dict[str, int]:
    """Fold the (outcome, running, n) triples every board contributed."""
    counts: dict[str, int] = {}
    for outcome, running, n in pairs:
        if isinstance(outcome, str) and outcome.strip():
            key = outcome.strip()
        else:
            key = "in_flight" if running else "unset"
        counts[key] = counts.get(key, 0) + n
    return counts


def _bot_row(name: str, info: dict[str, Any], stat: dict[str, Any],
             current: Optional[dict[str, Any]], in_roster: bool) -> dict[str, Any]:
    """One bot row: whitelisted fields only, everything bounded."""
    recent_runs = sorted(
        stat["recent_runs"],
        key=lambda r: (-(r.get("started_at") or 0), r.get("task_id") or ""),
    )[:_BOT_RECENT_RUNS_LIMIT]
    row: dict[str, Any] = {
        "profile": name,
        "in_roster": in_roster,
        "model": info["model"],
        "provider": info["provider"],
        "gateway_running": info["gateway_running"],
        "current_task": current,
        "recent_window": {
            "runs_by_outcome": _outcome_counter_from_pairs(stat["recent_outcomes"]),
            "worked_seconds_total": sum(stat["recent_durations"]),
            "worked_seconds_median": _median_int(stat["recent_durations"]),
        },
        "history": {
            "runs_by_outcome": _outcome_counter_from_pairs(stat["history_outcomes"]),
            "tasks_by_status": dict(sorted(stat["tasks_by_status"].items())),
            "worked_seconds_total": stat["worked_seconds_total"],
        },
        "last_issue": stat["last_issue"],
        "recent_runs": recent_runs,
    }
    return row


@router.get("/bots")
def get_bots_endpoint(window_days: int = Query(
        _BOT_WINDOW_DAYS_DEFAULT,
        ge=_BOT_WINDOW_DAYS_MIN, le=_BOT_WINDOW_DAYS_MAX)):
    """Read-only bot telemetry for the whole real profile roster.

    One bounded read-only connection per non-archived board; a board that
    fails is reported in ``errors`` and skipped (never failing the others),
    and once the server-side read deadline is reached the remaining boards
    are reported as skipped too. Strictly read-only: no write call, no
    secret, no base_url, no raw error text — run ``error`` is only read
    server-side to pick a sanitised ``failure_class``.
    """
    now = int(time.time())
    since = now - window_days * 86400
    roster, order = _bots_roster()
    stats: dict[str, dict[str, Any]] = {name: _new_bot_stats() for name in order}
    current: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, str]] = []
    boards_read: list[str] = []
    deadline = time.monotonic() + _BOTS_READ_DEADLINE_S
    for meta in sorted(
            kb.list_boards(include_archived=False),
            key=lambda m: (m.get("slug") or kb.DEFAULT_BOARD).lower()):
        slug = meta.get("slug") or kb.DEFAULT_BOARD
        if time.monotonic() > deadline:
            errors.append({"slug": slug, "detail": "skipped: read deadline reached"})
            continue
        try:
            with kbc.connect_closing(board=slug) as conn:
                _merge_board_into_bots(conn, slug, stats, current, now, since)
            boards_read.append(slug)
        except Exception as exc:  # health: allow BLE001 — one board must not fail the bots view
            errors.append({"slug": slug, "detail": _short_error(exc)})
    bots = []
    seen = set(order)
    for name in order + sorted(n for n in stats if n not in seen):
        if name not in roster:
            # A board-known profile outside the roster: honest minimal row,
            # no model/gateway invented for it.
            info = {"model": None, "provider": None, "gateway_running": None}
        else:
            info = roster[name]
        bots.append(_bot_row(name, info, stats[name], current.get(name),
                             in_roster=name in roster))
    return {"now": now, "window_days": window_days, "boards_read": boards_read,
            "errors": errors, "bots": bots}


# --- v1.3 — GET /hist + GET /hist/profiles : whitelisted historical aggregates --

# Windows are explicit and closed: no "all time" and no client-supplied span.
_HIST_WINDOWS = {"24h": 24 * 3600, "7d": 7 * 86400, "30d": 30 * 86400}
_HIST_BUCKET_SECONDS = {"hour": 3600, "day": 86400}
# A time series is capped so the payload stays small: 7 d hourly (168 points)
# is the largest combination allowed; 30 d is daily only.
_HIST_BUCKET_POINTS_MAX = 168
_HIST_TOP_N_MAX = 20
# Hard per-board cap on the rows the aggregate scan will read. A board above it
# is reported as skipped (never partially aggregated, so no silent bias).
_HIST_MAX_RUNS_PER_BOARD = 20000
_HIST_READ_DEADLINE_S = 20.0
# Heartbeat staleness: the kernel's own gap (kanban_db_dispatch
# _STALE_HEARTBEAT_GAP_SECONDS = 3600) — a running run with no heartbeat older
# than this is flagged, a newer one is not.
_HIST_STALE_HEARTBEAT_S = 3600
_HIST_IN_FLIGHT_KEPT = 50
_HIST_TITLE_MAX_LEN = 140
_HIST_ID_MAX_LEN = 200
_HIST_ERROR_EXCERPT_LEN = 400  # same bound as the /bots classifier; server-side only

# The card's six causes, plus the kernel's own explicit outcomes (spawn_failed,
# reclaimed) and one explicit unknown for a closed run that cannot be classified.
# Every entry is produced by a structured outcome or a bounded keyword match on
# the server-side error excerpt — never guessed.
_HIST_CAUSES = (
    "wall_clock_timeout", "iteration_budget", "provider_degraded",
    "rate_limited_quota", "crashed", "blocked", "spawn_failed", "reclaimed",
    "unknown",
)
_HIST_CAUSE_BY_CLASS = {"blocked_manual": "blocked"}
_HIST_SUCCESS_OUTCOMES = frozenset({"completed"})
_HIST_HANDOFF_OUTCOMES = frozenset({"review_requested", "changes_requested"})
_HIST_EOF_NEEDLES = ("eof", "broken pipe", "connection reset by peer",
                     "ssl handshake failed")

# Read-only projection. Exactly the columns the aggregates need: no summary,
# no metadata (it carries worker logs in this workspace), no body, no raw error
# text past the 400-char classifier excerpt, no claim/worker plumbing.
_HIST_RUN_SQL = f"""
SELECT r.id AS run_id, r.task_id AS task_id, r.profile AS profile,
       r.status AS status, r.outcome AS outcome,
       r.started_at AS started_at, r.ended_at AS ended_at,
       r.max_runtime_seconds AS run_max_runtime_seconds,
       r.last_heartbeat_at AS run_last_heartbeat_at,
       substr(r.error, 1, {_HIST_ERROR_EXCERPT_LEN}) AS error_excerpt,
       t.id AS task_row_id, t.title AS title,
       t.max_runtime_seconds AS task_max_runtime_seconds,
       t.last_heartbeat_at AS task_last_heartbeat_at,
       t.workflow_template_id AS workflow_template_id,
       t.skills AS skills, t.project_id AS project_id,
       t.model_override AS model_override
  FROM task_runs r
  LEFT JOIN tasks t ON t.id = r.task_id
 WHERE r.started_at >= ? AND r.started_at < ?
 ORDER BY r.started_at ASC, r.id ASC
 LIMIT ?
"""

# Comments are counted, never read: the subquery selects ids and the profile
# only, so a comment body cannot enter this file even as a value.
_HIST_COMMENTS_SQL = """
SELECT profile, COUNT(*) AS n FROM (
    SELECT DISTINCT c.id AS comment_id, r.profile AS profile
      FROM task_comments c
      JOIN task_runs r ON r.task_id = c.task_id
     WHERE c.created_at >= ? AND c.created_at < ?
       AND r.started_at >= ? AND r.started_at < ?
) AS comment_profiles
 GROUP BY profile
"""

# Latest heartbeat event for one task (kind only, never the payload). The
# kernel emits kind='heartbeat' with the event timestamp as the heartbeat
# time; it is only a fallback when the canonical last_heartbeat_at columns
# are both NULL — an absent heartbeat is never invented.
_HEARTBEAT_EVENT_SQL = """
SELECT created_at FROM task_events
 WHERE task_id = ? AND kind = 'heartbeat'
 ORDER BY created_at DESC, id DESC LIMIT 1
"""


def _hist_text(value: Any, limit: int) -> Optional[str]:
    """A trimmed, length-capped string, or None when absent."""
    if isinstance(value, str) and value.strip():
        return value.strip()[:limit]
    return None


def _hist_parse_skills(raw: Any) -> list[str]:
    """The structured skill list from a tasks.skills JSON column (or a list).

    Skills are structured labels, not free text: malformed JSON yields an
    empty list, and the list is de-duplicated and capped at 8 entries.
    """
    if isinstance(raw, list):
        items: Any = raw
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except Exception:
            return []
        items = parsed if isinstance(parsed, list) else []
    else:
        return []
    skills: list[str] = []
    for item in items:
        if isinstance(item, str) and item.strip():
            value = item.strip()
            if value not in skills:
                skills.append(value)
    return skills[:8]


def _hist_task_type(template: Any, skills_raw: Any, project_id: Any) -> str:
    """A task type from structured columns only — never from title/body.

    Precedence: workflow template, then the skills list, then the project id,
    then an explicit ``unclassified`` bucket. Nothing here reads free text.
    """
    template_text = _hist_text(template, 80)
    if template_text:
        return "template:" + template_text
    skills = _hist_parse_skills(skills_raw)
    if skills:
        return "skills:" + ",".join(skills)[:120]
    project = _hist_text(project_id, 80)
    if project:
        return "project:" + project
    return "unclassified"


def _hist_cause(outcome: Any, excerpt: Optional[str]) -> Optional[str]:
    """Classify a closed run into a failure cause — or None when it is not a failure.

    Reuses the /bots classifier so M4-DATA and /hist agree on every structured
    outcome; the card's ``blocked`` is that classifier's ``blocked_manual``.
    The free-text excerpt is a 400-char server-side read used only to pick a
    class (EOF-style deaths fill an otherwise ``unknown`` closed run); it is
    never returned and never stored. ``changes_requested``/``review_requested``
    are hand-offs, not failures.
    """
    if outcome in _HIST_SUCCESS_OUTCOMES or outcome in _HIST_HANDOFF_OUTCOMES:
        return None
    text = (excerpt or "").lower()
    failure = _classify_failure(outcome, excerpt)
    if failure in (None, "changes_requested"):
        return None
    if failure == "unknown" and any(needle in text for needle in _HIST_EOF_NEEDLES):
        return "crashed"
    return _HIST_CAUSE_BY_CLASS.get(failure, failure)


def _hist_run_context(row: Any, slug: str) -> Optional[dict[str, Any]]:
    """One run row reduced to the whitelisted aggregate fields.

    Returns None only when the run has no usable start timestamp. The run
    ``error`` column is deliberately NOT read here: the caller passes the
    bounded excerpt to the classifier and discards it.
    """
    started = _epoch_int(row["started_at"])
    if started is None:
        return None
    ended = _epoch_int(row["ended_at"])
    # A duration only feeds duration aggregates when it is plausible:
    # non-negative and not above a month (same bound as /bots). A corrupt
    # clock pair (ended far in the future) is invalid, not a duration.
    duration = None
    if ended is not None and ended >= started:
        candidate = ended - started
        if candidate <= _WORKED_DURATION_MAX_S:
            duration = candidate
    run_cap = row["run_max_runtime_seconds"]
    task_cap = row["task_max_runtime_seconds"]
    cap: Optional[int] = None
    cap_source: Optional[str] = None
    if isinstance(run_cap, int) and not isinstance(run_cap, bool) and run_cap > 0:
        cap, cap_source = run_cap, "run.max_runtime_seconds"
    elif isinstance(task_cap, int) and not isinstance(task_cap, bool) and task_cap > 0:
        cap, cap_source = task_cap, "task.max_runtime_seconds"
    raw_profile = row["profile"] if isinstance(row["profile"], str) and row["profile"].strip() else None
    profile = raw_profile or "unknown"
    override = row["model_override"]
    if isinstance(override, str) and override.strip():
        model = override.strip()[:_MODEL_MAX_LEN]
        model_source = "task_override"
    else:
        model, _provider = _profile_model(raw_profile)
        model = model[:_MODEL_MAX_LEN] if model else None
        model_source = "profile_config" if model else "unavailable"
    return {
        "run_id": row["run_id"],
        "board": slug,
        "task_id": _hist_text(row["task_id"], _HIST_ID_MAX_LEN) or "unknown",
        "profile": profile,
        "profile_raw": raw_profile,
        "status": row["status"] if isinstance(row["status"], str) and row["status"].strip() else "unknown",
        "outcome": row["outcome"] if isinstance(row["outcome"], str) and row["outcome"].strip() else None,
        "started_at": started,
        "ended_at": ended,
        "duration_s": duration,
        # A run is closed when the kernel wrote ended_at (the canonical
        # definition, same as kb.list_runs(include_active=False)).
        "running": ended is None,
        "cap_seconds": cap,
        "cap_source": cap_source,
        "model": model,
        "model_source": model_source,
        "task_type": _hist_task_type(row["workflow_template_id"], row["skills"], row["project_id"]),
        "title": _hist_text(row["title"], _HIST_TITLE_MAX_LEN),
        "has_task": row["task_row_id"] is not None,
        "heartbeat_at": (_epoch_int(row["run_last_heartbeat_at"])
                        or _epoch_int(row["task_last_heartbeat_at"])),
        "heartbeat_source": ("task_runs.last_heartbeat_at"
                             if _epoch_int(row["run_last_heartbeat_at"]) is not None
                             else ("task.last_heartbeat_at"
                                   if _epoch_int(row["task_last_heartbeat_at"]) is not None
                                   else None)),
    }


def _hist_percentile(values: list[int], q: float) -> Optional[float]:
    """Linear-interpolated percentile (numpy-style) over non-negative ints."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction, 1)


def _hist_timezone() -> tuple[str, int]:
    """The host's effective zone name and UTC offset in seconds — explicit in
    every payload so bucket labels are unambiguous."""
    now = datetime.now().astimezone()
    offset = int(now.utcoffset().total_seconds()) if now.utcoffset() is not None else 0
    return (now.tzname() or "UTC"), offset


def _hist_iso(timestamp: int, offset: int) -> str:
    """ISO-8601 with the effective UTC offset, second precision."""
    return datetime.fromtimestamp(timestamp, timezone(timedelta(seconds=offset))).isoformat(timespec="seconds")


def _hist_new_bucket() -> dict[str, Any]:
    """The per-profile accumulator (and the global one, which sums every profile)."""
    return {
        "runs": 0,
        "closed": 0,
        "running": 0,
        "invalid_durations": 0,
        "runs_without_task": 0,
        "runs_without_profile": 0,
        "durations": [],
        "outcomes": {},
        "causes": {},
        "cause_last": {},
        "types": {},
        "tasks": {},
        "signals": {},
        "series": {},
        "in_flight": [],
        "in_flight_truncated": 0,
        "comments": 0,
    }


def _hist_bucket_add(bucket: dict[str, Any], ctx: dict[str, Any],
                     excerpt: Optional[str], bucket_seconds: int, offset: int) -> None:
    """Fold one run into a bucket.

    Task/type counters count every attempt (running included); durations,
    closed/outcome totals and optimisation signals use closed runs only. The
    excerpt is used once for the class and never stored; no free-text field of
    any kind is retained.
    """
    bucket["runs"] += 1
    if not ctx["has_task"]:
        bucket["runs_without_task"] += 1
    if ctx["profile_raw"] is None:
        bucket["runs_without_profile"] += 1
    index = (ctx["started_at"] + offset) // bucket_seconds
    point = bucket["series"].setdefault(
        index, {"runs": 0, "closed": 0, "failures": 0, "worked_seconds": 0})
    point["runs"] += 1
    outcome = ctx["outcome"] or ctx["status"]
    duration = ctx["duration_s"]

    # Task/type counters count every attempt (running included); durations
    # are appended only for closed runs, so a running attempt never skews
    # totals/medians/types while the closed/outcome/cause counts stay intact.
    type_entry = bucket["types"].setdefault(
        ctx["task_type"], {"runs": 0, "durations": [], "outcomes": {}})
    type_entry["runs"] += 1
    type_entry["outcomes"][outcome] = type_entry["outcomes"].get(outcome, 0) + 1
    if duration is not None:
        type_entry["durations"].append(duration)

    task_key = (ctx["board"], ctx["task_id"])
    task = bucket["tasks"].get(task_key)
    if task is None:
        task = {"board": ctx["board"], "task_id": ctx["task_id"], "title": ctx["title"],
                "profile": ctx["profile"], "runs": 0, "durations": [], "outcomes": {},
                "total_worked_seconds": 0, "last_started_at": None,
                "last_ended_at": None, "profiles": set()}
        bucket["tasks"][task_key] = task
    task["runs"] += 1
    task["profiles"].add(ctx["profile"])
    task["outcomes"][outcome] = task["outcomes"].get(outcome, 0) + 1
    if duration is not None:
        task["durations"].append(duration)
        task["total_worked_seconds"] += duration
    if ctx["started_at"] >= (task["last_started_at"] or 0):
        task["last_started_at"] = ctx["started_at"]
    if ctx["ended_at"] is not None and ctx["ended_at"] >= (task["last_ended_at"] or 0):
        task["last_ended_at"] = ctx["ended_at"]

    if ctx["running"]:
        bucket["running"] += 1
        if len(bucket["in_flight"]) < _HIST_IN_FLIGHT_KEPT:
            bucket["in_flight"].append({
                "task_id": ctx["task_id"], "board": ctx["board"],
                "profile": ctx["profile"], "started_at": ctx["started_at"],
                "heartbeat_at": ctx["heartbeat_at"],
                "heartbeat_source": ctx["heartbeat_source"],
                "max_runtime_seconds": ctx["cap_seconds"],
            })
        else:
            bucket["in_flight_truncated"] += 1
        return

    bucket["closed"] += 1
    if duration is None:
        bucket["invalid_durations"] += 1
    else:
        bucket["durations"].append(duration)
        point["worked_seconds"] += duration
    bucket["outcomes"][outcome] = bucket["outcomes"].get(outcome, 0) + 1
    cause = _hist_cause(ctx["outcome"], excerpt)
    if cause is not None:
        point["failures"] += 1
        bucket["causes"][cause] = bucket["causes"].get(cause, 0) + 1
        ended_at = ctx["ended_at"] or 0
        previous = bucket["cause_last"].get(cause)
        if previous is None or ended_at >= previous["ended_at"]:
            bucket["cause_last"][cause] = {
                "task_id": ctx["task_id"],
                "board": ctx["board"],
                "profile": ctx["profile"],
                "outcome": ctx["outcome"] or ctx["status"],
                "ended_at": ctx["ended_at"],
                "ended_at_iso": _hist_iso(ctx["ended_at"], offset) if ctx["ended_at"] else None,
                "duration_s": duration,
            }
    signal_key = (ctx["profile"], ctx["model"])
    signal = bucket["signals"].get(signal_key)
    if signal is None:
        signal = {"closed": 0, "timeouts": 0, "durations": [], "caps": [],
                  "cap_sources": set(), "model_source": ctx["model_source"]}
        bucket["signals"][signal_key] = signal
    signal["closed"] += 1
    if duration is not None:
        signal["durations"].append(duration)
    if ctx["cap_seconds"] is not None:
        signal["caps"].append(ctx["cap_seconds"])
        if ctx["cap_source"]:
            signal["cap_sources"].add(ctx["cap_source"])
    if cause == "wall_clock_timeout":
        signal["timeouts"] += 1


def _hist_latest_heartbeat_event(conn, task_id: str) -> Optional[int]:
    """Fallback heartbeat time from the latest kind='heartbeat' event.

    Only the timestamp is read (the payload is never touched); None when the
    task has no such event, in which case the caller reports "unknown".
    """
    try:
        row = conn.execute(_HEARTBEAT_EVENT_SQL, (task_id,)).fetchone()
    except Exception:  # health: allow BLE001 — an unreadable event must not fail the aggregate
        return None
    return _epoch_int(row["created_at"]) if row is not None else None


def _hist_read_board(conn, slug: str, window_start: int, window_end: int,
                     cap: int, bucket_seconds: int, offset: int,
                     global_bucket: dict[str, Any],
                     profile_buckets: dict[str, dict[str, Any]],
                     ) -> tuple[dict[str, int], tuple, bool]:
    """Aggregate one board over the exact window.

    Returns ``(per_board_summary, content_signature, truncated)``. A single
    whitelisted-columns query feeds the accumulators; the run ``error``
    excerpt is sliced to 400 chars here and used only by the classifier. The
    board is never partially aggregated: when the row cap is reached the call
    reports ``truncated`` and the caller skips the board outright.
    """
    rows = conn.execute(_HIST_RUN_SQL, (window_start, window_end, cap + 1)).fetchall()
    truncated = len(rows) > cap
    if truncated:
        return {"runs": 0, "closed_runs": 0, "running_runs": 0,
                "worked_seconds_total": 0, "comments": 0, "comments_ok": True}, tuple(), True
    fingerprint = []
    summary = {"runs": 0, "closed_runs": 0, "running_runs": 0,
               "worked_seconds_total": 0, "comments": 0, "comments_ok": True}
    by_profile: dict[str, dict[str, int]] = {}
    for row in rows:
        ctx = _hist_run_context(row, slug)
        if ctx is None:
            continue
        excerpt = row["error_excerpt"] if isinstance(row["error_excerpt"], str) else None
        if ctx["running"] and ctx["heartbeat_at"] is None:
            # Canonical heartbeat columns are NULL: fall back to the kernel's
            # own 'heartbeat' event timestamp. Still None ⇒ the aggregate
            # reports the heartbeat as unknown, never as fresh.
            event_ts = _hist_latest_heartbeat_event(conn, ctx["task_id"])
            if event_ts is not None:
                ctx["heartbeat_at"] = event_ts
                ctx["heartbeat_source"] = "task_events:heartbeat"
        _hist_bucket_add(global_bucket, ctx, excerpt, bucket_seconds, offset)
        profile_bucket = profile_buckets.setdefault(ctx["profile"], _hist_new_bucket())
        _hist_bucket_add(profile_bucket, ctx, excerpt, bucket_seconds, offset)
        profile_counts = by_profile.setdefault(ctx["profile"], {
            "runs": 0, "closed_runs": 0, "running_runs": 0,
            "worked_seconds_total": 0, "comments": 0})
        profile_counts["runs"] += 1
        if ctx["running"]:
            summary["running_runs"] += 1
            profile_counts["running_runs"] += 1
        else:
            summary["closed_runs"] += 1
            profile_counts["closed_runs"] += 1
            if ctx["duration_s"] is not None:
                summary["worked_seconds_total"] += ctx["duration_s"]
                profile_counts["worked_seconds_total"] += ctx["duration_s"]
        summary["runs"] += 1
        fingerprint.append((ctx["task_id"], ctx["profile"], ctx["status"],
                            ctx["outcome"] or "", ctx["started_at"],
                            ctx["ended_at"] or 0))
    try:
        for row in conn.execute(_HIST_COMMENTS_SQL, (window_start, window_end,
                                                    window_start, window_end)):
            profile = row["profile"] if isinstance(row["profile"], str) and row["profile"].strip() else "unknown"
            profile_bucket = profile_buckets.setdefault(profile, _hist_new_bucket())
            profile_bucket["comments"] += int(row["n"] or 0)
            global_bucket["comments"] += int(row["n"] or 0)
            summary["comments"] += int(row["n"] or 0)
            by_profile.setdefault(profile, {
                "runs": 0, "closed_runs": 0, "running_runs": 0,
                "worked_seconds_total": 0, "comments": 0,
            })["comments"] += int(row["n"] or 0)
    except Exception:  # health: allow BLE001 — comments are not essential to the aggregates
        summary["comments_ok"] = False
    summary["by_profile"] = by_profile
    return summary, tuple(sorted(fingerprint)), False


def _hist_history_signals(bucket: dict[str, Any]) -> dict[str, Any]:
    """Machine-readable optimisation signals computed from closed runs only.

    ``repeated_timeouts`` groups runs by (profile, model) and keeps those with
    at least one wall-clock timeout; ``median_vs_cap`` compares the median run
    duration with the median cap when a cap exists. A profile/model with no
    cap is absent from ``median_vs_cap`` (never a fabricated ratio).
    """
    timeouts: list[dict[str, Any]] = []
    caps: list[dict[str, Any]] = []
    for (profile, model), signal in bucket["signals"].items():
        if signal["timeouts"]:
            timeouts.append({
                "profile": profile,
                "model": model,
                "model_source": signal["model_source"],
                "timeouts": signal["timeouts"],
                "closed_runs": signal["closed"],
                "timeout_rate": round(signal["timeouts"] / signal["closed"], 4)
                                if signal["closed"] else 0.0,
                "repeated": signal["timeouts"] >= 2,
            })
        if signal["durations"] and signal["caps"]:
            median_duration = _median_int(signal["durations"])
            median_cap = _median_int(signal["caps"])
            caps.append({
                "profile": profile,
                "model": model,
                "model_source": signal["model_source"],
                "median_seconds": median_duration,
                "cap_seconds": median_cap,
                "cap_sources": sorted(signal["cap_sources"]),
                "headroom_ratio": round(median_duration / median_cap, 3)
                                 if median_cap else None,
                "runs": signal["closed"],
                "runs_with_cap": len(signal["caps"]),
            })
    timeouts.sort(key=lambda row: (-row["timeouts"], -row["timeout_rate"],
                                  row["profile"], row["model"] or ""))
    caps.sort(key=lambda row: (-(row["headroom_ratio"] or 0), -row["median_seconds"],
                              row["profile"], row["model"] or ""))
    return {"repeated_timeouts": timeouts[:10], "median_vs_cap": caps[:20]}


def _hist_series_points(bucket: dict[str, Any], window_start: int, window_end: int,
                       bucket_seconds: int, offset: int) -> list[dict[str, Any]]:
    """Zero-filled buckets covering the exact window (bucket-aligned)."""
    first = (window_start + offset) // bucket_seconds
    last = (window_end - 1 + offset) // bucket_seconds
    points: list[dict[str, Any]] = []
    for index in range(first, last + 1):
        point = bucket["series"].get(index) or {}
        label = index * bucket_seconds - offset
        points.append({
            "bucket_start": label,
            "bucket_start_iso": _hist_iso(label, offset),
            "runs": int(point.get("runs") or 0),
            "closed_runs": int(point.get("closed") or 0),
            "failures": int(point.get("failures") or 0),
            "worked_seconds": int(point.get("worked_seconds") or 0),
        })
    return points


def _hist_task_entry(task: dict[str, Any]) -> dict[str, Any]:
    durations = task["durations"]
    return {
        "board": task["board"],
        "task_id": task["task_id"],
        "title": task["title"],
        "profile": task["profile"],
        "profiles_count": len(task["profiles"]),
        "runs": task["runs"],
        "total_worked_seconds": task["total_worked_seconds"],
        "worked_seconds_median": _median_int(durations),
        "outcomes": dict(sorted(task["outcomes"].items())),
        "last_ended_at": task["last_ended_at"],
    }


def _hist_finalize(bucket: dict[str, Any], *, now: int, window_start: int,
                   window_end: int, bucket_seconds: int, offset: int,
                   top_n: int, include_series: bool,
                   include_top: bool) -> dict[str, Any]:
    """Turn one accumulator into the whitelisted aggregate block."""
    durations = bucket["durations"]
    closed = bucket["closed"]
    total_worked = sum(durations)
    mean = round(total_worked / len(durations), 1) if durations else None
    median = _median_int(durations)
    causes = [
        {
            "cause": cause,
            "count": count,
            "share": round(count / closed, 4) if closed else 0.0,
            "failure_share": (round(count / sum(bucket["causes"].values()), 4)
                              if bucket["causes"] else 0.0),
            "last": bucket["cause_last"].get(cause),
        }
        for cause, count in sorted(bucket["causes"].items(),
                                  key=lambda item: (-item[1], item[0]))
    ]
    task_types: dict[str, Any] = {}
    for type_name, entry in bucket["types"].items():
        type_durations = entry["durations"]
        task_types[type_name] = {
            "runs": entry["runs"],
            "worked_seconds_total": sum(type_durations),
            "worked_seconds_mean": (round(sum(type_durations) / len(type_durations), 1)
                                    if type_durations else None),
            "worked_seconds_median": _median_int(type_durations),
            "outcomes": dict(sorted(entry["outcomes"].items())),
        }
    tasks = [_hist_task_entry(task) for task in bucket["tasks"].values()]
    longest = sorted(tasks, key=lambda row: (-row["total_worked_seconds"], -row["runs"],
                                           row["task_id"]))[:top_n]
    repeated = sorted((row for row in tasks if row["runs"] > 1),
                      key=lambda row: (-row["runs"], -row["total_worked_seconds"],
                                       row["task_id"]))[:top_n]
    in_flight_items: list[dict[str, Any]] = []
    heartbeat_unknown = 0
    for entry in bucket["in_flight"]:
        if entry["heartbeat_at"] is None:
            heartbeat_unknown += 1
            continue
        age = max(0, now - entry["heartbeat_at"])
        if age > _HIST_STALE_HEARTBEAT_S:
            in_flight_items.append({
                "profile": entry["profile"],
                "task_id": entry["task_id"],
                "board": entry["board"],
                "heartbeat_age_s": age,
                "elapsed_s": max(0, now - entry["started_at"]),
                "max_runtime_seconds": entry["max_runtime_seconds"],
                "heartbeat_source": entry["heartbeat_source"],
            })
    in_flight_items.sort(key=lambda row: (-row["heartbeat_age_s"], row["task_id"]))
    block: dict[str, Any] = {
        "totals": {
            "runs": bucket["runs"],
            "closed_runs": closed,
            "running_runs": bucket["running"],
            "worked_seconds_total": total_worked,
            "worked_seconds_mean": mean,
            "worked_seconds_median": median,
            "worked_seconds_p90": _hist_percentile(durations, 0.90),
            "worked_seconds_p95": _hist_percentile(durations, 0.95),
            "success_rate": round(bucket["outcomes"].get("completed", 0) / closed, 4)
                            if closed else None,
            "failure_rate": round(sum(bucket["causes"].values()) / closed, 4)
                            if closed else None,
            "handoff_rate": (round(sum(bucket["outcomes"].get(key, 0) for key in _HIST_HANDOFF_OUTCOMES)
                                / closed, 4) if closed else None),
            "invalid_durations": bucket["invalid_durations"],
            "runs_without_task": bucket["runs_without_task"],
            "runs_without_profile": bucket["runs_without_profile"],
            "comments_count": bucket["comments"],
        },
        "outcome_counts": dict(sorted(bucket["outcomes"].items())),
        "failure_causes": causes,
        "cause_taxonomy": list(_HIST_CAUSES),
        "optimization_signals": {
            **_hist_history_signals(bucket),
            "heartbeat_stale": {
                "scope": "current_runs_in_window",
                "stale_after_s": _HIST_STALE_HEARTBEAT_S,
                "items": in_flight_items[:20],
                "unknown_heartbeat": heartbeat_unknown,
                "truncated": bucket["in_flight_truncated"] > 0,
            },
        },
    }
    if task_types:
        block["avg_duration_by_task_type"] = task_types
    if include_series:
        block["time_series"] = {
            "bucket": "hour" if bucket_seconds == 3600 else "day",
            "bucket_seconds": bucket_seconds,
            "points": _hist_series_points(bucket, window_start, window_end,
                                         bucket_seconds, offset),
        }
    if include_top:
        block["top"] = {"longest_tasks": longest, "repeated_tasks": repeated}
    return block


def _hist_now() -> int:
    """Injectable clock (tests patch this) — seconds since epoch."""
    return int(time.time())


def _hist_bucket_plan(window: str, bucket: Optional[str]) -> tuple[str, int]:
    """Resolve the bucket and its point count, or raise 422.

    24h is hourly only (a daily bucket would collapse it to one partial day);
    30d is daily only (hourly would exceed the 168-point cap).
    """
    bucket_name = bucket or ("hour" if window in ("24h", "7d") else "day")
    if window == "24h" and bucket_name == "day":
        raise HTTPException(
            status_code=422,
            detail="bucket=day over a 24h window would produce a single partial day; use bucket=hour")
    points = _HIST_WINDOWS[window] // _HIST_BUCKET_SECONDS[bucket_name]
    if points > _HIST_BUCKET_POINTS_MAX:
        raise HTTPException(
            status_code=422,
            detail=f"bucket {bucket_name!r} over a {window} window would produce "
                   f"{points} points (max {_HIST_BUCKET_POINTS_MAX}); use bucket=day")
    return bucket_name, points


def _hist_collect(window: str, bucket_name: str, now: int,
                  offset: int) -> dict[str, Any]:
    """Read every non-archived board once and accumulate global + per-profile."""
    bucket_seconds = _HIST_BUCKET_SECONDS[bucket_name]
    window_seconds = _HIST_WINDOWS[window]
    # The window ends at the first local bucket boundary at or after `now`, so no
    # recent run can fall outside it; window_start = window_end - window_seconds
    # is then a bucket boundary too (window_seconds is a multiple of the bucket),
    # which is what makes the series exactly window_seconds / bucket points.
    local_now = now + offset
    window_end = ((local_now + bucket_seconds - 1) // bucket_seconds) * bucket_seconds - offset
    window_start = window_end - window_seconds
    global_bucket = _hist_new_bucket()
    profile_buckets: dict[str, dict[str, Any]] = {}
    per_board: list[dict[str, Any]] = []
    boards_read: list[str] = []
    skipped: list[dict[str, str]] = []
    signatures: dict[str, tuple] = {}
    deadline = time.monotonic() + _HIST_READ_DEADLINE_S
    for meta in sorted(kb.list_boards(include_archived=False),
                       key=lambda m: (m.get("slug") or kb.DEFAULT_BOARD).lower()):
        slug = meta.get("slug") or kb.DEFAULT_BOARD
        if time.monotonic() > deadline:
            skipped.append({"slug": slug, "detail": "skipped: read deadline reached"})
            continue
        try:
            with kbc.connect_closing(board=slug) as conn:
                summary, signature, truncated = _hist_read_board(
                    conn, slug, window_start, window_end, _HIST_MAX_RUNS_PER_BOARD,
                    bucket_seconds, offset, global_bucket, profile_buckets)
            if truncated:
                skipped.append({"slug": slug,
                                "detail": f"skipped: more than {_HIST_MAX_RUNS_PER_BOARD} runs in window"})
                continue
            signatures[slug] = signature
            boards_read.append(slug)
            per_board.append({
                "slug": slug,
                "runs": summary["runs"],
                "closed_runs": summary["closed_runs"],
                "running_runs": summary["running_runs"],
                "worked_seconds_total": summary["worked_seconds_total"],
                "comments": summary["comments"],
                "comments_ok": summary["comments_ok"],
                "by_profile": summary["by_profile"],
            })
        except Exception as exc:  # health: allow BLE001 — one board must not fail the aggregate
            skipped.append({"slug": slug, "detail": _short_error(exc)})
    groups: dict[tuple, list[str]] = {}
    for slug, signature in signatures.items():
        groups.setdefault(signature, []).append(slug)
    duplicated = [slugs for slugs in groups.values() if len(slugs) > 1]
    return {
        "window": window,
        "bucket": bucket_name,
        "bucket_seconds": bucket_seconds,
        "window_seconds": window_seconds,
        "window_start": window_start,
        "window_end": window_end,
        "now": now,
        "offset": offset,
        "global": global_bucket,
        "profiles": profile_buckets,
        "per_board": per_board,
        "boards_read": boards_read,
        "skipped": skipped,
        "duplicate_content": bool(duplicated),
        "duplicate_groups": duplicated,
    }


def _hist_data_quality(collected: dict[str, Any]) -> dict[str, Any]:
    """Provenance and honesty block: what was read, what was skipped, what is
    structurally unavailable, and how runs were attributed."""
    duplicate_note = None
    if collected["duplicate_content"]:
        slugs = [slug for group in collected["duplicate_groups"] for slug in group]
        duplicate_note = (f"{len(slugs)} boards share identical run content; "
                         f"global aggregates sum per board, so mirrored "
                         f"boards are counted per board")
    return {
        "boards_total": len(collected["boards_read"]) + len(collected["skipped"]),
        "boards_read": collected["boards_read"],
        "boards_skipped": collected["skipped"],
        "per_board": collected["per_board"],
        "duplicate_content": collected["duplicate_content"],
        "duplicate_note": duplicate_note,
        "runs_read": sum(board["runs"] for board in collected["per_board"]),
        "comments_complete": all(board.get("comments_ok", True)
                                for board in collected["per_board"]),
        "attribution": "a run belongs to the window containing its started_at; only closed runs (ended_at set) contribute durations; buckets are attributed by run start",
        "window_alignment": "bucket-aligned: window_end is the first local bucket boundary at or after generated_at and window_start = window_end - window_seconds, so the window is exactly window_seconds, starts on a bucket boundary, and never drops a recent run (it may begin up to one bucket after generated_at - window_seconds)",
        "unavailable_signals": {
            "provider_fallback_frequency": ("no per-run provider/fallback column exists; "
                                            "profile→provider is static config, not a fallback trace — "
                                            "the signal is omitted, never invented"),
        },
        "generated_from": ("task_runs + tasks (whitelisted columns) + task_comments counts + "
                          "task_events kind='heartbeat' timestamps only; no logs, no tool args, "
                          "no metadata/summary/body/error text forwarded"),
    }


@router.get("/hist")
def get_hist_endpoint(
    window: Literal["24h", "7d", "30d"] = Query("7d"),
    scope: Literal["global", "profile"] = Query("global"),
    profile: Optional[str] = Query(None),
    bucket: Optional[Literal["hour", "day"]] = Query(None),
    top_n: int = Query(5, ge=1, le=_HIST_TOP_N_MAX),
):
    """Whitelisted historical aggregates over every non-archived board.

    ``window`` is one of 24h/7d/30d, ``scope`` is ``global`` or ``profile``
    (the latter requires ``profile``). ``bucket`` defaults to hourly for
    24h/7d and daily for 30d, and is capped at 168 points. Only whitelisted
    fields leave this function: no run error text, no summary, no metadata,
    no task body, no tool arguments, no secrets. Read-only: one bounded
    query per board, a per-board deadline, and an explicit per-board skip
    when the row cap is reached. Windows and the timezone are echoed in the
    payload (``generated_at``, ``window``, ``window_start/end``, ``timezone``,
    ``utc_offset_seconds``).
    """
    if scope == "profile" and not (profile and profile.strip()):
        raise HTTPException(status_code=400,
                            detail="scope=profile requires a non-empty 'profile' parameter")
    bucket_name, _points = _hist_bucket_plan(window, bucket)
    tz_name, offset = _hist_timezone()
    now = _hist_now()
    collected = _hist_collect(window, bucket_name, now, offset)
    if scope == "profile":
        wanted = profile.strip()
        selected = collected["profiles"].get(wanted)
        if selected is None:
            selected = _hist_new_bucket()  # honest empty block, not an invented one
        block = _hist_finalize(selected, now=now, window_start=collected["window_start"],
                               window_end=collected["window_end"],
                               bucket_seconds=collected["bucket_seconds"],
                               offset=offset, top_n=top_n, include_series=True,
                               include_top=True)
    else:
        block = _hist_finalize(collected["global"], now=now,
                               window_start=collected["window_start"],
                               window_end=collected["window_end"],
                               bucket_seconds=collected["bucket_seconds"],
                               offset=offset, top_n=top_n, include_series=True,
                               include_top=True)
    block["generated_at"] = _hist_iso(now, offset)
    block["generated_at_epoch"] = now
    block["window"] = window
    block["window_seconds"] = collected["window_seconds"]
    block["window_start"] = collected["window_start"]
    block["window_end"] = collected["window_end"]
    block["timezone"] = tz_name
    block["utc_offset_seconds"] = offset
    block["bucket"] = bucket_name
    block["scope"] = scope
    block["profile"] = profile.strip() if (scope == "profile" and profile) else None
    block["data_quality"] = _hist_data_quality(collected)
    if scope == "profile":
        block["data_quality"]["profiles_in_window"] = len(collected["profiles"])
        # per_board is scoped to the requested profile, never a global total
        wanted = profile.strip()
        zeros = {"runs": 0, "closed_runs": 0, "running_runs": 0,
                 "worked_seconds_total": 0, "comments": 0}
        block["data_quality"]["per_board"] = [
            {"slug": board["slug"],
             **{key: board["by_profile"].get(wanted, zeros).get(key, 0)
                for key in ("runs", "closed_runs", "running_runs",
                            "worked_seconds_total", "comments")}}
            for board in collected["per_board"]
        ]
    return block


@router.get("/hist/profiles")
def get_hist_profiles_endpoint(
    window: Literal["24h", "7d", "30d"] = Query("7d"),
    bucket: Optional[Literal["hour", "day"]] = Query(None),
):
    """Compact per-profile table for a window (no series/top lists).

    Profiles with no run in the window are absent — use ``GET /hist?scope=profile&profile=X``
    for an explicit empty block (zeroed totals, null medians) rather than a
    fabricated profile.
    """
    bucket_name, _points = _hist_bucket_plan(window, bucket)
    tz_name, offset = _hist_timezone()
    now = _hist_now()
    collected = _hist_collect(window, bucket_name, now, offset)
    profiles = []
    for name in sorted(collected["profiles"], key=lambda n: (-collected["profiles"][n]["runs"], n)):
        bucket = collected["profiles"][name]
        durations = bucket["durations"]
        closed = bucket["closed"]
        top_cause = None
        if bucket["causes"]:
            top_cause = min(bucket["causes"].items(), key=lambda item: (-item[1], item[0]))[0]
        profiles.append({
            "profile": name,
            "runs": bucket["runs"],
            "closed_runs": closed,
            "running_runs": bucket["running"],
            "worked_seconds_total": sum(durations),
            "worked_seconds_median": _median_int(durations),
            "success_rate": round(bucket["outcomes"].get("completed", 0) / closed, 4)
                            if closed else None,
            "failure_rate": round(sum(bucket["causes"].values()) / closed, 4)
                            if closed else None,
            "top_failure_cause": top_cause,
            "comments_count": bucket["comments"],
        })
    return {
        "generated_at": _hist_iso(now, offset),
        "generated_at_epoch": now,
        "window": window,
        "window_seconds": collected["window_seconds"],
        "window_start": collected["window_start"],
        "window_end": collected["window_end"],
        "timezone": tz_name,
        "utc_offset_seconds": offset,
        "bucket": bucket_name,
        "profiles": profiles,
        "data_quality": _hist_data_quality(collected),
    }


# --- v1.4 — GET /ro-inbox : the read-only "À décider" queue across all boards ----
#
# Contract (RO-INBOX-AUDIT comment 218, framed for v1 by the orchestrator):
# ONE live GET that lists only the tasks actually waiting on a human, across
# every non-archived board, classified from STRUCTURED columns only (the
# dispatcher's ``block_kind``, the card's lane, a live ``scheduled_until``),
# with a strict field whitelist and per-board error isolation. NO write
# endpoint ships in v1: the audit's guarded "answer then unblock" action is
# deferred to a reviewed v2 — ``recommended_action`` names it, nothing
# performs it.
#
# Classification never reads free text: a blocked card whose ``block_kind`` is
# NULL lands in the explicit ``other`` bucket instead of being guessed from its
# body or its comments (measured 2026-12-14: a substring cascade over the whole
# card history misclassified 1 live candidate out of 4, and ``capability`` /
# ``arbitrage`` / ``headless`` appear in 29 / 28 / 21 live cards).
#
# Never emitted: tasks.body/result, task_comments.body, task_events.payload,
# task_runs.error/summary, any metadata blob. ``task_runs.error`` is read
# server-side as a bounded excerpt only to pick the sanitised failure_class.

_INBOX_TITLE_MAX_LEN = 90          # audit: bounded one-line title
_INBOX_READ_DEADLINE_S = 20.0      # same spirit as /bots (30s) and /hist (20s)
_INBOX_MAX_CANDIDATES_PER_BOARD = 200   # skip the board, never aggregate partially
_INBOX_ERROR_EXCERPT_LEN = 400     # same bound as the /bots & /hist classifiers
_INBOX_IMPACT_MAX_NODES = 200      # descendant-closure cap (real graphs are ≪)

_INBOX_CLOSED_STATUSES = frozenset({"done", "archived"})

# The audit's taxonomy, in ranking-tier order, plus the explicit ``other``
# bucket for a blocked card the dispatcher did not classify.
_INBOX_REASON_KINDS = (
    "needs_answer", "needs_decision", "needs_review",
    "external_wait", "stale_or_duplicate", "technical_blocked", "other",
)
_INBOX_TIER = {kind: rank for rank, kind in enumerate(_INBOX_REASON_KINDS)}
_INBOX_LABEL_FR = {
    "needs_answer": "à répondre",
    "needs_decision": "à décider",
    "needs_review": "à relire",
    "external_wait": "Attente externe",
    "stale_or_duplicate": "Obsolète ou doublon",
    "technical_blocked": "Blocage technique",
    "other": "Autres",
}
# Closed enum. v1 performs NONE of these — they name what a reviewed v2 (or the
# human, by opening the native card) would do.
_INBOX_RECOMMENDED = {
    "needs_answer": "comment_then_unblock_v2",
    "needs_decision": "comment_only_v2",
    "needs_review": "open_card",
    "external_wait": "wait_external",
    "stale_or_duplicate": "close_via_orchestrator",
    "technical_blocked": "open_card_monitor",
    "other": "open_card",
}
# The dispatcher's ``block_kind`` vocabulary -> the queue's reason tier.
_INBOX_REASON_BY_BLOCK_KIND = {
    "needs_input": "needs_answer",
    "capability": "needs_decision",
    "dependency": "technical_blocked",
    "transient": "technical_blocked",
}


class _InboxBoardTooLarge(Exception):
    """A board above the candidate cap is skipped whole, never read partially."""


def _inbox_now() -> int:
    """Injectable clock (tests patch this) — seconds since epoch."""
    return int(time.time())


def _inbox_title(value: Any) -> Optional[str]:
    """Bounded one-line title (audit cap: 90 chars) — case preserved."""
    if isinstance(value, str) and value.strip():
        return " ".join(value.split())[:_INBOX_TITLE_MAX_LEN]
    return None


def _inbox_block_kind(task: Any) -> Optional[str]:
    """The card's ``block_kind`` when it is one of the kernel's known kinds."""
    kind = getattr(task, "block_kind", None)
    return kind if isinstance(kind, str) and kind in kb.VALID_BLOCK_KINDS else None


def _inbox_reason(task: Any, now: int) -> Optional[str]:
    """The item's reason tier, from structured columns only (fail-closed).

    - a ``scheduled`` card with a live deadline waits on the outside world
      (``external_wait``); an overdue park or one with no deadline is a
      technical anomaly, never a human wait;
    - the ``review`` lane is a review;
    - a block maps from its ``block_kind``: needs_input -> needs_answer,
      capability -> needs_decision, dependency/transient -> technical_blocked;
    - a blocked card with no block_kind lands in the explicit ``other`` bucket;
    - any other status is not a queue candidate (None).
    """
    status = task.status
    if status == "scheduled":
        due = _epoch_int(task.scheduled_until)
        if due is not None and due > now:
            return "external_wait"
        return "technical_blocked" if due is not None else "other"
    if status == "review":
        return "needs_review"
    if status == "blocked":
        return _INBOX_REASON_BY_BLOCK_KIND.get(_inbox_block_kind(task), "other")
    if status == "triage":
        kind = _inbox_block_kind(task)
        if kind == "needs_input":
            return "needs_answer"
        if kind == "capability":
            return "needs_decision"
        return None
    return None


def _inbox_is_candidate(task: Any, now: int) -> bool:
    """Queue candidates: every blocked card, the review lane, every parked
    ``scheduled`` card, and a triage card the dispatcher tagged needs_input or
    capability. Todo cards are excluded by design: their open parents are the
    kernel's own dependency gating, not a human wait."""
    if task.status in ("blocked", "review", "scheduled"):
        return True
    return task.status == "triage" and _inbox_block_kind(task) in ("needs_input", "capability")


def _inbox_impact(root: str, children_map: dict[str, list[str]],
                  statuses: dict[str, str]) -> int:
    """Open descendants (transitively, via task_links) — bounded BFS; a child
    whose row is unreadable counts as open (fail-closed, never optimistic)."""
    seen = {root}
    queue = [root]
    count = 0
    while queue and len(seen) < _INBOX_IMPACT_MAX_NODES:
        current = queue.pop(0)
        for child in children_map.get(current, ()):
            if child in seen:
                continue
            seen.add(child)
            status = statuses.get(child)
            if status is None or status not in _INBOX_CLOSED_STATUSES:
                count += 1
            queue.append(child)
    return count


def _inbox_item(conn, task: Any, slug: str, now: int,
                statuses: dict[str, str],
                parents_map: dict[str, list[str]],
                children_map: dict[str, list[str]]) -> Optional[dict[str, Any]]:
    """One classified candidate, or None when it is not a queue item.

    Classification is structured-only (``_inbox_reason``); no body, comment or
    event payload is read. ``task_runs.error`` is read as a bounded excerpt
    purely to pick the sanitised ``failure_class`` — the excerpt never leaves
    this function.
    """
    tid = task.id
    sources = ["tasks"]

    blocked_event = conn.execute(
        "SELECT created_at FROM task_events"
        " WHERE task_id = ? AND kind = 'blocked' ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
    if blocked_event is not None:
        sources.append("task_events:blocked")

    run = conn.execute(
        "SELECT outcome, status, ended_at, substr(error, 1, ?) AS error_excerpt FROM task_runs"
        " WHERE task_id = ? ORDER BY id DESC LIMIT 1",
        (_INBOX_ERROR_EXCERPT_LEN, tid)).fetchone()
    error_excerpt = ""
    if run is not None:
        sources.append("task_runs")
        if isinstance(run["error_excerpt"], str) and run["error_excerpt"].strip():
            error_excerpt = run["error_excerpt"]

    block_kind = _inbox_block_kind(task)
    reason_kind = _inbox_reason(task, now)
    if reason_kind is None:
        return None  # not a queue candidate: never guessed into a needs_* kind

    parents = parents_map.get(tid, [])
    parent_status = [statuses.get(parent_id) for parent_id in parents]
    parents_open = sum(1 for status in parent_status
                       if status is None or status not in _INBOX_CLOSED_STATUSES)
    impact = _inbox_impact(tid, children_map, statuses)
    if parents or children_map.get(tid):
        sources.append("task_links")

    next_due = _epoch_int(task.scheduled_until)
    if next_due is not None:
        sources.append("tasks.scheduled_until")

    waiting_since = _epoch_int(blocked_event["created_at"]) if blocked_event is not None else None
    if waiting_since is None and task.status == "review":
        review_event = conn.execute(
            "SELECT created_at FROM task_events"
            " WHERE task_id = ? AND kind = 'review_requested' ORDER BY id DESC LIMIT 1",
            (tid,)).fetchone()
        if review_event is not None:
            sources.append("task_events:review_requested")
            waiting_since = _epoch_int(review_event["created_at"])
    if waiting_since is None and task.status == "scheduled":
        waiting_since = next_due
    if waiting_since is None:
        waiting_since = _epoch_int(task.started_at) or _epoch_int(task.created_at)

    last_activity = conn.execute(
        "SELECT MAX(ts) AS m FROM ("
        " SELECT created_at AS ts FROM task_events WHERE task_id = ?"
        " UNION ALL SELECT created_at FROM task_comments WHERE task_id = ?"
        " UNION ALL SELECT started_at FROM task_runs WHERE task_id = ?"
        " UNION ALL SELECT ended_at FROM task_runs WHERE task_id = ?)",
        (tid, tid, tid, tid)).fetchone()
    last_activity_at = _epoch_int(last_activity["m"]) if last_activity is not None else None
    if last_activity_at is None:
        last_activity_at = waiting_since

    actionable = reason_kind in ("needs_answer", "needs_decision", "needs_review") \
        and parents_open == 0
    failure_class = _classify_failure(run["outcome"], error_excerpt) if run is not None else None

    return {
        "board": slug,
        "id": tid,
        "title": _inbox_title(task.title),
        "assignee": task.assignee if isinstance(task.assignee, str) else None,
        "status": task.status,
        "priority": int(task.priority) if isinstance(task.priority, int) else 0,
        "reason_kind": reason_kind,
        "reason_label_fr": _INBOX_LABEL_FR[reason_kind],
        "recommended_action": (_INBOX_RECOMMENDED[reason_kind] if actionable
                               else "open_card"),
        "actionable": actionable,
        "tier": _INBOX_TIER[reason_kind],
        "waiting_since": waiting_since,
        "waiting_age_s": max(0, now - waiting_since) if waiting_since is not None else None,
        "last_activity_at": last_activity_at,
        "parents_open": parents_open,
        "parents_total": len(parents),
        "impact_children": impact,
        "next_due": next_due,
        "failure_class": failure_class if failure_class in _FAILURE_CLASSES else None,
        "block_kind": block_kind,
        "sources_used": sources,
    }


def _inbox_read_board(conn, slug: str, now: int) -> list[dict[str, Any]]:
    """All classified candidates of one board (caller owns the connection).

    Raises ``_InboxBoardTooLarge`` when the candidate cap is exceeded: the
    board is then skipped whole and reported, never partially aggregated.
    """
    tasks = kb.list_tasks(conn)
    statuses = {task.id: task.status for task in tasks}
    parents_map: dict[str, list[str]] = {}
    children_map: dict[str, list[str]] = {}
    for row in conn.execute("SELECT parent_id, child_id FROM task_links").fetchall():
        parents_map.setdefault(row["child_id"], []).append(row["parent_id"])
        children_map.setdefault(row["parent_id"], []).append(row["child_id"])
    candidates = [task for task in tasks if _inbox_is_candidate(task, now)]
    if len(candidates) > _INBOX_MAX_CANDIDATES_PER_BOARD:
        raise _InboxBoardTooLarge(
            f"more than {_INBOX_MAX_CANDIDATES_PER_BOARD} candidates on this board")
    items = []
    for task in candidates:
        item = _inbox_item(conn, task, slug, now, statuses, parents_map, children_map)
        if item is not None:
            items.append(item)
    return items


@router.get("/ro-inbox")
def get_ro_inbox_endpoint():
    """The read-only "À décider" queue: tasks actually waiting on a human,
    across every non-archived board, classified per the RO-INBOX-AUDIT
    taxonomy.

    Live query (never cached), one bounded read-only connection per board,
    per-board errors isolated, boards skipped past a server-side read deadline,
    a board over the candidate cap skipped whole. Strictly whitelisted fields;
    comment bodies / payloads / run errors are read server-side in bounded
    excerpts to classify and are never forwarded. No write call exists on this
    route: ``recommended_action`` names what a reviewed v2 would do, nothing
    performs it (v1 ships the GET alone by decision of the orchestrator).
    """
    now = _inbox_now()
    items: list[dict[str, Any]] = []
    boards_read: list[str] = []
    errors: list[dict[str, str]] = []
    deadline = time.monotonic() + _INBOX_READ_DEADLINE_S
    for meta in sorted(
            kb.list_boards(include_archived=False),
            key=lambda m: (m.get("slug") or kb.DEFAULT_BOARD).lower()):
        slug = meta.get("slug") or kb.DEFAULT_BOARD
        if time.monotonic() > deadline:
            errors.append({"board": slug,
                           "detail_court": "skipped: read deadline reached"})
            continue
        try:
            if not kb.kanban_db_path(slug).exists():
                raise RuntimeError("board database not found")
            with kbc.connect_closing(board=slug) as conn:
                items.extend(_inbox_read_board(conn, slug, now))
            boards_read.append(slug)
        except Exception as exc:  # health: allow BLE001 — one board must not fail the queue
            errors.append({"board": slug, "detail_court": _short_error(exc)})
    items.sort(key=lambda it: (it["tier"], 0 if it["actionable"] else 1,
                               -(it["waiting_age_s"] or 0), -it["impact_children"],
                               -it["priority"], it["board"].lower(), it["id"]))
    by_kind = {kind: 0 for kind in _INBOX_REASON_KINDS}
    for item in items:
        by_kind[item["reason_kind"]] += 1
    return {
        "now": now,
        "boards_read": boards_read,
        "errors": errors,
        "all_failed": bool(errors) and not boards_read,
        "items": items,
        "counts": {"by_reason_kind": by_kind,
                   "actionable": sum(1 for item in items if item["actionable"])},
    }