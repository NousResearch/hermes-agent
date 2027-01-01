"""Structured drain/wait helpers for dashboard-initiated ``hermes update`` runs.

Keeps ``web_routers/actions.py`` compact while enriching active work units with
navigable session metadata, deduplicating repeated 30-second drain heartbeats,
detecting safe pre-commit cancel windows, and escalating or cancelling a waiting
update without leaking gateway restart state.
"""

from __future__ import annotations

import contextlib
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Optional

from hermes_constants import get_default_hermes_root, get_hermes_home
from persistence.core.errors import PersistenceError
from persistence.core.keys import profile_from_session_key_namespace
from persistence_assembly import open_persistence_reader

_log = logging.getLogger("hermes_cli.web_server")

_WAITING_REMAINING_RE = re.compile(r"^\s*⏳\s+still waiting for idle\s+—\s+(\d+)s left\b")
_WAITING_BUDGET_RE = re.compile(r"^\s*⏳\s+Waiting up to (\d+)s for in-flight turns\b")
_WAITING_UNBOUNDED_RE = re.compile(
    r"^\s*⏳\s+(?:Waiting without a time limit for in-flight turns|still waiting for idle — no time limit)\b"
)
_HEARTBEAT_START_RE = re.compile(r"^\s*⏳\s+still waiting for idle\b")
_HEARTBEAT_CONT_RE = re.compile(
    r"^\s+(?:waiting on \d+ active work unit|•|\(|a chat turn waiting on|finish or kill the work above)"
)
_POST_PAUSE_LINE_RES = (
    re.compile(r"^\s*⏸ Paused for the update:"),
    re.compile(r"^\s*⚠ Could not pause every gateway \("),
    re.compile(r"^\s*⚠ .*\bthe update continues without the pause$"),
    re.compile(r"^\s*→ Resolving Python dependencies\b"),
    re.compile(r"^\s*→ Installing Python dependencies\b"),
    re.compile(r"^\s*→ Preparing Node dependencies\b"),
    re.compile(r"^\s*✓ Code updated!$"),
    re.compile(r"^\s*▶ Restarted paused gateway\b"),
    re.compile(r"^\s*→ Building the TUI\b"),
    re.compile(r"^\s*→ Building the web UI\b"),
    re.compile(r"^\s*→ Building the Webapp renderer\b"),
)
_SESSION_ROUTE_RE = re.compile(r"^agent:([^:]+):([^:]+):([^:]+)(?::(.+))?$")
_UPDATE_START_PREFIX = "=== hermes-update started "
_UPDATE_START_RE = re.compile(r"^=== hermes-update started \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?: ([A-Za-z0-9_-]{8,128}))? ===$")
_UPDATE_CANCELLED_RE = re.compile(r"^=== hermes-update cancelled \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?: ([A-Za-z0-9_-]{8,128}))? ===$")


def parse_session_route(session_key: Optional[str]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Parse ``agent:<ns>:<platform>:<chat_type>[:<chat_id>]`` into ``(profile, platform, chat_id)``."""
    if not session_key or not isinstance(session_key, str):
        return None, None, None
    match = _SESSION_ROUTE_RE.match(session_key.strip())
    if not match:
        return None, None, None
    return profile_from_session_key_namespace(match.group(1)), match.group(2), match.group(4) or None


def _profile_name_from_home(home: Optional[Any], root_home: Path) -> Optional[str]:
    """Derive a profile name from *home* relative to *root_home* (`default` for *root_home* itself)."""
    if not home:
        return None
    try:
        resolved = Path(str(home)).resolve()
        root_resolved = root_home.resolve()
    except OSError:
        return None
    if resolved == root_resolved:
        return "default"
    profiles_dir = root_resolved / "profiles"
    if resolved.parent == profiles_dir and resolved.name:
        return resolved.name
    return None


def _profile_home_for_name(profile: Optional[str], root_home: Path) -> Path:
    """Resolve *profile*'s home under *root_home* without hardcoding ``~/.hermes``."""
    if not profile or profile == "default":
        return root_home
    candidate = root_home / "profiles" / profile
    if candidate.is_dir():
        return candidate
    with contextlib.suppress(Exception):
        from hermes_cli.profiles import get_profile_dir
        resolved = get_profile_dir(profile)
        if resolved.is_dir():
            return resolved
    return root_home


def _lookup_session_metadata(
    profile_home: Path,
    *,
    session_id: Optional[str],
    session_key: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    """Read ``(session_id, title)`` read-only from *profile_home*'s ``state.db``; never raises."""
    db_path = profile_home / "state.db"
    if not db_path.is_file():
        return session_id, None
    try:
        with open_persistence_reader(db_path, patience_s=0.5, record_init_error=False) as store:
            ref = store.sessions.title_by_id_or_key(session_id=session_id, session_key=session_key)
    except (PersistenceError, ValueError):  # ValueError: the profile's config names an unknown persistence provider
        return session_id, None
    if ref is None:
        return session_id, None
    title = str(ref.title).strip() if ref.title else None
    return (str(ref.session_id) if ref.session_id else session_id), title or None


def _cron_title(job_id: Optional[str], home: Path) -> Optional[str]:
    if not job_id:
        return None
    with contextlib.suppress(Exception):
        from hermes_cli.update_cmd_drain_report import _cron_job_name
        return _cron_job_name(str(job_id), home)
    return None


def _candidate_gateway_homes() -> list[Path]:
    """Install-scoped gateway homes: root, active profile, and named profiles under ``root/profiles``."""
    from hermes_constants import named_profile_has_identity

    current = get_hermes_home()
    root = get_default_hermes_root(home=current)
    homes: list[Path] = []
    candidates: list[Path] = [root, current]
    profiles_dir = root / "profiles"
    if profiles_dir.is_dir():
        with contextlib.suppress(OSError):
            for entry in sorted(profiles_dir.iterdir()):
                if entry.is_dir() and not entry.name.startswith(".") and named_profile_has_identity(entry):
                    candidates.append(entry)
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in homes:
            homes.append(resolved)
    return homes


def _raw_active_work_units(homes: list[Path], root_home: Path, timeout: float = 1.5, *,
                           skip_gateway: Callable[[int], bool] = lambda _pid: False,
                           actor_subject: Optional[str] = None,
                           credential: Optional[str] = None) -> list[dict[str, Any]]:
    """Query live gateways over the control socket, falling back to verified live ``gateway_state.json``.

    *skip_gateway*: gateway PIDs whose work is left out.
    ``actor_subject``: the dashboard login forwarded to every gateway's owner gate (Req 17); a
    gateway answering an owner refusal surfaces as :class:`OwnerRequired`, never as the state-file
    fallback. ``credential``: the login's access token for the gateway-signed forward token
    (Req 21b); never logged."""
    from gateway.control_socket import query_gateway_control, query_gateway_control_response, signed_forward_params
    from gateway.toolset_access import OwnerRequired, is_owner_refusal
    from gateway.status import (
        read_runtime_status,
        runtime_status_is_stale,
        runtime_status_pid_is_live,
    )

    units: list[dict[str, Any]] = []
    seen_pids: set[int] = set()
    for home in homes:
        fallback_profile = _profile_name_from_home(home, root_home)
        answer, error = None, None
        with contextlib.suppress(Exception):
            # No forwarded login (CLI flows): keep the plain client so a test that stubs
            # query_gateway_control and the pre-D4 answer shape stay untouched.
            if actor_subject is None:
                answer = query_gateway_control(home, "active-work", timeout=timeout)
            else:
                params = signed_forward_params(home, {}, actor_subject, credential, timeout=timeout)
                answer, _reached, error = query_gateway_control_response(
                    home, "active-work", params=params, timeout=timeout)
        if is_owner_refusal(error):
            raise OwnerRequired("owner-only action")
        if isinstance(answer, dict) and isinstance(answer.get("active_work"), list):
            pid = answer.get("pid")
            if isinstance(pid, int) and (pid in seen_pids or skip_gateway(pid)):
                continue
            if isinstance(pid, int):
                seen_pids.add(pid)
            for raw in answer["active_work"]:
                if isinstance(raw, dict):
                    units.append({**raw, "_gateway_profile": fallback_profile})
            continue
        with contextlib.suppress(Exception):
            record = read_runtime_status(home / "gateway_state.json")
            if not isinstance(record, dict):
                continue
            # Only trust fallback state when the recorded gateway process is live and fresh;
            # a killed/crashed gateway must not leave ghost active work on future pre-flights.
            if not runtime_status_pid_is_live(record) or runtime_status_is_stale(record):
                continue
            pid = record.get("pid")
            if isinstance(pid, int) and (pid in seen_pids or skip_gateway(pid)):
                continue
            work = record.get("active_work")
            if isinstance(work, list):
                if isinstance(pid, int):
                    seen_pids.add(pid)
                for raw in work:
                    if isinstance(raw, dict):
                        units.append({**raw, "_gateway_profile": fallback_profile})
    return units


def _enrich_chat_identity(
    unit: dict[str, Any],
    profile_home: Path,
    raw_session: Optional[str],
    direct_sid: Optional[str],
    _profile: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    return _lookup_session_metadata(profile_home, session_id=direct_sid, session_key=raw_session)


def _enrich_cron_identity(
    unit: dict[str, Any],
    profile_home: Path,
    _raw_session: Optional[str],
    direct_sid: Optional[str],
    _profile: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    job_id = str(unit.get("job_id") or "").strip() or None
    title = _cron_title(job_id, profile_home) or (f"Routine {job_id}" if job_id else "Routine")
    return direct_sid, title


def _work_identity(unit: dict[str, Any]) -> Optional[str]:
    """Task-unique identifier preserved through enrichment so sibling subagents/processes stay distinct."""
    for field in ("delegation_id", "process_id", "job_id", "id", "task", "thread"):
        value = str(unit.get(field) or "").strip()
        if value:
            return value
    return None


def _enrich_delegation_identity(
    unit: dict[str, Any],
    profile_home: Path,
    raw_route: Optional[str],
    direct_sid: Optional[str],
    _profile: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    goal = str(unit.get("goal") or "").strip()
    title = goal or f"Subagent {unit.get('delegation_id') or ''}".strip()
    sid, _ = _lookup_session_metadata(profile_home, session_id=direct_sid, session_key=raw_route)
    return sid or direct_sid, title


def _enrich_process_identity(
    unit: dict[str, Any],
    _profile_home: Path,
    _raw_session: Optional[str],
    direct_sid: Optional[str],
    _profile: Optional[str],
) -> tuple[Optional[str], Optional[str]]:
    title = str(unit.get("command") or "").strip() or f"Background process {unit.get('process_id') or ''}".strip()
    return direct_sid, title


_KIND_ENRICHERS: dict[
    str,
    Callable[
        [dict[str, Any], Path, Optional[str], Optional[str], Optional[str]],
        tuple[Optional[str], Optional[str]],
    ],
] = {
    "chat": _enrich_chat_identity,
    "managed": _enrich_chat_identity,
    "session": _enrich_chat_identity,
    "cron": _enrich_cron_identity,
    "delegation": _enrich_delegation_identity,
    "process": _enrich_process_identity,
}


def _enrich_unit(unit: dict[str, Any], root_home: Path) -> dict[str, Any]:
    kind = str(unit.get("kind") or "work")
    raw_session = str(unit.get("session") or "").strip() or None
    raw_route = str(unit.get("route") or unit.get("session_key") or "").strip() or None
    parent_sid = str(unit.get("parent_session_id") or "").strip() or None

    route_key = raw_route or raw_session
    route_profile, platform, chat_id = parse_session_route(route_key)
    session_profile, session_platform, session_chat_id = (
        parse_session_route(raw_session) if raw_session != route_key else (route_profile, platform, chat_id)
    )

    explicit_profile = str(unit.get("profile") or "").strip() or None
    home_profile = _profile_name_from_home(unit.get("profile_home"), root_home)
    gateway_profile = str(unit.get("_gateway_profile") or "").strip() or None
    profile = explicit_profile or route_profile or home_profile or gateway_profile or "default"

    if parent_sid:
        direct_sid: Optional[str] = parent_sid
    elif raw_session and not session_profile:
        direct_sid = raw_session
    elif session_platform == "local" and session_chat_id:
        direct_sid = session_chat_id
    elif platform == "local" and chat_id:
        direct_sid = chat_id
    else:
        direct_sid = None

    profile_home = _profile_home_for_name(profile, root_home)
    lookup_key = route_key if (route_profile or session_profile) else None

    enricher = _KIND_ENRICHERS.get(kind)
    session_id, title = (
        enricher(unit, profile_home, lookup_key, direct_sid, profile)
        if enricher is not None
        else (direct_sid, None)
    )

    return {
        "kind": kind,
        "session_key": lookup_key or raw_session,
        "session_id": session_id,
        "profile": profile,
        "title": title,
        "model": unit.get("model"),
        "current_tool": unit.get("current_tool"),
        "elapsed_s": unit.get("elapsed_s"),
        "waiting_for_user": bool(unit.get("waiting_for_user")),
        "pid": unit.get("pid"),
        "job_id": unit.get("job_id"),
        "work_id": _work_identity(unit),
    }


def collect_update_active_work(
    *, only_homes: Optional[set[Path]] = None, skip_gateway: Callable[[int], bool] = lambda _pid: False,
    actor_subject: Optional[str] = None, credential: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Enriched active work units across the served gateway(s) for pre-flight and drain views.

    ``actor_subject``: the dashboard login forwarded to every gateway's owner gate (Req 17);
    None (CLI update flows) keeps the control-socket peer path. ``credential``: the login's
    access token for the gateway-signed forward token (Req 21b); never logged."""
    homes = [home for home in _candidate_gateway_homes() if only_homes is None or home in only_homes]
    root_home = homes[0] if homes else get_default_hermes_root(home=get_hermes_home())
    return _enriched_units(_raw_active_work_units(homes, root_home, skip_gateway=skip_gateway,
                                                   actor_subject=actor_subject, credential=credential), root_home)


def collect_gateway_active_work(homes: list[Path], *, timeout: float) -> list[dict[str, Any]]:
    """The same for exactly the gateways of *homes*, asked at once: *timeout* seconds bound them all."""
    root_home = get_default_hermes_root(home=get_hermes_home())
    with ThreadPoolExecutor(max_workers=max(1, len(homes))) as pool:
        answers = pool.map(lambda home: _raw_active_work_units([home], root_home, timeout), homes)
        return _enriched_units([unit for units in answers for unit in units], root_home)


def _enriched_units(raw_units: list[dict[str, Any]], root_home: Path) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    for unit in raw_units:
        if unit.get("kind") == "cron" and unit.get("restart_safe"):
            continue
        enriched = _enrich_unit(unit, root_home)
        identity = enriched["work_id"] or enriched["session_key"] or enriched["session_id"]
        if identity is not None:
            key = (enriched["kind"], enriched["profile"], identity, enriched["pid"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
        deduped.append(enriched)
    return deduped


def _current_run_lines(lines: list[str]) -> list[str]:
    """Slice *lines* from the latest ``=== hermes-update started`` header onward."""
    last_start = -1
    for idx, line in enumerate(lines):
        if line.startswith(_UPDATE_START_PREFIX):
            last_start = idx
    return lines[last_start:] if last_start >= 0 else list(lines)


def dedupe_drain_heartbeat_lines(lines: list[str]) -> list[str]:
    """Collapse repeated ``still waiting for idle`` blocks so only the newest heartbeat stays.

    Preserves all non-heartbeat lines (fetch/pull/build/error lines) in order so long
    30-minute drains do not evict real diagnostic context from the 300-line UI tail.
    """
    blocks: list[tuple[int, int]] = []
    i = 0
    total = len(lines)
    while i < total:
        if _HEARTBEAT_START_RE.match(lines[i]):
            end = i + 1
            while end < total and _HEARTBEAT_CONT_RE.match(lines[end]):
                end += 1
            blocks.append((i, end))
            i = end
        else:
            i += 1
    if len(blocks) <= 1:
        return list(lines)

    drop_ranges = blocks[:-1]
    result: list[str] = []
    cursor = 0
    for start, end in drop_ranges:
        if start > cursor:
            result.extend(lines[cursor:start])
        cursor = end
    if cursor < total:
        result.extend(lines[cursor:])
    return result


def detect_update_wait_state(
    lines: list[str],
    *,
    running: bool,
    action_id: Optional[str] = None,
    log_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Classify whether an in-flight ``hermes-update`` is waiting on active work, cancelling, or safe to cancel."""
    if not running:
        return {"waiting_for_idle": False, "can_cancel": False, "cancelling": False, "wait_remaining_s": None}

    from hermes_cli.update_cancel_gate import read_gate_state

    gate_state = read_gate_state(action_id, log_dir=log_dir) if action_id else None
    if gate_state == "cancel":
        # Once Cancel wins the gate, surface cancelling explicitly and withdraw both waiting_for_idle
        # and can_cancel so no tab can confirm Force or re-issue Cancel while rollback finishes.
        return {"waiting_for_idle": False, "can_cancel": False, "cancelling": True, "wait_remaining_s": None}

    run_lines = _current_run_lines(lines)
    past_pause = gate_state == "committed"
    forced = gate_state == "forced"
    in_wait = False
    remaining_s: Optional[int] = None

    for line in run_lines:
        if _HEARTBEAT_CONT_RE.match(line):
            continue
        if any(pattern.match(line) for pattern in _POST_PAUSE_LINE_RES):
            past_pause = True
            in_wait = False
            continue
        if _WAITING_UNBOUNDED_RE.match(line):
            in_wait = True
            remaining_s = None
            continue
        rem = _WAITING_REMAINING_RE.match(line)
        if rem:
            in_wait = True
            remaining_s = int(rem.group(1))
            continue
        budget = _WAITING_BUDGET_RE.match(line)
        if budget:
            in_wait = True
            remaining_s = int(budget.group(1))

    waiting_for_idle = (not past_pause) and in_wait
    can_cancel = bool(action_id) and (not past_pause) and (not forced)
    return {
        "waiting_for_idle": waiting_for_idle,
        "can_cancel": can_cancel,
        "cancelling": False,
        "wait_remaining_s": remaining_s if waiting_for_idle else None,
    }


def _verified_pause_targets(action_id: Optional[str]) -> list[tuple[Path, bool]]:
    """Return (home, wait-only) for this action's targets whose live PID still matches."""
    from gateway.control_socket import identify_gateway
    from hermes_cli.update_cancel_gate import read_pause_targets

    verified: list[tuple[Path, bool]] = []
    for target in read_pause_targets(action_id):
        home = Path(target["home"])
        expected_pid = target["pid"]
        with contextlib.suppress(Exception):
            ident = identify_gateway(home, timeout=2.0)
            if isinstance(ident, dict) and ident.get("pid") == expected_pid:
                verified.append((home, target.get("wait_only") is True))
    return verified


_ACTION_CONTROL_LOCK = threading.Lock()


def claim_action_cancel(action_id: str) -> bool:
    """Serialize cancel-gate claim against concurrent Force escalation and persist cancel record immediately."""
    from hermes_cli.update_cancel_gate import record_cancelled_action, request_cancel

    with _ACTION_CONTROL_LOCK:
        won = request_cancel(action_id)
        if won:
            # Record immediately on claim so even if cancel returns pending_exit and a replacement
            # action starts (and floods the log) before another tab polls, action_id is known cancelled.
            record_cancelled_action(action_id, finished=False)
        return won


def escalate_running_update_force(action_id: Optional[str] = None) -> bool:
    """Escalate only verified pause or read-only wait targets belonging to this update.

    Claims ``"forced"`` on the atomic per-action gate BEFORE sending any gateway force RPC,
    making Force and Cancel strictly mutually exclusive at admission even if a gateway force
    RPC times out with its callback already queued on the gateway event loop.
    """
    from gateway.control_socket import pause_gateway_for_update
    from hermes_cli.update_cancel_gate import claim_force

    with _ACTION_CONTROL_LOCK:
        targets = _verified_pause_targets(action_id)
        if not targets:
            # No owned pause target to force (e.g. only an adopted `/restart` is waiting):
            # leave the gate unclaimed so Cancel remains available.
            return False
        if action_id and not claim_force(action_id):
            return False

        escalated = False
        for home, wait_only in targets:
            if wait_only:
                # Windows hasn't armed a restart. The updater observes Force on the gate and
                # records custody before sending the only stop, even if the RPC answers late.
                escalated = True
                continue
            with contextlib.suppress(Exception):
                ack = pause_gateway_for_update(home, force=True, only_if_draining=True, timeout=5.0)
                if isinstance(ack, dict) and not ack.get("not_draining") and (ack.get("pausing") or ack.get("force")):
                    escalated = True
        return escalated


def _current_run_has_cancel_log(lines: list[str], *, action_id: Optional[str] = None) -> bool:
    """True when the current run in *lines* ended with a cancel log marker (and no completion).

    Untagged cancel text (``Update cancelled before modifying files``) only attributes to
    *action_id* when the current run's start header explicitly names *action_id* (or *action_id*
    is ``None``), so historical queries cannot inherit a replacement run's untagged cancel output
    after the replacement's start header scrolls out of the log tail.
    """
    run_lines = _current_run_lines(lines)
    if not run_lines:
        return False
    hdr = _UPDATE_START_RE.match(run_lines[0].strip())
    hdr_id = hdr.group(1) if hdr else None
    if action_id and hdr_id and hdr_id != action_id:
        return False
    allow_untagged = action_id is None or hdr_id == action_id

    cancelled = False
    for raw in run_lines:
        stripped = raw.strip()
        if stripped.startswith("=== hermes-update completed ") and allow_untagged:
            return False
        m = _UPDATE_CANCELLED_RE.match(stripped)
        if m:
            line_id = m.group(1)
            if (not action_id) or (line_id == action_id) or (not line_id and allow_untagged):
                cancelled = True
            continue
        if allow_untagged and "Update cancelled before modifying files" in stripped:
            cancelled = True
    return cancelled


def resolve_update_cancel_status(
    lines: list[str],
    *,
    running: bool,
    target_action_id: Optional[str],
    active_action_id: Optional[str],
    verified_done_id: Optional[str],
    receipt_summary: Optional[dict[str, Any]],
    log_dir: Optional[Path] = None,
) -> tuple[bool, bool]:
    """Return ``(cancelling, cancelled)`` for *target_action_id* without reporting terminal cancel early.

    Precedence:
    1. If the local live process IS *target_action_id*, it is still running → ``(True, False)``.
    2. Positive exit evidence for *target_action_id* (durable ``"cancelled"`` record, terminal
       receipt for *target_action_id*, observed local exit, or ID-attributed cancel log marker)
       wins immediately — even over a stale unfinalized ``running`` receipt.
    3. Otherwise (no positive exit proof yet — including a post-restart detached rollback where a
       replacement update has since spawned) keep ``(True, False)`` until exit is verified.
    """
    from hermes_cli.update_cancel_gate import (
        read_cancelled_action_state,
        read_gate_state,
        record_cancelled_action,
    )

    if not target_action_id:
        return False, (not running) and _current_run_has_cancel_log(lines)

    rec_state = read_cancelled_action_state(target_action_id, log_dir=log_dir)
    gate_is_cancel = read_gate_state(target_action_id, log_dir=log_dir) == "cancel"
    id_tagged_log = has_cancel_marker_for_action(lines, target_action_id)
    run_log_cancel = _current_run_has_cancel_log(lines, action_id=target_action_id)
    if rec_state is None and not gate_is_cancel and not id_tagged_log and not run_log_cancel:
        return False, False

    if running and (not active_action_id or active_action_id == target_action_id):
        return True, False

    target_terminal_receipt = (
        isinstance(receipt_summary, dict)
        and receipt_summary.get("action_id") == target_action_id
        and bool(receipt_summary.get("finished_at"))
        and receipt_summary.get("outcome") not in (None, "", "running")
    )
    exit_verified = bool(
        rec_state == "cancelled"
        or target_terminal_receipt
        or (not running and verified_done_id == target_action_id)
        or id_tagged_log
        or (not running and run_log_cancel)
    )
    if exit_verified:
        if rec_state == "cancelling":
            record_cancelled_action(target_action_id, finished=True, log_dir=log_dir)
        return False, True
    return True, False


def has_cancel_marker_for_action(lines: list[str], action_id: str) -> bool:
    """Return True if *lines* already contains a durable cancel marker naming *action_id*."""
    for raw in lines:
        m = _UPDATE_CANCELLED_RE.match(raw.strip())
        if m and m.group(1) == action_id:
            return True
    return False


def append_cancel_log(log_path: Path, action_id: Optional[str] = None) -> None:
    """Append a cancellation marker line (with optional *action_id*) to the action log file."""
    suffix = f" {action_id}" if action_id else ""
    with contextlib.suppress(OSError):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "ab", buffering=0) as log_file:
            log_file.write(f"\n=== hermes-update cancelled {time.strftime('%Y-%m-%d %H:%M:%S')}{suffix} ===\n".encode())
