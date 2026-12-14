"""Kanban diagnostics — structured, actionable distress signals for tasks.

A ``Diagnostic`` carries a **kind** (canonical code the UI/tests match on), a
**severity**, title/detail text, and **actions** the dashboard renders as
buttons and the CLI as hints. Rules are stateless and read-only over
(task, events, runs, optional graph); callers compute on demand. Only
operator-fixable signals (not a one-off provider 502); every diagnostic has a
recovery action and auto-clears when the failure mode resolves.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional
import json
import time


# Least → most urgent; sorted outputs put critical first.
SEVERITY_ORDER = ("warning", "error", "critical")


def severity_at_or_above(severity: Optional[str], threshold: Optional[str]) -> bool:
    """Return True when ``severity`` meets or exceeds ``threshold``."""
    if threshold is None:
        return True
    if severity not in SEVERITY_ORDER or threshold not in SEVERITY_ORDER:
        return False
    return SEVERITY_ORDER.index(severity) >= SEVERITY_ORDER.index(threshold)


@dataclass
class DiagnosticAction:
    """A recovery action. ``kind`` drives rendering: ``reclaim``/``reassign``
    POST to /tasks/:id/*; ``unblock`` PATCHes status to ready; ``cli_hint``
    shows ``payload.command``; ``open_docs`` links ``payload.url``; ``comment``
    nudges the operator. ``suggested=True`` = recommended first step."""

    kind: str
    label: str
    payload: dict = field(default_factory=dict)
    suggested: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Diagnostic:
    """One active distress signal on a task."""

    kind: str
    severity: str  # "warning" | "error" | "critical"
    title: str
    detail: str
    actions: list[DiagnosticAction] = field(default_factory=list)
    first_seen_at: int = 0
    last_seen_at: int = 0
    count: int = 1
    run_id: Optional[int] = None  # None = task-wide
    data: dict = field(default_factory=dict)  # structured payload for the UI

    def to_dict(self) -> dict:
        return asdict(self)


# --- Rule helpers ---

def _task_field(task, name, default=None):
    """Read a field from a sqlite3.Row, a kanban_db.Task dataclass, or a dict."""
    if task is None:
        return default
    try:
        if hasattr(task, "keys") and name in task.keys():
            return task[name]
    except Exception:
        pass
    if isinstance(task, dict):
        return task.get(name, default)
    return getattr(task, name, default)


def _parse_payload(ev) -> dict:
    """Tolerate event.payload being either a dict or a JSON string."""
    p = _task_field(ev, "payload", None)
    if isinstance(p, dict):
        return p
    if isinstance(p, str):
        try:
            return json.loads(p) or {}
        except Exception:
            return {}
    return {}


def _event_kind(ev) -> str:
    return _task_field(ev, "kind", "") or ""


def _event_ts(ev) -> int:
    return int(_task_field(ev, "created_at", 0) or 0)


def _first_field(task, primary: str, legacy: str, default=None):
    """``task[primary]`` unless it is None, else ``task[legacy]`` (old DB rows)."""
    v = _task_field(task, primary, None)
    return v if v is not None else _task_field(task, legacy, default)


def _latest_event_ts(events: Iterable[Any], kinds: set[str]) -> int:
    """Max ``created_at`` over events whose kind is in ``kinds`` (0 if none)."""
    return max([0, *(_event_ts(ev) for ev in events if _event_kind(ev) in kinds)])


def _skip_event_ts(events: Iterable[Any], assignee: str) -> int:
    """Timestamp of the dispatcher's refusal event for ``assignee`` (0 if none).

    The dispatcher writes ``unknown_assignee`` — and older rows
    ``skipped_nonspawnable`` — once per card when the assignee is not a profile
    in this home. The payload carries the assignee so the rule can tell a real
    unknown profile apart from a stale skip of a previous assignment.
    """
    ts = 0
    for ev in events:
        if _event_kind(ev) not in ("unknown_assignee", "skipped_nonspawnable"):
            continue
        if _parse_payload(ev).get("assignee") == assignee:
            ts = max(ts, _event_ts(ev))
    return ts


def _latest_gave_up_is_terminal_provider(events: Iterable[Any]) -> bool:
    """True when the most recent breaker trip was a terminal provider error (credential
    revoked, model gone) and nothing has resumed the task since."""
    for ev in reversed(list(events)):
        kind = _event_kind(ev)
        if kind == "gave_up":
            return bool(_parse_payload(ev).get("terminal_provider"))
        if kind in {"unblocked", "promoted", "completed", "claimed"}:
            return False
    return False


def _cli_hint(label: str, command: str, *, suggested: bool = False) -> DiagnosticAction:
    return DiagnosticAction(kind="cli_hint", label=label, payload={"command": command},
                            suggested=suggested)


def _log_hint_action(task_id: str) -> DiagnosticAction:
    cmd = f"hermes kanban log {task_id}"
    return _cli_hint(f"Check logs: {cmd}", cmd, suggested=True)


def _error_snippet(last_err) -> str:
    """First 500 chars of the error (with ellipsis), or "" when absent."""
    err_text = (last_err or "").strip() if last_err else ""
    return err_text[:500] + ("…" if len(err_text) > 500 else "") if err_text else ""


def _active_hallucination_events(events: Iterable[Any], kind: str) -> list[Any]:
    """Events of ``kind`` with no ``completed``/``edited`` event strictly after
    them. Requires id-sorted (arrival-order) input, which the DB provides."""
    active: list[Any] = []
    for ev in events:
        k = _event_kind(ev)
        if k in {"completed", "edited"}:
            active.clear()
        elif k == kind:
            active.append(ev)
    return active


def _unique_payload_ids(hits: list[Any], key: str) -> list[str]:
    """Ordered, de-duplicated ``payload[key]`` entries across ``hits``."""
    out: list[str] = []
    for ev in hits:
        for pid in _parse_payload(ev).get(key, []) or []:
            if pid not in out:
                out.append(pid)
    return out


def _generic_recovery_actions(task: Any, *, running: bool) -> list[DiagnosticAction]:
    """Baseline recovery primitives every diagnostic can fall back on."""
    out: list[DiagnosticAction] = []
    if running:
        out.append(DiagnosticAction(kind="reclaim", label="Reclaim task", payload={}))
    out.append(DiagnosticAction(
        kind="reassign", label="Reassign to different profile", payload={"reclaim_first": running},
    ))
    return out


def _is_running(task) -> bool:
    return _task_field(task, "status") == "running"


def _runs_newest_first(runs) -> list[Any]:
    # reversed(sorted()) not sorted(reverse=True): equal ids must keep the
    # last-listed run first.
    return list(reversed(sorted(runs, key=lambda r: _task_field(r, "id", 0))))


# --- Rule implementations ---

# Each rule: (task, events, runs, now_ts, config) -> list[Diagnostic].
# ``events``/``runs`` are kanban_db rows/dataclasses or same-shaped dicts.

RuleFn = Callable[[Any, list[Any], list[Any], int, dict], list[Diagnostic]]


def _aux_slot_explicit(slot: Any) -> bool:
    """True if the aux slot was user-configured: provider other than "auto",
    or any of model/base_url/api_key set (the default falls through to the
    main model)."""
    if not isinstance(slot, dict):
        return False
    provider = str(slot.get("provider") or "").strip().lower()
    if provider and provider != "auto":
        return True
    return any(str(slot.get(key) or "").strip() for key in ("model", "base_url", "api_key"))


def _main_model_visible(raw_config: Any) -> bool:
    """Best-effort "a main model is configured" from the raw config dict (the
    dashboard process may not share CLI runtime state). Unprovable => False,
    which errs toward NOT firing the diagnostic."""
    if not isinstance(raw_config, dict):
        return False
    model_cfg = raw_config.get("model")
    if isinstance(model_cfg, dict):
        provider = str(model_cfg.get("provider") or "").strip()
        model = str(
            model_cfg.get("default") or model_cfg.get("model") or model_cfg.get("name") or ""
        ).strip()
        return bool(provider and model)
    return bool(str(model_cfg or "").strip())


def triage_aux_status(config: Optional[dict]) -> Optional[dict]:
    """Report whether the triage aux paths look configured: ``{auto_decompose,
    decomposer_explicit, specifier_explicit, main_model_visible}``. ``None``
    when no config context is present (keeps low-level callers/tests silent)."""
    if not isinstance(config, dict):
        return None
    explicit = config.get("triage_aux_status")
    if isinstance(explicit, dict):
        return explicit

    aux = config.get("auxiliary")
    kanban_cfg = config.get("kanban") if isinstance(config.get("kanban"), dict) else {}
    # No auxiliary/kanban/model keys at all => a low-level caller passing {}.
    if not isinstance(aux, dict) and not kanban_cfg and "model" not in config:
        return None
    aux = aux if isinstance(aux, dict) else {}
    return {
        # ``auto_decompose`` defaults to True per kanban DEFAULT_CONFIG.
        "auto_decompose": bool(kanban_cfg["auto_decompose"]) if isinstance(kanban_cfg, dict) and "auto_decompose" in kanban_cfg else True,
        "decomposer_explicit": _aux_slot_explicit(aux.get("kanban_decomposer")),
        "specifier_explicit": _aux_slot_explicit(aux.get("triage_specifier")),
        "main_model_visible": _main_model_visible(config),
    }


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 1 else default


def _rule_hallucinated_cards(task, events, runs, now, cfg) -> list[Diagnostic]:
    """A worker's kanban_complete named created_cards that don't exist / weren't
    its own; the completion was blocked. Clears on a later completion/edit."""
    hits = _active_hallucination_events(events, "completion_blocked_hallucination")
    if not hits:
        return []
    actions = [DiagnosticAction(kind="comment", label="Add a comment explaining what to do",
                                suggested=False)]
    actions += _generic_recovery_actions(task, running=_is_running(task))
    return [Diagnostic(
        kind="hallucinated_cards", severity="error",
        title="Worker claimed cards that don't exist",
        detail="The completing worker declared created_cards that either didn't exist or weren't "
               "created by its profile. The completion was blocked and the task stayed in its prior "
               "state. Usually means the worker hallucinated ids instead of capturing return values "
               "from kanban_create.",
        actions=actions,
        first_seen_at=_event_ts(hits[0]), last_seen_at=_event_ts(hits[-1]), count=len(hits),
        data={"phantom_ids": _unique_payload_ids(hits, "phantom_cards")},
    )]


# (primary_slot, fallback_slot, primary_desc, detail_path) keyed by auto_decompose.
_TRIAGE_SLOTS = {
    True: (
        "auxiliary.kanban_decomposer", "auxiliary.triage_specifier", "decomposer",
        "Auto-decompose is on, so the dispatcher needs auxiliary.kanban_decomposer (with "
        "auxiliary.triage_specifier as a fallback for non-fan-out tasks).",
    ),
    False: (
        "auxiliary.triage_specifier", "auxiliary.kanban_decomposer", "specifier",
        "Auto-decompose is off, so triage tasks need "
        "`hermes kanban specify`, which uses auxiliary.triage_specifier.",
    ),
}


def _rule_triage_aux_unavailable(task, events, runs, now, cfg) -> list[Diagnostic]:
    """A triage task can't leave triage without a usable aux model. With
    auto-decompose on the primary slot is ``auxiliary.kanban_decomposer``
    (specifier as fallback); off, it is ``auxiliary.triage_specifier``. The
    default ``provider: auto`` falls back to the main model, so this fires only
    when the slot isn't explicit AND no main model is visible. Requires config
    context ({} keeps it silent)."""
    if _task_field(task, "status") != "triage":
        return []
    status = triage_aux_status(cfg)
    if status is None:
        return []

    auto_decompose = bool(status.get("auto_decompose"))
    main_visible = bool(status.get("main_model_visible"))
    decomposer_explicit = bool(status.get("decomposer_explicit"))
    specifier_explicit = bool(status.get("specifier_explicit"))
    primary_slot, fallback_slot, primary_desc, detail_path = _TRIAGE_SLOTS[auto_decompose]
    primary_explicit, fallback_explicit = (
        (decomposer_explicit, specifier_explicit) if auto_decompose
        else (specifier_explicit, decomposer_explicit)
    )
    if primary_explicit or main_visible:
        return []

    task_id = _task_field(task, "id") or "<task_id>"
    actions = [_cli_hint(
        f"Configure {primary_slot}", f"hermes config set {primary_slot}.provider auto", suggested=True,
    )]
    if not fallback_explicit and not main_visible:
        actions.append(_cli_hint(
            f"Or configure fallback {fallback_slot}", f"hermes config set {fallback_slot}.provider auto",
        ))
    if not auto_decompose:
        cmd = f"hermes kanban specify {task_id}"
        actions.append(_cli_hint(f"Specify manually: {cmd}", cmd))

    return [Diagnostic(
        kind="triage_aux_unavailable", severity="warning",
        title=f"Triage {primary_desc} has no usable model",
        detail=f"This task is still in triage and no working auxiliary model is visible to the "
               f"dispatcher. {detail_path} The default slot uses `provider: auto` which falls back to "
               f"the main model, but no main model is configured either. Configure the slot directly "
               f"or set a main model so the auto fallback can take over.",
        actions=actions,
        first_seen_at=now, last_seen_at=now, count=1,
        data={"task_id": task_id, "auto_decompose": auto_decompose,
              "primary_slot": primary_slot, "main_model_visible": main_visible},
    )]


def _rule_prose_phantom_refs(task, events, runs, now, cfg) -> list[Diagnostic]:
    """Advisory: the completion summary mentions ``t_<hex>`` ids that don't
    resolve. Warning only; clears on a later clean completion."""
    hits = _active_hallucination_events(events, "suspected_hallucinated_references")
    if not hits:
        return []
    return [Diagnostic(
        kind="prose_phantom_refs", severity="warning",
        title="Completion summary references unknown task ids",
        detail="The completion summary mentions task ids that don't resolve in this board's database. "
               "The completion itself succeeded, but downstream consumers parsing the summary may be "
               "pointed at cards that never existed.",
        actions=_generic_recovery_actions(task, running=_is_running(task)),
        first_seen_at=_event_ts(hits[0]), last_seen_at=_event_ts(hits[-1]), count=len(hits),
        data={"phantom_refs": _unique_payload_ids(hits, "phantom_refs")},
    )]


def _failure_threshold(cfg: dict) -> Any:
    """``failure_threshold`` with the legacy ``spawn_failure_threshold`` alias."""
    return cfg.get("failure_threshold", cfg.get("spawn_failure_threshold", 3))


_OUTCOME_LABELS = {"spawn_failed": "spawn", "timed_out": "timeout", "crashed": "crash"}


def _rule_repeated_failures(task, events, runs, now, cfg) -> list[Diagnostic]:
    """``consecutive_failures`` >= cfg["failure_threshold"] (legacy key
    ``spawn_failure_threshold``), regardless of failure mode — the kernel keeps
    retrying and the operator must intervene. Runtime callers derive the
    threshold from ``kanban.failure_limit`` so it doesn't lag the breaker.

    Exempt: done/archived (a manual done ends no run, so the streak is history)
    and running (a retry in flight must not read as a current failure; re-fires
    if it fails too)."""
    if _task_field(task, "status") in ("done", "archived", "running"):
        return []
    threshold = _positive_int(_failure_threshold(cfg), 3)
    failure_limit = _positive_int(cfg.get("failure_limit"), threshold)
    failures = _first_field(task, "consecutive_failures", "spawn_failures", 0)
    # A terminal provider error (credential revoked, model gone) blocks the card after ONE
    # attempt, below any threshold; it still needs an operator, so diagnose it now.
    terminal_trip = _latest_gave_up_is_terminal_provider(events)
    if not terminal_trip and (failures is None or failures < threshold):
        return []
    failures = failures or 0
    last_err = _first_field(task, "last_failure_error", "last_spawn_error")
    assignee = _task_field(task, "assignee")

    # Most recent failure outcome makes the title/action specific.
    most_recent_outcome = next(
        (oc for oc in (_task_field(r, "outcome") for r in _runs_newest_first(runs))
         if oc in {"spawn_failed", "timed_out", "crashed"}),
        None,
    )

    actions: list[DiagnosticAction] = []
    if most_recent_outcome == "spawn_failed" and assignee and assignee != "default":
        # Spawn is failing specifically — profile setup issue.
        doctor, auth = f"hermes -p {assignee} doctor", f"hermes -p {assignee} auth"
        actions.append(_cli_hint(f"Verify profile: {doctor}", doctor, suggested=True))
        actions.append(_cli_hint(f"Fix profile auth: {auth}", auth))
    elif most_recent_outcome in {"timed_out", "crashed"}:
        # Worker got off the ground but died: logs diagnose, reclaim/reassign recover.
        task_id = _task_field(task, "id")
        if task_id:
            actions.append(_log_hint_action(task_id))
    actions.extend(_generic_recovery_actions(task, running=_is_running(task)))

    severity = "critical" if failures >= threshold * 2 else "error"
    err_snippet = _error_snippet(last_err)
    outcome_label = _OUTCOME_LABELS.get(most_recent_outcome or "", "failure")
    if terminal_trip:
        title = "Provider rejected this profile's credential or model — blocked after one attempt"
        detail = (
            f"The worker's provider call failed with an error a retry cannot fix (revoked or invalid "
            f"API key, model not found), so the dispatcher blocked the task instead of spending the "
            f"{failure_limit}-attempt retry budget on it. Full last error:\n\n{err_snippet}\n\n"
            f"Fix the assignee profile's provider credentials/model, then unblock the task."
        )
    elif err_snippet:
        title = f"Agent {outcome_label} x{failures}: {err_snippet.splitlines()[0][:160]}"
        detail = (
            f"This task has failed {failures} times in a row (most recent: {outcome_label}). Full "
            f"last error:\n\n{err_snippet}\n\nThe dispatcher circuit breaker is configured for "
            f"{failure_limit} consecutive non-success attempts. Fix the root cause and reclaim or "
            f"unblock the task to retry."
        )
    else:
        title = f"Agent {outcome_label} x{failures} (no error recorded)"
        detail = (
            f"This task has failed {failures} times in a row (most recent: {outcome_label}) but no "
            f"error text was captured. Check the suggested command or the worker log."
        )
    return [Diagnostic(
        kind="repeated_failures", severity=severity,
        title=title, detail=detail, actions=actions,
        first_seen_at=now, last_seen_at=now, count=failures,
        data={
            "consecutive_failures": failures,
            "most_recent_outcome": most_recent_outcome,
            "last_error": last_err,
            "failure_threshold": threshold,
            "failure_limit": failure_limit,
        },
    )]


def _rule_repeated_crashes(task, events, runs, now, cfg) -> list[Diagnostic]:
    """Trailing run outcomes show >= cfg["crash_threshold"] (default 2)
    consecutive ``crashed`` with no ``completed``/``reclaimed`` between. Fires
    earlier than ``repeated_failures`` for a crash-specific heads-up and
    suppresses itself when the unified rule is about to fire.

    Exempt: done/archived (a manual done appends no completed run, so the
    streak would be permanent) and running (an in-flight run has no outcome
    and wouldn't break the scan)."""
    if _task_field(task, "status") in ("done", "archived", "running"):
        return []
    # Unified rule will catch this — let it handle to avoid double fire.
    if (_task_field(task, "consecutive_failures", 0) or 0) >= int(_failure_threshold(cfg)):
        return []

    threshold = int(cfg.get("crash_threshold", 2))
    # Count trailing consecutive 'crashed' outcomes; a success (or manual
    # reclaim) breaks the streak, other outcomes neither count nor break it.
    consecutive = 0
    last_err = None
    for r in _runs_newest_first(runs):
        outcome = _task_field(r, "outcome")
        if outcome == "crashed":
            consecutive += 1
            if last_err is None:
                last_err = _task_field(r, "error")
        elif outcome in {"completed", "reclaimed"}:
            break
    if consecutive < threshold:
        return []
    task_id = _task_field(task, "id")
    actions: list[DiagnosticAction] = []
    if task_id:
        actions.append(_log_hint_action(task_id))
    actions.extend(_generic_recovery_actions(task, running=_is_running(task)))
    severity = "critical" if consecutive >= threshold * 2 else "error"
    # Error up-front so operators see WHAT broke without opening the logs.
    err_snippet = _error_snippet(last_err)
    if err_snippet:
        title = f"Agent crashed {consecutive}x: {err_snippet.splitlines()[0][:160]}"
        detail = (
            f"The last {consecutive} runs ended with outcome=crashed. "
            f"Full last error:\n\n{err_snippet}"
        )
    else:
        title = f"Agent crashed {consecutive}x (no error recorded)"
        detail = (
            f"The last {consecutive} runs ended with outcome=crashed but "
            f"no error text was captured. Check the worker log for more."
        )
    return [Diagnostic(
        kind="repeated_crashes", severity=severity,
        title=title, detail=detail, actions=actions,
        first_seen_at=now, last_seen_at=now, count=consecutive,
        data={"consecutive_crashes": consecutive, "last_error": last_err},
    )]


def _rule_review_dependency_deadlock(task, events, runs, now, cfg) -> list[Diagnostic]:
    """Legacy review handoff starving children: the implementation is
    sticky-blocked with a ``review-required:`` reason while todo children wait
    for it to be terminal. Graph-aware; deliberately mutates nothing."""
    if _task_field(task, "status") != "blocked":
        return []
    latest_block = next((ev for ev in reversed(list(events)) if _event_kind(ev) == "blocked"), None)
    if latest_block is None:
        return []
    reason = str(_parse_payload(latest_block).get("reason") or "").strip()
    if not reason.lower().startswith("review-required:"):
        return []

    graph = cfg.get("_graph")
    if not isinstance(graph, dict):
        return []
    waiting_children = [
        child for child in (graph.get("children") or [])
        if isinstance(child, dict) and child.get("status") == "todo"
    ]
    if not waiting_children:
        return []

    task_id = str(_task_field(task, "id") or "")
    child_ids = [str(child.get("id")) for child in waiting_children if child.get("id")]
    actions: list[DiagnosticAction] = []
    if task_id:
        actions.append(_cli_hint(
            "Complete the finished implementation phase", f"hermes kanban complete {task_id}",
            suggested=True,
        ))
    if task_id and child_ids:
        actions.append(_cli_hint(
            "Or unlink the incorrectly gated reviewer", f"hermes kanban unlink {task_id} {child_ids[0]}",
        ))

    blocked_at = _event_ts(latest_block) or now
    return [Diagnostic(
        kind="review_dependency_deadlock", severity="error",
        title=f"Review handoff blocks {len(child_ids)} dependent task(s)",
        detail="This implementation is sticky-blocked for review while its downstream task(s) require "
               "the implementation to be done or archived before they can run. Complete the finished "
               "phase, unlink the incorrect dependency, or migrate this workflow to the first-class "
               "review lifecycle.",
        actions=actions,
        first_seen_at=blocked_at, last_seen_at=blocked_at, count=len(child_ids),
        data={"blocked_parent_id": task_id, "waiting_child_ids": child_ids, "block_reason": reason},
    )]


def _rule_running_with_open_parents(task, events, runs, now, cfg) -> list[Diagnostic]:
    """A ``running`` card with a direct parent that is not ``done``/``archived``:
    the dependency gate is not holding it (the parent reopened mid-run, or the
    edge predates the running-child refusal) and ``kanban_complete`` will be
    refused until the parents finish. Graph-aware; mutates nothing."""
    if _task_field(task, "status") != "running":
        return []
    graph = cfg.get("_graph")
    if not isinstance(graph, dict):
        return []
    open_parents = [
        parent for parent in (graph.get("parents") or [])
        if isinstance(parent, dict) and parent.get("id")
        and parent.get("status") not in ("done", "archived")
    ]
    if not open_parents:
        return []
    task_id = str(_task_field(task, "id") or "")
    parent_ids = [str(parent["id"]) for parent in open_parents]
    seen_at = int(_task_field(task, "started_at", default=0) or 0) or now
    return [Diagnostic(
        kind="running_with_open_parents", severity="warning",
        title=f"Running while {len(parent_ids)} parent(s) are not done",
        detail="This card is running concurrently with a parent it declares a dependency on, so the "
               "parent's work is not serialised ahead of it and completion will be refused until every "
               "parent is done or archived. Finish the parent, or unlink the edge if it was never meant "
               "to gate this run.",
        actions=[_cli_hint("Unlink the parent that should not gate this run",
                           f"hermes kanban unlink {parent_ids[0]} {task_id}")],
        first_seen_at=seen_at, last_seen_at=now, count=len(parent_ids),
        data={"open_parents": [{"id": p["id"], "status": p.get("status")} for p in open_parents]},
    )]


def _rule_stuck_in_blocked(task, events, runs, now, cfg) -> list[Diagnostic]:
    """Blocked for >= cfg["blocked_stale_hours"] (default 24) with no comment
    or unblock since the last ``blocked`` event."""
    hours = float(cfg.get("blocked_stale_hours", 24))
    if _task_field(task, "status") != "blocked":
        return []
    last_blocked_ts = _latest_event_ts(events, {"blocked"})
    if last_blocked_ts == 0:
        return []
    age_hours = (now - last_blocked_ts) / 3600.0
    if age_hours < hours:
        return []
    # Any comment / unblock after the block breaks the "stale" signal.
    if any(_event_kind(ev) in {"commented", "unblocked"} and _event_ts(ev) > last_blocked_ts
           for ev in events):
        return []
    return [Diagnostic(
        kind="stuck_in_blocked", severity="warning",
        title=f"Task has been blocked for {int(age_hours)}h",
        detail=f"This task transitioned to blocked {int(age_hours)}h ago and has had no comments or "
               f"unblock attempts since. Blocked tasks are waiting for human input — check the block "
               f"reason and either unblock with feedback or answer with a comment.",
        actions=[DiagnosticAction(kind="comment", label="Add a comment / unblock the task",
                                  suggested=True)],
        first_seen_at=last_blocked_ts, last_seen_at=last_blocked_ts, count=1,
        data={"blocked_at": last_blocked_ts, "age_hours": round(age_hours, 1)},
    )]


def _rule_block_unblock_cycling(task, events, runs, now, cfg) -> list[Diagnostic]:
    """>= cfg["block_cycle_threshold"] (default 3) blocked-after-unblocked
    cycles within cfg["block_cycle_window_seconds"] (default 24h). Complements
    ``_rule_stuck_in_blocked``, whose timer any unblock resets, so fast cyclers
    are invisible to it.

    ``_rule_stuck_in_blocked`` resets its timer on any ``commented`` / ``unblocked`` event, so a task that
    cycles every few minutes is invisible to it regardless of how many times it cycles (#29747 gap 1). This
    rule complements that one by counting block→unblock cycles in a sliding window.
    """
    threshold = _positive_int(cfg.get("block_cycle_threshold"), 3)
    window_seconds = float(cfg.get("block_cycle_window_seconds", 24 * 3600))
    cycle_cutoff = now - window_seconds

    # Walk in id (arrival) order — created_at alone can't order events that
    # share a second. A blocked event after >= 1 unblocked since the last
    # counted cycle is a new cycle.
    cycles = 0
    seen_unblock_since_last_cycle = False
    initial_blocked_ts = 0
    last_cycle_blocked_ts = 0
    for ev in events:
        ts = _event_ts(ev)
        if ts < cycle_cutoff:
            continue
        kind = _event_kind(ev)
        if kind == "blocked":
            if initial_blocked_ts == 0:
                initial_blocked_ts = ts
            if seen_unblock_since_last_cycle:
                cycles += 1
                last_cycle_blocked_ts = ts
                seen_unblock_since_last_cycle = False
        elif kind == "unblocked":
            seen_unblock_since_last_cycle = True

    if cycles < threshold:
        return []

    task_id = _task_field(task, "id")
    actions: list[DiagnosticAction] = []
    if task_id:
        cmd = f"hermes kanban events {task_id}"
        actions.append(_cli_hint(f"Check block reasons: {cmd}", cmd, suggested=True))
    return [Diagnostic(
        kind="block_unblock_cycling", severity="warning",
        title=f"Task block→unblock cycled {cycles}x in {int(window_seconds/3600)}h",
        detail=f"This task has been blocked {cycles} times after being unblocked, suggesting the "
               f"unblock is not addressing the root cause and the worker keeps hitting the same wall. "
               f"Review the block reasons in the event history; a different intervention (reassign, "
               f"change scope, archive) may be needed.",
        actions=actions,
        first_seen_at=int(initial_blocked_ts) if initial_blocked_ts else int(now),
        last_seen_at=int(last_cycle_blocked_ts) if last_cycle_blocked_ts else int(now),
        count=cycles,
        data={"cycles": cycles, "window_seconds": int(window_seconds)},
    )]


def _rule_unknown_assignee(task, events, runs, now, cfg) -> list[Diagnostic]:
    """A ``ready`` card the dispatcher refused to spawn: its assignee is not a
    profile in this home (or not in ``kanban.dispatch_profiles``).

    The dispatcher writes ``unknown_assignee`` with classification
    ``capability`` on the first tick; the card never spawns and stays ready.
    Classify it ``capability``, never ``needs_input``: the gap is a missing
    profile/registration (install, allowlist entry or reassignment), not a
    decision for Ro. An explicit ``needs_input`` block lives on a ``blocked``
    card and is a different status, so it is not reclassified here.
    """
    if _task_field(task, "status") != "ready":
        return []
    assignee = _task_field(task, "assignee") or ""
    if not assignee.strip():
        return []
    skip_ts = _skip_event_ts(events, assignee)
    if not skip_ts:
        return []
    task_id = _task_field(task, "id")
    return [Diagnostic(
        kind="unknown_assignee",
        severity="error",
        title=f"Ready card with unknown assignee {assignee!r}",
        detail=(f"The dispatcher refused to spawn this card at its first tick: assignee "
                f"{assignee!r} is not a profile in this home (or is not listed in "
                f"kanban.dispatch_profiles). The card stays in `ready` and is never spawned. "
                f"Install/create the profile, add it to the dispatch allowlist, or reassign "
                f"the card. Classified `capability`, not `needs_input`."),
        actions=[_cli_hint("List profiles", "hermes profile list"),
                 _cli_hint("Reassign the card", f"hermes kanban reassign {task_id}")],
        first_seen_at=skip_ts, last_seen_at=skip_ts, count=1,
        data={"assignee": assignee, "classification": "capability",
              "block_kind": "capability", "since": skip_ts},
    )]


def _rule_preflight_refused(task, events, runs, now, cfg) -> list[Diagnostic]:
    """K-A1: the dispatcher's card-contract preflight refused to spawn this card
    (declared dir workspace missing, code card without a test command). The card
    keeps its lane with a structured reason — this rule turns that event into an
    operator-actionable diagnostic. It auto-clears the moment the card moves: a
    claimed/spawned card is no longer ``ready``/``review``, and a repeated
    refusal is deduplicated on the dispatcher side, so at most one event names
    the current reason. Not a failure loop and no unblock needed."""
    if _task_field(task, "status") not in ("ready", "review"):
        return []
    hits = [ev for ev in events if _event_kind(ev) == "preflight_refused"]
    if not hits:
        return []
    last = hits[-1]
    payload = _parse_payload(last)
    code = payload.get("code") or "unknown"
    ts = _event_ts(last) or now
    task_id = _task_field(task, "id", "")
    if code == "workspace_missing":
        path = payload.get("workspace_path") or "(path)"
        detail = (f"The declared dir workspace '{path}' does not exist on this host, so the "
                  "dispatcher refuses to spawn a worker into a just-created empty dir. "
                  "Create the directory or repoint the card; the next dispatcher tick spawns it.")
        fix_cmd = f"mkdir '{path}'  # then the dispatcher spawns the card on its next tick"
    elif code == "no_test_command":
        detail = ("The card declares 'Preflight: code' but has no 'Test command:' line, so the "
                  "dispatcher cannot verify its work. Add the exact test command to the card "
                  "body, or mark it 'Preflight: readonly' if it is read-only/docs work.")
        fix_cmd = "hermes kanban show " + str(task_id) + "  # add a 'Test command:' line to the body"
    else:
        detail = f"The dispatcher's card-contract preflight refused this card: {payload.get('detail') or code}."
        fix_cmd = "hermes kanban tail " + str(task_id) + "  # inspect the preflight_refused event"
    return [Diagnostic(
        kind="preflight_refused", severity="error",
        title="Dispatcher preflight refused to spawn this card",
        detail=detail,
        actions=[_cli_hint("Fix the card contract", fix_cmd)],
        first_seen_at=ts, last_seen_at=ts, count=1,
        data={"code": code, **{k: v for k, v in payload.items() if k != "code"}},
    )]


def _rule_profile_unavailable(task, events, runs, now, cfg) -> list[Diagnostic]:
    """K-A4: the dispatcher held this card because its assignee declared an
    availability cooldown (``kanban.availability`` in the dispatching home's
    config: unavailable until an instant). The card keeps its lane with the
    instant and reason recorded on a ``profile_unavailable`` event — this rule
    turns that event into an operator-readable diagnostic. It auto-clears when
    the cooldown expires (a tick after the deadline spawns the card, the event
    stops) or the operator removes the cooldown; it never blocks the card.
    severity ``warning``: the card is held on purpose, nothing is failing, and
    the reason names the condition being waited out (a degraded provider, a
    rate-limited account) — until the deadline it recurs, which is correct."""
    if _task_field(task, "status") not in ("ready", "review"):
        return []
    hits = [ev for ev in events if _event_kind(ev) == "profile_unavailable"]
    if not hits:
        return []
    last = hits[-1]
    payload = _parse_payload(last)
    until = payload.get("unavailable_until") or 0
    reason = (payload.get("reason") or "").strip()
    assignee = payload.get("assignee") or _task_field(task, "assignee", "") or "(unassigned)"
    ts = _event_ts(last) or now
    task_id = _task_field(task, "id", "")
    if until and int(now) > int(until):
        # Expired but the card still has not been claimed/spawned: either the
        # tick has not run yet, or the hold was lifted from config while the
        # lane moved — either way the card is dispatchable again, not stuck.
        detail = (
            f"{assignee}'s cooldown expired at {until}; the next dispatcher tick "
            "should spawn this card."
        )
    else:
        until_fmt = (
            f"{int(until)} (unix epoch; see `hermes kanban show {task_id}`)"
            if until else "(unspecified)"
        )
        reason_fmt = f" Reason: {reason}" if reason else ""
        detail = (
            f"{assignee} is in a dispatcher cooldown until {until_fmt}.{reason_fmt} "
            "The card stays ready with no worker and no failure counted; a tick "
            "after the deadline spawns it normally."
        )
    return [Diagnostic(
        kind="profile_unavailable", severity="warning",
        title="Profile is in a dispatcher cooldown",
        detail=detail,
        actions=[_cli_hint(
            "Inspect the hold",
            "hermes kanban show " + str(task_id) + "  # + the profile_unavailable event")],
        first_seen_at=ts, last_seen_at=ts, count=1,
        data={
            "assignee": assignee,
            "unavailable_until": int(until) if until else None,
            "reason": reason,
        },
    )]


def _rule_stranded_in_ready(task, events, runs, now, cfg) -> list[Diagnostic]:
    """Assigned, unclaimed, ``ready`` for >= cfg["stranded_threshold_seconds"]
    (default 30 min). Deliberately age-based and identity-agnostic so it
    catches typo'd assignees, deleted profiles, and down external worker
    pools alike without a registry to curate. Unassigned tasks are excluded —
    the dispatcher's ``skipped_unassigned`` already covers them.

    A card carrying a dispatcher refusal event is reported by
    ``_rule_unknown_assignee`` as ``capability`` so the board does not list it
    twice.
    """
    if _skip_event_ts(events, _task_field(task, "assignee") or ""):
        return []
    threshold_seconds = float(cfg.get("stranded_threshold_seconds", 30 * 60))
    if _task_field(task, "status") != "ready":
        return []
    # A live claim means it's being worked on even without progress yet.
    if _task_field(task, "claim_lock"):
        return []
    assignee = _task_field(task, "assignee") or ""
    if not assignee.strip():
        return []

    # Most recent event that put the task into ready; with none (old task /
    # truncated events) fall back to created_at — over-flagging an ancient
    # task beats missing a stranded one.
    last_ready_ts = _latest_event_ts(events, {"created", "promoted", "reclaimed", "unblocked"})
    if last_ready_ts == 0:
        last_ready_ts = int(_task_field(task, "created_at", default=0) or 0)
    if last_ready_ts == 0:
        return []

    age_seconds = now - last_ready_ts
    if age_seconds < threshold_seconds:
        return []

    age_str = f"{age_seconds / 3600:.1f}h" if age_seconds >= 3600 else f"{int(age_seconds / 60)}m"
    # Escalate with age: <2x threshold warning, 2x-6x error, >6x critical.
    if age_seconds >= threshold_seconds * 6:
        severity = "critical"
    elif age_seconds >= threshold_seconds * 2:
        severity = "error"
    else:
        severity = "warning"

    actions = [
        DiagnosticAction(kind="reassign", label="Reassign to a different worker",
                         payload={"current_assignee": assignee}),
        _cli_hint("Check dispatcher status", "hermes kanban diagnostics"),
    ]
    return [Diagnostic(
        kind="stranded_in_ready", severity=severity,
        title=f"Ready for {age_str} with no worker",
        detail=f"This task has been ready for {age_str} but nothing has claimed it. Common causes: "
               f"assignee {assignee!r} is misspelled, the profile was deleted, or the external worker "
               f"pool for this lane is down. Confirm the assignee is correct and that a worker is "
               f"actually polling for it.",
        actions=actions,
        first_seen_at=last_ready_ts, last_seen_at=last_ready_ts, count=1,
        data={"ready_since": last_ready_ts, "age_seconds": int(age_seconds),
              "assignee": assignee, "threshold_seconds": int(threshold_seconds)},
    )]


def _rule_stale_running(task, events, runs, now, cfg) -> list[Diagnostic]:
    """A ``running`` card whose claim expired >= cfg["stale_running_grace_seconds"]
    (default 1h) ago with no live recorded worker.

    Nothing in the dispatcher is going to free this card — its reclaim paths can decline a
    card whose owner receipt never resolved, and until they could not, the failure was
    invisible: an operator saw only the cards queued behind the profile's worker cap. So the
    jam itself is the signal. Silent in every shape that can still progress: a live claim
    (the owner is still working), a heartbeat inside the dispatcher's max-stale window, a
    foreign host's lock (its pids say nothing here), or a live recorded worker. Read-only.
    """
    grace_seconds = float(cfg.get("stale_running_grace_seconds", 60 * 60))
    if _task_field(task, "status") != "running":
        return []
    from hermes_cli import kanban_db as kb
    expires = kb._to_epoch(_task_field(task, "claim_expires", None))
    if expires is None or (now - expires) < grace_seconds:
        return []
    lock = str(_task_field(task, "claim_lock", "") or "")
    if not lock.startswith(kb._host_prefix()):
        return []
    hb = kb._to_epoch(_task_field(task, "last_heartbeat_at", None))
    if hb is not None and (now - hb) <= kb.DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS:
        return []

    from hermes_cli.kanban_db_dispatch import _worker_alive
    recorded = [(_task_field(task, "worker_pid", None),
                 _task_field(task, "worker_started_at", None))]
    # Only this attempt's pids speak for it: an earlier run's worker that is still alive
    # (or whose number was reused) says nothing about whether the current run is executing.
    run_id = _task_field(task, "current_run_id", None)
    for ev in events:
        if run_id is not None and _task_field(ev, "run_id", None) != run_id:
            continue
        if _event_kind(ev) in {"spawned", "worker_bound"}:
            payload = _parse_payload(ev)
            recorded.append((payload.get("pid"), payload.get("started_at")))
    pids = sorted({int(pid) for pid, _ in recorded if pid})
    if any(_worker_alive(int(pid), started_at) for pid, started_at in recorded if pid):
        return []

    expired_seconds = now - expires
    age_str = (f"{expired_seconds / 3600:.1f}h" if expired_seconds >= 3600
               else f"{int(expired_seconds / 60)}m")
    # Escalate with age: <2x grace warning, 2x-6x error, >6x critical.
    if expired_seconds >= grace_seconds * 6:
        severity = "critical"
    elif expired_seconds >= grace_seconds * 2:
        severity = "error"
    else:
        severity = "warning"

    task_id = str(_task_field(task, "id") or "")
    return [Diagnostic(
        kind="stale_running", severity=severity,
        title=f"Running {age_str} past its expired claim with no live worker",
        detail=f"Nothing is executing this card and nothing has reclaimed it: the claim expired "
               f"{age_str} ago, no heartbeat arrived inside the last hour, and no pid recorded for "
               f"the run ({', '.join(str(p) for p in pids) or 'none'}) is alive. The dispatcher "
               f"declines a reclaim when the run's owner receipt never resolved, so the card can "
               f"hold its profile's worker slot indefinitely while every card queued behind it "
               f"stays deferred. Check the card's log, then reclaim it.",
        actions=[DiagnosticAction(kind="reclaim", label="Reclaim the dead claim", suggested=True),
                 _cli_hint("Reclaim from the CLI", f"hermes kanban reclaim {task_id}")],
        first_seen_at=expires, last_seen_at=expires, count=1,
        data={"claim_expires": expires, "expired_seconds": int(expired_seconds),
              "recorded_pids": pids, "last_heartbeat_at": hb,
              "grace_seconds": int(grace_seconds)},
    )]


# Order matters: earlier rules render first on severity ties.
_RULES: list[RuleFn] = [
    _rule_hallucinated_cards,
    _rule_triage_aux_unavailable,
    _rule_prose_phantom_refs,
    _rule_repeated_failures,
    _rule_repeated_crashes,
    _rule_review_dependency_deadlock,
    _rule_running_with_open_parents,
    _rule_stuck_in_blocked,
    _rule_block_unblock_cycling,
    _rule_unknown_assignee,
    _rule_preflight_refused,
    _rule_profile_unavailable,
    _rule_stranded_in_ready,
    _rule_stale_running,
]


DEFAULT_CONFIG = {
    # Match the dispatcher default (kanban.failure_limit) so repeated-failure
    # diagnostics do not lag behind the default auto-block threshold.
    "failure_threshold": 2,
    # Legacy alias accepted at read time by _rule_repeated_failures.
    "spawn_failure_threshold": 2,
    "crash_threshold": 2,
    "blocked_stale_hours": 24,
    # Below 30 min the signal is dominated by tasks about to be claimed on
    # the next dispatcher tick.
    "stranded_threshold_seconds": 30 * 60,
    # The dispatcher reclaims an expired claim on its own next tick, so a card
    # still `running` an hour past its expiry means every reclaim path declined
    # it. Same hour the heartbeat backstop uses.
    "stale_running_grace_seconds": 60 * 60,
}


def _has_explicit_threshold(cfg: dict) -> bool:
    return "failure_threshold" in cfg or "spawn_failure_threshold" in cfg


def config_from_kanban_config(kanban_cfg: Optional[dict]) -> dict:
    """Diagnostics config from the ``kanban`` section. ``kanban.diagnostics.
    failure_threshold`` is an explicit override; otherwise the threshold is
    ``kanban.failure_limit`` so diagnostics match the dispatcher's breaker."""
    kanban_cfg = kanban_cfg or {}
    diag_cfg = dict(kanban_cfg.get("diagnostics") or {})
    diag_cfg.setdefault(
        "failure_limit", kanban_cfg.get("failure_limit", DEFAULT_CONFIG["failure_threshold"]),
    )
    if not _has_explicit_threshold(diag_cfg):
        diag_cfg["failure_threshold"] = diag_cfg["failure_limit"]
    return diag_cfg


def config_from_runtime_config(raw_config: Optional[dict]) -> dict:
    """Diagnostics config from the full runtime config: folds ``kanban`` through
    ``config_from_kanban_config`` and carries ``kanban``/``auxiliary``/``model``
    through for the triage-aware rules."""
    raw_config = raw_config or {}
    if not isinstance(raw_config, dict):
        return {}
    cfg: dict = {}
    kanban_cfg = raw_config.get("kanban")
    if isinstance(kanban_cfg, dict):
        cfg.update(config_from_kanban_config(kanban_cfg))
        cfg["kanban"] = kanban_cfg
    for key in ("auxiliary", "model"):
        value = raw_config.get(key)
        if value is not None:
            cfg[key] = value
    return cfg


def compute_task_diagnostics(
    task,
    events: list,
    runs: list,
    *,
    now: Optional[int] = None,
    config: Optional[dict] = None,
    graph: Optional[dict] = None,
) -> list[Diagnostic]:
    """Run every rule for one task; critical first, then error, warning; ties
    broken by most-recent ``last_seen_at``."""
    now_ts = int(now if now is not None else time.time())
    config = config or {}
    cfg = {**DEFAULT_CONFIG, **config}
    if graph is not None:
        cfg["_graph"] = graph
    if not _has_explicit_threshold(config) and "failure_limit" in config:
        cfg["failure_threshold"] = _positive_int(
            config.get("failure_limit"), DEFAULT_CONFIG["failure_threshold"],
        )
    out: list[Diagnostic] = []
    for rule in _RULES:
        try:
            out.extend(rule(task, events, runs, now_ts, cfg))
        except Exception:
            # A broken rule must never 500 a whole /board request.
            continue
    severity_idx = {s: i for i, s in enumerate(SEVERITY_ORDER)}
    out.sort(key=lambda d: (-severity_idx.get(d.severity, -1), -(d.last_seen_at or 0)))
    return out


# ===========================================================================
# Board-level doctor (plan 2026-12-13 Task 13 / O5) — read-only health pass.
#
# The rules above are per-task and dashboard-facing; the doctor is one
# whole-board pass behind `hermes kanban doctor` that names MECHANISM-level
# breakage: untyped blocks, missing ro_action payloads, unknown assignees in
# ready, expired claims / stale heartbeats, capped runs past 50% without a
# checkpoint, self-reviews, per-profile cap overruns, concurrent writers on
# one repo, and core-module compilability. Strictly read-only: SELECTs and
# parse-only compile() — no DB writes, no unblock, no reclaim. Every finding
# names its subject so a dirty board yields explicit, greppable errors.
# ===========================================================================

_DOCTOR_CORE_MODULES = (
    "kanban_db.py", "kanban_db_connect.py", "kanban_db_context.py",
    "kanban_db_dispatch.py", "kanban.py", "kanban_checkpoint.py",
    "kanban_diagnostics.py",
)

# Event kinds carrying block provenance; O3 writes the five-field ro_action
# payload on the human kinds (needs_input / capability).
_RO_ACTION_EVENT_KINDS = (
    "blocked", "block_loop_detected", "gave_up", "classified_in_place",
)
_RO_ACTION_REQUIRED_FIELDS = (
    "ro_action", "summary_simple", "options", "recommendation",
    "consequence_if_delayed",
)


@dataclass
class DoctorFinding:
    """One named problem the doctor found. ``subject`` is the task id,
    profile, repo root or module the finding is about."""

    check: str
    severity: str  # "warning" | "error" | "critical"
    subject: str
    message: str
    data: dict = field(default_factory=dict)
    # Why the card is in this state, in the orchestrator's vocabulary:
    # ``capability`` = a system wall no retry clears (missing profile/agent),
    # ``needs_input`` = a decision or config change for Ro. Empty = not classified.
    classification: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DoctorContext:
    """Everything a doctor check may read: the open connection, the evaluation
    instant, the board's ``kanban`` config section, the core-module paths to
    compile, and the board slug."""

    conn: Any
    now: int
    config: dict
    core_module_paths: list[Path]
    board_slug: str


def default_doctor_core_module_paths() -> list[Path]:
    """The core kanban modules of the running install, by real path."""
    pkg_dir = Path(__file__).resolve().parent
    return [pkg_dir / name for name in _DOCTOR_CORE_MODULES]


def _doctor_core_imports(ctx: DoctorContext) -> tuple[str, list[DoctorFinding]]:
    """Parse-compile every core kanban module (no .pyc is written)."""
    findings: list[DoctorFinding] = []
    for path in ctx.core_module_paths:
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except (OSError, SyntaxError, ValueError) as exc:
            findings.append(DoctorFinding(
                check="core_imports", severity="critical", subject=path.name,
                message=f"core module does not compile: {exc}",
                data={"path": str(path)}))
    total = len(ctx.core_module_paths)
    return f"{total - len(findings)}/{total} core module(s) compile", findings


def _doctor_profile_caps(ctx: DoctorContext) -> tuple[str, list[DoctorFinding]]:
    """Running tasks per profile vs ``kanban.max_in_progress_per_profile``."""
    cap = ctx.config.get("max_in_progress_per_profile")
    if not isinstance(cap, int) or cap <= 0:
        cap = None
    rows = ctx.conn.execute(
        "SELECT assignee, COUNT(*) AS n FROM tasks "
        "WHERE status = 'running' AND assignee IS NOT NULL "
        "GROUP BY assignee ORDER BY n DESC, assignee"
    ).fetchall()
    per_profile = {row["assignee"]: row["n"] for row in rows}
    findings = [
        DoctorFinding(
            check="profile_caps", severity="error", subject=f"@{profile}",
            message=f"{n} running task(s) exceed the per-profile cap of {cap}",
            data={"profile": profile, "running": n, "cap": cap})
        for profile, n in per_profile.items()
        if cap is not None and n > cap
    ]
    counts = ", ".join(f"@{p}={n}" for p, n in sorted(per_profile.items()))
    limit = f"cap {cap}/profile" if cap is not None else "no per-profile cap set"
    return f"{limit}: {counts or '(no running tasks)'}", findings


def _doctor_repo_writers(ctx: DoctorContext) -> tuple[str, list[DoctorFinding]]:
    """Running code cards grouped by the Git repo they would write (K-O1 key)."""
    from hermes_cli.kanban_db_dispatch import _writer_repo_key

    memo: dict = {}
    repos: dict[str, tuple[str, list[str]]] = {}
    for row in ctx.conn.execute(
            "SELECT * FROM tasks WHERE status = 'running'").fetchall():
        key = _writer_repo_key(row, ctx.board_slug, memo)
        if key is not None:
            lock_key, root = key
            repos.setdefault(lock_key, (root, []))[1].append(row["id"])
    findings = []
    for root, task_ids in repos.values():
        if len(task_ids) > 1:
            findings.append(DoctorFinding(
                check="repo_writers", severity="error", subject=root,
                message=(f"{len(task_ids)} running code card(s) write the same "
                         f"repo: {', '.join(task_ids)}"),
                data={"repo_root": root, "task_ids": list(task_ids)}))
    writers = sum(len(ids) for _root, ids in repos.values())
    return f"{writers} active writer(s) across {len(repos)} repo(s)", findings


def _doctor_stale_claims(ctx: DoctorContext) -> tuple[str, list[DoctorFinding]]:
    """Running cards with an expired claim or a heartbeat past the
    dispatcher's own stale backstop."""
    from hermes_cli import kanban_db as kb

    findings: list[DoctorFinding] = []
    expired = stale = 0
    for row in ctx.conn.execute(
            "SELECT id, claim_expires, last_heartbeat_at FROM tasks "
            "WHERE status = 'running'").fetchall():
        expires = kb._to_epoch(row["claim_expires"])
        if expires is not None and expires < ctx.now:
            expired += 1
            findings.append(DoctorFinding(
                check="stale_claims", severity="error", subject=row["id"],
                message=f"claim expired {int((ctx.now - expires) / 60)} min ago "
                        f"on a running card",
                data={"claim_expires": expires}))
        hb = kb._to_epoch(row["last_heartbeat_at"])
        if (hb is not None
                and (ctx.now - hb) > kb.DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS):
            stale += 1
            findings.append(DoctorFinding(
                check="stale_claims", severity="warning", subject=row["id"],
                message=(f"no heartbeat for {int((ctx.now - hb) / 60)} min "
                         f"(backstop "
                         f"{kb.DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS // 60} min)"),
                data={"last_heartbeat_at": hb}))
    return f"{expired} expired claim(s), {stale} stale heartbeat(s)", findings


def _doctor_untyped_blocks(ctx: DoctorContext) -> tuple[str, list[DoctorFinding]]:
    """Blocked cards whose ``block_kind`` is NULL (no Ro triage possible)."""
    untyped = ctx.conn.execute(
        "SELECT id FROM tasks WHERE status = 'blocked' AND block_kind IS NULL "
        "ORDER BY id").fetchall()
    total = ctx.conn.execute(
        "SELECT COUNT(*) AS n FROM tasks WHERE status = 'blocked'"
    ).fetchone()["n"]
    findings = [
        DoctorFinding(
            check="untyped_blocks", severity="error", subject=row["id"],
            message="blocked without block_kind — cannot be triaged for Ro",
            data={"task_id": row["id"]})
        for row in untyped
    ]
    return f"{len(untyped)}/{total} blocked task(s) untyped", findings


def _doctor_missing_ro_action(ctx: DoctorContext) -> tuple[str, list[DoctorFinding]]:
    """``needs_input``/``capability`` blocks whose blocking event lacks the
    five-field ro_action payload (O3 contract)."""
    from hermes_cli import kanban_db as kb

    findings: list[DoctorFinding] = []
    rows = ctx.conn.execute(
        "SELECT id, block_kind FROM tasks WHERE status = 'blocked' "
        "AND block_kind IN ('needs_input', 'capability') ORDER BY id"
    ).fetchall()
    for row in rows:
        ev = ctx.conn.execute(
            "SELECT kind, payload FROM task_events WHERE task_id = ? "
            f"AND kind IN ({', '.join('?' * len(_RO_ACTION_EVENT_KINDS))}) "
            "ORDER BY id DESC LIMIT 1",
            (row["id"], *_RO_ACTION_EVENT_KINDS),
        ).fetchone()
        if ev is None:
            findings.append(DoctorFinding(
                check="missing_ro_action", severity="error", subject=row["id"],
                message=(f"blocked as {row['block_kind']} but no blocking "
                         f"event carries the ro_action payload"),
                data={"block_kind": row["block_kind"]}))
            continue
        payload = kb._json_dict(ev["payload"])
        missing = [f for f in _RO_ACTION_REQUIRED_FIELDS if not payload.get(f)]
        opts = payload.get("options")
        if (isinstance(opts, list) and opts and payload.get("recommendation")
                and payload["recommendation"] not in opts):
            missing.append("recommendation (not in options)")
        if missing:
            findings.append(DoctorFinding(
                check="missing_ro_action", severity="error", subject=row["id"],
                message=(f"blocked as {row['block_kind']} via {ev['kind']} "
                         f"event without a complete ro_action payload "
                         f"({', '.join(missing)})"),
                data={"block_kind": row["block_kind"], "event_kind": ev["kind"],
                      "missing_fields": missing}))
    return (f"{len(rows)} human-kind block(s), {len(findings)} without "
            f"ro_action payload", findings)


def unknown_assignee_classification(assignee: str) -> str:
    """Classify a ready card the dispatcher will not spawn, in Ro's vocabulary.

    ``capability`` — the assignee is not a live profile here: a system wall no
    retry or agent clears, and the dispatcher will never spawn it. It is NOT a
    decision for Ro, so it must never be reported as ``needs_input``; the fixes
    (create/install the profile, or reassign the card) are capability fixes.

    ``needs_input`` — the one exception: the assignee IS a live profile this
    home refuses to claim because ``kanban.dispatch_profiles`` is set and
    excludes it. That is an operator config decision (add the profile to the
    allowlist or reassign), not a missing capability.

    Returns ``capability`` when the profile roster cannot be read (fail-safe:
    the report still names the card and the missing assignee).
    """
    try:
        from hermes_cli import kanban_db_dispatch as kbd
        from hermes_cli import profiles
    except Exception:
        return "capability"
    try:
        if not profiles.profile_exists(assignee):
            return "capability"
        allowlist = kbd._dispatch_profile_allowlist(str)
        if allowlist is not None:
            from hermes_cli.profiles import normalize_profile_name

            if normalize_profile_name(assignee) not in allowlist:
                return "needs_input"
        # Live and claimable: the dispatcher would spawn it, so this helper is
        # not called for it — never invent a classification, default to
        # capability (the only one that applies to a skipped card).
        return "capability"
    except Exception:
        return "capability"


def _doctor_unknown_assignees(ctx: DoctorContext) -> tuple[str, list[DoctorFinding]]:
    """Ready cards the dispatcher cannot spawn: no live profile here (or the
    per-home allowlist excludes it).

    Detection reuses the dispatcher's own predicate so the report never flags a
    card the dispatcher would claim — and never stays silent about one it would
    skip. Every finding carries :func:`unknown_assignee_classification`.
    """
    from hermes_cli import kanban_db as kb

    try:
        spawnable = _profile_spawnable_predicate()
    except Exception:
        return "profile roster unreadable — check skipped", []
    rows = ctx.conn.execute(
        "SELECT id, assignee FROM tasks WHERE status = 'ready' "
        "AND assignee IS NOT NULL AND TRIM(assignee) != '' ORDER BY id"
    ).fetchall()
    findings = [
        DoctorFinding(
            check="unknown_assignees",
            severity="error",
            subject=row["id"],
            message=(f"ready but assigned to unknown profile "
                     f"'{row['assignee']}' — the dispatcher will never spawn it"),
            data={"assignee": row["assignee"]},
            classification=unknown_assignee_classification(row["assignee"]),
        )
        for row in rows
        if not spawnable(row["assignee"])
    ]
    return (f"{len(rows)} assigned ready task(s), {len(findings)} not spawnable",
            findings)


def _profile_spawnable_predicate() -> Callable[[str], bool]:
    """The dispatcher's own "would this assignee spawn here?" predicate.

    Falls back to the on-disk roster when the dispatch module cannot be
    imported, so a broken dispatch module cannot blind the check: unknown then
    means "no profile directory on disk", exactly like before O6.
    """
    try:
        from hermes_cli import kanban_db_dispatch as kbd

        predicate = kbd._profile_exists_fn()
    except Exception:
        from hermes_cli import kanban_db as kb

        on_disk = set(kb.list_profiles_on_disk())
        return lambda name: name in on_disk
    if predicate is None:
        # Profiles unimportable and no allowlist: the dispatcher trusts the
        # assignee and would claim it, so there is no wall to report.
        return lambda name: True
    return predicate


def _doctor_missing_checkpoints(ctx: DoctorContext) -> tuple[str, list[DoctorFinding]]:
    """Capped runs past 50% (80%) of their limit without a current-attempt
    checkpoint — the same window the dispatcher's checkpoint policy uses."""
    from hermes_cli import kanban_checkpoint as kcp
    from hermes_cli import kanban_db as kb

    rows = ctx.conn.execute(
        "SELECT t.id AS task_id, t.current_run_id AS run_id, "
        "       t.max_runtime_seconds AS limit_seconds, "
        "       COALESCE(r.started_at, t.started_at) AS started_at "
        "FROM tasks t LEFT JOIN task_runs r ON r.id = t.current_run_id "
        "WHERE t.status = 'running' AND t.max_runtime_seconds IS NOT NULL"
    ).fetchall()
    findings: list[DoctorFinding] = []
    capped = 0
    for row in rows:
        limit = int(row["limit_seconds"] or 0)
        if limit <= 0:
            continue
        capped += 1
        started = kb._to_epoch(row["started_at"])
        if started is None:
            continue
        elapsed = max(0, ctx.now - started)
        if elapsed < limit * kcp.DUE_FRACTION:
            continue
        checkpoint = None
        if row["run_id"] is not None:
            checkpoint = kcp.current_run_checkpoint(
                ctx.conn, row["task_id"], int(row["run_id"]), started)
        if checkpoint is not None:
            continue
        severity = ("error" if elapsed >= limit * kcp.OVERDUE_FRACTION
                    else "warning")
        findings.append(DoctorFinding(
            check="missing_checkpoints", severity=severity, subject=row["task_id"],
            message=(f"run at {int(elapsed * 100 / limit)}% of its {limit}s "
                     f"cap with no current-attempt checkpoint"),
            data={"progress_percent": int(elapsed * 100 / limit),
                  "limit_seconds": limit, "run_id": row["run_id"]}))
    return (f"{capped} capped run(s), {len(findings)} past 50% without "
            f"checkpoint", findings)


def _doctor_self_reviews(ctx: DoctorContext) -> tuple[str, list[DoctorFinding]]:
    """Review handoffs where the reviewer is (or became) the implementer."""
    from hermes_cli import kanban_db as kb

    findings: list[DoctorFinding] = []
    rows = ctx.conn.execute(
        "SELECT id, assignee FROM tasks WHERE status = 'review' ORDER BY id"
    ).fetchall()
    for row in rows:
        ev = ctx.conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? "
            "AND kind = 'review_requested' ORDER BY id DESC LIMIT 1",
            (row["id"],),
        ).fetchone()
        if ev is None:
            continue  # legacy review card with no handoff provenance
        payload = kb._json_dict(ev["payload"])
        implementer = payload.get("implementer")
        reviewer = payload.get("reviewer")
        if implementer and reviewer and reviewer == implementer:
            findings.append(DoctorFinding(
                check="self_reviews", severity="error", subject=row["id"],
                message="review handoff routed to its own implementer",
                data={"reviewer": reviewer, "implementer": implementer}))
        elif not reviewer and row["assignee"] and row["assignee"] == implementer:
            findings.append(DoctorFinding(
                check="self_reviews", severity="error", subject=row["id"],
                message="review card assigned to its own implementer",
                data={"reviewer": row["assignee"], "implementer": implementer}))
    return f"{len(rows)} review card(s), {len(findings)} self-review(s)", findings


_DOCTOR_CHECKS = [
    ("core_imports", "Core module compilation", _doctor_core_imports),
    ("profile_caps", "Per-profile caps & running tasks", _doctor_profile_caps),
    ("repo_writers", "Active writers per repo", _doctor_repo_writers),
    ("stale_claims", "Expired claims / stale heartbeats", _doctor_stale_claims),
    ("untyped_blocks", "Blocked tasks without block_kind", _doctor_untyped_blocks),
    ("missing_ro_action", "Human blocks without ro_action", _doctor_missing_ro_action),
    ("unknown_assignees", "Ready tasks with unknown assignee", _doctor_unknown_assignees),
    ("missing_checkpoints", "Runs past 50% without checkpoint", _doctor_missing_checkpoints),
    ("self_reviews", "Reviewer == implementer", _doctor_self_reviews),
]


def run_board_doctor(
    conn,
    *,
    now: Optional[int] = None,
    config: Optional[dict] = None,
    core_module_paths: Optional[list[Path]] = None,
    board_slug: Optional[str] = None,
) -> dict:
    """One read-only health pass over the board ``conn``.

    Returns ``{board, generated_at, ok, checks, findings, counts}``; ``ok`` is
    True only with zero findings. Never writes, never unblocks — callers
    render the dict (human) or ship it (``--json``) as-is.
    """
    now_ts = int(now if now is not None else time.time())
    if board_slug is None:
        try:
            from hermes_cli import kanban_db as kb

            board_slug = kb.get_current_board()
        except Exception:
            board_slug = "default"
    ctx = DoctorContext(
        conn=conn, now=now_ts, config=config or {},
        core_module_paths=(list(core_module_paths) if core_module_paths is not None
                           else default_doctor_core_module_paths()),
        board_slug=board_slug,
    )
    checks: list[dict] = []
    findings: list[DoctorFinding] = []
    for check_id, _label, fn in _DOCTOR_CHECKS:
        try:
            summary, check_findings = fn(ctx)
        except Exception as exc:  # a broken check must not kill the report
            summary = f"check failed: {exc}"
            check_findings = [DoctorFinding(
                check=check_id, severity="critical", subject=check_id,
                message=f"doctor check raised: {exc}", data={})]
        findings.extend(check_findings)
        checks.append({
            "check": check_id, "ok": not check_findings, "summary": summary,
            "findings": [f.to_dict() for f in check_findings],
        })
    counts: dict[str, int] = {"critical": 0, "error": 0, "warning": 0}
    for f in findings:
        counts[f.severity] = counts.get(f.severity, 0) + 1
    counts["total"] = len(findings)
    return {
        "board": ctx.board_slug, "generated_at": now_ts,
        "ok": not findings, "checks": checks,
        "findings": [f.to_dict() for f in findings], "counts": counts,
    }


def format_doctor_report(report: dict) -> str:
    """Human rendering: one line per check, findings under failing checks."""
    name_width = max(len(check_id) for check_id, _l, _f in _DOCTOR_CHECKS)
    lines = [f"kanban doctor — board {report.get('board') or 'default'}"]
    for entry in report.get("checks", []):
        mark = "OK  " if entry["ok"] else "FAIL"
        lines.append(f"  {mark}  {entry['check']:<{name_width}}  {entry['summary']}")
        for f in entry["findings"]:
            classification = f.get("classification")
            tag = f" [{classification}]" if classification else ""
            lines.append(
                f"        [{f['severity']}]{tag} {f['subject']}: {f['message']}")
    if report.get("ok"):
        lines.append(f"board OK — {len(report.get('checks', []))} check(s), 0 finding(s)")
    else:
        counts = report.get("counts", {})
        breakdown = ", ".join(
            f"{counts[k]} {k}" for k in ("critical", "error", "warning")
            if counts.get(k))
        lines.append(
            f"board UNHEALTHY — {len(report.get('checks', []))} check(s), "
            f"{counts.get('total', 0)} finding(s) ({breakdown})")
    return "\n".join(lines)
