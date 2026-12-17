"""Where a session's work actually ran: an observed receipt of model destinations and tool hosts.

Each surface that does work for a session notes it here as it happens: the main loop's model calls
(``turn_usage.record_response_usage`` on success; a failed attempt in ``turn_api_error.handle_api_error``,
the invalid-response and truncation handlers, or in the streaming layer / refusal handler when the retry loop
never sees it, each on the route the request was sent on), auxiliary model calls (``auxiliary_hooks``), tool calls (``tool_executor``: the terminal
backend a host tool ran on, or the kind of service a tool reaches) and the subagents a turn spawned
(``subagents/results``). ``receipt`` rolls the session (plus its children) up into steps with a place
(this computer / private network / cloud / unknown, from the destination's address) and a charge, and
``receipt_lines`` renders them for ``/usage``.

A place describes the destination Hermes sent to, nothing beyond it: a loopback or private address says
neither who runs that server nor where it forwards requests, so it implies no price and no local-only path.
The verdict never claims more than was observed: any cloud destination makes it a cloud run, and a
step whose place is unknown, or work the transcript shows but this process did not see (turns run
before a restart), keeps it from reading as local-only. A failed attempt is listed with no charge
instead of an invented one. Hermes's own downloads (updates, installs, model catalogs) are not task
egress and are not counted; neither is network traffic made by commands inside a terminal.

The ledger is in memory, per process, keyed by session id and bounded (oldest sessions dropped).
"""

from __future__ import annotations

import ipaddress
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import Enum
from typing import Any, Iterable, Optional, TypeGuard
from urllib.parse import urlparse

from hermes_constants import hermes_home_key

from agent.i18n import t
from agent.usage_pricing import format_cost_label

__all__ = [
    "HOST_TOOLS",
    "Place",
    "Receipt",
    "Step",
    "Verdict",
    "agent_receipt_lines",
    "begin_dispatch",
    "cancel_dispatch",
    "link_child",
    "note_extra_attempt",
    "note_failed_attempt",
    "note_model_call",
    "note_tool_call",
    "note_tool_place",
    "note_unseen_failure",
    "receipt",
    "receipt_lines",
    "served_aggregator_route",
    "session_receipt",
    "take_dispatch_route",
]


class Place(Enum):
    DEVICE = "device"
    NETWORK = "network"
    CLOUD = "cloud"
    UNKNOWN = "unknown"


class Verdict(Enum):
    NOTHING = "nothing"
    LOCAL = "local"
    CLOUD = "cloud"
    UNKNOWN = "unknown"


_MAX_SESSIONS = 256
_CGNAT = ipaddress.IPv4Network("100.64.0.0/10")
# Names no public resolver answers: where they point is only known from an address Hermes never saw.
_PRIVATE_NAME_SUFFIXES = (".local", ".internal", ".lan", ".home.arpa", ".localdomain")

# Terminal backends by where their commands run; a backend missing here (plugins) is unknown.
_BACKEND_PLACES = {
    "local": Place.DEVICE, "docker": Place.DEVICE, "podman": Place.DEVICE, "singularity": Place.DEVICE,
    "device": Place.DEVICE, "ssh": Place.UNKNOWN,
    "modal": Place.CLOUD, "daytona": Place.CLOUD, "vercel_sandbox": Place.CLOUD,
}
# Tools that run on the session's terminal backend.
HOST_TOOLS = frozenset({"terminal", "process_manage", "execute_code", "read_file", "write_file", "patch", "search_files"})
# Tools that only touch Hermes's own state in this process: no step of their own.
_IN_PROCESS_TOOLS = frozenset({
    "todo_list", "memory", "clarify", "session_search", "skill_view", "skills_list", "skill_manage", "delegate_task",
})
_BROWSER_PLACES = {"local": Place.DEVICE, "cloud": Place.CLOUD}


@dataclass
class Step:
    """One destination: ``kind`` is planner / auxiliary / subagent / tools / web / other; ``name`` the model
    (or backend, or tool); ``host`` the endpoint host when known."""

    kind: str
    name: str
    host: str
    place: Place
    task: str = ""
    calls: int = 0
    failed: int = 0
    cost_usd: float = 0.0  # sum over the ``priced`` calls
    priced: int = 0  # successful calls with a known amount (a known $0 included)
    included: int = 0  # successful calls a subscription covers


@dataclass
class _Ledger:
    steps: OrderedDict[tuple, Step] = field(default_factory=OrderedDict)
    children: list[str] = field(default_factory=list)
    observed_tools: int = 0
    browser_routes: OrderedDict[str, str] = field(default_factory=OrderedDict)


@dataclass(frozen=True)
class Receipt:
    steps: tuple[Step, ...]
    unrecorded_model_calls: int
    unrecorded_tool_calls: int
    verdict: Verdict


_lock = threading.Lock()
_ledgers: OrderedDict[tuple[str, str], _Ledger] = OrderedDict()


def _ledger(session_id: str) -> _Ledger:
    key = (hermes_home_key(), session_id)
    ledger = _ledgers.get(key)
    if ledger is None:
        ledger = _ledgers[key] = _Ledger()
        while len(_ledgers) > _MAX_SESSIONS:
            _ledgers.popitem(last=False)
    else:
        _ledgers.move_to_end(key)
    return ledger


def _host_of(base_url: str) -> str:
    try:
        return (urlparse(base_url if "://" in base_url else f"//{base_url}").hostname or "").lower()
    except ValueError:
        return ""


def _address_place(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> Place:
    addr = getattr(addr, "ipv4_mapped", None) or addr
    if addr.is_loopback or addr.is_unspecified:
        return Place.DEVICE
    if addr.is_private or addr.is_link_local or addr in _CGNAT:
        return Place.NETWORK
    return Place.CLOUD if addr.is_global else Place.UNKNOWN


def endpoint_place(base_url: str) -> Place:
    """Where a model endpoint's address is, from the parsed address alone: loopback is this computer, a private,
    link-local or tailnet (CGNAT) range is a private network, a global address is cloud. ``localhost`` names
    loopback; any other name that is not publicly resolvable (single-label, ``.local``, ``.internal``) was never
    seen as an address, so it is unknown, and a public DNS name (``10.1.example.com`` too) is cloud."""
    host = _host_of(base_url or "")
    if not host:
        return Place.UNKNOWN
    try:
        return _address_place(ipaddress.ip_address(host))
    except ValueError:
        pass
    if host == "localhost" or host.endswith(".localhost"):
        return Place.DEVICE
    if "." not in host.rstrip(".") or host.rstrip(".").endswith(_PRIVATE_NAME_SUFFIXES):
        return Place.UNKNOWN
    return Place.CLOUD


def note_model_call(
    session_id: str, *, kind: str, model: str, base_url: str, ok: bool, task: str = "",
    cost_usd: Optional[float] = None, cost_status: Optional[str] = None,
) -> None:
    """One model attempt for *session_id*: ``kind`` planner or auxiliary (``task`` names the side task).
    A failed attempt adds no cost."""
    if not session_id:
        return
    host = _host_of(base_url or "")
    key = (kind, task, model or "", host)
    with _lock:
        steps = _ledger(session_id).steps
        step = steps.get(key)
        if step is None:
            step = steps[key] = Step(kind=kind, name=model or "", host=host, place=endpoint_place(base_url), task=task)
        if not ok:
            step.failed += 1
            return
        step.calls += 1
        if cost_status == "included":
            step.included += 1
        elif cost_status != "unknown" and _amount(cost_usd):
            step.priced += 1
            step.cost_usd += float(cost_usd)


def _amount(value: Any) -> TypeGuard[float]:
    """A dollar amount a receipt can sum: a finite, non-negative real number (never a bool or a string)."""
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value < 1e9


def receipt_session_id(agent: Any) -> str:
    """Sessionless callers can use model and compression helpers without recording a receipt."""
    return str(getattr(agent, "session_id", "") or "")


# --- Main-loop dispatches ------------------------------------------------------------------------------
# ``perform_api_call`` records the route each request leaves on (``begin_dispatch``). The one turn-level note
# for that request (success, error, refusal, invalid or truncated response) takes it, so a ``/model`` or
# fallback switch after dispatch can neither move the note to the new route nor add a second one, and a
# failure raised before anything was sent (a build error, the stale-call breaker) finds no dispatch to note.
_DISPATCH_ATTR = "_where_ran_dispatch"


def _live_route(agent: Any) -> tuple[str, str]:
    return str(getattr(agent, "model", "") or ""), str(getattr(agent, "base_url", "") or "")


def advisor_sources(agent: Any, *, take: bool = False) -> dict:
    """Track advisor facades across route changes; detach the batch at settlement."""
    sources = getattr(agent, "_turn_advisor_sources", None)
    if not isinstance(sources, dict):
        sources = {}
        if not take:
            agent._turn_advisor_sources = sources
    elif take:
        agent._turn_advisor_sources = {}
    return sources


def begin_dispatch(agent: Any) -> None:
    """A main-loop request is about to leave on *agent*'s current route."""
    client = getattr(agent, "client", None) if getattr(agent, "provider", None) == "moa" else None
    if client is not None:
        # An outer fallback can replace the facade before the turn settles.
        owners = advisor_sources(agent)
        model, endpoint = _live_route(agent)
        owners[id(client)] = (client, ("moa", endpoint, model, getattr(agent, "_turn_route_task", "") or ""))
    # MoA resolves the actual destination inside the call. The client replaces this
    # dictionary on dispatch, so its previous value cannot identify a new request.
    setattr(agent, _DISPATCH_ATTR, (_live_route(agent), client, getattr(client, "last_aggregator_route", None)))


def cancel_dispatch(agent: Any) -> None:
    """The pending request never left (refused before any network call): nothing to note for it."""
    setattr(agent, _DISPATCH_ATTR, None)


def _resolved_for_dispatch(client: Any, previous: Any) -> Optional[dict]:
    resolved = getattr(client, "last_aggregator_route", None)
    return resolved if isinstance(resolved, dict) and resolved is not previous else None


def _dispatch_route(agent: Any, *, take: bool) -> Optional[tuple[str, str]]:
    route = getattr(agent, _DISPATCH_ATTR, None)
    if not isinstance(route, tuple):
        return None
    if take:
        cancel_dispatch(agent)
    sent, client, previous = route
    if client is None:
        return sent
    resolved = _resolved_for_dispatch(client, previous)
    if resolved is None:
        return sent[0], ""
    return str(resolved.get("model") or sent[0]), str(resolved.get("base_url") or "")


def served_aggregator_route(agent: Any) -> Optional[dict]:
    """The MoA aggregator route the pending request was really served on (a fallback's, not the configured
    slot's), without consuming the dispatch; None when it is not a MoA dispatch or no route was resolved for it."""
    route = getattr(agent, _DISPATCH_ATTR, None)
    if not isinstance(route, tuple) or route[1] is None:
        return None
    return _resolved_for_dispatch(route[1], route[2])


def take_dispatch_route(agent: Any) -> tuple[str, str]:
    """``(model, base_url)`` the answered request was sent on (consumed), else *agent*'s current route."""
    return _dispatch_route(agent, take=True) or _live_route(agent)


def _note_route_failure(agent: Any, route: tuple[str, str]) -> None:
    note_model_call(receipt_session_id(agent), kind="planner", model=route[0], base_url=route[1],
                    ok=False)


def note_failed_attempt(agent: Any) -> None:
    """The pending main-loop request failed (an error, a refusal, an invalid or truncated response): listed on
    the route it was sent on, never priced, at most once. No pending dispatch means nothing was sent."""
    route = _dispatch_route(agent, take=True)
    if route is not None:
        _note_route_failure(agent, route)


def recorded_summary_attempt(agent: Any, attempt: Any, retry_count: int) -> str:
    """The iteration limit summary bypasses the main loop; account for each retry here."""

    begin_dispatch(agent)
    try:
        text = attempt(retry_count)
    except BaseException:
        note_failed_attempt(agent)
        raise
    model, endpoint = take_dispatch_route(agent)
    note_model_call(receipt_session_id(agent), kind="planner", model=model, base_url=endpoint, ok=bool(text))
    return text


def note_extra_attempt(agent: Any) -> None:
    """A failed request inside the pending dispatch (a stream retry, a failed non-streaming probe) whose error
    never reaches the turn loop: noted on the dispatch's route, leaving the dispatch for its own note."""
    _note_route_failure(agent, _dispatch_route(agent, take=False) or _live_route(agent))


def note_unseen_failure(agent: Any, result: dict, retry: bool) -> bool:
    """After a failed streaming attempt (``retry``: the stream layer reopens it): note it when the turn's retry
    loop will never see it, because it is retried here or answered by the non-streaming re-issue (no error left
    in *result*). One that propagates is noted by :func:`note_failed_attempt`. Returns *retry*."""
    if retry or result.get("error") is None:
        note_extra_attempt(agent)
    return retry


def note_browser_route(backend: str) -> None:
    """Keep the actual browser choice across parallel tool completion, never a configured default."""
    from approval.context import _approval_session_id, _approval_tool_call_id
    sid, call_id = _approval_session_id.get(), _approval_tool_call_id.get()
    if sid and call_id:
        with _lock:
            routes = _ledger(sid).browser_routes
            routes[call_id] = backend
            if len(routes) > 512:
                routes.popitem(last=False)


def note_tool_place(agent: Any, tool_name: str, args: dict, task_id: str, call_id: str = "") -> None:
    """One tool call *agent* ran: a host tool's terminal backend (``device="user"`` is the user's computer),
    else the kind of service the tool reaches."""
    backend = None
    if tool_name in HOST_TOOLS:
        if args.get("device") == "user":
            backend = "device"
        else:
            from terminal_backends.workspace_paths import _terminal_env_type_for_task  # health: allow PLC0415 -- terminal backends import the tools layer
            backend = _terminal_env_type_for_task(task_id or "default")
    sid = receipt_session_id(agent)
    if sid and tool_name == "browser_exec":
        with _lock:
            backend = _ledger(sid).browser_routes.pop(call_id, None)
    note_tool_call(sid, tool_name, backend)


def tool_step(tool_name: str, backend: Optional[str]) -> Optional[tuple[str, str, Place]]:
    """``(kind, name, place)`` for one tool call, or None for a tool that stays inside Hermes."""
    if tool_name in _IN_PROCESS_TOOLS:
        return None
    if tool_name in HOST_TOOLS:
        name = (backend or "").lower()
        return ("tools", name, _BACKEND_PLACES.get(name, Place.UNKNOWN)) if name else ("tools", "", Place.UNKNOWN)
    if tool_name == "browser_exec":
        return ("web", tool_name, _BROWSER_PLACES.get(backend or "", Place.UNKNOWN))
    if tool_name.startswith("web_"):
        return ("web", tool_name, Place.CLOUD)
    return ("other", tool_name, Place.UNKNOWN)


def note_tool_call(session_id: str, tool_name: str, backend: Optional[str] = None, *, nested: bool = False) -> None:
    """One tool call for *session_id*; *backend* is the terminal backend a host tool ran on."""
    if not session_id:
        return
    step = tool_step(tool_name, backend)
    with _lock:
        ledger = _ledger(session_id)
        # In-process tools have transcript rows but no destination. Nested calls have the reverse.
        if not nested:
            ledger.observed_tools += 1
        if step is None:
            return
        kind, name, place = step
        entry = ledger.steps.get(step)
        if entry is None:
            entry = ledger.steps[step] = Step(kind=kind, name=name, host="", place=place)
        entry.calls += 1


def link_child(parent_session_id: str, child_session_id: str) -> None:
    """A subagent session that ran for *parent_session_id*: its steps join the parent's receipt."""
    if not parent_session_id or not child_session_id or parent_session_id == child_session_id:
        return
    with _lock:
        children = _ledger(parent_session_id).children
        if child_session_id not in children:
            children.append(child_session_id)


def _collect(session_id: str, kind_override: str = "", seen: Optional[set[str]] = None) -> list[Step]:
    seen = seen if seen is not None else set()
    if session_id in seen:
        return []
    seen.add(session_id)
    ledger = _ledgers.get((hermes_home_key(), session_id))
    if ledger is None:
        # A linked child without observations may have fallen out of the bounded cache.
        return [Step("subagent", "", "", Place.UNKNOWN)] if kind_override else []
    out = [replace(s, kind=kind_override if kind_override and s.kind == "planner" else s.kind)
           for s in ledger.steps.values()]
    for child in ledger.children:
        out += _collect(child, "subagent", seen)
    return out


def _verdict(steps: Iterable[Step], unrecorded: int) -> Verdict:
    places = {s.place for s in steps}
    if Place.CLOUD in places:
        return Verdict.CLOUD
    if not places and not unrecorded:
        return Verdict.NOTHING
    if Place.UNKNOWN in places or unrecorded:
        return Verdict.UNKNOWN
    return Verdict.LOCAL


def receipt(session_id: str, *, transcript_model_calls: int = 0, transcript_tool_calls: int = 0) -> Receipt:
    """The session's receipt. ``transcript_*`` are what the stored transcript holds (assistant replies,
    tool results): anything beyond what this process observed ran unrecorded and counts as unknown."""
    with _lock:
        steps = _collect(session_id)
        own = _ledgers.get((hermes_home_key(), session_id))
        seen_tools = own.observed_tools if own else 0
        own_steps = list(own.steps.values()) if own is not None else []
    seen_model = sum(s.calls for s in own_steps if s.kind == "planner")

    model_gap = max(0, transcript_model_calls - seen_model)
    tool_gap = max(0, transcript_tool_calls - seen_tools)
    return Receipt(steps=tuple(steps), unrecorded_model_calls=model_gap, unrecorded_tool_calls=tool_gap,
                   verdict=_verdict(steps, model_gap + tool_gap))


_KIND_LABELS = {
    "planner": "where_ran.kind_planner", "auxiliary": "where_ran.kind_auxiliary",
    "subagent": "where_ran.kind_subagent", "tools": "where_ran.kind_tools",
    "web": "where_ran.kind_web", "other": "where_ran.kind_other",
}
_PLACE_LABELS = {
    Place.DEVICE: "where_ran.place_device", Place.NETWORK: "where_ran.place_network",
    Place.CLOUD: "where_ran.place_cloud", Place.UNKNOWN: "where_ran.place_unknown",
}
_VERDICT_LABELS = {
    Verdict.NOTHING: "where_ran.verdict_nothing", Verdict.LOCAL: "where_ran.verdict_local",
    Verdict.CLOUD: "where_ran.verdict_cloud", Verdict.UNKNOWN: "where_ran.verdict_unknown",
}


def _what(step: Step) -> str:
    if step.kind == "tools":
        return t("where_ran.tools_on", backend=step.name) if step.name else t("where_ran.tools_unknown_backend")
    name = f"{step.task}: {step.name}" if step.task else step.name
    return f"{name} @ {step.host}" if step.host else name or "?"


def _charge(step: Step) -> str:
    """What *step*'s successful calls cost: an estimate over the priced ones (a known $0 included), the calls a
    plan covers, and how many had no price. Unpriced calls are never folded into the estimate."""
    if step.kind not in {"planner", "auxiliary", "subagent"} or not step.calls:
        return ""
    unpriced = max(0, step.calls - step.priced - step.included)
    if unpriced == step.calls:
        return t("where_ran.charge_unknown")
    parts = []
    if step.priced:
        parts.append(t("where_ran.charge_estimate", cost=format_cost_label(Decimal(str(step.cost_usd)))))
    if step.included:
        parts.append(t("where_ran.charge_included"))
    if unpriced:
        parts.append(t("where_ran.charge_unpriced", count=unpriced))
    return ", ".join(parts)


def _step_line(step: Step) -> str:
    parts = [t(_PLACE_LABELS[step.place])]
    if step.calls:
        parts.append(t("where_ran.calls", count=step.calls))
    if step.failed:
        parts.append(t("where_ran.failed", count=step.failed))
    if charge := _charge(step):
        parts.append(charge)
    return f"{t(_KIND_LABELS[step.kind]):<11} {_what(step)} · {' · '.join(parts)}"


def receipt_lines(rec: Receipt) -> list[str]:
    """``/usage``'s "where it ran" block for *rec*."""
    lines = [t("where_ran.header"), "─" * 40]
    lines += [_step_line(step) for step in rec.steps]
    if rec.unrecorded_model_calls:
        lines.append(t("where_ran.unrecorded_model", count=rec.unrecorded_model_calls))
    if rec.unrecorded_tool_calls:
        lines.append(t("where_ran.unrecorded_tools", count=rec.unrecorded_tool_calls))
    lines.append(t(_VERDICT_LABELS[rec.verdict]))
    lines.append(t("where_ran.not_counted"))
    return lines


def transcript_counts(messages: Iterable[Any]) -> tuple[int, int]:
    """``(assistant replies, tool results)`` in a stored transcript."""
    model = tools = 0
    for msg in messages or ():
        role = msg.get("role") if isinstance(msg, dict) else None
        model += role == "assistant"
        tools += role == "tool"
    return model, tools


def session_receipt(session_id: str, messages: Iterable[Any]) -> Receipt:
    """*session_id*'s receipt checked against its transcript *messages*."""
    model, tools = transcript_counts(messages)
    return receipt(session_id, transcript_model_calls=model, transcript_tool_calls=tools)


def agent_receipt_lines(agent: Any, messages: Iterable[Any]) -> list[str]:
    """The block for a live agent's session, checked against its transcript."""
    return receipt_lines(session_receipt(str(getattr(agent, "session_id", "") or ""), messages))


# --- Managed-worker transport -------------------------------------------------------------------------
# A managed session's agent runs in a worker process with its own ledger. The worker sends one snapshot of
# what it observed (``export_observations``) before its result frame; the owner adds it to the session of the
# execution it verified (``merge_observations``). The frame names no session: a worker can only add to its own.

_WIRE_VERSION = 2
_WIRE_MAX_STEPS = 256
_WIRE_MAX_TEXT = 512
_WIRE_KINDS = frozenset(_KIND_LABELS)
_WIRE_STEP_FIELDS = frozenset({"kind", "name", "host", "place", "task", "calls", "failed", "cost_usd", "priced", "included"})


def _wire_step(step: Step) -> dict:
    return {"kind": step.kind, "name": step.name[:_WIRE_MAX_TEXT], "host": step.host[:_WIRE_MAX_TEXT],
            "place": step.place.value, "task": step.task[:_WIRE_MAX_TEXT], "calls": step.calls,
            "failed": step.failed, "cost_usd": step.cost_usd, "priced": step.priced, "included": step.included}


def _wire_key(step: Step) -> tuple:
    """The owner ledger's key for *step*: rows sharing it are one destination and add up. A hostless model row
    with a known place (one folded past the wire cap) keeps its place in the key, so it never joins a row
    elsewhere."""
    if step.kind in {"tools", "web", "other"}:
        return (step.kind, step.name, step.place)
    key = (step.kind, step.task, step.name, step.host)
    return key + (step.place,) if not step.host and step.place is not Place.UNKNOWN else key


def _add_step(into: Step, step: Step) -> None:
    into.calls += step.calls
    into.failed += step.failed
    into.cost_usd += step.cost_usd
    into.priced += step.priced
    into.included += step.included


def _coalesce(steps: Iterable[Step], key=_wire_key) -> list[Step]:
    out: dict[tuple, Step] = {}
    for step in steps:
        entry = out.get(key(step))
        if entry is None:
            out[key(step)] = replace(step)
        else:
            _add_step(entry, step)
    return list(out.values())


def _fit_wire(steps: list[Step]) -> list[Step]:
    """At most ``_WIRE_MAX_STEPS`` rows. Rows past the cap are folded by (kind, place) into nameless rows that keep
    their calls, failures and cost, so a late cloud call still reads as cloud, plus one unknown-place marker so
    work whose destination was dropped never reads as local-only."""
    if len(steps) <= _WIRE_MAX_STEPS:
        return steps
    marker = Step("other", "", "", Place.UNKNOWN)
    keep = _WIRE_MAX_STEPS - 1 - len(_KIND_LABELS) * len(Place)
    folded = _coalesce(
        (replace(s, name="", host="", task="") for s in steps[keep:]), key=lambda s: (s.kind, s.place))
    return steps[:keep] + folded + [marker]


def export_observations(session_ids: Iterable[str]) -> dict:
    """Worker side: what this process observed for *session_ids* (a session and the ids it continued under),
    subagents folded in as ``subagent`` steps. Each ledger is read once, so a session reachable twice (listed
    and linked as a child) is never counted twice. Rows for one destination (subagents on the same model) are
    merged before the wire cap; see :func:`_fit_wire` for what happens past it."""
    seen: set[str] = set()
    steps: list[Step] = []
    observed_tools = 0
    with _lock:
        for sid in dict.fromkeys(s for s in session_ids if s):
            if sid in seen:
                continue
            ledger = _ledgers.get((hermes_home_key(), sid))
            steps += _collect(sid, "", seen)
            if ledger is not None:
                observed_tools += ledger.observed_tools
    return {"v": _WIRE_VERSION, "steps": [_wire_step(s) for s in _fit_wire(_coalesce(steps))],
            "observed_tools": observed_tools}


def _count(value: Any) -> bool:
    return type(value) is int and 0 <= value < 1 << 31


def _accept_wire_step(raw: Any) -> Optional[Step]:
    if not isinstance(raw, dict) or set(raw) != _WIRE_STEP_FIELDS or not isinstance(raw["kind"], str) or raw["kind"] not in _WIRE_KINDS:
        return None
    if any(not isinstance(raw[k], str) or len(raw[k]) > _WIRE_MAX_TEXT for k in ("name", "host", "task", "place")):
        return None
    cost = raw["cost_usd"]
    counts = [raw[k] for k in ("calls", "failed", "priced", "included")]
    if (not all(map(_count, counts)) or raw["priced"] + raw["included"] > raw["calls"] or not _amount(cost)
            or (cost and not raw["priced"])):
        return None
    try:
        place = Place(raw["place"])
    except ValueError:
        return None
    return Step(kind=raw["kind"], name=raw["name"], host=raw["host"], place=place, task=raw["task"],
                calls=raw["calls"], failed=raw["failed"], cost_usd=float(cost), priced=raw["priced"],
                included=raw["included"])


def merge_observations(session_id: str, payload: Any) -> bool:
    """Owner side: add a worker's ``export_observations`` snapshot to *session_id*'s ledger. All or nothing:
    a malformed snapshot adds nothing (the receipt then reports that work as unrecorded) and returns False."""
    if not session_id or not isinstance(payload, dict) or set(payload) != {"v", "steps", "observed_tools"}:
        return False
    raw_steps = payload["steps"]
    if (payload["v"] != _WIRE_VERSION or not isinstance(raw_steps, list) or len(raw_steps) > _WIRE_MAX_STEPS
            or not _count(payload["observed_tools"])):
        return False
    incoming: list[Step] = []
    for raw in raw_steps:
        parsed = _accept_wire_step(raw)
        if parsed is None:
            return False
        incoming.append(parsed)
    with _lock:
        ledger = _ledger(session_id)
        for step in incoming:
            key = _wire_key(step)
            entry = ledger.steps.get(key)
            if entry is None:
                ledger.steps[key] = step
            else:
                _add_step(entry, step)
        ledger.observed_tools += payload["observed_tools"]
    return True
