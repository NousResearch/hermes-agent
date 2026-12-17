"""``/execute`` — hand a reviewed ``/plan`` file to a named executor model, in the same chat.

The chat's own model is the planner: it wrote the plan (``/plan``), and its route never changes here.
``/execute <plan> --with <name>`` proposes a handoff to an executor preset from ``delegation.executors``
and shows what would run; nothing starts until ``/execute accept``. ``/execute reject`` closes it with
no executor. Accept re-reads the plan and refuses if it changed since the proposal, then spawns one
background subagent on exactly the preset's route with fallback disabled, so a failing route ends the
run and asks you what to do instead of quietly running on another model.

The executor reports a claim per requirement (one list item of the plan). Each claim is bound to the
digest of the requirement text it was made against: ``/execute status`` re-reads the plan, and a claim
whose requirement was edited or removed since no longer counts. A claim follows its own item only: it never
moves to another item with the same text, and once the list changes a repeated item's claim is void. A reply that misses the claim format, a run stopped at its
iteration limit, and ``done`` with no evidence are each shown as such, never as finished work. Cost is shown in two scopes, the
executor run alone and this chat as a whole.

Every surface (CLI, messaging gateway) calls :func:`run_execute_command`. Records are profile-scoped
under ``<home>/plan_executions/<conversation key>.json``: one active handoff per chat. The key is the root of
the chat's compression lineage, so a ``compression.in_place: false`` rotation keeps the handoff (and its lock)
while ``/new``, ``/branch``, a reset or a delegated child starts with none.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlsplit, urlunsplit

from agent.subagents.auto_resume import waiting_on_resume
from hermes_constants import get_hermes_home
from utils.files import atomic_json_write

logger = logging.getLogger(__name__)

_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?(?P<text>\S.*?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_PREVIEW_CAP = 20
_LINE_TEXT_CAP = 90
_ROUTE_KEYS = ("provider", "model", "base_url", "api_key", "api_mode")
# Providers whose base_url is taken as a bare endpoint: the child would be handed this chat's key for it.
_DIRECT_ENDPOINT_PROVIDERS = ("", "custom", "auto")
_URL_USERINFO_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s@]*@")
_URL_QUERY_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://[^\s?#]*)[?#][^\s]*")
_CLAIM_STATUSES = ("done", "not_done", "blocked")

USAGE = (
    "Usage: /execute [plan] --with <executor>  propose running a saved plan on an executor preset\n"
    "       /execute accept | reject | status"
)

CLAIM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "status": {"type": "string", "enum": ["done", "not_done", "blocked"]},
                    "evidence": {"type": "string"},
                },
                "required": ["id", "status"],
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["requirements"],
}


@dataclass(frozen=True)
class Requirement:
    id: str
    text: str
    digest: str


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_requirements(plan_text: str) -> list[Requirement]:
    """Every list item outside fenced code is one requirement; ids are positional (R1, R2, ...)."""
    items: list[str] = []
    in_fence = False
    for line in plan_text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence and (match := _LIST_ITEM_RE.match(line)):
            items.append(match.group("text"))
    return [Requirement(f"R{i}", text, _digest(text)) for i, text in enumerate(items, 1)]


@dataclass
class ExecutionRecord:
    plan_path: str
    plan_digest: str
    requirements: list[dict[str, str]]
    executor: str
    executor_route: dict[str, str]
    planner_route: dict[str, str]
    state: str = "proposed"  # proposed | rejected | dispatching | running | finished | failed
    delegation_id: str = ""
    subagent_id: str = ""  # set while the executor waits on its promised automatic resume
    error: str = ""
    claims: list[dict[str, str]] = field(default_factory=list)
    executor_cost: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    proposer: str = ""
    notes: list[str] = field(default_factory=list)  # why the claims are incomplete or unusable


def _store_path(session_id: str) -> Path:
    safe = _digest(session_id)
    return get_hermes_home() / "plan_executions" / f"{safe}.json"


def load_record(session_id: str) -> Optional[ExecutionRecord]:
    path = _store_path(session_id)
    try:
        return ExecutionRecord(**json.loads(path.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, TypeError):
        return None


def save_record(session_id: str, record: ExecutionRecord) -> None:
    path = _store_path(session_id)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    atomic_json_write(path, asdict(record), mode=0o600)


def find_plan(cwd: Path, arg: str) -> Path:
    """A path (absolute or cwd-relative), part of a file name under ``.hermes/plans/``, or the newest plan."""
    arg = arg.strip()
    if arg:
        direct = Path(arg).expanduser()
        direct = direct if direct.is_absolute() else cwd / direct
        if direct.is_file():
            return direct
    plans_dir = cwd / ".hermes" / "plans"
    candidates = sorted(plans_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True) if plans_dir.is_dir() else []
    if arg:
        candidates = [p for p in candidates if arg.lower() in p.name.lower()]
    if not candidates:
        where = f"matching '{arg}' " if arg else ""
        raise ValueError(f"No saved plan {where}under {plans_dir}. Write one with /plan <task> first.")
    return candidates[0]


def executor_presets(config: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    raw = ((config.get("delegation") or {}).get("executors") or {}) if isinstance(config, Mapping) else {}
    presets: dict[str, dict[str, str]] = {}
    for name, value in (raw.items() if isinstance(raw, Mapping) else ()):
        if isinstance(value, Mapping):
            route = {k: str(value.get(k) or "").strip() for k in _ROUTE_KEYS}
            if route["provider"] or route["model"] or route["base_url"]:
                presets[str(name)] = route
    return presets


def _public_url(url: str) -> str:
    """``scheme://host[:port]/path``: userinfo, query and fragment can carry credentials, so no reply or record
    holds them. The destination itself (host and path) stays visible and bound to consent."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc.rpartition("@")[2], parts.path, "", ""))


def _scrub_urls(text: str) -> str:
    """Strip URL userinfo and query strings from text bound for a reply or the record (route errors echo URLs)."""
    return _URL_QUERY_RE.sub(r"\1", _URL_USERINFO_RE.sub(r"\1", text))


def _destination(name: str, route: Mapping[str, str]) -> dict[str, str]:
    """The preset's route as shown and bound to consent (no key, public URL). ValueError when it cannot run as
    configured: it must name its model (else the child runs this chat's model id elsewhere), and a bare endpoint
    must carry its own key, because delegation hands an unkeyed endpoint the parent's key."""
    if not route["model"]:
        raise ValueError(f"Executor '{name}' names no model, so it would run this chat's model on another route. "
                         f"Set delegation.executors.{name}.model.")
    url = route["base_url"]
    if url:
        try:
            parts = urlsplit(url)
            _ = parts.port
        except ValueError:
            parts = None
        if parts is None or parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"Executor '{name}' base_url is not an http(s) endpoint.")
        if route["provider"].lower() in _DIRECT_ENDPOINT_PROVIDERS and not route["api_key"]:
            raise ValueError(f"Executor '{name}' points at its own endpoint but has no api_key; this chat's key is "
                             f"never sent to another endpoint. Set delegation.executors.{name}.api_key.")
    return {**{k: v for k, v in route.items() if k != "api_key"}, "base_url": _public_url(url) if url else ""}


def _route_label(route: Mapping[str, str]) -> str:
    provider, model = route.get("provider") or "", route.get("model") or ""
    label = "/".join(p for p in (provider, model) if p) or "(inherited)"
    return f"{label} at {route['base_url']}" if route.get("base_url") else label


def _parse_propose_args(arg: str) -> tuple[str, str]:
    tokens = arg.split()
    executor = ""
    rest: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] in ("--with", "--to") and i + 1 < len(tokens):
            executor = tokens[i + 1]
            i += 2
            continue
        rest.append(tokens[i])
        i += 1
    return " ".join(rest), executor


def _read_plan(ctx: ExecuteContext, plan: Path) -> str:
    if ctx.saved_only:
        directory = ctx.cwd.resolve() / ".hermes" / "plans"
        if plan.resolve().parent != directory or plan.suffix.lower() != ".md" or plan.is_symlink():
            raise ValueError("In messaging chats, choose a saved Markdown plan from .hermes/plans/.")
    return plan.read_text(encoding="utf-8-sig")


def _propose(ctx: ExecuteContext, arg: str) -> str:
    plan_arg, executor = _parse_propose_args(arg)
    presets = executor_presets(ctx.config)
    if not presets:
        raise ValueError("No executor presets. Add one under delegation.executors in config.yaml, e.g.\n"
                         "  delegation:\n    executors:\n      fast:\n        provider: openrouter\n"
                         "        model: <model id>")
    if not executor:
        raise ValueError(f"Choose an executor: /execute {plan_arg or '[plan]'} --with <name>. "
                         f"Configured: {', '.join(sorted(presets))}")
    if executor not in presets:
        raise ValueError(f"Unknown executor '{executor}'. Configured: {', '.join(sorted(presets))}")
    destination = _destination(executor, presets[executor])
    plan = find_plan(ctx.cwd, plan_arg)
    text = _read_plan(ctx, plan)
    requirements = parse_requirements(text)
    if not requirements:
        raise ValueError(f"{plan} has no list items to check off, so nothing could be verified. "
                         "Write the steps as a list and try again.")
    record = ExecutionRecord(
        plan_path=str(plan), plan_digest=_digest(text), requirements=[asdict(r) for r in requirements],
        executor=executor, executor_route=destination,
        planner_route=dict(ctx.planner_route), created_at=time.time(), proposer=ctx.proposer)
    save_record(ctx.session_id, record)
    lines = [
        f"Proposed: run {plan.name} on executor '{executor}' ({_route_label(record.executor_route)}).",
        f"This chat stays on {_route_label(record.planner_route)}.",
        f"{len(requirements)} requirements:",
    ]
    lines += [f"  {r.id}  {_clip(r.text)}" for r in requirements[:_PREVIEW_CAP]]
    if len(requirements) > _PREVIEW_CAP:
        lines.append(f"  … {len(requirements) - _PREVIEW_CAP} more in the plan file")
    lines.append("Nothing has started. /execute accept to run it, /execute reject to drop it.")
    return "\n".join(lines)


def _clip(text: str) -> str:
    return text if len(text) <= _LINE_TEXT_CAP else text[: _LINE_TEXT_CAP - 1] + "…"


def _require(ctx: ExecuteContext) -> ExecutionRecord:
    record = load_record(ctx.session_id)
    if record is None:
        raise ValueError("No plan handoff in this chat. " + USAGE)
    return record


def _reject(ctx: ExecuteContext, _arg: str) -> str:
    record = _require(ctx)
    if record.state not in ("proposed", "failed", "dispatching"):
        raise ValueError(f"Nothing to reject: the handoff is {record.state}.")
    unknown = record.state == "dispatching"
    record.state = "rejected"
    save_record(ctx.session_id, record)
    if unknown:
        return (f"Rejected {Path(record.plan_path).name}. The interrupted executor may still have started; "
                "if it did, its result can still arrive in this chat.")
    return f"Rejected. No executor was started for {Path(record.plan_path).name}."


def build_executor_context(record: ExecutionRecord, plan_text: str) -> str:
    """The accepted plan plus the minimum the executor needs: where it lives and what to report."""
    rows = "\n".join(f"{r['id']}: {r['text']}" for r in record.requirements)
    return (
        "You are the executor for a plan the user reviewed and accepted. Implement it in the workspace that "
        f"contains {record.plan_path}. Follow the plan; do not widen its scope. If a requirement cannot be met "
        "as written, mark it not_done or blocked and say why rather than substituting something else.\n\n"
        f"--- Accepted plan ({Path(record.plan_path).name}) ---\n{plan_text}\n--- End of plan ---\n\n"
        f"Requirements to report on, by id:\n{rows}\n\n"
        "Finish with one claim per requirement id: status done only when you verified it, with the evidence "
        "(command and outcome, or file and symbol)."
    )


_DISPATCH_UNKNOWN = ("A previous accept was interrupted before the executor reported back: it may have started. "
                     "Check /execute status, or /execute reject to close this handoff before starting another.")
_WAITING = ("The executor stopped and will resume automatically; its result returns to this chat. "
            "Accepting again would run the plan twice.")


def _accept(ctx: ExecuteContext, _arg: str) -> str:
    record = _require(ctx)
    if record.state == "dispatching":
        raise ValueError(_DISPATCH_UNKNOWN)
    if record.state == "running" and record.subagent_id:
        raise ValueError(_WAITING)
    if record.state not in ("proposed", "failed"):
        raise ValueError(f"Nothing to accept: the handoff is {record.state}.")
    plan = Path(record.plan_path)
    text = _read_plan(ctx, plan)
    if _digest(text) != record.plan_digest:
        raise ValueError(f"{plan.name} changed after it was proposed. Review it and propose again with "
                         f"/execute {plan.name} --with {record.executor}.")
    route = executor_presets(ctx.config).get(record.executor)
    if route is None:
        raise ValueError(f"Executor '{record.executor}' is no longer configured. Propose again with another one.")
    if _destination(record.executor, route) != record.executor_route:
        raise ValueError(f"Executor '{record.executor}' changed after the proposal. Review its configuration "
                         "and propose again. Nothing was sent.")
    # fallback_providers=[]: the chosen route or nothing. A failure is reported, never re-run elsewhere.
    credentials = {**route, "fallback_providers": []}
    # Saved before the dispatch: an accept interrupted mid-dispatch may have started the executor, so it must not
    # read as proposed or failed (which would accept again and run the plan twice).
    record.state, record.error, record.subagent_id = "dispatching", "", ""
    save_record(ctx.session_id, record)
    # delegate_task reports an unusable route as a tool error, never by raising.
    result = ctx.spawn(goal=f"Execute plan {plan.name}", context=build_executor_context(record, text),
                       output_schema=CLAIM_SCHEMA, credentials_cfg=credentials)
    if result.get("error"):
        return _mark_failed(ctx, record, str(result["error"]))
    record.state, record.error = "running", ""
    # An inline (joined) result also carries its live-transcript id as delegation_id: only a dispatch handle
    # means the result is still to come.
    record.delegation_id = str(result.get("delegation_id") or "")
    record.claims, record.executor_cost, record.notes = [], {}, []
    if result.get("status") != "dispatched":
        _absorb_result(record, result)
    save_record(ctx.session_id, record)
    if record.state != "running":
        return _status(ctx, "")
    return (f"Executor '{record.executor}' ({_route_label(record.executor_route)}) started on {plan.name}. "
            "Its result returns to this chat; /execute status checks each requirement.")


def _mark_failed(ctx: ExecuteContext, record: ExecutionRecord, error: str) -> str:
    record.state, record.error = "failed", _scrub_urls(error)
    save_record(ctx.session_id, record)
    return _failure_prompt(record)


def _failure_prompt(record: ExecutionRecord) -> str:
    others = "/execute <plan> --with <another executor>"
    return (f"Executor '{record.executor}' ({_route_label(record.executor_route)}) failed: {record.error}\n"
            "No other model was tried. Retry the same executor with /execute accept, pick another with "
            f"{others}, or /execute reject.")


def _absorb_result(record: ExecutionRecord, result: Mapping[str, Any]) -> None:
    """Fold a finished delegate_task result into the record: per-requirement claims, cost, or the failure."""
    results = result.get("results")
    entries: list[Any] = results if isinstance(results, list) else [result]
    entry: Mapping[str, Any] = next((e for e in entries if isinstance(e, Mapping)), {})
    if waiting_on_resume(dict(entry)):  # stopped with a promised automatic resume: its own result comes later
        record.state, record.error = "running", ""
        record.subagent_id = str(entry.get("subagent_id") or "")
        return
    record.subagent_id = ""
    status = str(entry.get("status") or "")
    raw_tokens = entry.get("tokens")
    tokens: Mapping[str, Any] = raw_tokens if isinstance(raw_tokens, Mapping) else {}
    record.executor_cost = {"cost_usd": entry.get("cost_usd"), "cost_status": entry.get("cost_status"),
                            "input_tokens": tokens.get("input"), "output_tokens": tokens.get("output"),
                            "model": entry.get("model")}
    if status != "completed":
        record.state = "failed"
        record.error = _scrub_urls(str(entry.get("error") or result.get("error") or f"executor ended with status {status!r}"))
        return
    record.state = "finished"
    record.notes = []
    if entry.get("truncated") or entry.get("exit_reason") == "max_iterations":
        record.notes.append("Executor stopped at its iteration limit before finishing: its work may be incomplete.")
    parsed = _claims_from_summary(entry.get("summary"))
    if entry.get("schema_valid") is False or parsed is None:
        errors = "; ".join(str(e) for e in (entry.get("schema_errors") or [])[:3])
        record.notes.append("Executor reply did not match the claim format" + (f" ({errors})" if errors else "")
                            + ", so no requirement counts as claimed.")
        record.claims = []
        return
    record.claims, ignored = _validated_claims(record.requirements, parsed)
    if ignored:
        record.notes.append(f"Ignored claims for ids not in the plan: {', '.join(ignored)}.")


def _validated_claims(requirements: list[dict[str, str]],
                      parsed: list[Mapping[str, Any]]) -> tuple[list[dict[str, str]], list[str]]:
    """One claim per known id; an off-schema status or a repeated id is kept as ``invalid``, never as done."""
    by_id = {r["id"]: r for r in requirements}
    claims: dict[str, dict[str, str]] = {}
    ignored: list[str] = []
    for claim in parsed:
        claim_id = str(claim.get("id") or "")
        requirement = by_id.get(claim_id)
        if requirement is None:
            ignored.append(claim_id or "(no id)")
            continue
        status = str(claim.get("status") or "")
        status = status if status in _CLAIM_STATUSES and claim_id not in claims else "invalid"
        claims[claim_id] = {"id": claim_id, "digest": requirement["digest"], "text": requirement["text"],
                            "status": status, "evidence": claim.get("evidence", "").strip()}
    return list(claims.values()), ignored


def _claims_from_summary(summary: Any) -> Optional[list[Mapping[str, Any]]]:
    """The reply's claim list, or None when it carries no claim list at all."""
    if not isinstance(summary, str):
        return None
    text = summary.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    try:
        data = json.loads(fenced.group(1) if fenced else text)
    except ValueError:
        return None
    # Resumed children may lack a schema verdict. Check CLAIM_SCHEMA's shape even
    # without jsonschema installed; unknown status strings are flagged per row.
    if not isinstance(data, dict) or not isinstance(data.get("summary", ""), str):
        return None
    items = data.get("requirements")
    if not isinstance(items, list):
        return None
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            return None
        if not isinstance(item.get("status"), str) or not isinstance(item.get("evidence", ""), str):
            return None
    return items


def _claim_label(claim: Mapping[str, str]) -> str:
    status = claim.get("status") or ""
    if status == "invalid" or status not in _CLAIM_STATUSES:
        return "invalid claim"
    if status == "done" and not (claim.get("evidence") or "").strip():
        return "done, no evidence"
    return status


def claim_report(record: ExecutionRecord, plan_text: Optional[str]) -> list[str]:
    """One line per current requirement, judged against claims made on the accepted revision."""
    current = parse_requirements(plan_text) if plan_text is not None else []
    matched = _match_claims(record, current)
    lines = []
    for req in current:
        claim = matched.get(req.id)
        label = "not claimed" if claim is None else _claim_label(claim)
        lines.append(f"  {req.id}  {label:<16}  {_clip(req.text)}")
    used = {id(c) for c in matched.values()}
    for claim in (c for c in record.claims if id(c) not in used):
        # "was Rn": the id on the accepted plan, which may now name another item.
        lines.append(f"  was {claim['id']}  void: edited after the run  {_clip(claim['text'])}")
    if plan_text is None:
        lines.append("  (plan file is gone: no claim can be checked)")
    return lines


def _match_claims(record: ExecutionRecord, current: list[Requirement]) -> dict[str, dict[str, str]]:
    """Current requirement id -> the claim made on that very item.

    An unchanged list (same texts in the same order) matches by position. Once the list changed, a claim follows
    its item only when the text is unique in both the accepted and the current plan: with twins there is no
    telling which one was edited or removed, so a repeated item's claim is void rather than handed to a twin."""
    def unique(digests: list[str]) -> set[str]:
        return {d for d in digests if digests.count(d) == 1}

    accepted = [r["digest"] for r in record.requirements]
    if accepted == [r.digest for r in current]:
        exact = {(c["id"], c["digest"]): c for c in record.claims}
        return {r.id: exact[(r.id, r.digest)] for r in current if (r.id, r.digest) in exact}
    followable = unique(accepted) & unique([r.digest for r in current])
    by_digest = {c["digest"]: c for c in record.claims if c["digest"] in followable}
    return {r.id: by_digest[r.digest] for r in current if r.digest in by_digest}


def _scope_text(usage: Mapping[str, Any], priced: bool) -> str:
    parts = [f"${usage['cost_usd']:.4f}"] if priced and isinstance(usage.get("cost_usd"), (int, float)) else []
    if usage.get("input_tokens") is not None:
        parts.append(f"{usage.get('input_tokens') or 0} in / {usage.get('output_tokens') or 0} out tokens")
    return ", ".join(parts) or "not reported"


def _cost_lines(record: ExecutionRecord, chat_usage: Mapping[str, Any]) -> list[str]:
    """Two scopes, never summed: the executor run alone, and this chat's own calls (its session row)."""
    cost = record.executor_cost or {}
    executor = _scope_text(cost, cost.get("cost_status") not in (None, "", "unknown"))
    chat = _scope_text(chat_usage, bool(chat_usage.get("cost_usd")))
    return [f"Cost: executor run {executor} · this chat {chat}"]


_LIVE_UNIT_STATES = ("running", "stalling")
# Hops one status may follow: a resume's unit, then its result, per automatic attempt (agent.subagents.auto_resume
# allows two), plus the stop that started the wait and a give-up.
_MAX_HOPS = 8


def _final_result(saved: Optional[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    """A ledger row's result once its unit ended. A running unit stores each finished child as a ``partial``
    result (``record_unit_child``): a child's entry there is not the unit's report and is never taken as one."""
    if not isinstance(saved, Mapping) or str(saved.get("state") or "") in _LIVE_UNIT_STATES:
        return None
    result = saved.get("result")
    return result if isinstance(result, Mapping) and not result.get("partial") else None


_UNVERIFIED = "Could not verify that the next report came from an automatic resume of this plan."


def _run_after(doc: Mapping[str, Any], unit: str) -> Optional[Mapping[str, Any]]:
    """The run the child's start order (``run_units``, durable per run) puts right after *unit*'s run, ``{}`` when
    none started yet, or None when that order is unknown or does not hold *unit* (nothing can be credited then)."""
    runs = doc.get("run_units")
    if not isinstance(runs, list) or not unit:
        return None
    units = [str(r.get("unit") or "") if isinstance(r, Mapping) else "" for r in runs]
    if unit not in units:
        return None
    nxt = len(units) - units[::-1].index(unit)
    return runs[nxt] if nxt < len(runs) and isinstance(runs[nxt], Mapping) else {}


def _continued_by_hand(record: ExecutionRecord, sid: str) -> None:
    record.state, record.subagent_id = "failed", ""
    record.error = (f"subagent {sid} was continued by hand, so its next result answers that message, not this "
                    "plan, and it will not resume automatically")


def _follow_start_order(record: ExecutionRecord, doc: Mapping[str, Any]) -> bool:
    """Settle the wait from the child's durable start order; False while no run has followed the stop yet."""
    successor = _run_after(doc, record.delegation_id)
    if not successor:
        if successor is None:
            record.state, record.error, record.subagent_id = "failed", _UNVERIFIED, ""
        return successor is None
    if successor.get("origin") == "auto" and successor.get("unit"):
        record.delegation_id, record.subagent_id = str(successor["unit"]), ""
    elif successor.get("origin") == "continue":
        _continued_by_hand(record, record.subagent_id)
    else:
        record.state, record.error, record.subagent_id = "failed", _UNVERIFIED, ""
    return True


def _follow_resume(ctx: ExecuteContext, record: ExecutionRecord) -> None:
    """A waiting executor reports once: from the run the scheduler started right after the stop that promised
    the resume, or with ONE give-up failure on its own ledger row. The child's durable start order (``run_units``)
    says which run followed which and who started it, so a later run replacing its current unit (a parent's own
    continue) never hides an automatic run that already reported. A run its parent continued by hand answers that
    parent's own message, not this plan, and ends automatic resumes, so the handoff fails. So does a resume nobody
    will run any more, and a successor whose provenance cannot be read back."""
    from agent.subagents.auto_resume import gave_up_delegation_id
    sid = record.subagent_id
    doc = ctx.resume_record(sid)
    if not isinstance(doc, Mapping):
        return
    ordered = "run_units" in doc  # absent only on a record written before runs were ordered
    if ordered and _follow_start_order(record, doc):
        return
    unit = str(doc.get("unit_id") or "")
    origin = str(doc.get("run_origin") or "")
    if reason := doc.get("auto_gave_up"):
        result = _final_result(ctx.lookup(gave_up_delegation_id(unit, sid))) if unit else None
        if result is not None:
            _absorb_result(record, result)
        if record.state == "running":
            record.state, record.error, record.subagent_id = "failed", f"automatic resume {reason}", ""
    elif origin == "continue":
        _continued_by_hand(record, sid)
    elif unit and unit != record.delegation_id:
        if ordered or origin != "auto":
            record.state, record.error, record.subagent_id = "failed", _UNVERIFIED, ""
            return
        record.delegation_id, record.subagent_id = unit, ""
    elif str(doc.get("state") or "") in ("stopped", "superseded", "expired"):
        note = doc.get("auto_note") or doc.get("state")
        record.state, record.error, record.subagent_id = "failed", f"it will not resume automatically ({note})", ""


def _refresh(ctx: ExecuteContext, record: ExecutionRecord) -> None:
    """Follow the ledger as far as it already went: a stop promising a resume, the resumed unit, its result."""
    for _ in range(_MAX_HOPS):
        if record.state != "running":
            return
        before = (record.delegation_id, record.subagent_id)
        if record.subagent_id:
            _follow_resume(ctx, record)
        elif record.delegation_id and (result := _final_result(ctx.lookup(record.delegation_id))) is not None:
            _absorb_result(record, result)
        if (record.delegation_id, record.subagent_id) == before:
            return


def _status(ctx: ExecuteContext, _arg: str) -> str:
    record = _require(ctx)
    before = asdict(record)
    _refresh(ctx, record)
    if asdict(record) != before:
        save_record(ctx.session_id, record)
    plan = Path(record.plan_path)
    head = [f"Plan {plan.name} · executor '{record.executor}' ({_route_label(record.executor_route)}) · "
            f"this chat on {_route_label(record.planner_route)}",
            f"State: {record.state}" + (" (incomplete, see below)" if record.notes else "")]
    if record.state == "dispatching":
        return "\n".join(head + [_DISPATCH_UNKNOWN])
    if record.state == "running" and record.subagent_id:
        head.append(_WAITING)
    if record.state == "failed":
        return "\n".join(head + [_failure_prompt(record)] + _cost_lines(record, ctx.chat_usage()))
    if record.state in ("proposed", "rejected"):
        return "\n".join(head)
    try:
        plan_text: Optional[str] = _read_plan(ctx, plan)
    except OSError:
        plan_text = None
    notes = [f"Note: {note}" for note in record.notes]
    return "\n".join(head + notes + ["Requirements:"] + claim_report(record, plan_text)
                     + _cost_lines(record, ctx.chat_usage()))


@dataclass
class ExecuteContext:
    """What a surface hands the engine: the chat's identity and route, its workspace, and the spawn/lookup seams."""
    session_id: str
    cwd: Path
    config: Mapping[str, Any]
    planner_route: Mapping[str, str]
    spawn: Callable[..., dict[str, Any]]
    lookup: Callable[[str], Optional[dict[str, Any]]]
    chat_usage: Callable[[], Mapping[str, Any]] = dict
    # A subagent's resumable record (its current ``unit_id``, ``auto_gave_up``, ``state``), or None.
    resume_record: Callable[[str], Optional[Mapping[str, Any]]] = lambda _sid: None
    proposer: str = ""
    saved_only: bool = False
    # The chat's rotated segment ids below its root ``session_id``, oldest first, ending at the live segment: a
    # handoff saved under one before records followed compression rotation is moved to ``session_id`` on first use.
    legacy_session_ids: tuple[str, ...] = ()


_VERBS: dict[str, Callable[[ExecuteContext, str], str]] = {
    "accept": _accept, "reject": _reject, "status": _status,
}


def run_execute_command(ctx: ExecuteContext, arg: str) -> str:
    """Dispatch ``/execute`` text. Errors a user can act on come back as text, not exceptions."""
    if not ctx.session_id:
        return "Send a message first: /execute needs an existing chat."
    from gateway.status import _try_acquire_file_lock
    path = _store_path(ctx.session_id)
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a+", encoding="utf-8") as lock:
            if not _try_acquire_file_lock(lock):
                return "A handoff update is in progress in this chat. Check /execute status before retrying."
            return _run_locked(ctx, (arg or "").strip())
    except OSError:
        logger.debug("Plan handoff I/O failed", exc_info=True)
        return "Could not read or save this handoff. Check the plan and /execute status before retrying."


_AMBIGUOUS = ("This chat has {n} saved handoffs from before /execute followed compression, and there is no "
              "telling which one is current:\n{rows}\nNothing was started or changed.")
_UNREADABLE = ("A handoff saved before /execute followed compression could not be read, so this chat cannot tell "
               "whether an executor is running. Nothing was started or changed.")


_OTHER_PARTICIPANT = "This handoff belongs to another participant. Ask them to finish or reject it first."


def _record_present(path: Path) -> bool:
    # Only ENOENT means absent. Permission errors propagate to the handoff I/O refusal.
    try:
        path.lstat()
    except FileNotFoundError:
        return False
    return True


def _adopt_legacy_record(ctx: ExecuteContext) -> Optional[str]:
    """Move a handoff saved under one of the chat's rotated segment ids onto its conversation key (caller holds
    the key's lock), so it neither disappears nor can be accepted again under a second key. Returns a refusal when
    that cannot be done safely: a segment's own lock is held, or the root and the segments hold more than one
    distinct handoff (an old proposal must never dispatch beside a newer one that may be running)."""
    segments = [s for s in dict.fromkeys(ctx.legacy_session_ids) if s and s != ctx.session_id]
    with ExitStack() as locks:
        from gateway.status import _try_acquire_file_lock
        found: list[tuple[str, ExecutionRecord]] = []
        for sid in segments:
            path = _store_path(sid)
            if not _record_present(path):
                continue
            lock = locks.enter_context(path.with_suffix(".lock").open("a+", encoding="utf-8"))
            if not _try_acquire_file_lock(lock):
                return "A handoff update is in progress in this chat. Check /execute status before retrying."
            if (record := load_record(sid)) is None:  # it may have been running: never guess past it
                return _UNREADABLE
            found.append((sid, record))
        root = load_record(ctx.session_id)
        if root is None and _record_present(_store_path(ctx.session_id)):
            return _UNREADABLE
        if not found:
            return None
        distinct: list[ExecutionRecord] = [root] if root is not None else []
        for _sid, record in found:
            if all(asdict(record) != asdict(other) for other in distinct):
                distinct.append(record)
        if len(distinct) > 1:
            if any(r.proposer != ctx.proposer for r in distinct):
                return _OTHER_PARTICIPANT
            rows = "\n".join(f"  {Path(r.plan_path).name} on '{r.executor}': {r.state}" for r in distinct)
            return _AMBIGUOUS.format(n=len(distinct), rows=rows)
        if root is None:  # exactly one handoff, as saved (proposer included)
            save_record(ctx.session_id, distinct[0])
        for sid, _record in found:  # the adopted one, or copies left by an interrupted adoption
            _store_path(sid).unlink(missing_ok=True)
    return None


def _run_locked(ctx: ExecuteContext, arg: str) -> str:
    verb, _, rest = arg.partition(" ")
    handler = _VERBS.get(verb.lower())
    if refusal := _adopt_legacy_record(ctx):
        return refusal
    previous = load_record(ctx.session_id)
    if previous and previous.proposer != ctx.proposer and (
            handler or not arg or previous.state in ("proposed", "running", "dispatching")):
        return _OTHER_PARTICIPANT
    try:
        if handler is not None:
            if rest.strip():
                return f"/execute {verb.lower()} takes no arguments.\n{USAGE}"
            return handler(ctx, rest)
        if not arg:
            return _status(ctx, "") if load_record(ctx.session_id) else USAGE
        if previous and previous.state == "dispatching":
            return _DISPATCH_UNKNOWN
        if previous and previous.state == "running":
            _status(ctx, "")
            if _require(ctx).state == "running":
                return "An executor is still running in this chat. Check /execute status before starting another."
        return _propose(ctx, arg)
    except ValueError as exc:
        return str(exc)


def execute_for_agent(agent: Any, arg: str, session_key: Optional[str], *, sender: str = "", saved_only: bool = False) -> str:
    """``/execute`` for a live chat agent, from any surface: the session's own workspace and profile config.

    ``session_key`` is the surface's key for the session's terminal cwd record (``""`` = the CLI's default)."""
    if agent is None:
        return "Send a message first: /execute works on an existing chat."
    from hermes_cli.config import load_config_readonly
    from hermes_cli.init_command import _resolve_session_cwd
    try:
        ctx = context_for_agent(agent, Path(_resolve_session_cwd(session_key)), load_config_readonly() or {})
    except Exception:  # the chat's history could not be read: never guess which handoff is this chat's
        logger.debug("/execute could not resolve this chat's conversation", exc_info=True)
        return "Could not read this chat's history to find its handoff. Try /execute again in a moment."

    ctx.proposer = _digest(sender) if sender else ""
    ctx.saved_only = saved_only
    return run_execute_command(ctx, arg)


def _rotated_segments(agent: Any, session_id: str, root: str) -> tuple[str, ...]:
    """Every segment the chat rotated through below *root*, oldest first, ending at *session_id*: a handoff saved
    before records followed rotation sits under whichever segment was live then. Raises when the parent walk
    does not reach *root*, rather than miss a segment that may hold a running handoff."""
    if not session_id or session_id == root:
        return ()
    from agent.agent_init_session import agent_interface
    from agent.runtime_session_store import call_off_event_loop
    store, db = agent_interface(agent), getattr(agent, "_session_db", None)

    def parent(sid: str) -> str:
        if store is not None:
            record = store.sessions.get(sid)
            return str(getattr(record, "parent_session_id", "") or "") if record is not None else ""
        row = db.get_session(sid) if db is not None else None
        return str((row or {}).get("parent_session_id") or "")

    chain, sid = [session_id], session_id
    while (sid := call_off_event_loop(parent, sid)) != root:
        if not sid or sid in chain:
            raise LookupError(f"segment {session_id!r} is not below its compression root {root!r}")
        chain.append(sid)
    return tuple(reversed(chain))


def context_for_agent(agent: Any, cwd: Path, config: Mapping[str, Any]) -> ExecuteContext:
    """The ExecuteContext for a live parent agent: spawns through delegate_task, reads the durable ledger."""
    def spawn(**kwargs: Any) -> dict[str, Any]:
        from agent.subagents.spawn import delegate_task
        raw = delegate_task(background=True, parent_agent=agent, **kwargs)
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"error": f"unexpected dispatch result: {raw!r}"}

    def lookup(delegation_id: str) -> Optional[dict[str, Any]]:
        from agent.subagents.background import get_durable_delegation
        return get_durable_delegation(delegation_id)

    from agent.prompt_cache_scope import compression_root
    session_id = str(getattr(agent, "session_id", "") or "")
    # Records and their lock follow the conversation across compression rotation; chat usage stays on this segment.
    key = compression_root(agent) if session_id else ""

    def resume_record(subagent_id: str) -> Optional[Mapping[str, Any]]:
        from agent.subagents.resumable import _db_path_for, _row, _write
        return _write(_db_path_for(agent), lambda ledger: _row(ledger, subagent_id))

    def chat_usage() -> Mapping[str, Any]:
        # The chat's own session row: on a gateway-backed CLI the turns run in the gateway, not this agent object.
        from persistence_assembly import open_persistence_reader
        try:
            with open_persistence_reader(get_hermes_home()) as reader:
                record = reader.sessions.get(session_id)
        except Exception:  # no store yet, or held by a writer: the chat scope is just not reported
            logger.debug("chat usage unavailable for /execute status", exc_info=True)
            return {}
        row = record.as_session_row() if record is not None else {}
        return {"cost_usd": row.get("estimated_cost_usd"), "input_tokens": row.get("input_tokens"),
                "output_tokens": row.get("output_tokens")}

    return ExecuteContext(
        session_id=key, legacy_session_ids=_rotated_segments(agent, session_id, key), cwd=cwd, config=config,
        planner_route={"provider": str(getattr(agent, "provider", "") or ""), "model": str(getattr(agent, "model", "") or "")},
        spawn=spawn, lookup=lookup, chat_usage=chat_usage, resume_record=resume_record)
