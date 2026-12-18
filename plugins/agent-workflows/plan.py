"""Compile a declarative workflow spec into a frozen, digest-bound plan.

A spec is plain data the model writes: named agent stages, the toolsets each may use, the route each runs on,
the stages each waits for, the committed conversation events each receives, and a spend ceiling. Compiling
refuses anything else (unknown keys, embedded shell, cycles, a stage count over the ceiling), so what the user
approves is exactly what runs. The digest covers every consent-bearing field; any change to a stage, route,
toolset, event selection or ceiling yields a different digest and therefore a fresh approval.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional

MAX_STAGES = 6
MAX_GOAL_CHARS = 8000
MAX_CONTEXT_CHARS = 16000
MAX_EVENTS_PER_STAGE = 20
# What one stage hands its subagent, measured by the same builder the runner sends: the lifecycle API's
# limits for a fresh launch's context and a continuation's message. Earlier results enter at most
# RESULT_MAX_CHARS each, so the worst case is known before approval and a plan that could exceed it is refused.
RESULT_MAX_CHARS = 4000
FRESH_INPUT_MAX_CHARS = 32000
RESUME_INPUT_MAX_CHARS = 16000

# Keys that would smuggle a command past the agent-stage model. A workflow is a graph of agent tasks; a stage
# that needs a command asks its child to run it, where the child's own tool approvals apply.
_SHELL_KEYS = frozenset({"shell", "command", "cmd", "run", "script", "exec", "bash", "sh", "code", "steps"})

# Toolsets that cannot change files, processes or the outside world (not ``skills``: skill_manage writes). Anything else (including a toolset this
# list does not know) counts as a write scope, so an unknown plugin toolset is shown to the user as one.
_READ_ONLY_TOOLSETS = frozenset({"web", "search", "vision", "session_search", "todo", "clarify"})

_STAGE_KEYS = frozenset({"id", "goal", "context", "toolsets", "model", "provider", "after", "events", "continue",
                         "receipts"})
# A continuation runs on the conversation it continues: its tools and route are that stage's, never its own.
_PINNED_BY_CONTINUE = ("toolsets", "model", "provider")
_SPEC_KEYS = frozenset({"name", "budget", "stages"})
_BUDGET_KEYS = frozenset({"max_children", "max_cost_usd"})
_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")


class PlanError(ValueError):
    """The spec cannot become an approvable plan."""


@dataclass(frozen=True)
class EventRef:
    """One committed conversation event a stage receives: its row id and the hash of its redacted text."""

    id: int
    kind: str
    tool: Optional[str]
    sha256: str
    text: str  # redacted and capped; the bytes the child receives


@dataclass(frozen=True)
class Stage:
    id: str
    goal: str
    context: str
    toolsets: tuple[str, ...]
    model: Optional[str]
    provider: Optional[str]
    after: tuple[str, ...]
    events: tuple[EventRef, ...]
    continues: Optional[str] = None  # the stage whose subagent this one continues (its root, after linking)
    receipts: tuple[str, ...] = ()  # stages whose results this continuation hands that subagent

    @property
    def write_scopes(self) -> tuple[str, ...]:
        return tuple(name for name in self.toolsets if name not in _READ_ONLY_TOOLSETS)


@dataclass(frozen=True)
class Plan:
    name: str
    max_children: int
    max_cost_usd: Optional[float]
    stages: tuple[Stage, ...]
    waves: tuple[tuple[str, ...], ...]
    digest: str

    def stage(self, stage_id: str) -> Stage:
        return next(s for s in self.stages if s.id == stage_id)


def _refuse_shell(where: str, raw: Mapping[str, Any]) -> None:
    smuggled = sorted(k for k in raw if isinstance(k, str) and k.lower() in _SHELL_KEYS)
    if smuggled:
        raise PlanError(
            f"{where}: embedded shell is not allowed ({', '.join(smuggled)}). A workflow stage is an agent task; "
            "put the work in its goal and give it the 'terminal' toolset, where the child's own command "
            "approvals apply.")


def _only_keys(where: str, raw: Any, allowed: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise PlanError(f"{where} must be an object.")
    _refuse_shell(where, raw)
    unknown = sorted(str(k) for k in raw if k not in allowed)
    if unknown:
        raise PlanError(f"{where}: unknown field(s) {', '.join(unknown)}.")
    return raw


def _text(where: str, value: Any, limit: int, *, required: bool) -> str:
    if value is None and not required:
        return ""
    if not isinstance(value, str) or (required and not value.strip()) or len(value) > limit:
        raise PlanError(f"{where} must be {'a non-empty' if required else 'a'} string of at most {limit} characters.")
    return value.strip()


def _opt_name(where: str, value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise PlanError(f"{where} must be a non-empty string of at most 128 characters.")
    return value.strip()


def _str_list(where: str, value: Any, *, required: bool) -> tuple[str, ...]:
    if value is None and not required:
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise PlanError(f"{where} must be a list of names.")
    return tuple(dict.fromkeys(v.strip() for v in value))


def _budget(raw: Any) -> tuple[int, Optional[float]]:
    budget = _only_keys("budget", raw, _BUDGET_KEYS)
    max_children = budget.get("max_children")
    if type(max_children) is not int or not 1 <= max_children <= MAX_STAGES:
        raise PlanError(f"budget.max_children must be an integer from 1 to {MAX_STAGES}.")
    cost = budget.get("max_cost_usd")
    if cost is not None and (isinstance(cost, bool) or not isinstance(cost, (int, float)) or not 0 < cost <= 1000):
        raise PlanError("budget.max_cost_usd must be a number above 0 and at most 1000.")
    return max_children, (float(cost) if cost is not None else None)


def _waves(stages: list[Stage]) -> tuple[tuple[str, ...], ...]:
    """Topological layers in spec order; a stage runs once every stage it waits for has run."""
    pending = {s.id: set(s.after) for s in stages}
    done: set[str] = set()
    waves: list[tuple[str, ...]] = []
    while pending:
        ready = tuple(sid for sid, deps in pending.items() if deps <= done)
        if not ready:
            raise PlanError(f"stages {', '.join(sorted(pending))} wait on each other (a cycle).")
        waves.append(ready)
        done.update(ready)
        for sid in ready:
            del pending[sid]
    return tuple(waves)


def _stage(index: int, raw: Any, resolve_events) -> Stage:
    where = f"stages[{index}]"
    body = _only_keys(where, raw, _STAGE_KEYS)
    sid = body.get("id")
    if not isinstance(sid, str) or not _ID_RE.match(sid):
        raise PlanError(f"{where}.id must match {_ID_RE.pattern}.")
    continues = body.get("continue")
    if continues is not None:
        if not isinstance(continues, str) or not _ID_RE.match(continues):
            raise PlanError(f"{where}.continue must name a stage id.")
        pinned = [k for k in _PINNED_BY_CONTINUE if k in body]
        if pinned:
            raise PlanError(f"{where}: a continuation keeps the continued subagent's {', '.join(pinned)}; remove them.")
    elif "receipts" in body:
        raise PlanError(f"{where}.receipts only applies to a stage that continues another.")
    toolsets = _str_list(f"{where}.toolsets", body.get("toolsets"), required=continues is None)
    if continues is None and not toolsets:
        raise PlanError(f"{where}.toolsets must name at least one toolset (e.g. ['todo'] for a read-only stage).")
    if "agent_workflows" in toolsets:
        raise PlanError(f"{where}: a stage cannot start workflows of its own.")
    event_ids = body.get("events")
    if event_ids is not None and (not isinstance(event_ids, list) or len(event_ids) > MAX_EVENTS_PER_STAGE
                                  or not all(type(e) is int for e in event_ids)):
        raise PlanError(f"{where}.events must be a list of at most {MAX_EVENTS_PER_STAGE} event ids.")
    return Stage(
        id=sid,
        goal=_text(f"{where}.goal", body.get("goal"), MAX_GOAL_CHARS, required=True),
        context=_text(f"{where}.context", body.get("context"), MAX_CONTEXT_CHARS, required=False),
        toolsets=toolsets,
        model=_opt_name(f"{where}.model", body.get("model")),
        provider=_opt_name(f"{where}.provider", body.get("provider")),
        after=_str_list(f"{where}.after", body.get("after"), required=False),
        events=tuple(resolve_events(list(dict.fromkeys(event_ids)))) if event_ids else (),
        continues=continues,
        receipts=_str_list(f"{where}.receipts", body.get("receipts"), required=False),
    )


def _link_continuations(stages: list[Stage]) -> list[Stage]:
    """Point each continuation at the subagent it continues (the root stage that launched it), give it that
    stage's toolsets and route, and order it after its target, its receipts and the previous continuation of
    the same subagent. A receipt reaches a subagent once: handing the same stage's result to it twice is
    refused."""
    by_id = {s.id: s for s in stages}
    linked: dict[str, Stage] = {}
    last_turn: dict[str, str] = {}  # root -> the stage that last ran on that subagent
    delivered: dict[str, set[str]] = {}
    for s in stages:
        if s.continues is None:
            linked[s.id] = s
            last_turn[s.id] = s.id
            continue
        target = linked.get(s.continues)
        if target is None:
            raise PlanError(f"stage '{s.id}' continues '{s.continues}', which must be an earlier stage.")
        root = target.continues or target.id
        unknown = [r for r in s.receipts if r not in by_id or r == s.id]
        if unknown:
            raise PlanError(f"stage '{s.id}' has unknown receipt stage(s) {', '.join(unknown)}.")
        repeated = sorted(set(s.receipts) & delivered.setdefault(root, set()))
        if repeated:
            raise PlanError(f"stage '{s.id}' would hand {', '.join(repeated)} to the '{root}' subagent a second time.")
        delivered[root].update(s.receipts)
        order = (*s.after, last_turn[root], *s.receipts)
        linked[s.id] = replace(s, continues=root, toolsets=linked[root].toolsets, model=linked[root].model,
                               provider=linked[root].provider, after=tuple(dict.fromkeys(order)))
        last_turn[root] = s.id
    return [linked[s.id] for s in stages]


def stage_input(stage: Stage, summary_of) -> str:
    """The text one stage's subagent receives besides its goal (a fresh launch's context) or, for a
    continuation, its whole message. *summary_of(stage_id)* returns an earlier stage's clipped result."""
    def results(header: str, ids: tuple[str, ...]) -> list[str]:
        return [header.format(dep=dep) + "\n" + (summary_of(dep) or "(no summary)")[:RESULT_MAX_CHARS] for dep in ids]

    parts = [stage.goal] if stage.continues else []
    if stage.continues and stage.receipts:
        parts.append("Receipts from the stages since your last turn:")
        parts += results("[{dep}]", stage.receipts)
    if stage.context:
        parts.append(stage.context)
    if not stage.continues:
        parts += results("Result of earlier stage '{dep}':", stage.after)
    if stage.events:
        parts.append("Committed events from the conversation (saved text, secrets redacted):")
        parts += [f"[event #{e.id} {e.kind}{' ' + e.tool if e.tool else ''}]\n{e.text}" for e in stage.events]
    return "\n\n".join(parts)


def _check_input_budget(stage: Stage) -> None:
    limit = RESUME_INPUT_MAX_CHARS if stage.continues else FRESH_INPUT_MAX_CHARS
    worst = len(stage_input(stage, lambda _dep: "x" * RESULT_MAX_CHARS))
    if worst > limit:
        raise PlanError(f"stage '{stage.id}' could hand its subagent {worst} characters (context, events and "
                        f"earlier results of up to {RESULT_MAX_CHARS} each); the limit is {limit}. Select fewer "
                        "events or receipts, or shorten its context.")


def _digest(name: str, max_children: int, max_cost: Optional[float], stages: tuple[Stage, ...]) -> str:
    canonical = {
        "name": name, "max_children": max_children, "max_cost_usd": max_cost,
        "stages": [{
            "id": s.id, "goal": s.goal, "context": s.context, "toolsets": list(s.toolsets), "model": s.model,
            "provider": s.provider, "after": list(s.after), "events": [[e.id, e.sha256] for e in s.events],
            "continues": s.continues, "receipts": list(s.receipts),
        } for s in stages],
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def compile_plan(spec: Any, resolve_events) -> Plan:
    """Validate *spec* and return its frozen plan. *resolve_events* maps a list of event ids to ``EventRef``s
    from the calling conversation, raising ``PlanError`` for any id it does not own."""
    body = _only_keys("spec", spec, _SPEC_KEYS)
    name = _text("name", body.get("name"), 80, required=True)
    max_children, max_cost = _budget(body.get("budget"))
    raw_stages = body.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        raise PlanError("stages must be a non-empty list.")
    if len(raw_stages) > MAX_STAGES:
        raise PlanError(f"at most {MAX_STAGES} stages.")
    stages = [_stage(i, raw, resolve_events) for i, raw in enumerate(raw_stages)]
    ids = [s.id for s in stages]
    if len(set(ids)) != len(ids):
        raise PlanError("stage ids must be unique.")
    stages = _link_continuations(stages)
    for s in stages:
        missing = [d for d in s.after if d not in ids]
        if missing or s.id in s.after:
            raise PlanError(f"stage '{s.id}' waits for unknown stage(s) {', '.join(missing or [s.id])}.")
    for s in stages:
        _check_input_budget(s)
    if len(stages) > max_children:
        raise PlanError(f"{len(stages)} stages need {len(stages)} subagents, over budget.max_children={max_children}.")
    frozen = tuple(stages)
    return Plan(name, max_children, max_cost, frozen, _waves(stages), _digest(name, max_children, max_cost, frozen))


def describe(plan: Plan) -> str:
    """The consent text: everything the approval binds, in plain words."""
    # One line per stage and MAX_STAGES kept small: the CLI approval card shows about ten description rows, and
    # consent text the user cannot see is not consent.
    lines = [f"Workflow '{plan.name}' #{plan.digest[:12]}: {len(plan.stages)} stages, <= {plan.max_children} subagents"]
    if plan.max_cost_usd is not None:
        # Not a hard cap: reported cost is read between stages, so a stage already running can go over it.
        lines.append(f"Spend ceiling ${plan.max_cost_usd:.2f}: checked before each stage starts; "
                     "a running stage can overshoot it.")
    for s in plan.stages:
        if s.continues:
            parts = [f"continues {s.continues}"] + ([f"gets {', '.join(s.receipts)}"] if s.receipts else [])
        else:
            parts = [f"WRITES [{', '.join(s.write_scopes)}]" if s.write_scopes else f"read-only [{', '.join(s.toolsets)}]"]
            if s.provider or s.model:
                parts.append("@" + "/".join(p for p in (s.provider, s.model) if p))
            if s.after:
                parts.append(f"after {', '.join(s.after)}")
        if s.events:
            parts.append("events #" + ",#".join(str(e.id) for e in s.events))
        lines.append(f"- {s.id}: {'; '.join(parts)}")
    lines.append("This run only: any change asks again. Subagent tool approvals still apply. "
                 "The full plan below lists every stage's task.")
    return "\n".join(lines)


def full_text(plan: Plan) -> str:
    """Every consent-bearing field in full, including each stage's task and context: the card's expandable
    body (CLI 'view'), so nothing the approval binds is hidden behind the digest."""
    # Desktop's card shows only this body, so it opens with the summary (cap, ceiling, write scopes, routes).
    out = describe(plan).splitlines()[:-1]
    for s in plan.stages:
        out.append(f"[{s.id}] toolsets: {', '.join(s.toolsets)}" + (f"; continues {s.continues}" if s.continues else ""))
        out.append(f"  task: {s.goal}")
        if s.context:
            out.append(f"  context: {s.context}")
        if s.events:
            out.append("  events: " + ", ".join(f"#{e.id} {e.kind} ({len(e.text.encode())} B)" for e in s.events))
    return "\n".join(out)


def to_dict(plan: Plan) -> dict[str, Any]:
    return {
        "name": plan.name, "digest": plan.digest, "max_children": plan.max_children,
        "max_cost_usd": plan.max_cost_usd, "waves": [list(w) for w in plan.waves],
        "stages": [{
            "id": s.id, "goal": s.goal, "context": s.context,
            "toolsets": list(s.toolsets), "write_scopes": list(s.write_scopes),
            "route": {"provider": s.provider, "model": s.model}, "after": list(s.after),
            "continues": s.continues, "receipts": list(s.receipts),
            "events": [{"id": e.id, "kind": e.kind, "tool": e.tool, "sha256": e.sha256, "bytes": len(e.text.encode())}
                       for e in s.events],
        } for s in plan.stages],
    }
