"""Start a Kanban swarm from one outcome and acceptance test.

``hermes kanban swarm "<outcome>" --acceptance "<test>"`` (no ``--worker``)
asks the ``kanban_decomposer`` auxiliary model for workers routed over the
installed profile roster, then shows a preview before anything is written:
every role resolved against installed profiles with the tools the dispatcher
will give it, the projected card fan-out, ownership conflicts and any missing
reviewer. The plan is saved as an editable JSON file; ``--plan <file>``
previews an edited plan without calling the model again. Cards are only
created after confirmation, through the existing atomic
:func:`hermes_cli.kanban_swarm.create_swarm`, keyed by the plan's content hash
so confirming the same plan twice returns the same graph.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import textwrap
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from hermes_cli import kanban_db as kb
from hermes_cli import profiles as profiles_mod
from hermes_cli.kanban_db_dispatch import _resolve_worker_cli_toolsets
from hermes_cli.kanban_decompose import _build_roster, _format_roster
from hermes_cli.kanban_specify import _call_aux, _extract_json_blob
from hermes_cli.kanban_swarm import SwarmWorkerSpec, check_ownership

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)

_SYSTEM_PROMPT = """You plan a Kanban swarm for the Hermes Agent board.

You get one outcome, the acceptance test that proves it, and the installed
profile roster. Split the outcome into 2-5 workers that can run in parallel,
route each to the best-matching profile by DESCRIPTION, and give each a
disjoint set of paths it owns (writes). Pick a reviewer profile that did not
do the work as "verifier", and a profile to assemble the result as
"synthesizer". Use null for a role when no installed profile fits; never
invent a profile name.

Output one JSON object, no prose, no code fences:

  {
    "workers": [
      {
        "profile": "<roster name>",
        "title": "<imperative, <= 80 chars, unique>",
        "body": "<self-contained spec: goal, approach, acceptance>",
        "owns": ["<path the worker writes>"],
        "reads": ["<path it only reads>"],
        "done_when": "<observable completion check>",
        "after": ["<title of a worker that must finish first>"]
      }
    ],
    "verifier": "<roster name or null>",
    "synthesizer": "<roster name or null>",
    "shared_writes": ["<path several workers may write, only if unavoidable>"]
  }
"""

_USER_TEMPLATE = """Outcome:
{goal}

Acceptance test:
{acceptance}

Installed profiles:
{roster}
"""


@dataclass(frozen=True)
class PlannedWorker:
    profile: str
    title: str
    body: str = ""
    owns: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()
    done_when: str = ""
    after: tuple[str, ...] = ()
    group: str = ""
    skills: tuple[str, ...] = ()


@dataclass(frozen=True)
class SwarmPlan:
    goal: str
    acceptance: str
    workers: tuple[PlannedWorker, ...]
    verifier: str = ""
    synthesizer: str = ""
    shared_writes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["workers"] = [asdict(w) for w in self.workers]
        return data

    def key(self) -> str:
        canonical = json.dumps(self.as_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    def worker_specs(self) -> list[SwarmWorkerSpec]:
        return [
            SwarmWorkerSpec(
                profile=w.profile, title=w.title, body=w.body or w.title, skills=list(w.skills),
                owns=w.owns, reads=w.reads, done_when=w.done_when, after=w.after, group=w.group,
            )
            for w in self.workers
        ]


@dataclass(frozen=True)
class RoleCheck:
    role: str
    title: str
    profile: str
    installed: bool
    toolsets: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlanPreview:
    plan: SwarmPlan
    roles: tuple[RoleCheck, ...]
    conflicts: tuple[str, ...]
    blockers: tuple[str, ...]
    card_count: int = field(default=0)

    @property
    def ready(self) -> bool:
        return not self.blockers


def _strings(value: Any, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{where} must be a list of strings")
    return tuple(v.strip() for v in value if v.strip())


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def parse_plan(data: Mapping[str, Any]) -> SwarmPlan:
    """A plan from its JSON form (model reply or edited file); ``ValueError``
    names the first malformed field."""
    raw_workers = data.get("workers")
    if not isinstance(raw_workers, list) or not raw_workers:
        raise ValueError("plan has no workers")
    workers = []
    for i, entry in enumerate(raw_workers):
        if not isinstance(entry, dict):
            raise ValueError(f"workers[{i}] is not an object")
        title = _text(entry.get("title"))
        if not title:
            raise ValueError(f"workers[{i}].title is missing")
        workers.append(PlannedWorker(
            profile=_text(entry.get("profile")), title=title[:200], body=_text(entry.get("body")),
            owns=_strings(entry.get("owns"), f"workers[{i}].owns"),
            reads=_strings(entry.get("reads"), f"workers[{i}].reads"),
            done_when=_text(entry.get("done_when")),
            after=_strings(entry.get("after"), f"workers[{i}].after"),
            group=_text(entry.get("group")),
            skills=_strings(entry.get("skills"), f"workers[{i}].skills"),
        ))
    return SwarmPlan(
        goal=_text(data.get("goal")), acceptance=_text(data.get("acceptance")), workers=tuple(workers),
        verifier=_text(data.get("verifier")), synthesizer=_text(data.get("synthesizer")),
        shared_writes=_strings(data.get("shared_writes"), "shared_writes"),
    )


def draft_plan(goal: str, acceptance: str, *, timeout: Optional[int] = None) -> tuple[Optional[SwarmPlan], str]:
    """Ask the decomposer model for a plan; ``(plan, "")`` or ``(None, reason)``."""
    roster, _names = _build_roster()
    raw, reason = _call_aux(
        "swarm-plan", "swarm-plan", aux_task="kanban_decomposer", system=_SYSTEM_PROMPT,
        user=_USER_TEMPLATE.format(goal=goal.strip(), acceptance=acceptance.strip() or "(none given)",
                                   roster=_format_roster(roster)),
        max_tokens=4000, timeout=timeout or 180, log=logger,
    )
    if raw is None:
        return None, reason
    parsed = _extract_json_blob(raw, _FENCE_RE)
    if parsed is None:
        return None, "the planning model returned malformed JSON"
    try:
        plan = parse_plan({**parsed, "goal": goal, "acceptance": acceptance})
    except ValueError as exc:
        return None, f"the planning model returned an unusable plan: {exc}"
    return plan, ""


def with_overrides(plan: SwarmPlan, *, verifier: Optional[str], synthesizer: Optional[str],
                   shared_writes: tuple[str, ...] = ()) -> SwarmPlan:
    data = plan.as_dict()
    if verifier:
        data["verifier"] = verifier
    if synthesizer:
        data["synthesizer"] = synthesizer
    if shared_writes:
        data["shared_writes"] = sorted({*plan.shared_writes, *shared_writes})
    return parse_plan(data)


def installed_profiles() -> dict[str, Path]:
    return {p.name: p.path for p in profiles_mod.list_profiles(lazy_skill_count=True)}


def preview_plan(
    plan: SwarmPlan, *, installed: Mapping[str, Path],
    toolsets_for: Callable[[Optional[str]], Optional[list[str]]] = _resolve_worker_cli_toolsets,
) -> PlanPreview:
    """Resolve every role against installed profiles; nothing is written."""
    def check(role: str, title: str, profile: str) -> RoleCheck:
        home = installed.get(profile)
        tools = tuple(toolsets_for(str(home)) or ()) if home is not None else ()
        return RoleCheck(role, title, profile, home is not None, tools)

    roles = [check("worker", w.title, w.profile) for w in plan.workers]
    roles.append(check("verifier", "Verify swarm outputs", plan.verifier))
    roles.append(check("synthesizer", "Synthesize swarm outputs", plan.synthesizer))
    blockers: list[str] = []
    if not plan.goal:
        blockers.append("No outcome: the plan's \"goal\" is empty.")
    if not plan.verifier:
        blockers.append("Missing reviewer: no verifier profile. Set \"verifier\" in the plan or pass --verifier.")
    if not plan.synthesizer:
        blockers.append("Missing synthesizer: set \"synthesizer\" in the plan or pass --synthesizer.")
    for r in roles:
        if r.profile and not r.installed:
            blockers.append(f"Profile {r.profile!r} ({r.role}: {r.title}) is not installed.")
        elif not r.profile and r.role == "worker":
            blockers.append(f"Worker {r.title!r} has no profile.")
    try:
        conflicts = tuple(check_ownership(plan.worker_specs(), shared_writes=plan.shared_writes))
    except ValueError as exc:
        conflicts = ()
        blockers.append(f"Ownership: {exc}")
    blockers.extend(f"Ownership conflict: {c}" for c in conflicts)
    return PlanPreview(plan, tuple(roles), conflicts, tuple(blockers), card_count=len(plan.workers) + 3)


def plans_dir() -> Path:
    return kb.kanban_home() / "kanban" / "swarm-plans"


def save_plan(plan: SwarmPlan, path: Optional[Path] = None) -> Path:
    target = path or plans_dir() / f"{plan.key()}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(plan.as_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def load_plan(path: Path) -> SwarmPlan:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read plan {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"plan {path} is not a JSON object")
    return parse_plan(data)


def _role_lines(label: str, r: RoleCheck, indent: str) -> list[str]:
    if not r.profile:
        return [f"{indent}{label}: MISSING"]
    state = "installed" if r.installed else "NOT INSTALLED"
    lines = [f"{indent}{label}: {r.profile}  [{state}]"]
    if r.toolsets:
        lines += textwrap.wrap(
            ", ".join(r.toolsets), width=100, initial_indent=f"{indent}  tools: ",
            subsequent_indent=f"{indent}         ",
        )
    return lines


def _display_path(path: Path) -> str:
    try:
        return "~/" + path.resolve().relative_to(Path.home().resolve()).as_posix()
    except ValueError:
        return str(path)


def render_preview(preview: PlanPreview, plan_path: Optional[Path]) -> str:
    plan = preview.plan
    n = len(plan.workers)
    lines = [
        f"Swarm plan {plan.key()}: {preview.card_count} cards "
        f"(root + {n} worker{'s' if n != 1 else ''} + verifier + synthesizer)",
        f"Outcome:     {plan.goal}",
        f"Acceptance:  {plan.acceptance or '(none)'}",
        "",
        "Workers (run in parallel unless ordered with \"after\"):",
    ]
    for i, (w, r) in enumerate(zip(plan.workers, preview.roles), start=1):
        lines.append(f"  {i}. {w.title}")
        lines += _role_lines("profile", r, "     ")
        if w.owns:
            lines.append(f"     owns:  {', '.join(w.owns)}")
        if w.reads:
            lines.append(f"     reads: {', '.join(w.reads)}")
        if w.after:
            lines.append(f"     after: {', '.join(w.after)}")
        if w.done_when:
            lines.append(f"     done when: {w.done_when}")
    lines += ["", "Review and synthesis:"]
    lines += _role_lines("verifier", preview.roles[-2], "  ")
    lines += _role_lines("synthesizer", preview.roles[-1], "  ")
    if plan.shared_writes:
        lines.append(f"Shared writes: {', '.join(plan.shared_writes)}")
    if preview.blockers:
        lines += ["", "Not ready to dispatch:"] + [f"  - {b}" for b in preview.blockers]
    else:
        lines += ["", "Ready to dispatch."]
    if plan_path is not None:
        shown = _display_path(plan_path)
        lines += ["", f"Plan file: {shown}",
                  f"Edit it, then preview again with: hermes kanban swarm --plan {shown}"]
    return "\n".join(lines)
