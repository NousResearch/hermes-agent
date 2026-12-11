"""The jobs a stable-release.yml caller runs, read from the checkout's workflow files.

A waiver decides from the workflow graph, not from job names: under a test caller, a red
job is a waivable test leg only when it is a real job (not a ``uses:`` call) that nothing
else in its own workflow waits on but aggregators. An aggregator is a job whose ``if:``
holds ``always()``: it runs whatever upstream did, so it reports and never feeds a test. A
job something else needs (a planner, a matrix expander, a tag picker, setup) is never a
leg, because waiving it would hide the tests it skipped.

GitHub names a run's jobs from the graph: a job's ``name:`` (its id when it has none), with
its matrix values appended in parentheses when the name uses no expression (cut short past
about a hundred characters), and a
reusable-workflow call's jobs prefixed ``"<call> / "``. Each job here is that name as a
pattern: an expression matches any text without ``" / "`` (a skipped job shows the
expression's own text, such as ``matrix.name``). Sibling calls can share a name that is one
expression. The reading with the most literal text wins; a call that ran is never a row of its
own; and where readings still name more than one job, the run's own listing decides: a call
named by an expression lists every job of its workflow under the name it got. A run job that
reads as no workflow job, or as more than one, is unknown, and an unknown job is never excused.
"""
from __future__ import annotations

import enum
import functools
import re
from dataclasses import dataclass
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
ROOT = "stable-release.yml"
_LOCAL = "./.github/workflows/"
_EXPRESSION = re.compile(r"\$\{\{.*?\}\}")
_SEGMENT = r"(?:(?! / ).)*?"
# GitHub cuts a long matrix suffix short with "...", dropping its closing parenthesis.
_MATRIX = r"(?: \((?:(?! / ).)*)?"
_SEP = " / "


class Kind(enum.Enum):
    LEG = "an executed test leg"
    AGGREGATOR = "an aggregator that runs whatever upstream did"
    NEEDED = "a job other jobs wait on"
    CALL = "a reusable-workflow call"


@dataclass(frozen=True)
class Job:
    """One workflow job as GitHub names it; ``jobs`` are a local reusable-workflow call's jobs."""

    workflow: str
    id: str
    kind: Kind
    shown: re.Pattern
    width: int  # the " / " segments its own name spans
    literal: int  # characters of its name that are not an expression
    expression: bool  # its name holds an expression, so siblings may share it
    jobs: tuple[Job, ...] = ()


@functools.cache
def jobs_of(workflow: str) -> dict:
    """The ``jobs:`` of a workflow file of the checkout."""
    # Imported here, not at module top: scripts.releases.stable imports this module and runs on
    # bare release interpreters (release_artifacts, the gates); only reading a waiver needs YAML,
    # and those steps run through scripts.ci.python_packages ruamel.yaml.
    from ruamel.yaml import YAML

    return YAML(typ="safe").load((WORKFLOWS / workflow).read_text(encoding="utf-8-sig"))["jobs"]


def needs(job: dict) -> set[str]:
    listed = job.get("needs") or []
    return {listed} if isinstance(listed, str) else set(listed)


@functools.cache
def ancestors(workflow: str, job_id: str) -> frozenset[str]:
    """Transitive ``needs`` of ``job_id`` inside ``workflow``."""
    jobs = jobs_of(workflow)
    seen: set[str] = set()
    pending = list(needs(jobs[job_id]))
    while pending:
        dep = pending.pop()
        if dep not in seen and dep in jobs:
            seen.add(dep)
            pending.extend(needs(jobs[dep]))
    return frozenset(seen)


def aggregator(job: dict) -> bool:
    return "always()" in str(job.get("if", ""))


def _kind(workflow: str, job_id: str) -> Kind:
    jobs = jobs_of(workflow)
    if "uses" in jobs[job_id]:
        return Kind.CALL
    if aggregator(jobs[job_id]):
        return Kind.AGGREGATOR
    waiting = [other for other, job in jobs.items() if job_id in needs(job) and not aggregator(job)]
    return Kind.NEEDED if waiting else Kind.LEG


def _job(workflow: str, job_id: str, kind: Kind) -> Job:
    job = jobs_of(workflow)[job_id]
    parts = _EXPRESSION.split(str(job.get("name", job_id)))
    shown = _SEGMENT.join(map(re.escape, parts))
    if (job.get("strategy") or {}).get("matrix") and len(parts) == 1:
        shown += _MATRIX
    uses = str(job.get("uses", ""))
    called = uses.removeprefix(_LOCAL) if uses.startswith(_LOCAL) else None
    children = tuple(_job(called, child, _kind(called, child)) for child in jobs_of(called)) if called else ()
    return Job(workflow, job_id, kind, re.compile(shown, re.DOTALL), "x".join(parts).count(_SEP) + 1,
               sum(map(len, parts)), len(parts) > 1, children)


@functools.cache
def root(caller: str) -> Job:
    """stable-release.yml's job ``caller`` and every job it runs.

    ``_kind`` yields ``Kind.CALL`` for reusable-workflow calls, ``Kind.AGGREGATOR``
    for ``if: always()`` jobs, ``Kind.NEEDED`` for jobs other non-aggregators wait
    on, and ``Kind.LEG`` for standalone leaf jobs (such as ``bootstrap-version``).
    """
    return _job(ROOT, caller, _kind(ROOT, caller))


def _head(segments: list[str], job: Job) -> str | None:
    head = _SEP.join(segments[:job.width])
    return head if len(segments) >= job.width and job.shown.fullmatch(head) else None


@functools.cache
def _ran(call: Job, here: str, listing: frozenset[str]) -> bool:
    """Whether ``listing`` shows every job of ``call`` under the name ``here``."""
    below = [name[len(here) + len(_SEP):].split(_SEP) for name in listing if name.startswith(here + _SEP)]
    return all(any(_head(rest, child) is not None for rest in below) for child in call.jobs)


def _readings(segments: list[str], jobs: tuple[Job, ...], listing: frozenset[str] | None, prefix: str,
              confirm: bool):
    """``(job, literal characters)`` for each way ``segments`` names one of ``jobs``; with
    ``confirm``, a call named by an expression must show all its jobs in ``listing``."""
    for job in jobs:
        head = _head(segments, job)
        if head is None:
            continue
        here, rest = prefix + head, segments[job.width:]
        if not rest:
            # A call that ran is listed as its jobs, never as a row of its own.
            if not (job.jobs and listing is not None and any(name.startswith(here + _SEP) for name in listing)):
                yield job, job.literal
        elif job.jobs and not (confirm and job.expression and not _ran(job, here, listing)):
            for leaf, literal in _readings(rest, job.jobs, listing, here + _SEP, confirm):
                yield leaf, literal + job.literal


def readings(caller: str, name: str, listing: frozenset[str] | None = None) -> tuple[Job, ...]:
    """The workflow jobs the run job ``name`` can be: the most literal readings, one per job.

    With the run's ``listing``, a tie between calls is settled by what the run lists under
    each; without it (a record checked on its own) every reading the names allow is kept.
    """
    found = _best(_readings(name.split(_SEP), (root(caller),), listing, "", False))
    if len(found) > 1 and listing is not None:
        found = _best(_readings(name.split(_SEP), (root(caller),), listing, "", True))
    return found


def _best(found) -> tuple[Job, ...]:
    found = list(found)
    best = max((literal for _, literal in found), default=0)
    return tuple({(job.workflow, job.id): job for job, literal in found if literal == best}.values())


def owns(caller: str, name: str) -> bool:
    """Whether the run job ``name`` is ``caller`` itself or one of the jobs it runs."""
    return _head(name.split(_SEP), root(caller)) is not None


def kind(caller: str, name: str, listing: frozenset[str]) -> Kind | None:
    """What the run job ``name`` is in the run that lists ``listing``, or None when unknown."""
    found = readings(caller, name, listing)
    return found[0].kind if len(found) == 1 else None


def resolve(name: str, listing: frozenset[str]) -> tuple[str, Job] | None:
    """``(top-level caller id, resolved Job)`` for ``name`` across all of stable-release.yml,
    or None when ``name`` cannot be placed on exactly one workflow job."""
    found = [
        (caller, job)
        for caller in jobs_of(ROOT)
        if owns(caller, name)
        for job in readings(caller, name, listing)
    ]
    return found[0] if len(found) == 1 else None


def waits_on(gate_name: str, gate: Job, name: str, job: Job, listing: frozenset[str]) -> bool:
    """Whether the run job ``name`` (read as ``job``) is one ``gate``, the run job ``gate_name``,
    waits on: in the same reusable-workflow call, one of ``gate``'s transitive ``needs`` or a job
    of a workflow one of them calls. Matched against ``job`` itself, since a call named by an
    expression reads as any single name."""
    here = _SEP.join(gate_name.split(_SEP)[:-gate.width])
    if not name.startswith(here + _SEP):
        return False
    needed = tuple(_job(gate.workflow, dep, _kind(gate.workflow, dep)) for dep in ancestors(gate.workflow, gate.id))
    rest = name[len(here + _SEP):].split(_SEP)
    return any((found.workflow, found.id) == (job.workflow, job.id)
               for found, _literal in _readings(rest, needed, listing, here + _SEP, False))


def is_continue_on_error(workflow: str, job_id: str) -> bool:
    """Whether ``workflow``'s ``job_id`` declares static ``continue-on-error: true``."""
    value = jobs_of(workflow)[job_id].get("continue-on-error")
    return value is True or (isinstance(value, str) and value.strip().lower() == "true")


@functools.cache
def reachable_jobs() -> frozenset[tuple[str, str]]:
    """Every ``(workflow, job_id)`` reachable from ``stable-release.yml``."""
    found: set[tuple[str, str]] = set()

    def walk(job: Job) -> None:
        found.add((job.workflow, job.id))
        for child in job.jobs:
            walk(child)

    for caller in jobs_of(ROOT):
        walk(root(caller))
    return frozenset(found)

