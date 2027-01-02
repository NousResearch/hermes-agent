"""Which cron execution the current code runs inside, for plugins (``ctx.current_cron_execution()``).

The scheduler binds it once it has won the execution's ``claimed`` → ``running`` transition (or a
restart-safe worker adopted it) and resets it when the fire ends. Work started from a send that
outlives it and serves other jobs' rows too (the gateway's ledger redelivery and adapter recovery)
starts in ``outside_cron_execution()``, and every ledger-row send runs inside
``without_cron_execution()``, so no job's identity rides along. It is a ContextVar, so it follows
the agent onto the threads the scheduler already runs it on via ``contextvars.copy_context()`` and
never leaks to another concurrently firing job or profile. Model output cannot reach it: tool
subprocesses do not share the interpreter. Delegated children read ``None`` — they are not the
scheduled occurrence.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import Context, ContextVar, Token, copy_context
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Optional


@dataclass(frozen=True)
class CronExecution:
    """One run of a cron job. `scheduled_instant` is `None` for a run started off schedule."""

    job_id: str
    job_name: str
    execution_id: str
    source: str  # "builtin" (ticker), "direct" (manual run / dashboard Run now), provider name...
    scheduled_instant: Optional[str]  # the occurrence fired; None for an off-schedule run
    started_at: Optional[str]
    profile: str


@dataclass(frozen=True)
class _BoundCronExecution:
    execution: CronExecution
    delivery_job: dict[str, Any]
    home_key: str


_CURRENT: ContextVar[Optional[_BoundCronExecution]] = ContextVar(
    "hermes_cron_execution", default=None,
)


def enter_cron_execution(job: Mapping[str, Any], execution_id: str, record: Mapping[str, Any]) -> Token:
    """Bind this fire's identity from *record*, the ledger row of the running transition."""
    from cron.scheduler_delivery import _snapshot_delivery_job
    from hermes_cli.profiles import current_profile_name
    from hermes_constants import hermes_home_key

    execution = CronExecution(
        job_id=str(job["id"]),
        job_name=str(job.get("name") or job["id"]),
        execution_id=str(execution_id),
        source=str(record.get("source") or ""),
        scheduled_instant=record.get("scheduled_instant"),
        started_at=record.get("started_at"),
        profile=current_profile_name("default") or "default",
    )
    return _CURRENT.set(_BoundCronExecution(execution, _snapshot_delivery_job(job), hermes_home_key()))


def exit_cron_execution(token: Optional[Token]) -> None:
    if token is not None:
        _CURRENT.reset(token)


def outside_cron_execution() -> Context:
    """A copy of the current context with no cron execution bound, for a task that outlives this
    send and drains other jobs' rows (``create_task(..., context=outside_cron_execution())``).

    asyncio copies the caller's context into every callback and task, so a shared worker armed from
    inside a fire would otherwise send every later row as that fire. Everything else the caller bound
    (profile scope, home override) carries over."""
    context = copy_context()
    context.run(_CURRENT.set, None)
    return context


@contextmanager
def without_cron_execution() -> Iterator[None]:
    """Run the block with no cron execution bound, whatever the caller bound; restored on exit.

    The boundary for sends that belong to no fire: a gateway delivery-ledger row stores no job or
    execution, so its send must never borrow the identity of whatever task happens to drain it."""
    token = _CURRENT.set(None)
    try:
        yield
    finally:
        _CURRENT.reset(token)
def _current_bound() -> Optional[_BoundCronExecution]:
    from agent.delegation_context import is_delegated_child_context

    from hermes_constants import hermes_home_key

    bound = _CURRENT.get()
    if bound is None or is_delegated_child_context() or bound.home_key != hermes_home_key():
        return None
    return bound


def current_cron_execution() -> Optional[CronExecution]:
    bound = _current_bound()
    return bound.execution if bound is not None else None


def _current_cron_execution_job() -> Optional[dict[str, Any]]:
    """Delivery-relevant snapshot of the firing job bound in this context, or ``None`` outside a
    cron run or inside a delegated child."""
    bound = _current_bound()
    return bound.delivery_job if bound is not None else None
