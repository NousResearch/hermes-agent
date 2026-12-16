"""Gated execution of a queued job's plan steps — the missing link after planning.

The planner emits DESCRIPTIVE steps (inspect/implement/verify/...) plus, for
each verification requirement it knows a runner-owned command for, an explicit
"command" step (gated behind the "shell" capability). Only steps that carry an
explicit command run, and only when the operator's ExecutionConfig grants the
capability that step needs. Everything else REFUSES — a job with nothing
executable must not look executed (the same fail-closed rule the harness
contracts follow).

Safety invariants:
- commands are lists, never shell strings (no shell-injection surface);
- every run is bounded by a timeout and pinned to the project root;
- a capability the config does not grant refuses the job BEFORE anything runs;
- the executor never writes the durable queue itself; ``run_job`` is the thin
  state-transition wrapper around it.
"""

from __future__ import annotations

import subprocess
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from autoschedule.config.schema import ExecutionConfig
from autoschedule.models import JobStatus, Project, ScheduledJob

# Step types this executor may run: only explicit runner-owned commands.
EXECUTABLE_STEP_TYPES = ("command",)

# Step capability -> the ExecutionConfig gate that must grant it.
_CAPABILITY_GATES = {
    "shell": "allow_shell",
    "git-write": "allow_git_write",
    "git-commit": "allow_git_commit",
    "network": "allow_network",
    "deployment": "allow_deployment",
    "destructive": "allow_destructive",
}

_DEFAULT_TIMEOUT_SECONDS = 300


@dataclass
class StepOutcome:
    """One executed (or refused) step."""

    step_id: str
    command: Optional[list[str]] = None
    returncode: Optional[int] = None
    output: str = ""
    error: Optional[str] = None


@dataclass
class ExecutionOutcome:
    """The whole-job outcome; ``refused`` means nothing was executed."""

    refused: bool = False
    refusal_reason: Optional[str] = None
    success: bool = False
    steps: list[StepOutcome] = field(default_factory=list)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


def _capability_granted(config: ExecutionConfig, capability: str) -> bool:
    gate = _CAPABILITY_GATES.get(capability)
    if gate is None:
        return False  # unknown capability: refuse, never guess
    return bool(getattr(config, gate, False))


def executable_steps(job: ScheduledJob) -> list[dict[str, Any]]:
    """The job's plan steps this executor may even consider."""
    return [
        step
        for step in (job.plan.steps or [])
        if isinstance(step, dict) and step.get("type") in EXECUTABLE_STEP_TYPES
    ]


def execute_job(
    job: ScheduledJob,
    project: Project,
    config: Optional[ExecutionConfig] = None,
    *,
    timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
) -> ExecutionOutcome:
    """Execute the job's executable steps, gated by *config*. Pure: no queue writes."""
    config = config or ExecutionConfig()
    outcome = ExecutionOutcome(started_at=datetime.now())

    steps = executable_steps(job)
    if not steps:
        outcome.refused = True
        outcome.refusal_reason = (
            "plan has no executable steps (only descriptive steps; "
            "the planner emits none yet)"
        )
        outcome.completed_at = datetime.now()
        return outcome

    # Gate check BEFORE anything runs: one ungranted capability refuses the job.
    for step in steps:
        capability = step.get("capability", "shell")
        if not _capability_granted(config, capability):
            outcome.refused = True
            outcome.refusal_reason = (
                f"step {step.get('step_id', '?')} needs capability "
                f"'{capability}', not granted by ExecutionConfig"
            )
            outcome.completed_at = datetime.now()
            return outcome

    root = project.root_path
    for step in steps:
        command = step.get("command")
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(part, str) for part in command)
        ):
            outcome.steps.append(
                StepOutcome(
                    step_id=str(step.get("step_id", "?")),
                    error="command must be a list of strings (no shell strings)",
                )
            )
            continue
        try:
            result = subprocess.run(
                command,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            outcome.steps.append(
                StepOutcome(
                    step_id=str(step.get("step_id", "?")),
                    command=command,
                    error=f"timed out after {timeout_seconds}s",
                )
            )
            continue
        except (OSError, subprocess.SubprocessError) as exc:  # a missing binary, an OSError, …
            outcome.steps.append(
                StepOutcome(
                    step_id=str(step.get("step_id", "?")),
                    command=command,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        outcome.steps.append(
            StepOutcome(
                step_id=str(step.get("step_id", "?")),
                command=command,
                returncode=result.returncode,
                output=result.stdout,
                error=result.stderr if result.returncode != 0 else None,
            )
        )

    outcome.success = all(
        step.error is None and step.returncode == 0 for step in outcome.steps
    )
    outcome.completed_at = datetime.now()
    return outcome


def run_job(
    job: ScheduledJob,
    project: Project,
    config: Optional[ExecutionConfig] = None,
    queue: Optional[Any] = None,
) -> ExecutionOutcome:
    """Execute *job* and persist the state transition (the pipeline link).

    Status map: refused → BLOCKED (nothing ran), success → COMPLETED,
    failure → FAILED with the first step error. The queue argument is injected
    so tests can pass the home-scoped singleton.
    """
    if queue is None:
        from autoschedule.scheduling.job_queue import get_job_queue

        queue = get_job_queue()

    job.status = JobStatus.RUNNING
    job.started_at = datetime.now()
    queue.update_job(job)

    outcome = execute_job(job, project, config)

    job.completed_at = outcome.completed_at
    if outcome.refused:
        job.status = JobStatus.BLOCKED
        job.error = outcome.refusal_reason
    elif outcome.success:
        job.status = JobStatus.COMPLETED
        for step in outcome.steps:
            job.logs.append(
                f"step {step.step_id}: exit {step.returncode}"
                + (f" — {step.output.strip()[:200]}" if step.output.strip() else "")
            )
    else:
        job.status = JobStatus.FAILED
        first_error = next(
            (s.error for s in outcome.steps if s.error),
            "execution failed",
        )
        job.error = first_error
        # Retry accounting belongs to the recovery engine (analyze_failure /
        # execute_recovery): incrementing here too double-counted attempts.
    queue.update_job(job)
    return outcome
