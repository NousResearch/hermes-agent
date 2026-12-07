"""The tick runner's DEGRADED paths — what a tick does when a piece breaks.

`run_tick`'s docstring promises "never raises on job failure", and its four
uncovered blocks are exactly where that promise is kept or broken:

    76-91   the project-unresolvable return AND the engine-error arm
    108-109 the verification-error arm
    121-125 the recovery-error arm

The end-to-end file (test_tick_runner.py) proves the happy paths against real
fixtures; this one drives the four degraded paths with injected fakes so each is
deterministic and independent of a real verifier, a real recovery engine and a
real plan.

The contracts pinned here distinguish THREE different meanings of "it did not
work", which the outcome object encodes separately and callers must not merge:

  - `verified=False`      verification RAN and said no
  - `verified=None`       verification could not run at all (`verification_error`)
  - `status="failed"`     the job failed; recovery may or may not have run

and one ordering contract: a job whose execution ENGINE explodes is marked failed
but is NOT put through recovery — the recovery branch is guarded on
`job.status == FAILED` *after* a successful run_job, so the engine arm returns
first.
"""

from __future__ import annotations

from typing import Any

from autoschedule.execution import tick_runner as tick_mod
from autoschedule.execution.job_executor import ExecutionOutcome
from autoschedule.execution.tick_runner import run_tick
from datetime import datetime

from autoschedule.models import (
    ExecutionPlan,
    FailureCategory,
    JobStatus,
    Project,
    ScheduledJob,
)
from autoschedule.recovery.recovery_engine import (
    FailureContext,
    RecoveryAction,
    RecoveryStrategy,
)
from autoschedule.verification.verification_engine import VerificationReport


class _Queue:
    """A minimal queue that records every update."""

    def __init__(self, job: ScheduledJob | None) -> None:
        self._job = job
        self.updated: list[ScheduledJob] = []

    def get_next_job(self) -> ScheduledJob | None:
        return self._job

    def update_job(self, job: ScheduledJob) -> None:
        self.updated.append(job)


class _Workload:
    def can_schedule_job(self, job: ScheduledJob) -> tuple[bool, str]:
        return True, ""


def _job(**ov) -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="t", project_id="p", objective="do the thing", steps=[]
    )
    kw = dict(task_id="t", project_id="p", plan=plan, priority=5.0)
    kw.update(ov)
    return ScheduledJob.create(**kw)


def _report(ok: bool) -> VerificationReport:
    now = datetime.now()
    return VerificationReport(
        job_id="j",
        task_id="t",
        project_id="p",
        results=[],
        overall_success=ok,
        total_duration_seconds=0.0,
        started_at=now,
        completed_at=now,
    )


def _run(
    monkeypatch,
    queue,
    *,
    job,
    project="proj",
    run_result,
    verifier=None,
    recoverer=None,
):
    """Drive one tick with controlled collaborators."""
    monkeypatch.setattr(tick_mod, "run_job", lambda *a, **k: run_result)
    if project is None:
        project_lookup = lambda _j: None
    else:
        project_lookup = lambda _j: project
    return run_tick(
        None,
        queue=queue,
        workload=_Workload(),
        project_lookup=project_lookup,
        verification_engine=verifier,
        recovery_engine=recoverer,
    )


# --- the project cannot be resolved ----------------------------------------------------------


def test_an_unresolvable_project_stops_the_tick_before_anything_runs(
    tmp_path, monkeypatch
):
    """MEASURED: a job whose project cannot be resolved returns ran=False with
    reason "project for job not resolvable" BEFORE the job is executed. The job
    is not failed, not blocked and not touched — it stays queued for a later tick
    that may be able to resolve it. No execution and no verification happen."""
    job = _job()

    called: list[str] = []

    def _boom(*a, **k):
        called.append("run_job")
        raise AssertionError("run_job must not be called")

    monkeypatch.setattr(tick_mod, "run_job", _boom)
    queue = _Queue(job)

    outcome = run_tick(
        None,
        queue=queue,
        workload=_Workload(),
        project_lookup=lambda _j: None,
    )

    assert outcome.ran is False
    assert outcome.reason == "project for job not resolvable"
    assert outcome.job_id == job.job_id
    assert outcome.status is None
    assert outcome.verified is None
    assert queue.updated == []  # the job was never written back
    assert called == []


def test_no_project_lookup_means_no_project(monkeypatch):
    """MEASURED, REPORTED: `project_lookup` is Optional, and when it is omitted
    the project stays None — so the tick cannot resolve a project on its own and
    takes the same unresolvable path. The caller MUST supply the lookup for any
    job to run at all."""
    job = _job()
    queue = _Queue(job)

    outcome = run_tick(None, queue=queue, workload=_Workload())

    assert outcome.ran is False
    assert outcome.reason == "project for job not resolvable"
    assert queue.updated == []


# --- the execution engine explodes -------------------------------------------------------------


def test_an_exploding_engine_fails_the_job_and_records_the_error(monkeypatch):
    """MEASURED: run_job raising is caught, the job is marked FAILED with
    "execution engine error: {exc}" persisted to the queue, and the tick returns
    normally. `outcome.details["engine_error"]` carries the message; the tick
    itself never raises."""
    job = _job()
    queue = _Queue(job)

    monkeypatch.setattr(
        tick_mod,
        "run_job",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("plan exploded")),
    )

    outcome = run_tick(
        None,
        queue=queue,
        workload=_Workload(),
        project_lookup=lambda _j: Project.create("P", "/tmp"),
    )

    assert outcome.ran is True
    assert outcome.status == "failed"
    assert outcome.details["engine_error"] == "plan exploded"
    assert job.status is JobStatus.FAILED
    assert job.error == "execution engine error: plan exploded"
    assert len(queue.updated) == 1
    assert outcome.verified is None  # verification never ran


def test_an_exploding_engine_bypasses_recovery_entirely(monkeypatch):
    """MEASURED, REPORTED — the ordering contract. The recovery branch is guarded
    on `job.status == FAILED` *after* a SUCCESSFUL run_job, and the engine arm
    returns first, so a job whose engine exploded is marked failed and never put
    through recovery: `outcome.recovery` stays None and the recovery engine is
    never constructed or consulted. A crashed engine is treated as unrecoverable
    in this tick."""
    job = _job()
    queue = _Queue(job)
    probes: list[str] = []

    class _Recoverer:
        def analyze_failure(self, *a, **k):
            probes.append("analyze")
            raise AssertionError("recovery must not run after an engine error")

    monkeypatch.setattr(
        tick_mod,
        "run_job",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    outcome = run_tick(
        None,
        queue=queue,
        workload=_Workload(),
        project_lookup=lambda _j: Project.create("P", "/tmp"),
        recovery_engine=_Recoverer(),
    )

    assert outcome.recovery is None
    assert "recovery_description" not in outcome.details
    assert probes == []


# --- verification itself breaks -----------------------------------------------------------------


def test_an_exploding_verifier_keeps_the_job_completed_but_verified_none(monkeypatch):
    """MEASURED, REPORTED — the three-way distinction. verify_job raising is
    caught, the tick returns normally and the job stays COMPLETED, but
    `outcome.verified` is None rather than False: "verification said no" and
    "verification could not run" are different states, and merging them would
    turn an infrastructure fault into a project defect. The message lands in
    details["verification_error"] and nothing is persisted to verification_state.
    """
    job = _job(status=JobStatus.COMPLETED)
    queue = _Queue(job)

    class _Verifier:
        def verify_job(self, *a, **k):
            raise OSError("checker not installed")

    outcome = _run(
        monkeypatch,
        queue,
        job=job,
        run_result=ExecutionOutcome(steps=[]),
        verifier=_Verifier(),
    )

    assert outcome.ran is True
    assert outcome.status == "completed"
    assert outcome.verified is None
    assert outcome.details["verification_error"] == "checker not installed"
    assert job.status is JobStatus.COMPLETED
    assert job.verification_state in (None, {})  # nothing persisted
    assert queue.updated == []  # the job was never written back


def test_a_passing_verification_is_recorded_on_both_the_outcome_and_the_job(
    monkeypatch,
):
    """MEASURED: a green report sets `verified` True, writes
    verification_state["overall_success"] and persists the job through the queue
    — the same value in both places, so a reader of either sees the same answer.
    """
    job = _job(status=JobStatus.COMPLETED)
    queue = _Queue(job)

    class _Verifier:
        def verify_job(self, *a, **k):
            return _report(True)

    outcome = _run(
        monkeypatch,
        queue,
        job=job,
        run_result=ExecutionOutcome(steps=[]),
        verifier=_Verifier(),
    )

    assert outcome.verified is True
    assert job.verification_state["overall_success"] is True
    assert len(queue.updated) == 1
    assert queue.updated[0] is job


def test_a_failing_verification_records_false_and_leaves_the_job_completed(monkeypatch):
    """MEASURED, REPORTED — pinned, not fixed. A RED verification report sets
    `verified` False and persists it, but the job's status stays COMPLETED: this
    pipeline records the verification verdict without demoting the job, so a
    task can be simultaneously "completed" and "verified=False". Any future
    change that demotes here must be a deliberate decision, because the two
    fields are read independently by callers."""
    job = _job(status=JobStatus.COMPLETED)
    queue = _Queue(job)

    class _Verifier:
        def verify_job(self, *a, **k):
            return _report(False)

    outcome = _run(
        monkeypatch,
        queue,
        job=job,
        run_result=ExecutionOutcome(steps=[]),
        verifier=_Verifier(),
    )

    assert outcome.verified is False
    assert job.status is JobStatus.COMPLETED
    assert job.verification_state["overall_success"] is False
    assert len(queue.updated) == 1


# --- recovery itself breaks ----------------------------------------------------------------------


def test_an_exploding_recovery_engine_leaves_the_job_failed_and_records_it(monkeypatch):
    """MEASURED: the recovery engine raising is caught, the tick returns normally
    with the job still FAILED, and `details["recovery_error"]` carries the
    message. `outcome.recovery` stays None because no action was decided."""
    job = _job(status=JobStatus.FAILED, error="command exited 3")
    queue = _Queue(job)

    class _Recoverer:
        def analyze_failure(self, *a, **k):
            raise RuntimeError("recovery engine down")

    outcome = _run(
        monkeypatch,
        queue,
        job=job,
        run_result=ExecutionOutcome(steps=[]),
        recoverer=_Recoverer(),
    )

    assert outcome.ran is True
    assert outcome.status == "failed"
    assert outcome.recovery is None
    assert outcome.details["recovery_error"] == "recovery engine down"
    assert job.status is JobStatus.FAILED


def test_a_successful_recovery_records_the_strategy_and_description(monkeypatch):
    """MEASURED: on a green recovery the outcome carries the strategy's value and
    the action's description, and the job is persisted after the recovery ran —
    so a requeue performed by execute_recovery is the state that gets written."""
    job = _job(status=JobStatus.FAILED, error="command exited 3")
    queue = _Queue(job)
    order: list[str] = []

    class _Recoverer:
        def analyze_failure(self, job_, error):
            order.append("analyze")
            return FailureContext(
                job=job_,
                error=error,
                category=FailureCategory.TRANSIENT,
                attempt=0,
                timestamp=datetime.now(),
            )

        def determine_recovery(self, context):
            order.append("determine")
            return RecoveryAction(
                strategy=RecoveryStrategy.RETRY_SAME,
                description="retry the step",
            )

        def execute_recovery(self, context, action):
            order.append("execute")

    outcome = _run(
        monkeypatch,
        queue,
        job=job,
        run_result=ExecutionOutcome(steps=[]),
        recoverer=_Recoverer(),
    )

    assert outcome.recovery == RecoveryStrategy.RETRY_SAME.value
    assert outcome.details["recovery_description"] == "retry the step"
    assert order == ["analyze", "determine", "execute"]
    assert len(queue.updated) == 1


def test_a_recovery_that_raises_after_deciding_records_the_error(monkeypatch):
    """MEASURED, REPORTED: the whole recovery block is one try, so an
    execute_recovery that explodes AFTER a decision still lands in
    `recovery_error` and the job stays FAILED — the decided strategy is NOT
    recorded, because `outcome.recovery` is only assigned after the block
    completes. A partially-applied recovery is therefore invisible in the outcome.
    """
    job = _job(status=JobStatus.FAILED, error="command exited 3")
    queue = _Queue(job)

    class _Recoverer:
        def analyze_failure(self, job_, error):
            return FailureContext(
                job=job_,
                error=error,
                category=FailureCategory.TRANSIENT,
                attempt=0,
                timestamp=datetime.now(),
            )

        def determine_recovery(self, context):
            return RecoveryAction(
                strategy=RecoveryStrategy.MARK_BLOCKED, description="requeue it"
            )

        def execute_recovery(self, context, action):
            raise RuntimeError("requeue failed")

    outcome = _run(
        monkeypatch,
        queue,
        job=job,
        run_result=ExecutionOutcome(steps=[]),
        recoverer=_Recoverer(),
    )

    assert outcome.recovery is None
    assert outcome.details["recovery_error"] == "requeue failed"
    assert job.status is JobStatus.FAILED
    assert queue.updated == []


def test_a_refused_job_is_reported_without_verification_or_recovery(monkeypatch):
    """MEASURED: a refused execution short-circuits BEFORE either the verification
    or the recovery branch, so `verified` and `recovery` both stay None and only
    the refusal reason is recorded — the job was blocked by a gate, not failed,
    so neither verdict applies.

    The job status here is deliberately COMPLETED. A PENDING job would make the
    short-circuit unobservable, because the verification and recovery branches
    would be skipped by their own status guards whether or not the refusal
    short-circuited; with COMPLETED, losing the short-circuit lets verification
    run and `verified` flip to True."""
    job = _job(status=JobStatus.COMPLETED)
    queue = _Queue(job)
    probes: list[str] = []

    class _Verifier:
        def verify_job(self, *a, **k):
            probes.append("verify")
            return _report(True)

    class _Recoverer:
        def analyze_failure(self, *a, **k):
            probes.append("analyze")
            raise AssertionError("must not run")

    outcome = _run(
        monkeypatch,
        queue,
        job=job,
        run_result=ExecutionOutcome(
            steps=[], refused=True, refusal_reason="gate closed"
        ),
        verifier=_Verifier(),
        recoverer=_Recoverer(),
    )

    assert outcome.ran is True
    assert outcome.details["refusal_reason"] == "gate closed"
    assert outcome.verified is None
    assert outcome.recovery is None
    assert probes == []
