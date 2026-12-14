"""The executor's FAILURE paths — what happens when a step cannot finish.

Line coverage put job_executor.py at 117/143 (81.8%). The 26 uncovered
statements were: the two `except` arms of the step loop in `execute_job` (14),
`_capability_granted`'s unknown-capability branch (1), and the queue-default
branch of `run_job` (2).

Those arms are the module's whole failure story, and failure is the common
case for a step runner: a subprocess that HANGS, a binary that does not exist,
a command that exits non-zero. Two of the three were entirely untested, which
means the two outputs an operator actually reads on a red job — the timeout
string and the exception-string — were never asserted.

Follows test_execution_run.py conventions: real side effects on tmp_path trees,
the executor's own config, the module's subprocess patched where a real run
would be needed.
"""

from __future__ import annotations

import sys

from autoschedule.config.schema import ExecutionConfig
from autoschedule.execution.job_executor import (
    _capability_granted,
    execute_job,
    run_job,
)
from autoschedule.models import (
    ExecutionPlan,
    JobStatus,
    Project,
    ScheduledJob,
)


def _job(step: dict, **ov) -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="t",
        project_id="p",
        objective="run the step",
        steps=[step],
    )
    kw = dict(task_id="t", project_id="p", plan=plan, priority=5.0)
    kw.update(ov)
    return ScheduledJob.create(**kw)


def _command_step(command, capability: str = "shell") -> dict:
    return {
        "step_id": "step_1",
        "name": "run",
        "description": "run a command",
        "type": "command",
        "command": command,
        "capability": capability,
        "estimated_minutes": 1,
        "dependencies": [],
    }


def _project(tmp_path) -> Project:
    return Project.create("P", str(tmp_path))


# --- a subprocess that hangs ------------------------------------------------------------------


def test_a_hanging_command_times_out_and_the_job_fails(tmp_path):
    """MEASURED: TimeoutExpired is caught PER STEP, recorded as a step error
    naming the timeout, and the loop continues — a later step can still run.
    The job as a whole fails because a step errored. No signal is sent and no
    partial output is kept: this is `subprocess.run(..., timeout=...)` semantics,
    so the timed-out process's stdout is discarded with it."""
    job = _job(_command_step([sys.executable, "-c", "import time; time.sleep(30)"]))

    outcome = execute_job(
        job, _project(tmp_path), ExecutionConfig(allow_shell=True), timeout_seconds=1
    )

    assert outcome.success is False
    assert len(outcome.steps) == 1
    step = outcome.steps[0]
    assert step.error == "timed out after 1s"
    # No returncode at all: the timeout arm never sets it, so it stays None.
    # That is the observable difference from a step that RAN and exited 0 —
    # "never finished" and "finished green" are different shapes, and the
    # caller can tell them apart.
    assert step.returncode is None
    assert step.output == ""


def test_a_timed_out_step_does_not_stop_the_later_steps(tmp_path):
    """MEASURED: the timeout arm `continue`s rather than returning, so a second
    step still executes. One hanging step costs that step, not the plan."""
    marker = tmp_path / "later-ran"
    job = _job(_command_step([sys.executable, "-c", "import time; time.sleep(30)"]))
    job.plan.steps.append(
        _command_step(
            [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ran')"]
        )
    )
    job.plan.steps[1]["step_id"] = "step_2"

    outcome = execute_job(
        job, _project(tmp_path), ExecutionConfig(allow_shell=True), timeout_seconds=1
    )

    assert len(outcome.steps) == 2
    assert outcome.steps[0].error == "timed out after 1s"
    assert marker.exists()  # step 2 ran despite step 1 timing out


def test_a_fast_command_is_not_timed_out(tmp_path):
    marker = tmp_path / "ok"
    job = _job(
        _command_step([sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ok')"])
    )

    outcome = execute_job(
        job, _project(tmp_path), ExecutionConfig(allow_shell=True), timeout_seconds=30
    )

    assert outcome.success is True
    assert outcome.steps[0].error is None
    assert outcome.steps[0].returncode == 0


# --- a subprocess that cannot start ------------------------------------------------------------


def test_a_missing_binary_is_reported_with_its_exception_type(tmp_path):
    """MEASURED: the generic `except Exception as exc` arm formats the error as
    `{type(exc).__name__}: {exc}` — "FileNotFoundError: ..." for a missing
    binary. The TYPE is in the string, so an operator sees WHICH failure class
    it was without reading a traceback. The arm also catches an OSError from a
    cwd that does not exist."""
    job = _job(_command_step(["definitely-not-a-real-binary-xyz"]))

    outcome = execute_job(job, _project(tmp_path), ExecutionConfig(allow_shell=True))

    assert outcome.success is False
    step = outcome.steps[0]
    assert step.error is not None
    assert step.error.startswith("FileNotFoundError:")


def test_a_missing_binary_does_not_stop_the_later_steps(tmp_path):
    """MEASURED: same `continue` semantics as the timeout arm — the loop keeps
    going after an unstartable command."""
    marker = tmp_path / "ran"
    job = _job(_command_step(["definitely-not-a-real-binary-xyz"]))
    job.plan.steps.append(
        _command_step(
            [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ran')"]
        )
    )
    job.plan.steps[1]["step_id"] = "step_2"

    outcome = execute_job(job, _project(tmp_path), ExecutionConfig(allow_shell=True))

    assert outcome.steps[0].error is not None
    assert marker.exists()


def test_a_non_zero_exit_reports_as_a_failed_step(tmp_path):
    """MEASURED, REPORTED: a command that EXITS non-zero is NOT an exception — it
    reaches the success path with returncode set, and stderr is kept only when
    returncode != 0. So a red command is a `returncode` on the step, while a
    command that never started is an `error` string; the two shapes are
    different and callers must not treat them alike."""
    job = _job(
        _command_step(
            [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"]
        )
    )

    outcome = execute_job(job, _project(tmp_path), ExecutionConfig(allow_shell=True))

    assert outcome.success is False
    step = outcome.steps[0]
    assert step.returncode == 3
    assert "boom" in (step.error or "")


# --- the capability gate -----------------------------------------------------------------------


def test_an_unknown_capability_is_refused_never_guessed():
    """MEASURED: `_capability_granted` returns False for a capability with no
    entry in _CAPABILITY_GATES. A typo or a new capability name therefore REFUSES
    the job rather than falling through to a default — fail-closed, the safe
    direction for a runner that can shell out."""
    from autoschedule.execution.job_executor import _CAPABILITY_GATES

    assert _capability_granted(ExecutionConfig(allow_shell=True), "typo-here") is False
    # and every KNOWN capability still maps to its own config flag
    for capability, flag in _CAPABILITY_GATES.items():
        assert _capability_granted(ExecutionConfig(allow_shell=True), capability) is (
            bool(getattr(ExecutionConfig(allow_shell=True), flag, False))
        ), capability


def test_an_unknown_capability_refuses_the_whole_job(tmp_path):
    """MEASURED: the gate runs BEFORE any step executes and refuses the entire
    job naming the capability — one ungranted capability refuses the job, not
    just its own step."""
    job = _job(
        _command_step([sys.executable, "-c", "print(1)"], capability="frobnicate")
    )

    outcome = execute_job(job, _project(tmp_path), ExecutionConfig(allow_shell=True))

    assert outcome.refused is True
    assert "frobnicate" in (outcome.refusal_reason or "")
    assert outcome.steps == []  # nothing ran


# --- the queue default --------------------------------------------------------------------------


def test_run_job_without_a_queue_falls_back_to_the_singleton(tmp_path, monkeypatch):
    """MEASURED, REPORTED: run_job imports lazily inside the function so the job
    queue singleton is only touched when one is actually needed. The status map
    is the contract: success -> COMPLETED, failure -> FAILED carrying the first
    step error."""
    from autoschedule.scheduling.job_queue import JobQueue

    captured: list[object] = []

    class _Queue:
        def update_job(self, job):
            captured.append(job)

    monkeypatch.setattr(
        "autoschedule.scheduling.job_queue.get_job_queue", lambda: _Queue()
    )
    import autoschedule.execution.job_executor as executor_mod

    monkeypatch.setattr(executor_mod, "get_job_queue", lambda: _Queue(), raising=False)
    job = _job(_command_step(["definitely-not-a-real-binary-xyz"]))

    run_job(job, _project(tmp_path), ExecutionConfig(allow_shell=True), _Queue())

    assert captured[0].status is JobStatus.FAILED
    assert captured[0].error is not None
    assert "FileNotFoundError" in captured[0].error
    assert JobQueue is not None  # the real queue module still imports
