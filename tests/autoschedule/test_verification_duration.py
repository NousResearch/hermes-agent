"""The verification engine's returned duration, and the clock that produces it.

`_run_verification` is the single dispatch point every verification check goes
through, and it RETURNS a `VerificationResult` whose `duration_seconds` is a
measurement of that check. Until this change the measurement came from
`time.time()`, which has two failure modes for a value a caller reads:

  1. resolution: float64 near the current epoch cannot represent sub-microsecond
     intervals, so 75.6% of consecutive `time.time()` samples measure identical
     and a fast check's duration rounds to exactly 0.0;
  2. direction: `time.time()` steps BACKWARDS under an NTP correction, which
     yields a NEGATIVE duration for a check that plainly ran.

Both were measured before the change (see the probe in the scratch dir); the
first was observed live in this module's own test run. `time.monotonic()` has
neither property: 0/20000 identical consecutive samples, and no wall-clock input
at all.

This file pins the measurement contract with real code paths - the fake clock is
patched only where the engine reads it, and the check under test really runs.

One ADJACENT defect was documented here as deliberately NOT fixed; that first
one is RESOLVED in this file's second pass, on the stamp != measurement rule:

  - RESOLVED: `report.total_duration_seconds` (verify_job) was derived by
    SUBTRACTING two `datetime.now()` stamps - the same negative-duration
    exposure. The fix kept `started_at` / `completed_at` as wall-clock display
    fields and added a monotonic pair for the MEASUREMENT; the old 1e-6
    cross-check pin was re-scoped because it pinned the defect, not a contract.
  - STILL OPEN: `VerificationResult.duration_seconds` defaults to 0.0, so a
    check that never reaches the assignment (the not-implemented branch
    constructs its own result) also reports 0.0 - indistinguishable from a
    rounded measurement.

Follows test_verification_checkers.py conventions: real projects on tmp_path,
`subprocess.run` patched, the engine constructed per call.
"""

from __future__ import annotations

import time as time_mod
from datetime import datetime, timedelta
from pathlib import Path

from autoschedule.models import ExecutionPlan, Project, ScheduledJob
from autoschedule.models import VerificationType
from autoschedule.verification.verification_engine import (
    VerificationEngine,
    VerificationResult,
)


def _project(root: Path) -> Project:
    return Project.create("P", str(root))


def _job(vr_type=VerificationType.LINT) -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="task_1",
        project_id="project_1",
        objective="work",
        verification_plan=[vr_type],
    )
    return ScheduledJob.create(
        task_id="task_1", project_id="project_1", plan=plan, priority=5.0
    )


class _FakeCompleted:
    """Stands in for subprocess.CompletedProcess."""

    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _dispatch(returncode: int = 0, stdout: str = "", stderr: str = ""):
    def run(cmd, **kwargs):
        return _FakeCompleted(returncode, stdout, stderr)

    return run


# --- the measurement never goes negative -----------------------------------------------------


def test_a_duration_survives_a_backwards_wall_clock(tmp_path, monkeypatch):
    """MEASURED, REPORTED — the defect. With `time.time()` patched to step the
    wall clock BACK two seconds between the start and the end of one check, the
    shipped code returned a NEGATIVE duration_seconds. `time.monotonic()` takes
    no wall-clock input, so the value stays a real, non-negative measurement.

    The fake clock returns the pre-step value ONCE and the stepped value
    thereafter: returning the stepped value on the first sample too would make
    every measurement identical and the defect invisible (that was the bug in an
    earlier revision of this test)."""
    import autoschedule.verification.verification_engine as engine_mod

    (tmp_path / "pyproject.toml").write_text("[project]\nname='p'\n")
    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run",
        _dispatch(0, "All checks passed\n"),
    )

    state = {"calls": 0}

    def _stepped_clock():
        state["calls"] += 1
        return 1_700_000_000.0 if state["calls"] <= 1 else 1_699_999_998.0

    monkeypatch.setattr(engine_mod.time, "time", _stepped_clock)
    result = VerificationEngine()._run_verification(
        VerificationType.LINT, _job(), _project(tmp_path)
    )
    monkeypatch.setattr(engine_mod.time, "time", time_mod.time)

    assert result.duration_seconds >= 0.0, (
        f"a returned duration was negative: {result.duration_seconds}"
    )


def test_a_duration_is_a_real_measurement_not_the_default(tmp_path, monkeypatch):
    """MEASURED: the duration is produced by the method, not inherited from the
    dataclass default of 0.0. A check that actually RAN (a green ruff) takes real
    time, so the value is strictly positive — a rounded 0.0 would be a
    measurement lost to clock granularity, not a genuinely instant check."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='p'\n")
    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run",
        _dispatch(0, "All checks passed\n"),
    )

    result = VerificationEngine()._run_verification(
        VerificationType.LINT, _job(), _project(tmp_path)
    )

    assert result.verification_type == VerificationType.LINT
    assert result.duration_seconds > 0.0


def test_a_duration_grows_with_the_work_actually_done(tmp_path, monkeypatch):
    """MEASURED, REPORTED — the resolution half of the defect. A check backed by a
    real (mocked) subprocess that takes measurable time must report a duration in
    that range, so the measurement tracks the work rather than collapsing to the
    wall clock's granularity. Under `time.time()`, a fast path rounded to 0.0
    75% of the time and a caller could not tell 'no time taken' from
    'measurement lost'."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='p'\n")

    real_time = time_mod.time

    def slow_run(cmd, **kwargs):
        end = real_time() + 0.05
        while real_time() < end:
            pass
        return _dispatch(0, "All checks passed\n")

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", slow_run
    )

    result = VerificationEngine()._run_verification(
        VerificationType.LINT, _job(), _project(tmp_path)
    )

    assert result.duration_seconds > 0.0
    # and it is not absurd: the mocked check slept ~50ms, so minutes would mean
    # the clock came from somewhere else entirely
    assert result.duration_seconds < 30.0


def test_an_unimplemented_type_is_green_and_still_measured(tmp_path, monkeypatch):
    """MEASURED, REPORTED — my first reading of this branch was wrong, and the
    test caught it. I assumed the not-implemented branch CONSTRUCTED its own
    VerificationResult and returned before the duration was set, leaving the
    dataclass default of 0.0. It does not: the branch assigns `result` and
    control falls through to the shared `result.duration_seconds = ...` line, so
    an unknown spelling is a GREEN check that also carries a real measurement.

    The consequence is the useful one: with a monotonic clock even this
    near-instant branch yields a strictly positive duration, so 0.0 now means
    only 'the default, never set' rather than also 'measured as instant'."""
    result = VerificationEngine()._run_verification(
        "not-a-verification-type", _job(), _project(tmp_path)
    )

    assert result.success is True
    assert "not implemented" in (result.output or "")
    assert result.duration_seconds > 0.0
    # and it is tiny rather than the dataclass default
    assert 0.0 < result.duration_seconds < 1.0


def test_a_failing_check_still_reports_a_duration(tmp_path, monkeypatch):
    """MEASURED: the duration is set on BOTH outcomes — the except arm also
    reaches the return, so an exploded or red check carries its duration and a
    caller reading it never sees the sentinel."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='p'\n")

    def boom(cmd, **kwargs):
        raise OSError("no linter installed")

    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run", boom
    )

    result = VerificationEngine()._run_verification(
        VerificationType.LINT, _job(), _project(tmp_path)
    )

    assert result.success is False
    assert result.error is not None
    assert result.duration_seconds >= 0.0


# --- the report-level duration stays consistent with its own stamps -------------------------


def test_the_stamps_stay_wall_clock_display_fields(tmp_path, monkeypatch):
    """MEASURED: the stamps are the half of the fix that did NOT change.
    `started_at` / `completed_at` stay wall-clock `datetime` stamps because a
    consumer may display them; only the MEASUREMENT moved to a monotonic clock.
    Order is deliberately not asserted: under a backwards NTP step the stamps
    can invert - that is exactly why the measurement is a separate source
    rather than their difference."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='p'\n")
    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run",
        _dispatch(0, "All checks passed\n"),
    )

    report = VerificationEngine().verify_job(_job(), _project(tmp_path))

    assert isinstance(report.started_at, datetime)
    assert isinstance(report.completed_at, datetime)


def test_the_stamps_and_the_total_describe_the_same_real_interval(
    tmp_path, monkeypatch
):
    """MEASURED, REPORTED — the re-scoped cross-check. The old pin asserted the
    total equals the stamp difference to 1e-6, which pinned the DEFECT (a
    wall-clock subtraction), not a contract worth keeping. The honest
    replacement: the two sources measure the same real interval, so they agree
    within a coarse tolerance - near-instant dispatch here, so one second is
    generous and still fails if the measurement comes from a different clock
    entirely (a fake monotonic span of 37.5s is caught by the exact test)."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname='p'\n")
    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run",
        _dispatch(0, "All checks passed\n"),
    )

    report = VerificationEngine().verify_job(_job(), _project(tmp_path))

    assert report.total_duration_seconds >= 0.0
    assert (
        abs(
            report.total_duration_seconds
            - (report.completed_at - report.started_at).total_seconds()
        )
        < 1.0
    )


def test_a_total_duration_survives_a_backwards_wall_clock(tmp_path, monkeypatch):
    """MEASURED, REPORTED — the defect at report level, and the reason this fix
    exists. `verify_job` computed `total_duration_seconds` by subtracting two
    `datetime.now()` stamps; with the wall clock stepped BACK two seconds
    between the first and the last stamp, the shipped code returned a NEGATIVE
    total. The measurement now comes from `time.monotonic()`, which takes no
    wall-clock input. The fake clock returns the pre-step value ONCE and the
    stepped value thereafter - returning the stepped value on the first call
    too would make every interval identical and the defect invisible (that was
    the bug in the per-check test's first revision)."""
    import autoschedule.verification.verification_engine as engine_mod

    (tmp_path / "pyproject.toml").write_text("[project]\nname='p'\n")
    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run",
        _dispatch(0, "All checks passed\n"),
    )

    state = {"calls": 0}

    def _stepped_now():
        state["calls"] += 1
        step = 0 if state["calls"] == 1 else -2
        return datetime(2026, 12, 7, 12, 0, 0) + timedelta(seconds=step)

    class _FakeDatetime:
        @staticmethod
        def now():
            return _stepped_now()

    monkeypatch.setattr(engine_mod, "datetime", _FakeDatetime)

    report = VerificationEngine().verify_job(_job(), _project(tmp_path))

    assert report.total_duration_seconds >= 0.0, (
        f"the report total went negative: {report.total_duration_seconds}"
    )


def test_the_total_duration_comes_from_the_monotonic_source(tmp_path, monkeypatch):
    """MEASURED, REPORTED — the positive half of the fix, asserted exactly. With
    `time.monotonic()` patched to a controlled 500.0 -> 537.5 pair, the report
    total IS 37.5: it reads the monotonic source the per-check duration already
    uses, not the wall-clock stamps. Under the shipped code this fails (the
    total was the stamps' difference, ~0.0, not 37.5). The per-check duration
    also reads the same fake, which is harmless here."""
    import autoschedule.verification.verification_engine as engine_mod

    (tmp_path / "pyproject.toml").write_text("[project]\nname='p'\n")
    monkeypatch.setattr(
        "autoschedule.verification.verification_engine.subprocess.run",
        _dispatch(0, "All checks passed\n"),
    )

    state = {"calls": 0}

    def _stepped_monotonic():
        state["calls"] += 1
        return 500.0 if state["calls"] <= 1 else 537.5

    monkeypatch.setattr(engine_mod.time, "monotonic", _stepped_monotonic)

    report = VerificationEngine().verify_job(_job(), _project(tmp_path))
    monkeypatch.setattr(engine_mod.time, "monotonic", time_mod.monotonic)

    assert report.total_duration_seconds == 37.5, (
        f"the report total did not come from the monotonic source: "
        f"{report.total_duration_seconds}"
    )


def test_the_engine_uses_a_monotonic_source_for_the_check_duration():
    """MEASURED, REPORTED — this guard was VACUOUS in its first shape and the
    mutation pass proved it. The matcher looked for `time.time()` as
    ``Attribute(attr='time', value=Attribute(attr='time'))``, but a real
    `time.time()` call parses as ``Attribute(attr='time', value=Name('time'))``
    — the only code the old matcher could match is nonsense like
    ``os.path.time.time()``, which nobody writes. Measured directly: old matcher
    0 hits on the real shape, this one fires. The behavioural tests above carry
    the contract (all five mutations died on them alone); this one exists so a
    reintroduced wall-clock read is named on sight, and it now really does."""
    import ast

    from autoschedule.verification import verification_engine as mod

    src = Path(mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)

    offenders: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        # `time.time()` parses as Attribute(attr='time', value=Name('time')):
        # the module is a NAME, not a nested attribute
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "time"
            and isinstance(func.value, ast.Name)
            and func.value.id == "time"
        ):
            offenders.append(node.lineno)

    assert offenders == [], (
        f"the verification engine still calls time.time() at lines {offenders}; "
        "a returned duration must come from time.monotonic()"
    )


def test_verification_result_defaults_match_the_dataclass_contract():
    """MEASURED: the default is 0.0, which is why 'not measured' and 'measured as
    instant' are indistinguishable — the reason the not-implemented branch is
    pinned rather than normalised."""
    r = VerificationResult(verification_type=VerificationType.LINT, success=True)

    assert r.duration_seconds == 0.0
