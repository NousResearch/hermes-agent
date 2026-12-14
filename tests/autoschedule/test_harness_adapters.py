"""The harness adapters' outer family — probes, availability, declared profiles.

``harness_resolver`` decides WHICH harness runs a task (its selection layer is
covered in test_harness_resolver.py, its closure contracts in
test_execution_contract.py). This file covers the ADAPTER family that layer
routes to: the bounded availability probe, each built-in adapter's availability,
declared capabilities, cost and honest no-op status.

Contracts pinned here, each with the reason it matters:

* The availability probe is bounded and check-free. An unbounded probe on the
  event loop hangs every concurrent resolution: a wedged Docker daemon blocks
  forever and a blocking probe starves the loop (module docstring). The probe's
  ``subprocess.run`` call must carry ``timeout`` and ``check=False``.
* A tool that is not installed makes its harness UNAVAILABLE, not a crash.
* ``get_capabilities()`` reports the harness's own contract: Hermes native runs
  offline; the container harness claims container+isolation.
* ``cancel``/``get_status`` are honest: fire-and-forget None, and "unknown"
  rather than a fabricated healthy status.
* ``validate_environment``'s probe arm treats a BROKEN probe as unavailability
  (fail-closed), not as an exception escaping validation.

MEASURED (structural, cannot be covered by behaviour tests): the abstract
method bodies (``pass``) and the multi-line ``def`` signature continuations of
``resolve_harness``/``_get_candidates``/``_score_candidates`` count as
executable lines in a co_lines probe but never fire — abstract bodies are
unreachable and signature lines are not statements.
"""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from autoschedule.intelligence.harness_resolver import (
    ClaudeCodeHarness,
    CodexHarness,
    DockerIsolatedHarness,
    ExecutionHarness,
    ExecutionPlan,
    HarnessResolver,
    HermesNativeHarness,
    JobStatus,
    OpenCodeHarness,
    ProjectContext,
    ScheduledTask,
    _probe,
)

_EXTERNAL_ADAPTERS = [
    (OpenCodeHarness, ("opencode", "--version")),
    (CodexHarness, ("codex", "--version")),
    (ClaudeCodeHarness, ("claude", "--version")),
    (DockerIsolatedHarness, ("docker", "version")),
]


def _task() -> ScheduledTask:
    return ScheduledTask(
        job_id="j",
        task_id="t",
        project_id="p",
        plan=ExecutionPlan(plan_id="plan", objective="x", steps=[], verification_plan=[]),
        required_skills=[],
        agent_id="",
        model_id="",
    )


class _FakeSubprocess:
    """Stands in for the module's ``subprocess`` name (never the stdlib one)."""

    def __init__(self, *, run_result=None, run_exc=None):
        self.run_result = run_result
        self.run_exc = run_exc
        self.calls: list[dict] = []

    def run(self, command, **kwargs):
        self.calls.append({"command": command, **kwargs})
        if self.run_exc is not None:
            raise self.run_exc
        return self.run_result

    @property
    def TimeoutExpired(self):
        return subprocess.TimeoutExpired


# --- the availability probe -----------------------------------------------------


@pytest.mark.asyncio
async def test_probe_runs_bounded_check_free_and_returns_the_result(monkeypatch):
    """The probe must bound its command and never raise on a non-zero exit."""
    fake = _FakeSubprocess(run_result=SimpleNamespace(returncode=0))
    monkeypatch.setattr(
        "autoschedule.intelligence.harness_resolver.subprocess", fake
    )

    result = await _probe(["docker", "version"])

    assert result.returncode == 0
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["command"] == ["docker", "version"]
    # capture output, bound the wait, treat non-zero as an outcome (not a raise)
    assert call["capture_output"] is True
    assert call["timeout"] > 0
    assert call["check"] is False


@pytest.mark.asyncio
async def test_a_probe_timeout_propagates_to_the_adapter(monkeypatch):
    """The timeout is real: the adapter's own ``except Exception`` is what turns
    a hung tool into 'unavailable'. If it were swallowed here, an adapter could
    not distinguish a timeout from a success."""
    fake = _FakeSubprocess(
        run_exc=subprocess.TimeoutExpired(cmd="docker version", timeout=10.0)
    )
    monkeypatch.setattr(
        "autoschedule.intelligence.harness_resolver.subprocess", fake
    )

    with pytest.raises(subprocess.TimeoutExpired):
        await _probe(["docker", "version"])


# --- availability -----------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_native_harness_availability_needs_no_external_tool(monkeypatch):
    """Native execution is Hermes itself: no probe may gate it. If a future
    change adds a subprocess here, a machine without that binary silently stops
    executing natively — this pins that it does not."""
    def exploding_probe(_command):
        raise AssertionError("the native harness must not shell out")

    monkeypatch.setattr(
        "autoschedule.intelligence.harness_resolver._probe", exploding_probe
    )

    assert await HermesNativeHarness().is_available() is True


@pytest.mark.parametrize("harness_cls,command", _EXTERNAL_ADAPTERS)
@pytest.mark.asyncio
async def test_a_tool_that_answers_zero_is_available(monkeypatch, harness_cls, command):
    """Each external adapter probes ITS OWN tool — a wrong command here would
    report availability from a binary that is not the harness."""
    seen: list[tuple[str, ...]] = []

    async def recording_probe(cmd):
        seen.append(tuple(cmd))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        "autoschedule.intelligence.harness_resolver._probe", recording_probe
    )

    assert await harness_cls().is_available() is True
    assert seen == [command]


@pytest.mark.parametrize("harness_cls,command", _EXTERNAL_ADAPTERS)
@pytest.mark.asyncio
async def test_a_missing_or_failing_tool_is_not_available(monkeypatch, harness_cls, command):
    """An uninstalled tool (FileNotFoundError from run) and a failing tool
    (non-zero exit) both mean 'not available'. Crashing here would take the
    scheduler down instead of routing around the harness."""
    async def missing(_cmd):
        raise FileNotFoundError(command[0])

    monkeypatch.setattr("autoschedule.intelligence.harness_resolver._probe", missing)

    assert await harness_cls().is_available() is False

    async def failing(_cmd):
        return SimpleNamespace(returncode=127)

    monkeypatch.setattr("autoschedule.intelligence.harness_resolver._probe", failing)

    assert await harness_cls().is_available() is False


# --- declared capabilities and costs ------------------------------------------------


@pytest.mark.asyncio
async def test_each_adapter_declares_its_own_capabilities():
    expected = {
        "hermes_native": {"coding", "terminal", "file_ops", "git", "shell"},
        "opencode": {"coding", "terminal", "file_ops", "git", "shell", "repository_aware"},
        "codex": {"coding", "terminal", "file_ops", "git", "shell", "repository_aware"},
        "claude_code": {
            "coding", "terminal", "file_ops", "git", "shell", "repository_aware", "analysis",
        },
        "docker_isolated": {
            "coding", "terminal", "file_ops", "git", "shell", "container", "isolation",
        },
    }
    for harness_cls in (HermesNativeHarness, OpenCodeHarness, CodexHarness,
                        ClaudeCodeHarness, DockerIsolatedHarness):
        harness = harness_cls()
        profile = await harness.get_capabilities()
        assert profile.harness_id == harness.harness_id
        assert profile.name == harness.name
        # The declared set is the harness's contract with selection scoring:
        # e.g. only the container harness claims container+isolation, only
        # Claude claims analysis.
        assert set(profile.capabilities) == expected[harness.harness_id]


@pytest.mark.parametrize(
    "harness_cls,cost",
    [
        (HermesNativeHarness, 0.0),
        (OpenCodeHarness, 0.0),
        (CodexHarness, 0.0),
        (ClaudeCodeHarness, 0.0),
        (DockerIsolatedHarness, 0.001),  # container overhead is priced
    ],
)
@pytest.mark.asyncio
async def test_only_the_container_harness_estimates_a_cost(harness_cls, cost):
    assert await harness_cls().estimate_cost(_task()) == cost


@pytest.mark.parametrize(
    "harness_cls",
    [HermesNativeHarness, OpenCodeHarness, CodexHarness, ClaudeCodeHarness, DockerIsolatedHarness],
)
@pytest.mark.asyncio
async def test_cancel_and_get_status_are_honest_noops(harness_cls):
    """A cancel that is not implemented must not pretend success, and status
    must not fabricate progress — 'unknown' is the honest answer for an adapter
    with no execution path."""
    harness = harness_cls()

    assert await harness.cancel("job_1") is None

    status = await harness.get_status("job_1")
    assert isinstance(status, JobStatus)
    assert status.status == "unknown"
    assert status.progress == 0.0


# --- environment validation arms ------------------------------------------------------


class _Mini(ExecutionHarness):
    @property
    def harness_id(self) -> str:
        return "mini"

    @property
    def name(self) -> str:
        return "Mini"

    async def is_available(self) -> bool:
        return True

    async def get_capabilities(self):
        raise NotImplementedError

    async def estimate_cost(self, task) -> float:
        return 0.0

    async def cancel(self, job_id: str) -> None:
        pass

    async def get_status(self, job_id: str) -> JobStatus:
        return JobStatus(status="unknown")


def _project(root_path) -> ProjectContext:
    return ProjectContext(
        project_id="p", root_path=root_path, languages=[], frameworks=[]
    )


@pytest.mark.asyncio
async def test_a_context_without_a_root_path_is_invalid():
    """A project context that never carried a root is invalid, not a crash."""
    result = await _Mini().validate_environment(_project(""))

    assert not result.valid
    assert "no root_path" in " ".join(result.issues)


@pytest.mark.asyncio
async def test_a_file_is_not_a_project_root(tmp_path):
    """A plain file where the project root should be fails validation."""
    target = tmp_path / "not-a-dir"
    target.write_text("x", encoding="utf-8")

    result = await _Mini().validate_environment(_project(str(target)))

    assert not result.valid
    assert any("is not a directory" in issue for issue in result.issues)


@pytest.mark.asyncio
async def test_a_broken_probe_is_not_availability():
    """Fail-closed: an availability probe that RAISES must not escape
    validation and must not be read as 'available'. The harness reports
    unavailability plus the warning that says why."""

    class _BrokenProbe(_Mini):
        async def is_available(self) -> bool:
            raise RuntimeError("probe exploded")

    result = await _BrokenProbe().validate_environment(_project("."))

    assert not result.valid
    assert "harness mini is not available" in result.issues
    assert any("availability probe failed" in w for w in result.warnings)


@pytest.mark.asyncio
async def test_docker_validation_reports_a_stopped_daemon(monkeypatch):
    """The Docker override checks the DAEMON, not just the project root: a
    machine with the binary but no running daemon must fail validation with
    that named reason."""
    async def stopped_daemon(_command):
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(
        "autoschedule.intelligence.harness_resolver._probe", stopped_daemon
    )

    result = await DockerIsolatedHarness().validate_environment(_project("."))

    assert not result.valid
    assert "Docker daemon not running" in result.issues


@pytest.mark.asyncio
async def test_a_broken_docker_probe_is_not_a_crash(monkeypatch):
    """A probe exception in the Docker override becomes a validation issue —
    the environment check answers 'cannot run here', it does not raise."""

    async def broken(_command):
        raise RuntimeError("docker exploded")

    monkeypatch.setattr("autoschedule.intelligence.harness_resolver._probe", broken)

    result = await DockerIsolatedHarness().validate_environment(_project("."))

    assert not result.valid
    assert "Docker not available" in result.issues


# --- the default-profile fallback -------------------------------------------------------


def test_an_unregistered_harness_gets_a_bare_profile():
    """MEASURED semantic: a harness without a default entry gets a profile that
    declares NOTHING — and in candidate filtering an empty
    ``supported_task_types`` list means 'no task-type restriction' (the filter
    skips falsy lists). So the default is permissive, not restrictive; pin it
    so a future tightening is a conscious change."""
    profile = HarnessResolver()._get_default_profile(_Mini())

    assert profile.harness_id == "mini"
    assert profile.name == "Mini"
    assert profile.capabilities == []
    assert profile.supported_task_types == []