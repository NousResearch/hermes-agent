import subprocess

import pytest

from hermes_cli.execution_isolation.backend import (
    ExecutionRequest,
    IsolationLaunchError,
    StreamMode,
)
from hermes_cli.execution_isolation.policy import ExecutionPolicy
from hermes_cli.execution_isolation.result import IsolationStatus
from hermes_cli.execution_isolation.windows.process import (
    CREATE_SUSPENDED,
    WindowsProcess,
    launch_windows_process,
)


class FakeJob:
    def __init__(self, resources):
        self.resources = resources
        self.assigned = []
        self.closed = False
        self.fail_assignment = False

    def assign(self, handle):
        if self.fail_assignment:
            raise OSError("Assignment failed")
        self.assigned.append(handle)

    def close(self):
        self.closed = True


class FakeStream:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


class FakeProcess:
    def __init__(self):
        self.pid = 12345
        self._handle = 9876
        self.returncode = None
        self.stdin = FakeStream()
        self.stdout = FakeStream()
        self.stderr = FakeStream()
        self.killed = False
        self.terminated = False
        self.waited = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.waited = True
        if self.returncode is None:
            self.returncode = -9 if self.killed else 0
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9

    def terminate(self):
        self.terminated = True
        self.returncode = -15


def make_request():
    return ExecutionRequest(
        argv=("python", "-c", "print('hello')"),
        cwd=".",
        environment={"PATH": "C:\\Windows\\System32"},
        policy=ExecutionPolicy(),
        stdin=StreamMode.PIPE,
        stdout=StreamMode.PIPE,
        stderr=StreamMode.PIPE,
    )


def test_launch_assigns_before_resuming():
    events = []
    job = FakeJob(None)
    proc = FakeProcess()

    def job_factory(resources):
        events.append("job_created")
        return job

    def popen_factory(argv, **kwargs):
        assert kwargs["creationflags"] == CREATE_SUSPENDED
        events.append("process_created_suspended")
        return proc

    def resume_process(child):
        assert child is proc
        events.append("resumed")

    result = launch_windows_process(
        make_request(),
        job_factory=job_factory,
        popen_factory=popen_factory,
        resume_process=resume_process,
    )

    assert events == [
        "job_created",
        "process_created_suspended",
        "resumed",
    ]
    assert job.assigned == [9876]
    assert isinstance(result, WindowsProcess)
    assert result.pid == 12345
    assert result.result.status == IsolationStatus.DEGRADED


def test_assignment_failure_kills_child_and_closes_job():
    job = FakeJob(None)
    job.fail_assignment = True
    proc = FakeProcess()
    resumed = []

    with pytest.raises(IsolationLaunchError) as exc:
        launch_windows_process(
            make_request(),
            job_factory=lambda _: job,
            popen_factory=lambda *args, **kwargs: proc,
            resume_process=lambda child: resumed.append(child),
        )

    assert exc.value.failures[0].restriction == "job_assignment"
    assert proc.killed is True
    assert proc.waited is True
    assert job.closed is True
    assert resumed == []


def test_resume_failure_kills_child_and_closes_job():
    job = FakeJob(None)
    proc = FakeProcess()

    def fail_resume(child):
        raise OSError("Resume failed")

    with pytest.raises(IsolationLaunchError) as exc:
        launch_windows_process(
            make_request(),
            job_factory=lambda _: job,
            popen_factory=lambda *args, **kwargs: proc,
            resume_process=fail_resume,
        )

    assert exc.value.failures[0].restriction == "process_resume"
    assert proc.killed is True
    assert job.closed is True


def test_process_creation_failure_closes_job():
    job = FakeJob(None)

    def fail_create(*args, **kwargs):
        raise OSError("CreateProcess failed")

    with pytest.raises(IsolationLaunchError) as exc:
        launch_windows_process(
            make_request(),
            job_factory=lambda _: job,
            popen_factory=fail_create,
            resume_process=lambda child: None,
        )

    assert exc.value.failures[0].restriction == "suspended_process_creation"
    assert job.closed is True


def test_job_creation_failure_does_not_start_process():
    process_started = []

    def fail_job(resources):
        raise OSError("Job creation failed")

    with pytest.raises(IsolationLaunchError):
        launch_windows_process(
            make_request(),
            job_factory=fail_job,
            popen_factory=lambda *args, **kwargs: process_started.append(True),
            resume_process=lambda child: None,
        )

    assert process_started == []


def test_windows_process_close_closes_job_and_streams():
    job = FakeJob(None)
    proc = FakeProcess()

    process = WindowsProcess(proc, job)
    process.close()
    process.close()

    assert job.closed is True
    assert proc.waited is True
    assert proc.stdin.closed is True
    assert proc.stdout.closed is True
    assert proc.stderr.closed is True


def test_windows_process_terminate_and_kill():
    job = FakeJob(None)
    proc = FakeProcess()
    process = WindowsProcess(proc, job)

    process.terminate()
    assert proc.terminated is True

    proc.returncode = None
    process.kill()
    assert proc.killed is True
