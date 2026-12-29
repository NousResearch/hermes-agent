import pytest

from hermes_cli.execution_isolation.windows.launch import (
    AppContainerLaunchError,
    assign_and_resume,
)


class FakeProcess:
    def __init__(self, *, resume_error=None, terminate_error=None):
        self.process_handle = 12345
        self.resumed = False
        self.resume_error = resume_error
        self.terminate_error = terminate_error
        self.events = []

    def resume(self):
        self.events.append("resume")

        if self.resume_error:
            raise self.resume_error

        self.resumed = True

    def terminate(self):
        self.events.append("terminate")

        if self.terminate_error:
            raise self.terminate_error


class FakeJob:
    def __init__(self, *, assign_error=None):
        self.assign_error = assign_error
        self.events = []

    def assign(self, process_handle):
        self.events.append(("assign", process_handle))

        if self.assign_error:
            raise self.assign_error


def test_assigns_before_resuming():
    process = FakeProcess()
    job = FakeJob()

    assign_and_resume(process, job)

    assert job.events == [("assign", 12345)]
    assert process.events == ["resume"]
    assert process.resumed is True


def test_assignment_failure_terminates_process():
    process = FakeProcess()
    job = FakeJob(assign_error=OSError("assignment failed"))

    with pytest.raises(AppContainerLaunchError):
        assign_and_resume(process, job)

    assert process.events == ["terminate"]
    assert process.resumed is False


def test_resume_failure_terminates_process():
    process = FakeProcess(resume_error=OSError("resume failed"))
    job = FakeJob()

    with pytest.raises(AppContainerLaunchError):
        assign_and_resume(process, job)

    assert job.events == [("assign", 12345)]
    assert process.events == ["resume", "terminate"]


def test_already_resumed_process_is_rejected():
    process = FakeProcess()
    process.resumed = True

    job = FakeJob()

    with pytest.raises(AppContainerLaunchError):
        assign_and_resume(process, job)

    assert job.events == []
    assert process.events == []


def test_termination_failure_is_reported():
    process = FakeProcess(
        resume_error=OSError("resume failed"),
        terminate_error=OSError("termination failed"),
    )

    job = FakeJob()

    with pytest.raises(
        AppContainerLaunchError,
        match="termination also failed",
    ):
        assign_and_resume(process, job)


def test_invalid_process_is_rejected():
    with pytest.raises(TypeError):
        assign_and_resume(object(), FakeJob())


def test_invalid_job_is_rejected():
    with pytest.raises(TypeError):
        assign_and_resume(FakeProcess(), object())
