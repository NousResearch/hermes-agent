import ctypes

import pytest

from hermes_cli.execution_isolation.policy import ResourceLimits
from hermes_cli.execution_isolation.windows.job import (
    WindowsJob,
    _ExtendedLimitInformation,
    _JOB_OBJECT_LIMIT_ACTIVE_PROCESS,
    _JOB_OBJECT_LIMIT_JOB_MEMORY,
    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    _JOB_OBJECT_LIMIT_PROCESS_TIME,
)


class FakeFunction:
    def __init__(self, callback):
        self.callback = callback
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.callback(*args)


class FakeKernel32:
    def __init__(self, *, create_ok=True, configure_ok=True, assign_ok=True):
        self.create_ok = create_ok
        self.configure_ok = configure_ok
        self.assign_ok = assign_ok
        self.closed_handles = []
        self.assigned_handles = []
        self.configuration = None

        self.CreateJobObjectW = FakeFunction(
            lambda *_: 1234 if self.create_ok else None
        )
        self.SetInformationJobObject = FakeFunction(self._set_information)
        self.AssignProcessToJobObject = FakeFunction(self._assign)
        self.CloseHandle = FakeFunction(self._close)

    def _set_information(self, handle, info_class, pointer, size):
        self.configuration = _ExtendedLimitInformation.from_buffer_copy(
            ctypes.string_at(pointer, size)
        )
        return int(self.configure_ok)

    def _assign(self, job_handle, process_handle):
        self.assigned_handles.append((job_handle, process_handle))
        return int(self.assign_ok)

    def _close(self, handle):
        self.closed_handles.append(handle)
        return 1


def test_job_always_enables_kill_on_close():
    api = FakeKernel32()
    job = WindowsJob(ResourceLimits(), api=api)

    flags = api.configuration.BasicLimitInformation.LimitFlags

    assert flags & _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    job.close()


def test_job_configures_process_count():
    api = FakeKernel32()
    job = WindowsJob(ResourceLimits(process_count=12), api=api)

    basic = api.configuration.BasicLimitInformation

    assert basic.LimitFlags & _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
    assert basic.ActiveProcessLimit == 12
    job.close()


def test_job_configures_aggregate_memory_limit():
    api = FakeKernel32()
    job = WindowsJob(
        ResourceLimits(memory_bytes=512 * 1024 * 1024),
        api=api,
    )

    limits = api.configuration

    assert limits.BasicLimitInformation.LimitFlags & _JOB_OBJECT_LIMIT_JOB_MEMORY
    assert limits.JobMemoryLimit == 512 * 1024 * 1024
    job.close()


def test_job_configures_cpu_time_limit():
    api = FakeKernel32()
    job = WindowsJob(ResourceLimits(cpu_time_seconds=60), api=api)

    basic = api.configuration.BasicLimitInformation

    assert basic.LimitFlags & _JOB_OBJECT_LIMIT_PROCESS_TIME
    assert basic.PerProcessUserTimeLimit == 600_000_000
    job.close()


def test_job_assigns_process_handle():
    api = FakeKernel32()
    job = WindowsJob(ResourceLimits(), api=api)

    job.assign(9876)

    assert api.assigned_handles == [(1234, 9876)]
    job.close()


def test_job_assignment_failure_raises():
    api = FakeKernel32(assign_ok=False)
    job = WindowsJob(ResourceLimits(), api=api)

    with pytest.raises(OSError):
        job.assign(9876)

    job.close()


def test_configuration_failure_closes_job_handle():
    api = FakeKernel32(configure_ok=False)

    with pytest.raises(OSError):
        WindowsJob(ResourceLimits(), api=api)

    assert api.closed_handles == [1234]


def test_close_is_idempotent():
    api = FakeKernel32()
    job = WindowsJob(ResourceLimits(), api=api)

    job.close()
    job.close()

    assert api.closed_handles == [1234]
    assert job.closed is True


def test_assignment_after_close_is_rejected():
    api = FakeKernel32()
    job = WindowsJob(ResourceLimits(), api=api)
    job.close()

    with pytest.raises(RuntimeError):
        job.assign(9876)
