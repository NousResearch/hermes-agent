import ctypes

import pytest

from hermes_cli.execution_isolation.windows.create_process import (
    SuspendedAppContainerProcess,
    create_suspended_appcontainer_process,
)
from hermes_cli.execution_isolation.windows.launcher import (
    AppContainerStartup,
)
from hermes_cli.execution_isolation.windows.native import (
    CREATE_SUSPENDED,
    CREATE_UNICODE_ENVIRONMENT,
    EXTENDED_STARTUPINFO_PRESENT,
    PROCESS_INFORMATION,
)


class FakeFunction:
    def __init__(self, callback):
        self.callback = callback
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.callback(*args)


class FakeKernel32:
    def __init__(
        self,
        *,
        create_success=True,
        resume_result=1,
    ):
        self.create_success = create_success
        self.resume_result = resume_result

        self.create_calls = []
        self.resume_calls = []
        self.terminate_calls = []
        self.wait_calls = []
        self.close_calls = []

        self.CreateProcessW = FakeFunction(self.create_process)
        self.ResumeThread = FakeFunction(self.resume_thread)
        self.TerminateProcess = FakeFunction(self.terminate_process)
        self.WaitForSingleObject = FakeFunction(self.wait)
        self.CloseHandle = FakeFunction(self.close)

        self.InitializeProcThreadAttributeList = FakeFunction(
            self.initialize_attributes
        )
        self.UpdateProcThreadAttribute = FakeFunction(
            self.update_attribute
        )
        self.DeleteProcThreadAttributeList = FakeFunction(
            self.delete_attributes
        )

        self.attribute_delete_calls = []

    def initialize_attributes(self, pointer, count, flags, size_pointer):
        size = ctypes.cast(
            size_pointer,
            ctypes.POINTER(ctypes.c_size_t),
        )

        if pointer is None:
            size.contents.value = 128
            return 0

        return 1

    def update_attribute(
        self,
        pointer,
        flags,
        attribute,
        value,
        value_size,
        previous_value,
        return_size,
    ):
        return 1

    def delete_attributes(self, pointer):
        self.attribute_delete_calls.append(pointer)

    def create_process(self, *args):
        self.create_calls.append(args)

        if not self.create_success:
            return 0

        process_info_ptr = args[-1]

        info = ctypes.cast(
            process_info_ptr,
            ctypes.POINTER(PROCESS_INFORMATION),
        ).contents

        info.hProcess = 111
        info.hThread = 222
        info.dwProcessId = 333
        info.dwThreadId = 444

        return 1

    def resume_thread(self, handle):
        self.resume_calls.append(handle)
        return self.resume_result

    def terminate_process(self, handle, code):
        self.terminate_calls.append((handle, code))
        return 1

    def wait(self, handle, timeout):
        self.wait_calls.append((handle, timeout))
        return 0

    def close(self, handle):
        self.close_calls.append(handle)
        return 1


def make_startup():
    return AppContainerStartup(
        12345,
        (100, 200, 300),
        api=FakeKernel32(),
        last_error=lambda: 122,
    )


def make_process(api=None):
    api = api or FakeKernel32()

    startup = make_startup()

    process = create_suspended_appcontainer_process(
        application_name=r"C:\Python314\python.exe",
        argv=(
            r"C:\Python314\python.exe",
            "-c",
            "print('hello')",
        ),
        cwd=r"C:\Temp",
        environment={"PATH": r"C:\Python314"},
        startup=startup,
        api=api,
        last_error=lambda: 5,
    )

    return process, startup, api


def test_creates_suspended_appcontainer_process():
    process, startup, api = make_process()

    assert process.pid == 333
    assert process.thread_id == 444
    assert process.process_handle == 111
    assert process.thread_handle == 222
    assert process.resumed is False

    startup.close()
    process.close()


def test_create_process_uses_required_flags():
    process, startup, api = make_process()

    call = api.create_calls[0]

    assert call[0] == r"C:\Python314\python.exe"
    assert call[4] is True

    flags = call[5]

    assert flags & CREATE_SUSPENDED
    assert flags & CREATE_UNICODE_ENVIRONMENT
    assert flags & EXTENDED_STARTUPINFO_PRESENT

    startup.close()
    process.close()


def test_create_process_uses_explicit_environment_and_cwd():
    process, startup, api = make_process()

    call = api.create_calls[0]

    assert call[6] is not None
    assert call[7] == r"C:\Temp"
    assert call[8] is not None

    startup.close()
    process.close()


def test_resume_thread_closes_primary_thread_handle():
    process, startup, api = make_process()

    process.resume()

    assert api.resume_calls == [222]
    assert 222 in api.close_calls
    assert process.resumed is True

    with pytest.raises(RuntimeError):
        _ = process.thread_handle

    startup.close()
    process.close()


def test_resume_cannot_be_called_twice():
    process, startup, api = make_process()

    process.resume()

    with pytest.raises(RuntimeError):
        process.resume()

    startup.close()
    process.close()


def test_unexpected_suspend_count_is_rejected():
    api = FakeKernel32(resume_result=2)
    process, startup, api = make_process(api)

    with pytest.raises(RuntimeError):
        process.resume()

    startup.close()
    process.close()


def test_create_process_failure_raises():
    api = FakeKernel32(create_success=False)
    startup = make_startup()

    with pytest.raises(OSError):
        create_suspended_appcontainer_process(
            application_name=r"C:\Python314\python.exe",
            argv=(r"C:\Python314\python.exe",),
            cwd=r"C:\Temp",
            environment={},
            startup=startup,
            api=api,
            last_error=lambda: 5,
        )

    startup.close()


def test_terminate_waits_for_process():
    process, startup, api = make_process()

    process.terminate(7)

    assert api.terminate_calls == [(111, 7)]
    assert len(api.wait_calls) == 1

    startup.close()
    process.close()


def test_close_releases_both_handles():
    process, startup, api = make_process()

    process.close()
    process.close()

    assert api.close_calls == [222, 111]

    startup.close()


def test_create_process_rejects_mismatched_executable():
    startup = make_startup()

    with pytest.raises(ValueError):
        create_suspended_appcontainer_process(
            application_name=r"C:\Python314\python.exe",
            argv=("other.exe",),
            cwd=r"C:\Temp",
            environment={},
            startup=startup,
            api=FakeKernel32(),
        )

    startup.close()


def test_create_process_requires_explicit_working_directory():
    startup = make_startup()

    with pytest.raises(ValueError):
        create_suspended_appcontainer_process(
            application_name=r"C:\Python314\python.exe",
            argv=(r"C:\Python314\python.exe",),
            cwd="",
            environment={},
            startup=startup,
            api=FakeKernel32(),
        )

    startup.close()
