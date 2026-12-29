import ctypes

import pytest

from hermes_cli.execution_isolation.windows.pipes import (
    HANDLE_FLAG_INHERIT,
    WindowsPipeSet,
    SECURITY_ATTRIBUTES,
)


class FakeFunction:
    def __init__(self, callback):
        self.callback = callback
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.callback(*args)


class FakeKernel32:
    def __init__(self, *, fail_pipe_at=None, fail_set=False):
        self.next_handle = 100
        self.pipe_calls = 0
        self.fail_pipe_at = fail_pipe_at
        self.fail_set = fail_set

        self.created = []
        self.closed = []
        self.set_calls = []

        self.CreatePipe = FakeFunction(self.create_pipe)
        self.SetHandleInformation = FakeFunction(self.set_handle)
        self.CloseHandle = FakeFunction(self.close_handle)

    def create_pipe(self, read_ptr, write_ptr, security, size):
        self.pipe_calls += 1

        if self.pipe_calls == self.fail_pipe_at:
            return 0

        read_handle = self.next_handle
        write_handle = self.next_handle + 1
        self.next_handle += 2

        ctypes.cast(
            read_ptr,
            ctypes.POINTER(ctypes.c_void_p),
        ).contents.value = read_handle

        ctypes.cast(
            write_ptr,
            ctypes.POINTER(ctypes.c_void_p),
        ).contents.value = write_handle

        self.created.extend([read_handle, write_handle])

        security_attributes = ctypes.cast(
            security,
            ctypes.POINTER(SECURITY_ATTRIBUTES),
        ).contents

        assert security_attributes.bInheritHandle == 1

        return 1

    def set_handle(self, handle, mask, flags):
        self.set_calls.append((handle, mask, flags))
        return int(not self.fail_set)

    def close_handle(self, handle):
        self.closed.append(handle)
        return 1


def test_creates_three_pipes():
    api = FakeKernel32()

    pipes = WindowsPipeSet(api=api)

    assert api.pipe_calls == 3
    assert len(api.created) == 6

    pipes.close()


def test_child_and_parent_handles_are_distinct():
    pipes = WindowsPipeSet(api=FakeKernel32())

    child = pipes.child_handles
    parent = pipes.parent_handles

    assert len(child) == 3
    assert len(parent) == 3
    assert not set(child).intersection(parent)

    pipes.close()


def test_only_parent_handles_have_inheritance_disabled():
    api = FakeKernel32()

    pipes = WindowsPipeSet(api=api)

    assert len(api.set_calls) == 3

    for handle, mask, flags in api.set_calls:
        assert handle in pipes.parent_handles
        assert mask == HANDLE_FLAG_INHERIT
        assert flags == 0

    pipes.close()


def test_child_handles_can_be_closed_separately():
    api = FakeKernel32()
    pipes = WindowsPipeSet(api=api)

    child = pipes.child_handles

    pipes.close_child_handles()

    assert all(handle in api.closed for handle in child)
    assert pipes.parent_handles

    pipes.close()


def test_parent_handles_can_be_closed_separately():
    api = FakeKernel32()
    pipes = WindowsPipeSet(api=api)

    parent = pipes.parent_handles

    pipes.close_parent_handles()

    assert all(handle in api.closed for handle in parent)
    assert pipes.child_handles

    pipes.close()


def test_close_is_idempotent():
    api = FakeKernel32()
    pipes = WindowsPipeSet(api=api)

    pipes.close()
    pipes.close()

    assert len(api.closed) == 6


def test_pipe_creation_failure_cleans_up_previous_handles():
    api = FakeKernel32(fail_pipe_at=2)

    with pytest.raises(OSError):
        WindowsPipeSet(api=api)

    assert len(api.closed) == 2


def test_inheritance_configuration_failure_cleans_up():
    api = FakeKernel32(fail_set=True)

    with pytest.raises(OSError):
        WindowsPipeSet(api=api)

    assert len(api.closed) == 6


def test_closed_pipe_set_rejects_handle_access():
    pipes = WindowsPipeSet(api=FakeKernel32())

    pipes.close()

    with pytest.raises(RuntimeError):
        _ = pipes.child_handles

    with pytest.raises(RuntimeError):
        _ = pipes.parent_handles
