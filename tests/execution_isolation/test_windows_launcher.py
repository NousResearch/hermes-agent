import ctypes

import pytest

from hermes_cli.execution_isolation.windows.launcher import (
    ERROR_INSUFFICIENT_BUFFER,
    PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
    ProcessAttributeList,
    SecurityCapabilities,
    build_security_capabilities,
    configure_appcontainer_attribute,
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
        initialize_error=ERROR_INSUFFICIENT_BUFFER,
        second_initialize_success=True,
        update_success=True,
    ):
        self.initialize_calls = 0
        self.initialize_error = initialize_error
        self.second_initialize_success = second_initialize_success
        self.update_success = update_success

        self.update_calls = []
        self.delete_calls = []

        self.InitializeProcThreadAttributeList = FakeFunction(
            self.initialize
        )
        self.UpdateProcThreadAttribute = FakeFunction(self.update)
        self.DeleteProcThreadAttributeList = FakeFunction(self.delete)

    def initialize(self, pointer, count, flags, size_pointer):
        self.initialize_calls += 1

        size = ctypes.cast(
            size_pointer,
            ctypes.POINTER(ctypes.c_size_t),
        )

        if pointer is None:
            size.contents.value = 128
            return 0

        if not self.second_initialize_success:
            return 0

        assert count >= 1
        assert flags == 0
        assert size.contents.value == 128
        return 1

    def update(
        self,
        pointer,
        flags,
        attribute,
        value,
        value_size,
        previous_value,
        return_size,
    ):
        self.update_calls.append(
            (pointer, flags, attribute, value, value_size)
        )
        return int(self.update_success)

    def delete(self, pointer):
        self.delete_calls.append(pointer)


def test_security_capabilities_has_expected_layout():
    capabilities = build_security_capabilities(12345)

    assert capabilities.AppContainerSid == 12345
    assert capabilities.Capabilities is None
    assert capabilities.CapabilityCount == 0
    assert capabilities.Reserved == 0
    assert ctypes.sizeof(SecurityCapabilities) in (24, 16)


def test_build_security_capabilities_rejects_invalid_sid():
    with pytest.raises(ValueError):
        build_security_capabilities(0)

    with pytest.raises(ValueError):
        build_security_capabilities(-1)

    with pytest.raises(TypeError):
        build_security_capabilities(True)


def test_attribute_list_uses_two_call_initialization():
    api = FakeKernel32()

    attributes = ProcessAttributeList(
        1,
        api=api,
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    assert api.initialize_calls == 2
    assert attributes.size == 128
    assert attributes.pointer > 0

    attributes.close()


def test_attribute_list_rejects_invalid_attribute_count():
    with pytest.raises(ValueError):
        ProcessAttributeList(0, api=FakeKernel32())

    with pytest.raises(TypeError):
        ProcessAttributeList(True, api=FakeKernel32())


def test_attribute_list_requires_insufficient_buffer_on_sizing_call():
    api = FakeKernel32()

    with pytest.raises(OSError):
        ProcessAttributeList(
            1,
            api=api,
            last_error=lambda: 5,
        )


def test_attribute_list_rejects_failed_second_initialization():
    api = FakeKernel32(second_initialize_success=False)

    with pytest.raises(OSError):
        ProcessAttributeList(
            1,
            api=api,
            last_error=lambda: 5,
        )


def test_configures_appcontainer_security_attribute():
    api = FakeKernel32()

    attributes = ProcessAttributeList(
        1,
        api=api,
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    capabilities = build_security_capabilities(12345)

    configure_appcontainer_attribute(attributes, capabilities)

    assert len(api.update_calls) == 1

    call = api.update_calls[0]

    assert call[1] == 0
    assert call[2] == PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES
    assert call[4] == ctypes.sizeof(SecurityCapabilities)

    attributes.close()


def test_update_failure_raises():
    api = FakeKernel32(update_success=False)

    attributes = ProcessAttributeList(
        1,
        api=api,
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    capabilities = build_security_capabilities(12345)

    with pytest.raises(OSError):
        configure_appcontainer_attribute(attributes, capabilities)

    attributes.close()


def test_attribute_list_delete_is_idempotent():
    api = FakeKernel32()

    attributes = ProcessAttributeList(
        1,
        api=api,
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    attributes.close()
    attributes.close()

    assert len(api.delete_calls) == 1


def test_closed_attribute_list_cannot_be_reused():
    api = FakeKernel32()

    attributes = ProcessAttributeList(
        1,
        api=api,
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    attributes.close()

    with pytest.raises(RuntimeError):
        _ = attributes.pointer

    with pytest.raises(RuntimeError):
        attributes.update(
            PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
            build_security_capabilities(12345),
        )


def test_context_manager_releases_attribute_list():
    api = FakeKernel32()

    with ProcessAttributeList(
        1,
        api=api,
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    ):
        pass

    assert len(api.delete_calls) == 1


from hermes_cli.execution_isolation.windows.launcher import (
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
    configure_handle_list_attribute,
)


def test_configures_explicit_handle_list():
    api = FakeKernel32()

    attributes = ProcessAttributeList(
        2,
        api=api,
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    handles = configure_handle_list_attribute(
        attributes,
        (100, 200, 300),
    )

    assert list(handles) == [100, 200, 300]
    assert len(api.update_calls) == 1

    call = api.update_calls[0]

    assert call[2] == PROC_THREAD_ATTRIBUTE_HANDLE_LIST
    assert call[4] == ctypes.sizeof(handles)

    attributes.close()


def test_handle_list_rejects_empty_list():
    api = FakeKernel32()

    attributes = ProcessAttributeList(
        2,
        api=api,
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    with pytest.raises(ValueError):
        configure_handle_list_attribute(attributes, ())

    attributes.close()


@pytest.mark.parametrize(
    "handles",
    [
        (0,),
        (-1,),
        (True,),
        ("123",),
    ],
)
def test_handle_list_rejects_invalid_handles(handles):
    api = FakeKernel32()

    attributes = ProcessAttributeList(
        2,
        api=api,
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    with pytest.raises((ValueError, TypeError)):
        configure_handle_list_attribute(attributes, handles)

    attributes.close()


def test_handle_list_requires_sequence():
    api = FakeKernel32()

    attributes = ProcessAttributeList(
        2,
        api=api,
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    with pytest.raises(TypeError):
        configure_handle_list_attribute(attributes, 123)

    attributes.close()


from hermes_cli.execution_isolation.windows.launcher import (
    AppContainerStartup,
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
)
from hermes_cli.execution_isolation.windows.native import (
    STARTF_USESTDHANDLES,
    STARTUPINFOEX,
)


def test_appcontainer_startup_combines_both_attributes():
    api = FakeKernel32()

    startup = AppContainerStartup(
        12345,
        (100, 200, 300),
        api=api,
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    assert len(api.update_calls) == 2

    attributes = [call[2] for call in api.update_calls]

    assert attributes == [
        PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
        PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
    ]

    startup.close()


def test_appcontainer_startup_configures_standard_handles():
    startup = AppContainerStartup(
        12345,
        (100, 200, 300),
        api=FakeKernel32(),
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    info = startup.startup_info.StartupInfo

    assert info.dwFlags & STARTF_USESTDHANDLES
    assert info.hStdInput == 100
    assert info.hStdOutput == 200
    assert info.hStdError == 300

    startup.close()


def test_appcontainer_startup_uses_extended_structure_size():
    startup = AppContainerStartup(
        12345,
        (100, 200, 300),
        api=FakeKernel32(),
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    assert startup.startup_info.StartupInfo.cb == ctypes.sizeof(
        STARTUPINFOEX
    )

    assert startup.startup_info.lpAttributeList > 0

    startup.close()


def test_appcontainer_startup_rejects_wrong_handle_count():
    with pytest.raises(ValueError):
        AppContainerStartup(
            12345,
            (100, 200),
            api=FakeKernel32(),
            last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
        )


def test_appcontainer_startup_releases_attributes_on_close():
    api = FakeKernel32()

    startup = AppContainerStartup(
        12345,
        (100, 200, 300),
        api=api,
        last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
    )

    startup.close()
    startup.close()

    assert len(api.delete_calls) == 1
    assert startup.attributes is None
    assert startup.handle_array is None


def test_appcontainer_startup_cleans_up_on_attribute_failure():
    api = FakeKernel32(update_success=False)

    with pytest.raises(OSError):
        AppContainerStartup(
            12345,
            (100, 200, 300),
            api=api,
            last_error=lambda: ERROR_INSUFFICIENT_BUFFER,
        )

    assert len(api.delete_calls) == 1
