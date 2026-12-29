"""Native Windows AppContainer process-launch primitives.

This module prepares the security attributes required to create an
AppContainer process. It does not create processes yet.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from typing import Any


ERROR_INSUFFICIENT_BUFFER = 122

# PROC_THREAD_ATTRIBUTE_VALUE(9, FALSE, TRUE, FALSE)
PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES = 0x00020009
PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002


class SecurityCapabilities(ctypes.Structure):
    """Native SECURITY_CAPABILITIES structure."""

    _fields_ = [
        ("AppContainerSid", ctypes.c_void_p),
        ("Capabilities", ctypes.c_void_p),
        ("CapabilityCount", wintypes.DWORD),
        ("Reserved", wintypes.DWORD),
    ]


def _load_kernel32():
    if os.name != "nt":
        raise OSError("Windows process attributes require Windows")

    return ctypes.WinDLL("kernel32", use_last_error=True)


class ProcessAttributeList:
    """Owns an initialized Windows process attribute list."""

    def __init__(
        self,
        attribute_count: int,
        *,
        api: Any = None,
        last_error=None,
    ) -> None:
        if isinstance(attribute_count, bool) or not isinstance(
            attribute_count, int
        ):
            raise TypeError("attribute_count must be an integer")

        if attribute_count <= 0:
            raise ValueError("attribute_count must be positive")

        self._api = api if api is not None else _load_kernel32()
        self._last_error = (
            last_error if last_error is not None else ctypes.get_last_error
        )

        self._buffer = None
        self._initialized = False
        self._closed = False
        self._size = 0

        self._configure_api()
        self._initialize(attribute_count)

    def _configure_api(self) -> None:
        self._api.InitializeProcThreadAttributeList.argtypes = [
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._api.InitializeProcThreadAttributeList.restype = wintypes.BOOL

        self._api.UpdateProcThreadAttribute.argtypes = [
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._api.UpdateProcThreadAttribute.restype = wintypes.BOOL

        self._api.DeleteProcThreadAttributeList.argtypes = [
            ctypes.c_void_p,
        ]
        self._api.DeleteProcThreadAttributeList.restype = None

    def _initialize(self, attribute_count: int) -> None:
        required_size = ctypes.c_size_t(0)

        # First call: obtain required buffer size.
        success = self._api.InitializeProcThreadAttributeList(
            None,
            attribute_count,
            0,
            ctypes.byref(required_size),
        )

        if success:
            raise OSError(
                "Expected sizing call to fail with insufficient buffer"
            )

        error = self._last_error()

        if error != ERROR_INSUFFICIENT_BUFFER:
            raise ctypes.WinError(error)

        if required_size.value <= 0:
            raise OSError("Windows returned an invalid attribute-list size")

        self._size = required_size.value
        self._buffer = ctypes.create_string_buffer(self._size)

        # Second call: initialize allocated buffer.
        success = self._api.InitializeProcThreadAttributeList(
            ctypes.cast(self._buffer, ctypes.c_void_p),
            attribute_count,
            0,
            ctypes.byref(required_size),
        )

        if not success:
            error = self._last_error()
            self._buffer = None
            raise ctypes.WinError(error)

        self._initialized = True

    @property
    def pointer(self) -> int:
        if self._closed or not self._initialized:
            raise RuntimeError("Attribute list is not available")

        return ctypes.addressof(self._buffer)

    @property
    def size(self) -> int:
        return self._size

    def update(
        self,
        attribute: int,
        value: ctypes.Structure,
    ) -> None:
        if self._closed or not self._initialized:
            raise RuntimeError("Attribute list is not available")

        if not isinstance(attribute, int) or attribute <= 0:
            raise ValueError("attribute must be a positive integer")

        if not isinstance(value, (ctypes.Structure, ctypes.Array)):
            raise TypeError("value must be a ctypes structure")

        success = self._api.UpdateProcThreadAttribute(
            ctypes.c_void_p(self.pointer),
            0,
            attribute,
            ctypes.cast(ctypes.byref(value), ctypes.c_void_p),
            ctypes.sizeof(value),
            None,
            None,
        )

        if not success:
            raise ctypes.WinError(self._last_error())

    def close(self) -> None:
        if self._closed:
            return

        if self._initialized:
            self._api.DeleteProcThreadAttributeList(
                ctypes.c_void_p(self.pointer)
            )

        self._initialized = False
        self._closed = True
        self._buffer = None

    def __enter__(self) -> "ProcessAttributeList":
        if self._closed:
            raise RuntimeError("Attribute list is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def build_security_capabilities(
    appcontainer_sid: int,
) -> SecurityCapabilities:
    """Build a no-extra-capabilities AppContainer security descriptor."""

    if isinstance(appcontainer_sid, bool) or not isinstance(
        appcontainer_sid, int
    ):
        raise TypeError("appcontainer_sid must be an integer pointer")

    if appcontainer_sid <= 0:
        raise ValueError("appcontainer_sid must be a valid pointer")

    return SecurityCapabilities(
        AppContainerSid=appcontainer_sid,
        Capabilities=None,
        CapabilityCount=0,
        Reserved=0,
    )


def configure_appcontainer_attribute(
    attributes: ProcessAttributeList,
    security_capabilities: SecurityCapabilities,
) -> None:
    """Attach AppContainer security capabilities to the process attributes."""

    if not isinstance(attributes, ProcessAttributeList):
        raise TypeError("attributes must be ProcessAttributeList")

    if not isinstance(security_capabilities, SecurityCapabilities):
        raise TypeError(
            "security_capabilities must be SecurityCapabilities"
        )

    attributes.update(
        PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES,
        security_capabilities,
    )


def configure_handle_list_attribute(
    attributes: ProcessAttributeList,
    handles: tuple[int, ...],
):
    """Register the exact inheritable handles allowed in the child.

    Returns the ctypes array. The caller MUST retain it until
    CreateProcessW returns.
    """

    if not isinstance(attributes, ProcessAttributeList):
        raise TypeError("attributes must be ProcessAttributeList")

    if not isinstance(handles, (tuple, list)):
        raise TypeError("handles must be a tuple or list")

    if not handles:
        raise ValueError("handle list cannot be empty")

    for handle in handles:
        if isinstance(handle, bool) or not isinstance(handle, int):
            raise TypeError("handles must be integer values")

        if handle <= 0:
            raise ValueError("handles must be valid non-zero values")

    from ctypes import wintypes

    handle_array = (wintypes.HANDLE * len(handles))(
        *handles
    )

    attributes.update(
        PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
        handle_array,
    )

    return handle_array

from .native import STARTUPINFOEX, STARTF_USESTDHANDLES


class AppContainerStartup:
    """Owns all native structures required for AppContainer creation.

    Keeps the security capabilities, inherited handle array and
    process attribute list alive until CreateProcessW completes.
    """

    def __init__(
        self,
        appcontainer_sid: int,
        child_handles: tuple[int, int, int],
        *,
        api=None,
        last_error=None,
    ):
        if not isinstance(child_handles, (tuple, list)):
            raise TypeError("child_handles must be a tuple or list")

        if len(child_handles) != 3:
            raise ValueError(
                "Exactly three standard-I/O handles are required"
            )

        self.security_capabilities = build_security_capabilities(
            appcontainer_sid
        )

        self.attributes = None
        self.handle_array = None
        self.startup_info = STARTUPINFOEX()

        try:
            self.attributes = ProcessAttributeList(
                2,
                api=api,
                last_error=last_error,
            )

            configure_appcontainer_attribute(
                self.attributes,
                self.security_capabilities,
            )

            self.handle_array = configure_handle_list_attribute(
                self.attributes,
                tuple(child_handles),
            )

            self.startup_info.StartupInfo.cb = ctypes.sizeof(
                STARTUPINFOEX
            )

            self.startup_info.StartupInfo.dwFlags = (
                STARTF_USESTDHANDLES
            )

            (
                self.startup_info.StartupInfo.hStdInput,
                self.startup_info.StartupInfo.hStdOutput,
                self.startup_info.StartupInfo.hStdError,
            ) = child_handles

            self.startup_info.lpAttributeList = (
                self.attributes.pointer
            )

        except BaseException:
            self.close()
            raise

    def close(self):
        if self.attributes is not None:
            self.attributes.close()
            self.attributes = None

        self.handle_array = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
