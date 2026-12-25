"""Native CreateProcessW integration for AppContainer processes."""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from typing import Any

from .launcher import AppContainerStartup
from .native import (
    CREATE_SUSPENDED,
    CREATE_UNICODE_ENVIRONMENT,
    EXTENDED_STARTUPINFO_PRESENT,
    PROCESS_INFORMATION,
    build_command_line,
    build_environment_block,
)


_RESUME_FAILED = 0xFFFFFFFF
_WAIT_OBJECT_0 = 0
_INFINITE = 0xFFFFFFFF


def _load_kernel32():
    if os.name != "nt":
        raise OSError("Native process creation requires Windows")

    return ctypes.WinDLL("kernel32", use_last_error=True)


class SuspendedAppContainerProcess:
    """Owns a newly created, initially suspended AppContainer process."""

    def __init__(self, process_info, api):
        self._api = api
        self._process_handle = int(process_info.hProcess or 0)
        self._thread_handle = int(process_info.hThread or 0)
        self.pid = int(process_info.dwProcessId)
        self.thread_id = int(process_info.dwThreadId)
        self._resumed = False
        self._closed = False

        if not self._process_handle or not self._thread_handle:
            raise OSError("CreateProcessW returned invalid handles")

        if self.pid <= 0 or self.thread_id <= 0:
            raise OSError("CreateProcessW returned invalid process identity")

    @property
    def process_handle(self) -> int:
        if self._closed or not self._process_handle:
            raise RuntimeError("Process handle is unavailable")
        return self._process_handle

    @property
    def thread_handle(self) -> int:
        if self._closed or not self._thread_handle:
            raise RuntimeError("Thread handle is unavailable")
        return self._thread_handle

    @property
    def resumed(self) -> bool:
        return self._resumed

    def resume(self) -> None:
        """Resume the primary thread exactly once."""

        if self._closed:
            raise RuntimeError("Process handles are closed")

        if self._resumed:
            raise RuntimeError("Process has already been resumed")

        if not self._thread_handle:
            raise RuntimeError("Primary thread handle is unavailable")

        previous_count = int(
            self._api.ResumeThread(self._thread_handle)
        )

        if previous_count == _RESUME_FAILED:
            raise ctypes.WinError(ctypes.get_last_error())

        # CREATE_SUSPENDED should give the primary thread a count of 1.
        # Anything else is unexpected and must not be silently accepted.
        if previous_count != 1:
            raise RuntimeError(
                f"Unexpected primary thread suspend count: {previous_count}"
            )

        self._resumed = True
        self._close_thread_handle()

    def terminate(self, exit_code: int = 1) -> None:
        """Terminate the process and wait until it exits."""

        if self._closed:
            return

        if self._process_handle:
            success = self._api.TerminateProcess(
                self._process_handle,
                exit_code,
            )

            if not success:
                error = ctypes.get_last_error()

                # ERROR_ACCESS_DENIED can mean the process has already exited.
                if error != 5:
                    raise ctypes.WinError(error)

            result = self._api.WaitForSingleObject(
                self._process_handle,
                _INFINITE,
            )

            if int(result) != _WAIT_OBJECT_0:
                raise ctypes.WinError(ctypes.get_last_error())

    def _close_thread_handle(self) -> None:
        if not self._thread_handle:
            return

        success = self._api.CloseHandle(self._thread_handle)

        if not success:
            raise ctypes.WinError(ctypes.get_last_error())

        self._thread_handle = 0

    def close(self) -> None:
        if self._closed:
            return

        errors = []

        for attribute in ("_thread_handle", "_process_handle"):
            handle = getattr(self, attribute)

            if not handle:
                continue

            if self._api.CloseHandle(handle):
                setattr(self, attribute, 0)
            else:
                errors.append(ctypes.get_last_error())

        if not self._thread_handle and not self._process_handle:
            self._closed = True

        if errors:
            raise ctypes.WinError(errors[0])

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Process handles are closed")
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def _configure_api(api: Any) -> None:
    api.CreateProcessW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.LPWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.BOOL,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.LPCWSTR,
        ctypes.c_void_p,
        ctypes.POINTER(PROCESS_INFORMATION),
    ]
    api.CreateProcessW.restype = wintypes.BOOL

    api.ResumeThread.argtypes = [wintypes.HANDLE]
    api.ResumeThread.restype = wintypes.DWORD

    api.TerminateProcess.argtypes = [
        wintypes.HANDLE,
        wintypes.UINT,
    ]
    api.TerminateProcess.restype = wintypes.BOOL

    api.WaitForSingleObject.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
    ]
    api.WaitForSingleObject.restype = wintypes.DWORD

    api.CloseHandle.argtypes = [wintypes.HANDLE]
    api.CloseHandle.restype = wintypes.BOOL


def create_suspended_appcontainer_process(
    *,
    application_name: str,
    argv: tuple[str, ...],
    cwd: str,
    environment: dict[str, str],
    startup: AppContainerStartup,
    api: Any = None,
    last_error=None,
) -> SuspendedAppContainerProcess:
    """Create an AppContainer process without allowing it to execute yet.

    The caller must assign the returned process to its Job Object before
    calling process.resume().

    This function does not grant network capabilities or filesystem ACLs.
    """

    if not isinstance(application_name, str) or not application_name:
        raise ValueError("application_name must be non-empty")

    if "\x00" in application_name:
        raise ValueError("application_name cannot contain NUL")

    if not isinstance(cwd, str) or not cwd:
        raise ValueError("cwd must be an explicit non-empty path")

    if "\x00" in cwd:
        raise ValueError("cwd cannot contain NUL")

    if not isinstance(startup, AppContainerStartup):
        raise TypeError("startup must be AppContainerStartup")

    if not isinstance(environment, dict):
        raise TypeError("environment must be a dictionary")

    if not isinstance(argv, tuple) or not argv:
        raise ValueError("argv must be a non-empty tuple")

    if argv[0] != application_name:
        raise ValueError("argv[0] must match application_name")

    api = api if api is not None else _load_kernel32()
    _configure_api(api)

    error_reader = (
        last_error if last_error is not None else ctypes.get_last_error
    )

    command_line = build_command_line(argv)
    environment_block = build_environment_block(environment)

    process_info = PROCESS_INFORMATION()

    startup_pointer = ctypes.cast(
        ctypes.byref(startup.startup_info),
        ctypes.c_void_p,
    )

    environment_pointer = ctypes.cast(
        environment_block,
        ctypes.c_void_p,
    )

    flags = (
        CREATE_SUSPENDED
        | CREATE_UNICODE_ENVIRONMENT
        | EXTENDED_STARTUPINFO_PRESENT
    )

    success = api.CreateProcessW(
        application_name,
        command_line,
        None,
        None,
        True,
        flags,
        environment_pointer,
        cwd,
        startup_pointer,
        ctypes.byref(process_info),
    )

    if not success:
        error = error_reader()
        raise ctypes.WinError(error)

    try:
        return SuspendedAppContainerProcess(process_info, api)

    except BaseException:
        # If Windows created a process but the wrapper could not take
        # ownership, terminate it and release every returned handle.
        if process_info.hProcess:
            api.TerminateProcess(process_info.hProcess, 1)
            api.WaitForSingleObject(process_info.hProcess, _INFINITE)
            api.CloseHandle(process_info.hProcess)

        if process_info.hThread:
            api.CloseHandle(process_info.hThread)

        raise
