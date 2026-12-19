"""Explicitly managed Windows standard-I/O pipes."""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from typing import Any


HANDLE_FLAG_INHERIT = 0x00000001


class SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("nLength", wintypes.DWORD),
        ("lpSecurityDescriptor", ctypes.c_void_p),
        ("bInheritHandle", wintypes.BOOL),
    ]


def _load_kernel32():
    if os.name != "nt":
        raise OSError("Windows pipes require Windows")

    return ctypes.WinDLL("kernel32", use_last_error=True)


class WindowsPipeSet:
    """Owns three pipes for isolated process standard I/O.

    Child handles:
        stdin_read
        stdout_write
        stderr_write

    Parent handles:
        stdin_write
        stdout_read
        stderr_read
    """

    def __init__(self, *, api: Any = None) -> None:
        self._api = api if api is not None else _load_kernel32()
        self._handles: set[int] = set()
        self._closed = False

        self._configure_api()

        self.stdin_read = None
        self.stdin_write = None
        self.stdout_read = None
        self.stdout_write = None
        self.stderr_read = None
        self.stderr_write = None

        try:
            self.stdin_read, self.stdin_write = self._create_pipe()
            self.stdout_read, self.stdout_write = self._create_pipe()
            self.stderr_read, self.stderr_write = self._create_pipe()

            # Parent-side handles must never be inherited.
            self._make_non_inheritable(self.stdin_write)
            self._make_non_inheritable(self.stdout_read)
            self._make_non_inheritable(self.stderr_read)

        except BaseException:
            self.close()
            raise

    def _configure_api(self) -> None:
        self._api.CreatePipe.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(SECURITY_ATTRIBUTES),
            wintypes.DWORD,
        ]
        self._api.CreatePipe.restype = wintypes.BOOL

        self._api.SetHandleInformation.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.DWORD,
        ]
        self._api.SetHandleInformation.restype = wintypes.BOOL

        self._api.CloseHandle.argtypes = [wintypes.HANDLE]
        self._api.CloseHandle.restype = wintypes.BOOL

    def _create_pipe(self) -> tuple[int, int]:
        read_handle = ctypes.c_void_p()
        write_handle = ctypes.c_void_p()

        security = SECURITY_ATTRIBUTES(
            ctypes.sizeof(SECURITY_ATTRIBUTES),
            None,
            True,
        )

        success = self._api.CreatePipe(
            ctypes.byref(read_handle),
            ctypes.byref(write_handle),
            ctypes.byref(security),
            0,
        )

        if not success:
            raise ctypes.WinError(ctypes.get_last_error())

        if not read_handle.value or not write_handle.value:
            raise OSError("CreatePipe returned invalid handles")

        read_value = int(read_handle.value)
        write_value = int(write_handle.value)

        self._handles.add(read_value)
        self._handles.add(write_value)

        return read_value, write_value

    def _make_non_inheritable(self, handle: int) -> None:
        success = self._api.SetHandleInformation(
            handle,
            HANDLE_FLAG_INHERIT,
            0,
        )

        if not success:
            raise ctypes.WinError(ctypes.get_last_error())

    @property
    def child_handles(self) -> tuple[int, int, int]:
        self._ensure_open()

        return (
            self.stdin_read,
            self.stdout_write,
            self.stderr_write,
        )

    @property
    def parent_handles(self) -> tuple[int, int, int]:
        self._ensure_open()

        return (
            self.stdin_write,
            self.stdout_read,
            self.stderr_read,
        )

    def close_child_handles(self) -> None:
        self._close_handle("stdin_read")
        self._close_handle("stdout_write")
        self._close_handle("stderr_write")

    def close_parent_handles(self) -> None:
        self._close_handle("stdin_write")
        self._close_handle("stdout_read")
        self._close_handle("stderr_read")

    def _close_handle(self, attribute: str) -> None:
        handle = getattr(self, attribute)

        if handle is None:
            return

        success = self._api.CloseHandle(handle)

        if not success:
            raise ctypes.WinError(ctypes.get_last_error())

        self._handles.discard(handle)
        setattr(self, attribute, None)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Pipe set is closed")

    def close(self) -> None:
        if self._closed:
            return

        errors = []

        for attribute in (
            "stdin_read",
            "stdin_write",
            "stdout_read",
            "stdout_write",
            "stderr_read",
            "stderr_write",
        ):
            try:
                self._close_handle(attribute)
            except OSError as exc:
                errors.append(exc)

        if not self._handles:
            self._closed = True

        if errors:
            raise OSError(
                f"Failed to close {len(errors)} Windows pipe handle(s)"
            ) from errors[0]

    def __enter__(self) -> "WindowsPipeSet":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
