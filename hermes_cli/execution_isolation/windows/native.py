"""Native Windows process structures and argument/environment helpers."""

from __future__ import annotations

import subprocess
from ctypes import wintypes
import ctypes


CREATE_SUSPENDED = 0x00000004
CREATE_UNICODE_ENVIRONMENT = 0x00000400
EXTENDED_STARTUPINFO_PRESENT = 0x00080000
STARTF_USESTDHANDLES = 0x00000100

WAIT_OBJECT_0 = 0x00000000
WAIT_TIMEOUT = 0x00000102
WAIT_FAILED = 0xFFFFFFFF
INFINITE = 0xFFFFFFFF


class STARTUPINFO(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("lpReserved", wintypes.LPWSTR),
        ("lpDesktop", wintypes.LPWSTR),
        ("lpTitle", wintypes.LPWSTR),
        ("dwX", wintypes.DWORD),
        ("dwY", wintypes.DWORD),
        ("dwXSize", wintypes.DWORD),
        ("dwYSize", wintypes.DWORD),
        ("dwXCountChars", wintypes.DWORD),
        ("dwYCountChars", wintypes.DWORD),
        ("dwFillAttribute", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("wShowWindow", wintypes.WORD),
        ("cbReserved2", wintypes.WORD),
        ("lpReserved2", ctypes.POINTER(ctypes.c_ubyte)),
        ("hStdInput", wintypes.HANDLE),
        ("hStdOutput", wintypes.HANDLE),
        ("hStdError", wintypes.HANDLE),
    ]


class STARTUPINFOEX(ctypes.Structure):
    _fields_ = [
        ("StartupInfo", STARTUPINFO),
        ("lpAttributeList", ctypes.c_void_p),
    ]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", wintypes.HANDLE),
        ("hThread", wintypes.HANDLE),
        ("dwProcessId", wintypes.DWORD),
        ("dwThreadId", wintypes.DWORD),
    ]


def build_command_line(argv: tuple[str, ...]) -> ctypes.Array:
    """Return a writable Unicode command-line buffer."""

    if not isinstance(argv, tuple) or not argv:
        raise ValueError("argv must be a non-empty tuple")

    for argument in argv:
        if not isinstance(argument, str):
            raise TypeError("all arguments must be strings")
        if "\x00" in argument:
            raise ValueError("arguments cannot contain NUL characters")

    command_line = subprocess.list2cmdline(list(argv))

    return ctypes.create_unicode_buffer(command_line)


def build_environment_block(
    environment: dict[str, str],
) -> ctypes.Array:
    """Build a sorted, double-NUL-terminated Unicode environment block."""

    if not isinstance(environment, dict):
        raise TypeError("environment must be a dictionary")

    normalized: dict[str, tuple[str, str]] = {}

    for key, value in environment.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environment keys and values must be strings")

        if not key or "=" in key or "\x00" in key or "\x00" in value:
            raise ValueError("invalid environment variable")

        folded = key.casefold()

        if folded in normalized:
            raise ValueError(
                f"duplicate environment variable: {key}"
            )

        normalized[folded] = (key, value)

    entries = [
        f"{key}={value}"
        for key, value in sorted(
            normalized.values(),
            key=lambda item: item[0].casefold(),
        )
    ]

    block = "\x00".join(entries) + "\x00\x00"

    return ctypes.create_unicode_buffer(block, len(block))
