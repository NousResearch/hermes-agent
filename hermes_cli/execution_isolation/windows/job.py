"""Windows Job Object resource enforcement and process-tree ownership."""

from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes
from typing import Any

from hermes_cli.execution_isolation.policy import ResourceLimits


# Windows Job Object limit flags.
_JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
_JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000

_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


class _BasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_ulonglong)
        for name in (
            "ReadOperationCount",
            "WriteOperationCount",
            "OtherOperationCount",
            "ReadTransferCount",
            "WriteTransferCount",
            "OtherTransferCount",
        )
    ]


class _ExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class WindowsJob:
    """Own a Windows Job Object with mandatory process-tree cleanup.

    Closing the final job handle terminates every process still assigned
    to the job. Descendants cannot normally break away.

    Resource limits are configured before a process is assigned.
    """

    def __init__(
        self,
        resources: ResourceLimits,
        *,
        api: Any = None,
    ) -> None:
        if not isinstance(resources, ResourceLimits):
            raise TypeError("resources must be a ResourceLimits instance")

        if api is None:
            if not hasattr(ctypes, "WinDLL"):
                raise OSError("Windows Job Objects are only available on Windows")
            api = ctypes.WinDLL("kernel32", use_last_error=True)

        self._api = api
        self._handle = None
        self._lock = threading.Lock()

        self._configure_api()

        handle = self._api.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())

        self._handle = handle

        try:
            self._configure_limits(resources)
        except BaseException:
            self.close()
            raise

    def _configure_api(self) -> None:
        """Declare the Win32 API signatures."""

        self._api.CreateJobObjectW.argtypes = [
            ctypes.c_void_p,
            wintypes.LPCWSTR,
        ]
        self._api.CreateJobObjectW.restype = wintypes.HANDLE

        self._api.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        self._api.SetInformationJobObject.restype = wintypes.BOOL

        self._api.AssignProcessToJobObject.argtypes = [
            wintypes.HANDLE,
            wintypes.HANDLE,
        ]
        self._api.AssignProcessToJobObject.restype = wintypes.BOOL

        self._api.CloseHandle.argtypes = [wintypes.HANDLE]
        self._api.CloseHandle.restype = wintypes.BOOL

    def _configure_limits(self, resources: ResourceLimits) -> None:
        """Apply all requested Job Object resource limits."""

        limits = _ExtendedLimitInformation()
        basic = limits.BasicLimitInformation

        # Always kill the complete process tree when the job closes.
        basic.LimitFlags |= _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE

        if resources.cpu_time_seconds is not None:
            basic.LimitFlags |= _JOB_OBJECT_LIMIT_PROCESS_TIME
            # Windows represents CPU time in 100-nanosecond intervals.
            basic.PerProcessUserTimeLimit = (
                resources.cpu_time_seconds * 10_000_000
            )

        if resources.process_count is not None:
            basic.LimitFlags |= _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            basic.ActiveProcessLimit = resources.process_count

        if resources.memory_bytes is not None:
            basic.LimitFlags |= _JOB_OBJECT_LIMIT_JOB_MEMORY
            limits.JobMemoryLimit = resources.memory_bytes

        if not self._api.SetInformationJobObject(
            self._handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        ):
            raise ctypes.WinError(ctypes.get_last_error())

    def assign(self, process_handle: int) -> None:
        """Assign a process handle to this job.

        The caller must provide a valid process HANDLE, not a PID.
        """
        with self._lock:
            if self._handle is None:
                raise RuntimeError("Cannot assign a process to a closed job")

            if not process_handle:
                raise ValueError("process_handle must be valid")

            if not self._api.AssignProcessToJobObject(
                self._handle,
                process_handle,
            ):
                raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        """Close the job handle and terminate its remaining process tree."""

        with self._lock:
            if self._handle is None:
                return

            handle = self._handle

            if not self._api.CloseHandle(handle):
                raise ctypes.WinError(ctypes.get_last_error())

            self._handle = None

    @property
    def closed(self) -> bool:
        return self._handle is None

    def __enter__(self) -> WindowsJob:
        if self.closed:
            raise RuntimeError("Cannot enter a closed job")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
