"""Regression for #159631: a gateway record naming an exited process that another process still holds
open must not read as a running gateway.

Windows keeps an exited process's PID taken while any handle to it stays open, and ``OpenProcess`` on
it fails with ``ERROR_ACCESS_DENIED`` when that object's DACL denies us -- the same answer a running
process of another user or session gives. After a reboot, the previous gateway's PID in
``gateway_state.json`` and in its token lock can name such a PID; the start-time guard cannot help
because an exited process has no readable start time. The fixture builds both shapes for real: a
child whose process object has an empty DACL, probed while it runs and after it exited with our
handle to it still open.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import subprocess
import sys
from ctypes import wintypes

import psutil
import pytest

from gateway import status
from tests.live_process_fixtures import sleeper_script_path
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("windows")

_QUERY_LIMITED, _SYNCHRONIZE, _WRITE_DAC = 0x1000, 0x100000, 0x40000
_DACL_SECURITY_INFORMATION, _SDDL_REVISION_1, _ERROR_ACCESS_DENIED = 4, 1, 5
_SECURITY_IMPERSONATION, _TOKEN_ADJUST_PRIVILEGES, _SE_PRIVILEGE_REMOVED = 2, 0x20, 4
_GATEWAY_ARGV = [sys.executable, "-m", "hermes_cli.main", "gateway", "run"]


class _Luid(ctypes.Structure):
    _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]


class _OnePrivilege(ctypes.Structure):  # TOKEN_PRIVILEGES with a single entry
    _fields_ = [("PrivilegeCount", wintypes.DWORD), ("Luid", _Luid), ("Attributes", wintypes.DWORD)]


def _win32():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentThread.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    advapi32.SetKernelObjectSecurity.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p]
    advapi32.OpenThreadToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL,
                                         ctypes.POINTER(wintypes.HANDLE)]
    advapi32.LookupPrivilegeValueW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.POINTER(_Luid)]
    advapi32.AdjustTokenPrivileges.argtypes = [wintypes.HANDLE, wintypes.BOOL, ctypes.POINTER(_OnePrivilege),
                                               wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
    return kernel32, advapi32


def _open_error(kernel32, pid: int) -> int:
    """What ``OpenProcess`` answers for the access the liveness probe asks for (0 = opened)."""
    handle = kernel32.OpenProcess(_QUERY_LIMITED | _SYNCHRONIZE, False, pid)
    if not handle:
        return ctypes.get_last_error()
    kernel32.CloseHandle(handle)
    return 0


@contextlib.contextmanager
def _without_debug_privilege(kernel32, advapi32):
    """Run the block on a thread token without SeDebugPrivilege. psutil enables it on import, so in an
    elevated process (a hosted CI runner) ``OpenProcess`` would ignore the DACL and never be denied."""
    assert advapi32.ImpersonateSelf(_SECURITY_IMPERSONATION), ctypes.get_last_error()
    try:
        token = wintypes.HANDLE()
        assert advapi32.OpenThreadToken(kernel32.GetCurrentThread(), _TOKEN_ADJUST_PRIVILEGES, True,
                                        ctypes.byref(token)), ctypes.get_last_error()
        try:
            privilege = _OnePrivilege(1, _Luid(), _SE_PRIVILEGE_REMOVED)
            assert advapi32.LookupPrivilegeValueW(None, "SeDebugPrivilege", ctypes.byref(privilege.Luid))
            # Succeeds with ERROR_NOT_ALL_ASSIGNED when the token never had the privilege.
            assert advapi32.AdjustTokenPrivileges(token, False, ctypes.byref(privilege), 0, None, None)
        finally:
            kernel32.CloseHandle(token)
        yield
    finally:
        advapi32.RevertToSelf()


@contextlib.contextmanager
def _denied_child():
    """A running child whose process object has an empty DACL (only the owner's implicit READ_CONTROL
    and WRITE_DAC remain), with a handle to it, opened before the DACL changed, held until the block ends."""
    kernel32, advapi32 = _win32()
    child = subprocess.Popen([sys._base_executable, sleeper_script_path()],
                             creationflags=subprocess.CREATE_NO_WINDOW)
    held = kernel32.OpenProcess(_WRITE_DAC | _SYNCHRONIZE, False, child.pid)
    try:
        assert held, f"could not open PID {child.pid}: error {ctypes.get_last_error()}"
        descriptor = ctypes.c_void_p()
        assert advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            "D:P", _SDDL_REVISION_1, ctypes.byref(descriptor), None)
        try:
            assert advapi32.SetKernelObjectSecurity(held, _DACL_SECURITY_INFORMATION, descriptor)
        finally:
            kernel32.LocalFree(descriptor)
        with _without_debug_privilege(kernel32, advapi32):
            assert _open_error(kernel32, child.pid) == _ERROR_ACCESS_DENIED, "fixture: the child must deny us"
            yield child, kernel32
    finally:
        child.kill()
        child.wait(timeout=10)
        if held:
            kernel32.CloseHandle(held)


def test_records_naming_an_exited_process_still_held_open_stop_blocking_the_gateway(hermes_home):
    with _denied_child() as (child, kernel32):
        # What a gateway running as this PID leaves behind: its runtime record and its token lock.
        record = {**status._build_pid_record(), "pid": child.pid, "argv": _GATEWAY_ARGV,
                  "start_time": status._get_process_start_time(child.pid)}
        (hermes_home / "gateway_state.json").write_text(
            json.dumps({**record, "gateway_state": "running"}), encoding="utf-8")
        token_lock = status._get_scope_lock_path("telegram-bot-token", "secret")
        token_lock.parent.mkdir(parents=True, exist_ok=True)
        token_lock.write_text(json.dumps(record), encoding="utf-8")

        # While it runs, a gateway we may not open still counts and still blocks a second one.
        assert status._pid_exists(child.pid) is True
        assert status.get_running_pid() == child.pid
        assert status.acquire_scoped_lock("telegram-bot-token", "secret")[0] is False

        child.kill()
        child.wait(timeout=10)
        wait_until(lambda: not psutil.pid_exists(child.pid), what="the exited child to leave the process list")
        assert _open_error(kernel32, child.pid) == _ERROR_ACCESS_DENIED, "fixture: the exited PID must stay taken"

        assert status._pid_exists(child.pid) is False
        assert status.get_running_pid() is None
        assert status.acquire_scoped_lock("telegram-bot-token", "secret")[0] is True
