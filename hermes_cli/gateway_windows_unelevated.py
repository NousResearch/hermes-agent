"""Hand a detached Windows gateway that started elevated to the desktop's normal token (#159572).

An elevated gateway refuses every normal Hermes window (``gateway_elevated``), so the Desktop
sits on "connecting". Two starts hand a detached gateway an elevated token while the user's
desktop runs filtered: the logon Scheduled Task on the built-in Administrator with Admin Approval
Mode on (``FilterAdministratorToken=1``), where the task engine hands out the full token despite
``RunLevel=LeastPrivilege``; and ``hermes gateway install|start`` approved through UAC or run from
an administrator prompt, whose detached spawn inherits the caller's token.

Such a gateway starts itself again as a child of the desktop shell (``GetShellWindow``), so the
new process inherits the shell's token (``PROC_THREAD_ATTRIBUTE_PARENT_PROCESS``), and exits. Only
the same user's shell in the same session, and only one that is not elevated, is used: with
nothing filtered to lock out (UAC off, or the built-in Administrator without Admin Approval Mode,
where every window is elevated and attaches) the gateway runs as it is.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from ctypes import wintypes
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

_PROCESS_CREATE_PROCESS = 0x0080
_PROCESS_DUP_HANDLE = 0x0040
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_SHELL_ACCESS = _PROCESS_QUERY_LIMITED_INFORMATION | _PROCESS_CREATE_PROCESS | _PROCESS_DUP_HANDLE
_TOKEN_QUERY = 0x0008
_TOKEN_ELEVATION = 20
_TOKEN_SESSION_ID = 12
_DUPLICATE_CLOSE_SOURCE = 0x1
_DUPLICATE_SAME_ACCESS = 0x2
_PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
_STARTF_USESTDHANDLES = 0x00000100
_PROC_THREAD_ATTRIBUTE_PARENT_PROCESS = 0x00020000
_EXTENDED_STARTUPINFO_PRESENT = 0x00080000
_CREATE_UNICODE_ENVIRONMENT = 0x00000400
_CREATE_NEW_PROCESS_GROUP = 0x00000200
_CREATE_NO_WINDOW = 0x08000000


@dataclass(frozen=True)
class ShellProcess:
    """The desktop shell's process as this gateway sees it."""

    pid: int
    session: int | None
    same_user: bool
    elevated: bool | None
    #: Open while the decision and the spawn use it, so the PID cannot be recycled in between.
    handle: int = field(default=0, repr=False, compare=False)


def should_hand_to_shell(*, own_elevated: bool, own_session: int | None, shell: ShellProcess | None) -> bool:
    """True when an elevated gateway has a filtered twin desktop to run under instead.

    Never another account's shell (its token would run this user's gateway), never another
    session's, and never an elevated or unreadable one (nothing filtered to lock out)."""
    return bool(own_elevated and shell is not None and shell.same_user and shell.session is not None
                and shell.session == own_session and shell.elevated is False)


def _token_facts(k, process: int) -> tuple[str, int, int] | None:
    """``(user SID, TokenElevation, TokenSessionId)`` of *process*'s token, None when unreadable."""
    from gateway.runtime_bootstrap_windows import _token_sid

    advapi = ctypes.WinDLL("advapi32", use_last_error=True)  # ty: ignore[missing-attribute]
    advapi.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                           ctypes.POINTER(wintypes.DWORD)]
    token = wintypes.HANDLE()
    if not advapi.OpenProcessToken(process, _TOKEN_QUERY, ctypes.byref(token)):
        return None
    try:
        values = []
        for info_class in (_TOKEN_ELEVATION, _TOKEN_SESSION_ID):
            value, size = wintypes.DWORD(), wintypes.DWORD()
            if not advapi.GetTokenInformation(token, info_class, ctypes.byref(value), ctypes.sizeof(value),
                                              ctypes.byref(size)):
                return None
            values.append(value.value)
        return _token_sid(token), values[0], values[1]
    except PermissionError:
        return None
    finally:
        k.CloseHandle(token)


@contextmanager
def desktop_shell() -> Iterator[ShellProcess | None]:
    """The process owning this desktop's shell window, held open for the block; None when there is
    none (no logon yet, session 0) or it cannot be opened.

    Every fact is read through that one handle, after the window is seen to still belong to its
    PID, so a shell that exits meanwhile cannot hand its PID (and the checks) to another process."""
    from gateway.runtime_bootstrap_windows import _process_sid

    user32 = ctypes.WinDLL("user32", use_last_error=True)  # ty: ignore[missing-attribute]
    user32.GetShellWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    k = _kernel32()

    def owner(window) -> int:
        pid = wintypes.DWORD()
        return pid.value if window and user32.GetWindowThreadProcessId(window, ctypes.byref(pid)) else 0

    window = user32.GetShellWindow()
    pid = owner(window)
    process = (k.OpenProcess(_SHELL_ACCESS, False, pid) or 0) if pid else 0
    try:
        facts = _token_facts(k, process) if process and owner(window) == pid else None
        if facts is None:
            yield None
            return
        sid, elevated, session = facts
        yield ShellProcess(pid, session, sid == _process_sid(os.getpid()), bool(elevated), handle=process)
    finally:
        if process:
            k.CloseHandle(process)


class _StartupInfoEx(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
                ("lpTitle", wintypes.LPWSTR), ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
                ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD), ("dwXCountChars", wintypes.DWORD),
                ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD),
                ("lpReserved2", ctypes.c_void_p), ("hStdInput", wintypes.HANDLE),
                ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE),
                ("lpAttributeList", ctypes.c_void_p)]


class _ProcessInformation(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE), ("dwProcessId", wintypes.DWORD),
                ("dwThreadId", wintypes.DWORD)]


def _kernel32():
    k = ctypes.WinDLL("kernel32", use_last_error=True)  # ty: ignore[missing-attribute]
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.DuplicateHandle.argtypes = [wintypes.HANDLE, wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.HANDLE),
                                  wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.InitializeProcThreadAttributeList.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD,
                                                    ctypes.POINTER(ctypes.c_size_t)]
    k.UpdateProcThreadAttribute.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p,
                                            ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    k.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    k.CreateProcessW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL,
                                 wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_void_p,
                                 ctypes.POINTER(_ProcessInformation)]
    return k


def _check(ok: int, what: str) -> None:
    if not ok:
        err = ctypes.get_last_error()  # ty: ignore[missing-attribute]
        raise OSError(0, f"{what}: {ctypes.FormatError(err).strip()}", None, err)  # ty: ignore[missing-attribute]


def _attribute_list(k, parent: wintypes.HANDLE, inherited) -> ctypes.Array:
    """Two attributes: *parent* as the new parent, and only the *inherited* handles (valid in it)."""
    size = ctypes.c_size_t()
    k.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
    attrs = ctypes.create_string_buffer(size.value)
    _check(k.InitializeProcThreadAttributeList(attrs, 2, 0, ctypes.byref(size)), "InitializeProcThreadAttributeList")
    _check(k.UpdateProcThreadAttribute(attrs, 0, _PROC_THREAD_ATTRIBUTE_PARENT_PROCESS, ctypes.byref(parent),
                                       ctypes.sizeof(parent), None, None), "UpdateProcThreadAttribute(parent)")
    _check(k.UpdateProcThreadAttribute(attrs, 0, _PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                       ctypes.sizeof(inherited), None, None), "UpdateProcThreadAttribute(handles)")
    return attrs


def spawn_as_child_of(parent_process: int, argv: list[str], *, cwd: str, env: dict[str, str], stdio_log: str) -> int:
    """Start *argv* with the process behind *parent_process* (a handle with ``PROCESS_CREATE_PROCESS``
    and ``PROCESS_DUP_HANDLE``) as its parent, so it runs on that process's token; its PID.

    Hidden console and own process group, like a detached spawn; stdout and stderr append to
    *stdio_log*, stdin is NUL. A child inherits handles from its new parent, so the two are
    duplicated into the parent for the call and closed there afterwards."""
    import msvcrt

    k = _kernel32()
    parent = wintypes.HANDLE(parent_process)
    remote, attrs = [], None
    try:
        with open(stdio_log, "ab", buffering=0) as out, open(os.devnull, "rb") as nul:
            for local in (msvcrt.get_osfhandle(out.fileno()), msvcrt.get_osfhandle(nul.fileno())):  # ty: ignore[missing-attribute]
                dup = wintypes.HANDLE()
                _check(k.DuplicateHandle(k.GetCurrentProcess(), local, parent, ctypes.byref(dup), 0, True,
                                         _DUPLICATE_SAME_ACCESS), "DuplicateHandle")
                remote.append(dup)
        inherited = (wintypes.HANDLE * 2)(*remote)
        attrs = _attribute_list(k, parent, inherited)
        info = _StartupInfoEx(cb=ctypes.sizeof(_StartupInfoEx), dwFlags=_STARTF_USESTDHANDLES, hStdInput=remote[1],
                              hStdOutput=remote[0], hStdError=remote[0],
                              lpAttributeList=ctypes.cast(attrs, ctypes.c_void_p))
        block = "".join(f"{key}={value}\0" for key, value in sorted(env.items(), key=lambda kv: kv[0].upper()))
        process = _ProcessInformation()
        flags = (_EXTENDED_STARTUPINFO_PRESENT | _CREATE_UNICODE_ENVIRONMENT | _CREATE_NEW_PROCESS_GROUP
                 | _CREATE_NO_WINDOW)
        # create_unicode_buffer sizes by UTF-16 units (an emoji is two) and adds the block's final NUL.
        _check(k.CreateProcessW(None, ctypes.create_unicode_buffer(subprocess.list2cmdline(argv)), None, None, True,
                                flags, ctypes.create_unicode_buffer(block + "\0"), cwd, ctypes.byref(info),
                                ctypes.byref(process)), f"CreateProcessW({argv[0]})")
        k.CloseHandle(process.hThread)
        k.CloseHandle(process.hProcess)
        return int(process.dwProcessId)
    finally:
        if attrs is not None:
            k.DeleteProcThreadAttributeList(attrs)
        for dup in remote:  # the parent's copies: the child holds its own
            k.DuplicateHandle(parent, dup, None, None, 0, False, _DUPLICATE_CLOSE_SOURCE)


def _stdio_log() -> str:
    """Where a detached spawn's stray stdout/stderr go (``gateway_windows._spawn_detached``)."""
    from hermes_constants import get_hermes_home

    logs = get_hermes_home() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    return str(logs / "gateway-stdio.log")


def prepare_detached_gateway(exit_diag) -> None:
    """Drop the launching worker's context, then hand an elevated start to the desktop.

    Exit 0 after a successful handoff so the logon task does not restart the gateway.
    Otherwise continue here, recording why an elevated start stayed elevated.
    """
    if sys.platform != "win32" or os.environ.get("HERMES_GATEWAY_DETACHED") != "1":
        return
    # Already-installed CMD/VBS launchers, direct starts and update restarts converge
    # here. Do this before a desktop handoff copies the environment a second time.
    from hermes_cli.gateway_runtime_start import clear_gateway_worker_context
    clear_gateway_worker_context()

    from gateway.runtime_bootstrap_windows import _session_of
    from hermes_dir_acl import process_elevation

    if not process_elevation():
        return
    with desktop_shell() as shell:
        if not should_hand_to_shell(own_elevated=True, own_session=_session_of(os.getpid()), shell=shell):
            exit_diag("gateway.elevated_start", shell=repr(shell), outcome="runs elevated: no filtered desktop shell")
            return
        argv = [sys.executable, *sys.orig_argv[1:]]
        try:
            # health: allow PS-P05 -- this same gateway relaunched: its own home and environment
            pid = spawn_as_child_of(shell.handle, argv, cwd=os.getcwd(), env=dict(os.environ), stdio_log=_stdio_log())
        except OSError as exc:
            exit_diag("gateway.elevated_start", shell=repr(shell), outcome=f"runs elevated: relaunch failed: {exc}")
            return
    exit_diag("gateway.elevated_start", shell=repr(shell), outcome="relaunched unelevated", child_pid=pid)
    sys.exit(0)
