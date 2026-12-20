"""Hand a detached Windows gateway that started elevated to the desktop's normal token (#159572).

An elevated gateway refuses every normal Hermes window (``gateway_elevated``), so the Desktop
sits on "connecting". Two starts hand a detached gateway an elevated token while the user's
desktop runs filtered: the logon Scheduled Task on the built-in Administrator with Admin Approval
Mode on (``FilterAdministratorToken=1``), where the task engine hands out the full token despite
``RunLevel=LeastPrivilege``; and ``hermes gateway install`` approved through UAC or run from an
administrator prompt (or a start with no console to choose, such as the Desktop's or a script's),
whose detached spawn inherits the caller's token.

Such a gateway starts itself again as a child of the desktop shell (``GetShellWindow``), so the
new process inherits the shell's token (``PROC_THREAD_ATTRIBUTE_PARENT_PROCESS``), and exits. Only
the same user's shell in the same session, and only one that is not elevated, is used: with
nothing filtered to lock out (UAC off, or the built-in Administrator without Admin Approval Mode,
where every window is elevated and attaches) the gateway runs as it is.

An elevated token is kept when its starter picked it: a foreground ``hermes gateway run`` (by hand
or from a custom task, whatever its stdin; no ``HERMES_GATEWAY_DETACHED``), or ``hermes gateway
start`` typed at an elevated interactive console. Such a gateway's replacements carry
``--keep-elevation`` on their command line (never a file, setting or inherited variable), so
``/restart``, CLI restarts (``--all`` too) and update respawns keep it. Every restart decides from
the live gateway it replaces (its token, argv and live environment, read before the stop): a
normal, detached-without-flag or unreadable one is never promoted.
"""

from __future__ import annotations

import ctypes
import functools
import json
import os
import subprocess
import sys
from ctypes import wintypes
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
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


#: ``gateway run``/``gateway restart`` (hidden): the starter chose this elevated token; keep it.
KEEP_ELEVATION_FLAG = "--keep-elevation"

#: This gateway process kept an elevated token its starter chose (set once at boot, in memory only).
_elevation_kept = False

#: Set (``"1"``) only in the environment of a gateway this process starts in place of one that ran
#: with a standard token: the child must not run elevated. Popped at its boot, so never inherited.
STANDARD_ONLY_ENV = "_HERMES_GATEWAY_STANDARD_ONLY"

#: This command's decision for the gateway it starts (an *elevation choice*): True keep its elevated
#: token, False it replaces a standard gateway (it must not run elevated), None a fresh start that
#: follows the gateway's own rule (logon, install, Desktop).
_keep_requested: ContextVar[bool | None] = ContextVar("hermes_keep_elevation", default=None)

#: Per update pause (``pause_id``): ``{(pid, creation time): choice}`` for each paused gateway whose
#: choice was known (``remember_paused_elevation``). In memory, handed only to the completion child.
_choice_by_pause: dict[str, dict[tuple[str, str | None], bool]] = {}

#: ``{pid: choice}`` while a paused set is resumed (``resuming_paused_elevation``).
_resumed_choice: ContextVar[dict[int, bool] | None] = ContextVar("hermes_resumed_elevation", default=None)


def kept_elevation() -> bool:
    """True when this gateway runs elevated because its starter chose it, so ``/restart`` keeps it."""
    return _elevation_kept


@contextmanager
def keeping_elevation(choice: bool | None) -> Iterator[None]:
    """Within the block, gateways this process starts follow *choice* (an elevation choice)."""
    token = _keep_requested.set(choice)
    try:
        yield
    finally:
        _keep_requested.reset(token)


def chose_elevation(*, elevated: bool | None, argv, environ) -> bool:
    """Whether a gateway's elevated token was its starter's choice, so restarts keep it.

    Only a gateway elevated now, whose command line is a gateway's, and that either carries
    ``--keep-elevation`` or runs in the foreground (no ``HERMES_GATEWAY_DETACHED=1`` in its live
    environment: ``hermes gateway run`` by hand, or a custom task). Detached logon/install/Desktop
    starts never qualify, and anything unreadable keeps nothing."""
    if elevated is not True or argv is None:
        return False
    if KEEP_ELEVATION_FLAG in argv:
        return True
    return environ is not None and {k.upper(): v for k, v in environ.items()}.get("HERMES_GATEWAY_DETACHED") != "1"


def elevation_choice(*, elevated: bool | None, argv, environ) -> bool | None:
    """A live gateway's elevation choice: True when it chose elevation, False only when its token
    is known to be standard, None otherwise (unreadable, or elevated without choosing it: a logon
    or install start, or every window on a desktop with nothing filtered)."""
    if argv is None:
        return None
    if chose_elevation(elevated=elevated, argv=argv, environ=environ):
        return True
    return False if elevated is False else None


def _live_runtime(pid: int) -> tuple[list[str] | None, dict | None]:
    """``(argv, environ)`` of live process *pid* when it hosts a gateway runtime: ``gateway run``,
    or the restart command running its manual fallback's gateway in-process. None parts when
    unreadable (gone, denied, invalid) or not a gateway runtime."""
    try:
        import psutil
    except ImportError:
        return None, None
    from gateway.status import looks_like_gateway_runtime_command_line

    try:
        process = psutil.Process(pid)
        argv = [str(arg) for arg in process.cmdline() or []]
    except (psutil.Error, OSError, ValueError):
        return None, None
    if not looks_like_gateway_runtime_command_line(" ".join(argv)):
        return None, None
    try:
        return argv, dict(process.environ())
    except (psutil.Error, OSError, ValueError):
        return argv, None


def target_elevation_choice(pid: int | None) -> bool | None:
    """``elevation_choice`` of the live gateway *pid* (never this process), from its token, argv
    and environment."""
    if sys.platform != "win32" or not pid or pid == os.getpid():
        return None
    argv, environ = _live_runtime(pid)
    if argv is None:
        return None
    from hermes_dir_acl import process_elevation

    return elevation_choice(elevated=process_elevation(pid), argv=argv, environ=environ)


def caller_chose_elevation() -> bool:
    """An elevated Windows command typed at an interactive console: its user picked that token.
    Desktop, the dashboard and scripts run commands with no console to answer, so never count."""
    if sys.platform != "win32":
        return False
    from hermes_cli.gateway_windows import _console_can_answer
    from hermes_dir_acl import process_elevation

    return bool(process_elevation()) and _console_can_answer()


def combined_choice(choices) -> bool | None:
    """One elevation choice for replacing several live gateways: keep only when every one chose
    elevation, standard-only when any one is standard (never promote it), else unspecified."""
    choices = list(choices)
    if choices and all(choice is True for choice in choices):
        return True
    return False if False in choices else None


def live_restart_keeps_elevation(live_pids: list[int]) -> bool | None:
    """A restart's elevation choice: the live gateways' own (``combined_choice``), read before they
    are stopped, so an administrator never upgrades a standard gateway; with none running
    (``/restart`` waits for its exit) the command's (``--keep-elevation``, typed at an admin
    console, else unspecified)."""
    return combined_choice(map(target_elevation_choice, live_pids)) if live_pids else _keep_requested.get()


def _cli_restart_decision(args) -> bool | None:
    from gateway.status import get_running_pid
    from hermes_cli import gateway as gw

    owner = gw._host_multiplexer_for_all_verb() if getattr(args, "all", False) else None
    pids = [owner.pid] if owner else [p for p in (get_running_pid(), *gw.find_gateway_pids(
        all_profiles=bool(getattr(args, "all", False)))) if p and p != os.getpid()]
    if pids:
        return combined_choice(map(target_elevation_choice, dict.fromkeys(pids)))
    return True if getattr(args, "keep_elevation", False) or caller_chose_elevation() else None


def deciding_restart_elevation(command):
    """Wrap the restart command: on Windows fix the replacement's elevation before anything stops,
    for every route it takes (service restart, ``--all``, the manual fallback), and drop the
    decision when the command returns."""
    @functools.wraps(command)
    def run(args):
        if sys.platform != "win32":
            return command(args)
        with keeping_elevation(_cli_restart_decision(args)):
            return command(args)
    return run


def remember_paused_elevation(pause: dict) -> None:
    """``hermes update`` stops its gateways before relaunching them: record, while each is still
    live, its elevation choice, by this pause's identity (``pause_id`` and each gateway's
    ``(pid, creation time)`` from ``identities``). Process memory only: the completion child gets
    it through its stdin (``paused_elevation_handoff``), never the durable recovery record, so a
    recovery by a later process relaunches them as fresh starts."""
    choices = {(str(pid), ct): target_elevation_choice(_pid(pid)) for pid, ct in _identities(pause)}
    _choice_by_pause[str(pause.get("pause_id"))] = {ident: c for ident, c in choices.items() if c is not None}


def _pid(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _identities(token: dict) -> list[tuple[str, str | None]]:
    """``(pid, creation time)`` pairs of a pause token, skipping malformed entries (a merged
    record from another run): they keep nothing, and never abort the pause or the resume."""
    identities = token.get("identities")
    if not isinstance(identities, dict):
        return []
    return [(str(pid), None if ct is None else str(ct)) for pid, ct in identities.items() if _pid(pid) is not None]


def paused_elevation_handoff(token: dict | None) -> str:
    """This process's record for *token*'s pause, as the text the completion child adopts; empty
    when nothing is recorded."""
    pause_id = str((token or {}).get("pause_id"))
    choices = sorted((_choice_by_pause.get(pause_id) or {}).items())
    return json.dumps({"pause_id": pause_id, "choices": [[pid, ct, c] for (pid, ct), c in choices]}) if choices else ""


def adopt_paused_elevation(text: str) -> None:
    """Take over the parent's record from ``paused_elevation_handoff``; anything malformed adopts nothing."""
    try:
        data = json.loads(text) if text.strip() else {}
        choices = {(str(pid), ct if ct is None else str(ct)): c for pid, ct, c in data.get("choices") or ()
                   if isinstance(c, bool)}
    except (ValueError, TypeError, AttributeError):
        return
    if choices:
        _choice_by_pause[str(data.get("pause_id"))] = choices


@contextmanager
def resuming_paused_elevation(token: dict) -> Iterator[None]:
    """While the block relaunches and verifies *token*'s paused gateways, each follows the choice
    this pause recorded for that same ``(pid, creation time)``; anything else is a fresh start."""
    recorded = _choice_by_pause.get(str(token.get("pause_id"))) or {}
    choices = {int(pid): recorded[(str(pid), ct)] for pid, ct in _identities(token) if (str(pid), ct) in recorded}
    reset = _resumed_choice.set(choices)
    try:
        yield
    finally:
        _resumed_choice.reset(reset)


def _replacement_choice(old_pid: int) -> bool | None:
    resumed = _resumed_choice.get()
    return resumed.get(_pid(old_pid)) if resumed is not None else target_elevation_choice(_pid(old_pid))


def replacement_argv(old_pid: int, run_argv: list[str]) -> list[str]:
    """*run_argv* for the gateway replacing *old_pid*: it carries ``--keep-elevation`` exactly when
    the old gateway chose its elevation (recorded by the update pause being resumed, else read
    live), so a rebuilt command keeps the choice and a replayed one never upgrades a normal one."""
    if sys.platform != "win32":
        return run_argv
    argv = [arg for arg in run_argv if arg != KEEP_ELEVATION_FLAG]
    return [*argv, KEEP_ELEVATION_FLAG] if _replacement_choice(old_pid) is True else argv


def replacement_env(old_pid: int) -> dict[str, str]:
    """Environment for the gateway replacing *old_pid*: ``STANDARD_ONLY_ENV`` when the old one ran
    with a standard token and this (elevated) process would otherwise hand it an elevated one."""
    if sys.platform != "win32" or _replacement_choice(old_pid) is not False:
        return {}
    return standard_only_env(choice=False)


def keep_elevation_args() -> list[str]:
    """Extra ``gateway run`` arguments for a spawn: the flag when ``keeping_elevation`` is on and
    this process is elevated, so a normal process never hands it on."""
    from hermes_dir_acl import process_elevation

    return [KEEP_ELEVATION_FLAG] if _keep_requested.get() is True and process_elevation() else []


def standard_only_env(*, choice: bool | None = None) -> dict[str, str]:
    """Extra environment for a spawn that replaces a standard gateway (the choice is False, by
    default ``keeping_elevation``'s) from an elevated process; empty otherwise."""
    from hermes_dir_acl import process_elevation

    choice = _keep_requested.get() if choice is None else choice
    return {STANDARD_ONLY_ENV: "1"} if choice is False and process_elevation() else {}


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


def must_refuse_elevated_run(requested: bool | None, shell: ShellProcess | None) -> bool:
    """A restart decided this gateway runs normally (*requested* False) but it cannot move to the
    desktop token: refuse to run rather than promote it. Not when this user's desktop is itself
    elevated (UAC off, the built-in Administrator without Admin Approval Mode): every window is."""
    return requested is False and not (shell is not None and shell.same_user and shell.elevated is True)


def _refuse_if_known_normal(requested, shell, exit_diag, why: str) -> None:
    if must_refuse_elevated_run(requested, shell):
        exit_diag("gateway.elevated_start", shell=repr(shell), outcome=f"refused: would promote a normal gateway ({why})")
        print(f"✗ Not starting the gateway elevated: the one it replaces ran normally and this one could not "
              f"move to your desktop's normal token ({why}). Restart it from a normal terminal.",
              file=sys.stderr, flush=True)
        sys.exit(1)


def exit_if_handed_to_shell(exit_diag) -> None:
    """Relaunch an elevated gateway under the desktop shell's token and exit 0 (the logon task's
    launcher reads 0 as a clean stop) unless its starter chose that token (``chose_elevation``:
    ``--keep-elevation``, or a foreground run); return to run as it is otherwise. A restart command
    running the gateway in-process decides instead (``deciding_restart_elevation``), so a failed service
    restart's fallback never promotes a gateway that ran normally. A kept elevation is remembered for
    ``/restart``. *exit_diag* records the decision in ``logs/gateway-exit-diag.log`` for every
    elevated start, so a gateway that stays elevated says why."""
    global _elevation_kept
    if sys.platform != "win32":
        return
    from hermes_dir_acl import process_elevation

    requested = _keep_requested.get()
    _keep_requested.set(None)  # this boot's decision: never this gateway's own later spawns
    if os.environ.pop(STANDARD_ONLY_ENV, None) == "1" and requested is None:  # never inherited past boot
        requested = False
    if not process_elevation():
        return
    if requested if requested is not None else chose_elevation(elevated=True, argv=sys.orig_argv, environ=os.environ):
        _elevation_kept = True
        exit_diag("gateway.elevated_start", outcome="runs elevated: its starter chose it")
        return
    from gateway.runtime_bootstrap_windows import _session_of

    with desktop_shell() as shell:
        if not should_hand_to_shell(own_elevated=True, own_session=_session_of(os.getpid()), shell=shell):
            _refuse_if_known_normal(requested, shell, exit_diag, "no filtered desktop shell")
            exit_diag("gateway.elevated_start", shell=repr(shell), outcome="runs elevated: no filtered desktop shell")
            return
        argv = [sys.executable, *sys.orig_argv[1:]]
        try:
            # health: allow PS-P05 -- this same gateway relaunched: its own home and environment
            pid = spawn_as_child_of(shell.handle, argv, cwd=os.getcwd(), env=dict(os.environ), stdio_log=_stdio_log())
        except OSError as exc:
            _refuse_if_known_normal(requested, None, exit_diag, f"relaunch failed: {exc}")
            exit_diag("gateway.elevated_start", shell=repr(shell), outcome=f"runs elevated: relaunch failed: {exc}")
            return
    exit_diag("gateway.elevated_start", shell=repr(shell), outcome="relaunched unelevated", child_pid=pid)
    sys.exit(0)
