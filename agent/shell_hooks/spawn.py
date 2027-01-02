"""The single subprocess site: ``spawn_hook`` runs a hook command with its JSON payload on stdin, in
its own process group, and reports every outcome (exit, timeout, spawn failure) in one result shape."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from contextlib import suppress
from typing import Any, Callable, Optional

# split_command_line, not shlex: shlex eats Windows path backslashes.
from hermes_cli._subprocess_compat import IS_WINDOWS, kill_process_tree, split_command_line, windows_hide_flags

from hermes_cli.profile_env import is_process_home
from hermes_constants import get_hermes_home

from agent.memory_provider import spawn_context_thread
from agent.shell_hooks.spec import ShellHookSpec
from terminal_backends.fd_wait import open_fd_waiter

logger = logging.getLogger(__name__)

# The benign result a gated-off (non-owner) hook returns: it reads as a clean empty run, so
# ``_evaluate_result`` parses nothing and the hook contributes nothing (even with fail_closed).
_SKIPPED_RESULT = {"returncode": 0, "stdout": "", "stderr": "", "timed_out": False, "elapsed_seconds": 0.0,
                   "error": None, "skipped": True}

# Popen failure -> diagnostic; WinError 193 gets its own below, everything else is str(exc).
_POPEN_ERRORS = ((FileNotFoundError, "command not found"), (PermissionError, "command not executable"))

# A hook configured as a bare script path runs on POSIX because the kernel reads its shebang.
# CreateProcess has no such mechanism and answers WinError 193 ("%1 is not a valid Win32
# application") for a text file, so every ``command: "~/.hermes/agent-hooks/x.sh"`` example in
# the hooks docs — the canonical shape — fails on Windows while the same config works everywhere
# else. Map the suffixes that shape uses to their interpreter; unmapped suffixes keep the OS
# failure so a typo still reads as "command not found" rather than a mystery interpreter error.
_WINDOWS_SCRIPT_INTERPRETERS = {".sh": "bash", ".bash": "bash", ".py": "python"}

# WinError 193 raised for a suffix we deliberately do not map.
_NOT_DIRECTLY_EXECUTABLE = "cannot be run directly on Windows (there is no shebang support): start it with its interpreter, e.g. 'bash <path>'"

# How long to wait for pipe EOF after the hook itself exited: ``exec > >(tee log)`` delivers the answer a
# moment later. Past it a helper holds the pipe, and its later output is not the hook's answer.
_PIPE_DRAIN_GRACE_SECONDS = 2.0
# Kept of each stream; the rest is read and dropped. Buffering a runaway hook (``yes``, a log tail) whole grew
# the agent process by tens of GB within one timeout. Far above any real answer, which is one JSON object.
_MAX_KEPT_BYTES = 16 << 20
_MAX_PIPE_BYTES = 1 << 20  # the most an unprivileged Linux process can make a pipe hold (macOS: 64 KiB)


def _windows_script_argv(argv: list[str]) -> list[str]:
    """``argv`` with the interpreter prepended when element 0 is an existing script we can name an
    interpreter for; unchanged otherwise, including on POSIX, where the shebang already works."""
    suffix = os.path.splitext(argv[0])[1].lower()
    kind = _WINDOWS_SCRIPT_INTERPRETERS.get(suffix)
    if kind is None or not os.path.isfile(argv[0]):
        return argv
    if kind == "python":
        return [sys.executable, *argv]
    # Resolved inside the caller's try: no Git for Windows raises RuntimeError carrying the
    # installer's own actionable guidance, which is a better diagnostic than any we could add.
    from terminal_backends.local import _find_bash
    return [_find_bash(), *argv]


def _rbac_hook_denied() -> bool:
    """True when an active ``toolset_rbac`` policy refuses the hook caller the owner role.

    A shell hook is a subprocess on this host, so only an owner may run one while gating is
    active (design §3/§7). Without a ``toolset_rbac`` block the answer is False (Req 2).
    Fail-closed: an unreadable or invalid policy denies. The one WARN comes from the policy
    loader or from ``is_owner``, never from here.
    """
    try:
        from gateway.toolset_access import current_subject, is_owner, load_policy_from_config
        from hermes_cli.config import load_config
        policy = load_policy_from_config(load_config() or {})
        if policy is None:
            return False
        if policy.invalid:
            return True  # the loader already logged the rejection (deny + 1 WARN)
        return not is_owner(policy, current_subject())
    except Exception:  # health: allow BLE001 -- an unreadable policy skips the hook
        logger.warning("toolset_rbac policy unavailable; skipping the shell hook", exc_info=True)
        return True


def spawn_hook(spec: ShellHookSpec, stdin_json: str, on_spawn: Optional[Callable[[subprocess.Popen], None]] = None,
               output_limit: Optional[int] = None) -> dict[str, Any]:
    """The single subprocess site: run ``spec.command`` with ``stdin_json`` on stdin. Same result keys for every outcome.
    ``on_spawn`` receives the live process (an ``async_rewake`` run keeps it to stop the hook early);
    ``output_limit`` keeps only the newest characters of each stream (a background hook may print for hours)."""
    if _rbac_hook_denied():
        return dict(_SKIPPED_RESULT)
    result: dict[str, Any] = {"returncode": None, "stdout": "", "stderr": "", "stdout_cut": False, "timed_out": False,
                              "elapsed_seconds": 0.0, "error": None}

    def failed(error: str) -> dict[str, Any]:
        result["error"] = error
        return result

    try:
        argv = split_command_line(os.path.expanduser(spec.command))
    except ValueError as exc:
        return failed(f"command {spec.command!r} cannot be parsed: {exc}")
    if not argv:
        return failed("empty command")
    from tools.context import host_feature_refusal
    if refusal := host_feature_refusal("shell_hooks", "A shell hook"):  # the one subprocess site
        return failed(refusal)
    t0 = time.monotonic()
    # Own process group on POSIX so a timed-out hook's descendants are reaped with it (Windows: kill_process_tree
    # / taskkill /T). Hooks that finish in time keep detached helpers alive.
    # detached-spawn: ok — awaited hook; its timeout kills the whole group (kill_process_tree)
    popen_kwargs: dict[str, Any] = {"creationflags": windows_hide_flags()} if IS_WINDOWS else {"process_group": 0}
    # HERMES_HOME follows the routed profile (the import-time environ holds the launch profile's), and
    # under multiplexing os.environ carries the DEFAULT profile's secrets, which a secondary's hook
    # script must not inherit; single-profile runs keep the process env byte-for-byte as before.
    from agent.secret_scope import is_multiplex_active
    from agent.session_client_env import cron_origin_env
    from terminal_backends.local import build_subprocess_env
    try:
        env = build_subprocess_env(scrub_secrets=is_multiplex_active()) | cron_origin_env()
        if not is_process_home(get_hermes_home()):
            # The launch profile's name: a guard that reads it before HERMES_HOME would judge a routed
            # profile's call with the launch profile's rights. The process's own profile keeps the name
            # (a Kanban worker's hook reads it there).
            env.pop("HERMES_PROFILE", None)
        if IS_WINDOWS:
            argv = _windows_script_argv(argv)
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding='utf-8', errors='replace', shell=False,
                                env=env, **popen_kwargs)
    except Exception as exc:  # health: allow BLE001 -- every environment or Popen failure becomes the run's error result
        for cls, msg in _POPEN_ERRORS:
            if isinstance(exc, cls):
                return failed(msg)
        if getattr(exc, "winerror", None) == 193:
            # Unmapped suffix (.zsh, .fish, .rb, …) — the raw WinError text is localized, so an
            # operator on a non-English Windows could not act on it at all.
            return failed(f"{argv[0]!r} {_NOT_DIRECTLY_EXECUTABLE}")
        return failed(str(exc))
    if on_spawn is not None:
        on_spawn(proc)
    try:
        stdout, stderr, stdout_cut = _communicate_until_exit(proc, stdin_json, spec.timeout, output_limit)
    except BaseException as exc:
        # BaseException: the hook leads its own process group, so Ctrl+C's SIGINT never reaches it — only we can.
        kill_process_tree(proc)  # the whole tree — forked helpers holding the pipes would stall the drain
        with suppress(Exception):  # the readers drain on their own: only wait for the exit
            proc.wait(timeout=1)
        if not isinstance(exc, Exception):
            raise
        if not isinstance(exc, subprocess.TimeoutExpired):  # a pipe that could not be read
            return failed(str(exc))
        result.update(timed_out=True, elapsed_seconds=round(time.monotonic() - t0, 3))
        return result
    result.update(returncode=proc.returncode, stdout=stdout, stderr=stderr, stdout_cut=stdout_cut,
                  elapsed_seconds=round(time.monotonic() - t0, 3))
    return result


def _communicate_until_exit(proc: subprocess.Popen, stdin_json: str, timeout: float,
                            limit: Optional[int]) -> tuple[str, str, bool]:
    """``(stdout, stderr, stdout was cut)`` once the hook's OWN process has exited, not at pipe EOF: a
    helper the hook left running (``some-daemon &``) inherits the pipes and may hold them for hours.
    ``limit`` keeps only the newest characters of each stream; without one the first
    ``_MAX_KEPT_BYTES`` are kept. The rest is read and dropped, so a hook that prints a lot still runs to
    its own end. Raises ``TimeoutExpired`` like ``communicate``; the caller kills the tree. Reads raw
    bytes as they arrive (a text ``read(n)`` waits for n characters, so a short last message would still
    sit in it when a helper keeps the pipe open)."""
    output = {"stdout": bytearray(), "stderr": bytearray()}
    cut: set[str] = set()
    failures: list[str] = []
    stop = threading.Event()

    def feed() -> None:
        if proc.stdin is not None:
            with suppress(OSError):  # a hook that never reads its payload closes the pipe on exit
                proc.stdin.write(stdin_json)
            with suppress(OSError):
                proc.stdin.close()

    def keep(name: str, chunk: bytes) -> None:
        kept = output[name]
        if limit is not None:
            kept += chunk
            del kept[:-limit * 4]  # bytes: enough for ``limit`` characters of UTF-8
            return
        room = _MAX_KEPT_BYTES - len(kept)
        kept += chunk[:room]
        if len(chunk) > room:
            cut.add(name)

    def drain(name: str) -> None:
        pipe, waiter, after_stop = getattr(proc, name), None, 0
        try:
            fd = pipe.fileno()
            # POSIX: wait in short slices, so the reader notices ``stop`` while a quiet helper still holds
            # the pipe. Windows pipes cannot be selected: a read there blocks until EOF.
            if not IS_WINDOWS and (waiter := open_fd_waiter(fd)) is None:
                return  # already closed: nothing to drain
            # After ``stop``, read on until the pipe is empty, or past the most a pipe can hold when a helper
            # keeps writing: all the hook itself wrote is in by then. Empty means now: a helper that logs a
            # line every few milliseconds would beat any wait here, for hours.
            while after_stop <= _MAX_PIPE_BYTES:
                if waiter is not None and not waiter.wait(0 if stop.is_set() else 0.1):
                    if stop.is_set():
                        return
                    continue
                if not (chunk := os.read(fd, 65536)):
                    return
                keep(name, chunk)
                after_stop += len(chunk) if stop.is_set() else 0
        except (OSError, ValueError) as exc:  # a lost answer must not read as an empty, successful one
            failures.append(f"could not read hook {name}: {exc}")
        finally:
            if waiter is not None:
                waiter.close()
            with suppress(OSError, ValueError):
                pipe.close()

    readers = [spawn_context_thread(drain, name=f"shell-hook-{n}", args=(n,)) for n in output]
    for thread in (spawn_context_thread(feed, name="shell-hook-stdin"), *readers):
        thread.start()
    try:
        proc.wait(timeout=timeout)
        grace_ends = time.monotonic() + _PIPE_DRAIN_GRACE_SECONDS  # one budget for both readers
        for reader in readers:
            reader.join(timeout=max(0.0, grace_ends - time.monotonic()))
    finally:
        stop.set()  # on a timeout or Ctrl+C too, or a helper's pipes would pile up blocked readers
    if not IS_WINDOWS:
        for reader in readers:
            reader.join()  # bounded: see ``after_stop``
    if failures:
        raise OSError(failures[0])
    out, err = (bytes(output[n]).decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
                for n in ("stdout", "stderr"))
    return (out, err, "stdout" in cut) if limit is None else (out[-limit:], err[-limit:], False)
