"""The single subprocess site: ``spawn_hook`` runs a hook command with its JSON payload on stdin, in
its own process group, and reports every outcome (exit, timeout, spawn failure) in one result shape."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from contextlib import suppress
from typing import Any, Callable, Optional

# split_command_line, not shlex: shlex eats Windows path backslashes.
from hermes_cli._subprocess_compat import IS_WINDOWS, kill_process_tree, split_command_line, windows_hide_flags

from agent.memory_provider import spawn_context_thread
from agent.shell_hooks.spec import ShellHookSpec
from terminal_backends.fd_wait import open_fd_waiter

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

# How long to keep reading after the hook itself exited; later output of a helper is not its answer.
_PIPE_DRAIN_GRACE_SECONDS = 0.5
# A hook answers with one small JSON object. Past this many bytes on either pipe it is runaway (``yes``, a log
# tail) and is killed: buffering it whole grew the agent process by tens of GB within one timeout.
_MAX_HOOK_STREAM_BYTES = 1 << 20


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


def spawn_hook(spec: ShellHookSpec, stdin_json: str, on_spawn: Optional[Callable[[subprocess.Popen], None]] = None,
               output_limit: Optional[int] = None) -> dict[str, Any]:
    """The single subprocess site: run ``spec.command`` with ``stdin_json`` on stdin. Same result keys for every outcome.
    ``on_spawn`` receives the live process (an ``async_rewake`` run keeps it to stop the hook early);
    ``output_limit`` keeps only the newest characters of each stream (a background hook may print for hours);
    without it a hook that prints past ``_MAX_HOOK_STREAM_BYTES`` is killed and reported as an error."""
    result: dict[str, Any] = {"returncode": None, "stdout": "", "stderr": "", "timed_out": False, "elapsed_seconds": 0.0, "error": None}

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
    from terminal_backends.local import build_subprocess_env
    try:
        if IS_WINDOWS:
            argv = _windows_script_argv(argv)
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding='utf-8', errors='replace', shell=False,
                                env=build_subprocess_env(scrub_secrets=is_multiplex_active()), **popen_kwargs)
    except Exception as exc:  # health: allow BLE001 -- every Popen failure becomes the run's error result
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
        stdout, stderr = _communicate_until_exit(proc, stdin_json, spec.timeout, output_limit)
    except BaseException as exc:
        # BaseException: the hook leads its own process group, so Ctrl+C's SIGINT never reaches it — only we can.
        kill_process_tree(proc)  # the whole tree — forked helpers holding the pipes would stall the drain
        with suppress(Exception):  # the readers drain on their own: only wait for the exit
            proc.wait(timeout=1)
        if not isinstance(exc, Exception):
            raise
        if not isinstance(exc, subprocess.TimeoutExpired):  # runaway output, or a pipe that could not be read
            return failed(str(exc))
        result.update(timed_out=True, elapsed_seconds=round(time.monotonic() - t0, 3))
        return result
    result.update(returncode=proc.returncode, stdout=stdout or "", stderr=stderr or "", elapsed_seconds=round(time.monotonic() - t0, 3))
    return result


def _communicate_until_exit(proc: subprocess.Popen, stdin_json: str, timeout: float,
                            limit: Optional[int]) -> tuple[str, str]:
    """``communicate()`` that returns once the hook's OWN process has exited, not at pipe EOF: a helper
    the hook left running (``some-daemon &``) inherits the pipes and may hold them for hours. ``limit``
    keeps only the newest characters of stdout and stderr; without one, output past
    ``_MAX_HOOK_STREAM_BYTES`` kills the hook and raises. Raises ``TimeoutExpired`` like
    ``communicate``; the caller kills the tree, which ends the readers. Reads raw bytes as they arrive
    (a text ``read(n)`` waits for n characters, so a short last message would still sit in it when a
    helper keeps the pipe open)."""
    output = {"stdout": bytearray(), "stderr": bytearray()}
    overflowed: list[str] = []
    failures: list[str] = []
    stop = threading.Event()

    def feed() -> None:
        with suppress(OSError):  # a hook that never reads its payload closes the pipe on exit
            if proc.stdin is not None:
                proc.stdin.write(stdin_json)
                proc.stdin.close()

    def drain(name: str) -> None:
        waiter = None
        try:
            fd = getattr(proc, name).fileno()
            # POSIX: wait in short slices, so the reader notices ``stop`` while a quiet helper still holds
            # the pipe. Windows pipes cannot be selected: a read there blocks until EOF.
            if not IS_WINDOWS and (waiter := open_fd_waiter(fd)) is None:
                return  # already closed: nothing to drain
            while not stop.is_set():
                if waiter is not None and not waiter.wait(0.1):
                    continue
                if not (chunk := os.read(fd, 65536)):
                    return
                output[name] += chunk
                if limit is not None:
                    del output[name][:-limit * 4]  # bytes: enough for ``limit`` characters of UTF-8
                elif len(output[name]) > _MAX_HOOK_STREAM_BYTES:
                    overflowed.append(name)
                    kill_process_tree(proc)  # ends proc.wait() below now, not at the timeout
                    return
        except (OSError, ValueError) as exc:
            if not stop.is_set():  # a lost answer must not read as an empty, successful one
                failures.append(f"{name}: {type(exc).__name__}: {exc}")
        finally:
            if waiter is not None:
                waiter.close()

    readers = {n: spawn_context_thread(drain, name=f"shell-hook-{n}", args=(n,)) for n in output}
    threads = [spawn_context_thread(feed, name="shell-hook-stdin"), *readers.values()]
    for thread in threads:
        thread.start()
    proc.wait(timeout=timeout)
    grace_ends = time.monotonic() + _PIPE_DRAIN_GRACE_SECONDS  # one budget for all three threads
    for thread in threads:
        thread.join(timeout=max(0.0, grace_ends - time.monotonic()))
    # Release the readers and pipes a helper still holds, or repeated runs pile up blocked threads and fds.
    stop.set()
    for name, reader in readers.items():
        reader.join(timeout=0.5)
        if not reader.is_alive():
            with suppress(OSError, ValueError):
                getattr(proc, name).close()
    if overflowed:  # checked after the drain: output that crossed the cap during the grace still counts
        raise RuntimeError(f"printed more than {_MAX_HOOK_STREAM_BYTES >> 20} MiB on {overflowed[0]} and was stopped; "
                           "a hook answers with one JSON object")
    if failures:
        raise OSError(f"could not read hook output ({failures[0]})")
    out, err = (bytes(output[n]).decode("utf-8", errors="replace") for n in ("stdout", "stderr"))
    return (out, err) if limit is None else (out[-limit:], err[-limit:])
