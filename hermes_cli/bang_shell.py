"""``!<command>`` shell mode for the interactive CLI.

``!git status`` at the composer runs directly in the session's working directory. The model is
never invoked — no user/assistant message or tool result enters history — so a bang command costs
zero tokens and cannot perturb role alternation or the prompt cache. CLI-only by design:
gateway/API/cron sessions have their own shells and no composer (:func:`bang_shell_enabled`).
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
from contextlib import suppress
from typing import Optional

USAGE_HINT = "Usage: !<command> — run a shell command without spending a model turn (e.g. !git status)"

# Interactive convenience, not agent work: keep the ceiling well under the terminal tool's foreground
# cap so an accidental `!sleep 999` cannot wedge the composer (the user can Ctrl+C anyway).
DEFAULT_TIMEOUT = 120

# `!cat big.log` must not pin megabytes of scrollback. The cap bounds what is *displayed*; past it
# the output is still drained (never buffered), so the command keeps running and its real exit code
# is still reported.
MAX_OUTPUT_BYTES = 256 * 1024

# One read at a time, so a single endless line cannot be held whole in memory before it is shown.
_READ_CHUNK = 64 * 1024


def is_bang_command(text: Optional[str]) -> bool:
    """True when *text* is a ``!`` shell-mode submission.

    Only a leading ``!`` (after surrounding whitespace) counts; ``fix the bug!`` is an ordinary
    prompt and must reach the agent untouched. An escaped ``\\!…`` is ordinary prose too
    (:func:`unescape_bang` removes the backslash before the text is sent on).
    """
    return isinstance(text, str) and text.strip().startswith("!")


def is_escaped_bang(text: Optional[str]) -> bool:
    """True for ``\\!…`` — the opt-out for a message that really does start with ``!``.

    Without it, ``!important: …`` or a pasted snippet could never reach the model (review of
    #2637). The escape costs one character and leaves every other submission untouched.
    """
    return isinstance(text, str) and text.lstrip().startswith("\\!")


def unescape_bang(text: str) -> str:
    """``\\!important …`` -> ``!important …``; every other string is returned unchanged.

    The composer calls this for submissions :func:`is_bang_command` rejected, so the escape
    character never leaks into the prompt the model sees. Leading whitespace is preserved.
    """
    if not is_escaped_bang(text):
        return text
    stripped = text.lstrip()
    return text[:len(text) - len(stripped)] + stripped[1:]


def parse_bang_command(text: str) -> str:
    """The shell command inside a bang submission (``""`` when bare).

    ``!  ls -la`` -> ``ls -la``; ``!!`` -> ``!`` — a literal second bang belongs to the user's shell
    (history expansion), not to Hermes.
    """
    return text.strip()[1:].strip() if is_bang_command(text) else ""


def bang_shell_enabled() -> bool:
    """True only for interactive local CLI sessions.

    Gateway, API, and cron sessions never reach the composer and their users already have a shell;
    running arbitrary commands for them would be a remote-execution surface with no approving human
    at the keyboard.
    """
    try:
        from utils import env_var_enabled
    except Exception:  # pragma: no cover - utils is always importable in-tree
        def env_var_enabled(name, default=""):  # type: ignore[misc]
            return str(os.getenv(name, default)).strip().lower() in {"1", "true", "yes", "on"}

    return not (env_var_enabled("HERMES_GATEWAY_SESSION") or env_var_enabled("HERMES_CRON_SESSION")
                or (os.getenv("HERMES_SESSION_PLATFORM") or "").strip())


def resolve_bang_cwd(session_key: Optional[str] = None) -> Optional[str]:
    """The directory a bang command should run in.

    Mirrors the terminal tool's order so ``!pwd`` matches the agent's own commands: the session's
    recorded ``cd`` state first, then the configured ``TERMINAL_CWD``/backend default.
    """
    try:
        from tools.terminal_tool import _get_env_config, get_session_cwd
        return get_session_cwd(session_key) or (_get_env_config() or {}).get("cwd") or None
    except Exception:
        return None


def check_bang_approval(command: str) -> dict:
    """Run *command* through the terminal tool's approval gate.

    Reuses ``tools.terminal_tool._check_all_guards`` — exactly what ``terminal_tool()`` calls — so the
    hardline blocklist, user deny rules and the dangerous-command prompt all apply
    to user-typed bang commands too. Returns the gate's ``{"approved": bool, "message": ...}``;
    falls back to *approved* only when the gate itself cannot be imported (a broken install, not a
    policy decision).
    """
    try:
        from tools.terminal_tool import _check_all_guards
    except Exception:
        return {"approved": True, "message": None}

    # Bang commands always run locally in the CLI process, never inside a remote/sandbox backend.
    return _check_all_guards(command, "local", has_host_access=False)


def _bang_env() -> dict:
    """Environment for a bang command with Hermes-managed secrets filtered.

    The CLI process holds every provider API key; a user-typed command may still run a third-party
    script, so reuse the sanitizer ``quick_commands`` and the local terminal backend use. If that
    boundary is unavailable, let the launch fail rather than passing the CLI's full environment.
    """
    from terminal_backends.local import build_subprocess_env
    return build_subprocess_env()


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop *proc* **and** everything ``shell=True`` started under it.

    ``proc.kill()`` only reaches the shell: ``!sleep 300 | cat`` leaves its children holding the
    pipe — and the composer — until they finish on their own. The command runs in its own process
    group (POSIX ``start_new_session``), so signal the whole group: SIGTERM, then SIGKILL for
    whatever ignored it.
    """
    def _signal(sig: int) -> None:
        with suppress(Exception):
            if os.name == "posix":
                os.killpg(os.getpgid(proc.pid), sig)
            elif sig == signal.SIGTERM:
                proc.terminate()
            else:
                proc.kill()

    _signal(signal.SIGTERM)
    try:
        proc.wait(timeout=5)
        return
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        # A second Ctrl+C must not strand the group either: escalate instead of propagating.
        pass
    _signal(signal.SIGKILL)
    with suppress(Exception):
        proc.wait(timeout=5)


def _pump(proc: subprocess.Popen, emit, max_bytes: int) -> None:
    """Stream merged stdout/stderr through *emit*, redacted, showing at most *max_bytes*.

    Every line goes through the same redaction the quick commands use: a user-typed command may
    still print a secret this process holds in its environment.
    """
    from agent.redact import redact_sensitive_text

    stream = proc.stdout
    if stream is None:
        return
    shown = 0
    pending = ""      # a line longer than one read, assembled across reads
    truncated = False
    while True:
        chunk = stream.readline(_READ_CHUNK)  # returns at a newline; never buffers a huge line whole
        if not chunk:
            break
        if truncated:
            continue  # keep draining: a full pipe must not stall the command we are waiting on
        pending += chunk
        complete = chunk.endswith("\n")
        # An unfinished line counts against the cap as it grows, so `!cat` of a file with no
        # newline cannot pile up in memory before anything is shown.
        size = len(pending.encode("utf-8", errors="replace"))
        if shown + size > max_bytes:
            truncated = True
            pending = ""
            emit(f"!: output truncated at {max_bytes // 1024} KiB — the command keeps running")
            continue
        if not complete:
            continue
        line, pending = pending.rstrip("\n"), ""
        shown += size
        emit(redact_sensitive_text(line, force=True))
    if pending and not truncated:
        emit(redact_sensitive_text(pending, force=True))


def run_bang_command(command: str, *, cwd: Optional[str] = None, timeout: int = DEFAULT_TIMEOUT,
                     writer=None, max_output_bytes: int = MAX_OUTPUT_BYTES) -> int:
    """Execute *command*, streaming merged stdout/stderr through *writer* (default ``print``); return the exit code.

    Output exists only on the user's terminal — nothing is returned for insertion into history.
    """
    emit = writer or (lambda line: print(line, end="" if line.endswith("\n") else "\n"))
    run_cwd = os.path.expanduser(cwd) if cwd else None
    if run_cwd and not os.path.isdir(run_cwd):
        run_cwd = None
    try:
        from hermes_cli._subprocess_compat import windows_hide_flags
        creationflags = windows_hide_flags()
    except Exception:
        creationflags = 0
    try:
        # shell=True is intentional (matches quick_commands): the human typed this, not the model.
        # stdin is DEVNULL so an interactive `!cat` / `!git commit` fails fast at EOF instead of
        # fighting prompt_toolkit for the tty until the deadline.
        proc = subprocess.Popen(  # noqa: S602 -- the human typed this command (see comment above)
            command, shell=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", cwd=run_cwd,
            env=_bang_env(), creationflags=creationflags, start_new_session=(os.name == "posix"))
    except Exception as exc:
        emit(f"!: failed to run command: {exc}")
        return 127
    # A watchdog, not a read timeout: output is streamed on this thread, so while a command holds
    # the pipe open (`!sleep 999`, `!tail -f`) nothing here can act. Waiting for EOF first would
    # make the timeout unreachable — and the group kill below dead code.
    timed_out = threading.Event()

    def _on_deadline() -> None:
        timed_out.set()
        _kill_tree(proc)

    watchdog = threading.Timer(timeout, _on_deadline)
    watchdog.daemon = True
    watchdog.start()
    try:
        _pump(proc, emit, max_output_bytes)
        proc.wait()  # EOF normally means exit; the watchdog still bounds a child that keeps running
    except KeyboardInterrupt:
        # Ctrl+C interrupts the command, not the Hermes session.
        watchdog.cancel()
        _kill_tree(proc)
        emit("!: interrupted")
        return 130
    finally:
        watchdog.cancel()
        if proc.stdout is not None:
            with suppress(Exception):
                proc.stdout.close()
    if timed_out.is_set():
        emit(f"!: command timed out after {timeout}s")
        return 124
    return int(proc.returncode or 0)
