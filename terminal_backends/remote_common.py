"""Helpers shared by the non-local terminal backends (docker, ssh, cloud SDKs)."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import shlex
import subprocess
import threading
import time
from typing import Callable, Iterable

from agent import secret_scope
from terminal_backends.environment_session_env import _SHELL_ENV_NAME_RE
from terminal_backends.local_env_policy import (
    _is_hermes_internal_secret, _is_provider_env_blocklisted, _plugin_terminal_env_strip_folded)
from hermes_cli import profile_env

logger = logging.getLogger(__name__)


def load_hermes_env_vars() -> dict[str, str]:
    """``~/.hermes/.env`` values, or ``{}`` — a broken .env must not fail command execution."""
    try:
        from hermes_cli.config import load_env
        return load_env() or {}
    except Exception:
        return {}


def resolve_passthrough_env(explicit_forward: Iterable[str] = (),
                            hermes_env_loader: Callable[[], dict[str, str]] = load_hermes_env_vars,
                            ) -> tuple[dict[str, str], set[str]]:
    """Values to forward into a remote shell plus the scoped names that must be unset there.

    Implicit passthrough (skill ``required_environment_variables`` + ``terminal.env_passthrough``)
    is filtered through the Hermes provider-credential blocklist and the dynamic internal-secret
    check; ``explicit_forward`` entries (docker_forward_env) are an operator opt-in that bypasses
    both. Each value is the routed profile's secret when multiplex is active; a name the active
    scope lacks is returned in the unset set so a shared sandbox cannot leak another profile's
    value.
    """
    passthrough_keys: set[str] = set()
    resolve_passthrough_value = None
    multiplex_active = False
    try:
        from terminal_backends.env_passthrough import get_all_passthrough, resolve_passthrough_value
        multiplex_active = secret_scope.is_multiplex_active()
        passthrough_keys = set(get_all_passthrough())
    except Exception:
        pass
    implicit_forward = {k for k in passthrough_keys if not _is_hermes_internal_secret(k)}
    explicit = set(explicit_forward)
    forward_keys = explicit | {
        k for k in implicit_forward if not _is_provider_env_blocklisted(k)}
    # A plugin-declared credential name never rides implicit passthrough, as on the local terminal.
    # It stays a scoped name with no value: under multiplex it is unset like one the routed profile
    # lacks, so the remote shell's own (or an earlier profile's) value cannot answer for it.
    strip = _plugin_terminal_env_strip_folded()
    withheld = {k for k in forward_keys - explicit if k.upper() in strip}
    hermes_env = hermes_env_loader() if forward_keys - withheld else {}
    exec_env: dict[str, str] = {}
    unset_names: set[str] = set()
    for key in sorted(forward_keys):
        value = None
        if key not in withheld:
            value = os.getenv(key) or hermes_env.get(key)
            if resolve_passthrough_value is not None:
                value = resolve_passthrough_value(key, value)
        if value is not None:
            exec_env[key] = value
        elif multiplex_active and not profile_env.is_global_env(key) and _SHELL_ENV_NAME_RE.fullmatch(key):
            unset_names.add(key)
    return exec_env, unset_names


def prepend_unset(cmd_string: str, names: Iterable[str]) -> str:
    """Prefix ``cmd_string`` with ``unset`` of the profile-scoped names the remote shell must not see."""
    names = sorted(names)
    if not names:
        return cmd_string
    return f"unset {' '.join(shlex.quote(n) for n in names)} 2>/dev/null || true\n{cmd_string}"


def client_env_with(values: dict[str, str]) -> dict[str, str] | None:
    """Env for the docker/ssh CLIENT subprocess: forwarded values travel here (owner-readable
    /proc/*/environ) while the argv carries names only; ``None`` = inherit when nothing to add."""
    return {**os.environ, **values} if values else None


def run_capture(cmd: list[str], *, timeout: float, check: bool = False, env: dict | None = None,
                ) -> subprocess.CompletedProcess:
    """``subprocess.run`` with the backend-standard capture settings: text mode with utf-8/replace
    decoding and stdin closed (DEVNULL) so a CLI that unexpectedly prompts cannot hang the agent."""
    return subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout, check=check, stdin=subprocess.DEVNULL, env=env)


def ssh_connect_timeout(target_args: list[str], default: int) -> tuple[list[str], int]:
    """``(-o ConnectTimeout options, seconds)`` for ``[-p N] [-i K] user@host``. An ``-o`` beats the
    user's ssh config, so a ``ConnectTimeout`` set there gets none from us; otherwise *default*, jump hosts
    included: a dead server must fail fast. ``ssh -G`` only resolves the config, it does not connect."""
    try:
        out = run_capture(["ssh", "-G", *target_args], timeout=10).stdout or ""
    except (OSError, subprocess.SubprocessError):
        out = ""
    configured = dict(line.partition(" ")[::2] for line in out.splitlines()).get("connecttimeout", "")
    if configured.isdigit():
        return [], int(configured) or 120  # 0: no limit of ssh's own
    return ["-o", f"ConnectTimeout={default}"], default


# --- Commands for an SSH remote's LOGIN shell ---
# sshd hands every command string to the user's login shell, which reads its rc files first: an
# ``echo`` there (config.fish, .zshenv, .tcshrc) prints ahead of the command's own output, and fish
# and tcsh/csh do not parse POSIX quoting the same way (fish treats ``\\`` inside ``'…'``, tcsh
# refuses a newline inside quotes). So every POSIX script travels as one line that any login shell
# hands to ``sh``/``bash`` unchanged, with its stdout bracketed by marker lines.
EXEC_OUT_BEGIN = "__HERMES_SSH_OUT_BEGIN__"
EXEC_OUT_END = "__HERMES_SSH_OUT_END__"

_PRINTF_B_ESCAPES = {
    "\\": "\\\\",
    "\n": "\\n",
    "\r": "\\0015",
    "!": "\\0041",
    '"': "\\0042",
    "$": "\\0044",
    "'": "\\0047",
    "`": "\\0140",
}
_PRINTF_B_ESCAPE_RE = re.compile(r"[\\\n\r!\"$'`]")


def login_shell_quote(value: str) -> str:
    """Quote for the login shell sshd invokes. fish treats ``\\`` inside ``'…'``; POSIX does not, so
    close the quote and escape outside it so both decode identically."""
    return "'" + re.sub(r"['\\]", lambda m: "'\\''" if m.group(0) == "'" else "'\\\\'", str(value)) + "'"


def posix_exec_command(script: str, *, runner: str = "sh -c", frame: str = "both") -> str:
    """The one line sshd hands the login shell to run POSIX ``script`` under ``runner``.

    The script travels with ``\\`` and newline escaped and ``printf %b`` restores it byte for byte.
    ``frame="both"`` runs it in a subshell between ``EXEC_OUT_BEGIN``/``EXEC_OUT_END`` lines (read
    back with ``unframe_exec_output``) and exits with its status; ``"begin"`` only prints the begin
    line first, for a streamed reader that drops what precedes it; ``"none"`` adds nothing. The begin
    line is preceded by a newline, so a startup banner without one cannot join it."""
    body = {
        "both": (f"printf '\\n%s\\n' {EXEC_OUT_BEGIN}\n(\n{script}\n)\n__hrc=$?\n"
                 f"printf '\\n%s\\n' {EXEC_OUT_END}\nexit $__hrc"),
        "begin": f"printf '\\n%s\\n' {EXEC_OUT_BEGIN}\n{script}",
        "none": script,
    }[frame]
    # Escape characters that break single-quoted login shells (\n, \r, ', and ! for tcsh/csh history)
    # or trip macOS /bin/sh's (Bash 3.2) outer double-quoted "$(...)" lexer (", $, `), keeping the
    # printf %b argument one unbroken '...' word so quoted {...} literals are never brace-expanded.
    encoded = _PRINTF_B_ESCAPE_RE.sub(lambda m: _PRINTF_B_ESCAPES[m.group(0)], body)
    return f"{runner} " + login_shell_quote(f"eval \"$(printf %b '{encoded}')\"")


def unframe_exec_output(stdout: str) -> str:
    """The framed script's stdout; unframed text (a Windows remote, a killed script) is returned as is.
    With ``RequestTTY force`` in the user's ssh config every line ends in ``\\r\\n``."""
    for eol in ("\n", "\r\n"):
        begin = f"\n{EXEC_OUT_BEGIN}{eol}"
        start = stdout.find(begin)
        body = start + len(begin)
        end = stdout.rfind(f"{eol}{EXEC_OUT_END}{eol}")
        if start >= 0 and end >= body:
            return stdout[body:end]
    return stdout


_BEGIN_LINE_RE = re.compile(rf"\n{EXEC_OUT_BEGIN}\r?\n".encode())
_MARKER_SCAN_LIMIT = 256 * 1024


def copy_after_begin_marker(read_chunk: Callable[[], bytes], write: Callable[[bytes], object]) -> None:
    """Copy a ``frame="begin"`` stream, dropping everything up to and including its begin line
    (the login shell's startup output, ssh's own notices). A stream that never shows the line
    within ``_MARKER_SCAN_LIMIT`` bytes (the script never started) is copied whole, so whatever
    the remote said still reaches the reader."""
    pending = b""
    started = False
    while chunk := read_chunk():
        if not started:
            pending += chunk
            begin = _BEGIN_LINE_RE.search(pending)
            if begin is None and len(pending) <= _MARKER_SCAN_LIMIT:
                continue
            chunk = pending[begin.end():] if begin else pending
            pending, started = b"", True
        write(chunk)
    if pending:
        write(pending)


def bash_argv(cmd_string: str, login: bool = False) -> list[str]:
    """``bash [-l] -c <cmd>`` argv tail used by every spawn-per-call backend."""
    return ["bash", "-l", "-c", cmd_string] if login else ["bash", "-c", cmd_string]


# The shell that runs a command must not carry the command's text in its argv: ``pkill -f 'sleep 9'``
# matches the wrapper ``bash -c "pkill -f 'sleep 9'; …"`` too and SIGTERMs it mid-command (no output,
# rc -15), and ``pgrep -f`` reports the wrapper as a phantom match. Backends with an env channel carry
# the text in this variable instead; the shell unsets it before running it, so nothing inherits it. A shell
# that never received it (a wrapper or startup file cleared the environment) fails instead of running nothing.
COMMAND_ENV_VAR = "HERMES_RUN_COMMAND"
_EVAL_COMMAND_ENV = f'eval "unset {COMMAND_ENV_VAR}; ${{{COMMAND_ENV_VAR}?was cleared before the command could run}}"'


def bash_env_argv(login: bool = False) -> list[str]:
    """``bash [-l] -c`` argv tail that runs the command held in ``COMMAND_ENV_VAR``."""
    return bash_argv(_EVAL_COMMAND_ENV, login)


# Killing the local client of a spawn-per-call backend (``ssh``, ``docker exec``) does not signal
# the command it started on the other side: sshd sends nothing to a session without a pty and moby
# leaves the exec'd process alone, so a timed-out or interrupted command kept running there. The
# remote shell records its PID; the kill runs on the far side over a separate connection.
# A kill can land before the shell has recorded its PID (the session is still starting). The kill
# first leaves a ``.stop`` marker, then reads the PID; the shell first records its PID, then checks
# the marker. Whichever runs second sees the other's write, so either the kill finds the PID or the
# shell exits before running the command. The command runs in a subshell so the record is removed
# even when it sets its own EXIT trap or ``exec``s; a killed tree leaves the removal to the kill.
def record_exec_group(cmd_string: str, pidfile: str) -> str:
    """``cmd_string`` wrapped to record its shell's PID in ``pidfile`` for :func:`exec_group_kill_script`."""
    q = shlex.quote(pidfile)
    return (f"{{ echo $$ > {q}; }} 2>/dev/null\n"
            f"if [ -e {q}.stop ]; then rm -f {q} {q}.stop; exit 130; fi\n(\n{cmd_string}\n)\n"
            f"__hermes_exec_rc=$?\nrm -f {q}\nexit $__hermes_exec_rc")


def exec_group_kill_script(pidfile: str) -> str:
    """Bash script that kills the process group :func:`record_exec_group` recorded in ``pidfile``
    (``ps`` resolves the group when the shell is not its leader; otherwise the PID's own group, then
    the PID alone): TERM, up to 1s grace, then KILL. A hard exit uses the same TERM first: the kill
    runs in its own session on the far side, so this host exiting does not cut its grace, and on an
    MSYS2 / Git Bash host only TERM ends native grandchildren (``cmd.exe`` → ``ping.exe``): a SIGKILL
    removes the Cygwin stub that would stop them, and their Windows parent chain does not follow
    the MSYS tree, so ``taskkill /T`` from the shell cannot reach them either."""
    q = shlex.quote(pidfile)
    return (f': 2>/dev/null > {q}.stop; p=$(cat {q} 2>/dev/null); [ -n "$p" ] || exit 0; rm -f {q} {q}.stop; '
            'g=$(ps -o pgid= -p "$p" 2>/dev/null | tr -d " "); t=-${g:-$p}; '
            'kill -TERM -- "$t" 2>/dev/null || { t=$p; kill -TERM "$t" 2>/dev/null; } || exit 0; '
            'for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 -- "$t" 2>/dev/null || exit 0; sleep 0.1; done; '
            'kill -KILL -- "$t" 2>/dev/null; exit 0')


# Bound on one remote kill round trip (the script's own TERM grace is 1s). Enforced by a reaper,
# never by the caller: see launch_remote_kill.
REMOTE_KILL_TIMEOUT_S = 5.0


def launch_remote_kill(argv: list[str], *, timeout: float = REMOTE_KILL_TIMEOUT_S,
                       label: str = "remote-kill", env: dict[str, str] | None = None) -> subprocess.Popen | None:
    """Start ``argv`` (a kill that runs on the far side: ``ssh … bash -c``, ``docker exec …``) and
    return at once. ``_kill_process`` runs inside the timeout path of ``_wait_for_process``, under
    the ``run_bounded_sync`` backstop that allows only ``_EXECUTE_WAIT_BOUND_GRACE_S`` past the
    command's timeout, and ``kill_live_foreground_processes`` calls it once per live command on exit
    paths, so a kill that waited for its round trip made timeouts late and serialized shutdown.
    A daemon thread reaps the client and kills it after ``timeout`` so a dead link cannot leave it
    behind; its own session lets it finish if this host exits first. ``env``: the client's
    environment (``None`` inherits this process's)."""
    try:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
                                # its own session lets the kill land if this host hard-exits first
                                # detached-spawn: ok — bounded by the reaper thread below
                                start_new_session=True)
    except (OSError, subprocess.SubprocessError) as e:
        logger.debug("%s could not start: %s", label, e)
        return None

    def _reap() -> None:
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            logger.debug("%s did not finish within %.1fs; abandoning it", label, timeout)
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                proc.wait(timeout=1)

    threading.Thread(target=_reap, name=f"hermes-{label}", daemon=True).start()
    return proc


def wait_remote_kills(procs: Iterable[subprocess.Popen], budget: float = REMOTE_KILL_TIMEOUT_S) -> None:
    """Wait, at most ``budget`` seconds in total, for kills from :func:`launch_remote_kill` to end.
    For a teardown that is about to close the transport those kills travel over (ssh ``-O exit``)."""
    deadline = time.monotonic() + budget
    for proc in procs:
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))


def ensure_lazy_dep(extra: str) -> None:
    """Lazy-install an optional SDK's pm extra (idempotent). Install failures
    surface as ``ImportError``."""
    import pm

    try:
        pm.ensure_import(extra)
    except Exception as e:
        raise ImportError(str(e))
