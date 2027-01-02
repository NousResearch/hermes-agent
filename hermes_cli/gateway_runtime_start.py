"""One detached-process primitive; callers must first prove owner/service absence."""
from __future__ import annotations

from functools import partial
import importlib
import os
from pathlib import Path
import subprocess
import sys

from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER, KANBAN_ENV_KEYS
from hermes_cli._subprocess_compat import (
    _WINDOWS_GATEWAY_BREAKAWAY_ENV,
    windows_detach_popen_kwargs,
)
from hermes_cli.gateway_launchd_runtime import GatewayJob, start_gateway_job
from hermes_cli.gateway_runtime_service import RuntimeStartError, remaining
from hermes_cli._startup_fast import project_root_str


def _noop_reap_in_background(_proc: subprocess.Popen) -> None:
    """Pre-update fallback: detached child stays unreaped until this process exits/restarts."""


# v0.23.6 processes cache hermes_cli._subprocess_compat at boot before reap_in_background existed.
reap_in_background = getattr(
    importlib.import_module("hermes_cli._subprocess_compat"),
    "reap_in_background",
    _noop_reap_in_background,
)


# A detached gateway claiming any of these believes the service launched it: it skips the
# supervised-gateway conflict guard and races the unit (#73480).
SUPERVISOR_MARKER_ENV = (
    # A terminal's shell under a systemd service (gnome-terminal-server, a user unit) carries these; the
    # unmanaged daemon would then identify as "systemd" and maintenance would refuse it as supervised.
    "INVOCATION_ID", "JOURNAL_STREAM",
    # Same for any process below a launchd/--external-supervisor gateway (its agents' tools, scripts they
    # run): the daemon would identify as "launchd", never arm --idle-exit, and outlive every client.
    # HERMES_S6_SUPERVISED_CHILD stays: without it `gateway run` in an s6 container redirects to s6.
    "XPC_SERVICE_NAME", "LAUNCHD_SOCKET", "HERMES_LAUNCHD_LABEL",
    "HERMES_GATEWAY_EXTERNAL_SUPERVISOR", "HERMES_SUPERVISED_CHILD",
    # systemd's notify socket and watchdog name the unit's main process: the daemon would feed them.
    "NOTIFY_SOCKET", "WATCHDOG_USEC", "WATCHDOG_PID",
)


_KANBAN_PINS = (
    *KANBAN_ENV_KEYS, "HERMES_KANBAN_WORKSPACE", "HERMES_KANBAN_BRANCH", "HERMES_KANBAN_CLAIM_TTL_SECONDS",
    "HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_BOARD",
)


# One launch's policy and pins, never the shared daemon's: hook consent would become daemon-lifetime
# auto-approval for messaging/cron, and a Kanban worker's or terminal's pins would retarget every later
# session's board, cwd and source. The behaviour values main's CLI read per process (ephemeral prompt,
# prefill file, provider request, project plugins) ride each session's ``client_env`` instead
# (agent.session_client_env); an operator-started gateway keeps its own environment.
DAEMON_STRIPPED_ENV = (
    "HERMES_PROFILE", "HERMES_YOLO_MODE", "HERMES_IGNORE_RULES", "HERMES_SAFE_MODE",
    "HERMES_IGNORE_USER_CONFIG", "HERMES_ACCEPT_HOOKS", "HERMES_SESSION_SOURCE", "TERMINAL_CWD",
    *_KANBAN_PINS, "HERMES_TENANT", "HERMES_SESSION_SOURCE_EXPLICIT", "HERMES_TURN_AUTHOR",
    # Human-presence/one-shot markers: inherited, every messaging/cron turn would read as attended or -q.
    "HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_CRON_SCRIPT",
    # Inherited, a cron script's own `hermes -z` would read as started by the turn (or delegate) that started
    # the daemon. The delegate marker also fences Kanban writes: strip it only while the board pins above go too.
    "HERMES_TURN_LINEAGE", "HERMES_DELEGATED_CHILD_CONTEXT",
    "HERMES_EPHEMERAL_SYSTEM_PROMPT", "HERMES_PREFILL_MESSAGES_FILE", "HERMES_INFERENCE_PROVIDER",
    "HERMES_ENABLE_PROJECT_PLUGINS", "HERMES_TUI_CLIENT_ENV", "HERMES_SERVE_HEADLESS", *SUPERVISOR_MARKER_ENV,
)


def clear_gateway_worker_context() -> None:
    """A detached gateway serves independent sessions after the launching worker exits."""
    for key in (*_KANBAN_PINS, "HERMES_KANBAN_WORKTREE", DELEGATED_CHILD_ENV_MARKER):
        os.environ.pop(key, None)
    if os.environ.get("HERMES_SESSION_SOURCE") == "kanban":
        del os.environ["HERMES_SESSION_SOURCE"]


def strip_supervisor_markers(env: dict) -> dict:
    """Drop :data:`SUPERVISOR_MARKER_ENV` and process-private flags from a detached gateway's env, in place."""
    from terminal_backends.local_env_policy import GATEWAY_PROFILE_PIN_ENV, strip_supervised_process_identity
    strip_supervised_process_identity(env)  # preserves profile pin; drops HERMES_SERVE_HEADLESS + supervisor identity
    if env.get("INVOCATION_ID"):
        # A `gateway run` under INVOCATION_ID skips the sticky active_profile (_under_gateway_supervisor):
        # without the pin a default respawn (no --profile) would boot the active named profile instead.
        env[GATEWAY_PROFILE_PIN_ENV] = "1"
    for key in SUPERVISOR_MARKER_ENV:
        env.pop(key, None)
    return env


# The daemon would inherit an elevated client's token, and no normal window can reach it (gateway_elevated).
# Installing the task is not offered: registered through the UAC hand-off it can start the gateway
# elevated too (#152218).
CLIENT_ELEVATED_REMEDY = (
    "Hermes is running as administrator, and a gateway it started would run as administrator too, "
    "which locks every normal Hermes window out of it. Start Hermes from a normal (non-administrator) window")


def _daemon_python(root: Path, home: Path) -> str:
    """The interpreter an auto-started daemon of *home* runs on.

    PM's committed Python tool when this install has a dependency environment for it to load --
    never the invoking client's interpreter: a client shim on pre-PM Python must not decide the
    daemon's ABI (its dependency generation, linked SQLite and logging all follow this
    interpreter). get_python_path() falls back to sys.executable when the store records no Python.

    The client's own interpreter in the two cases where the bare store Python would exit with
    nothing to import. A launcher that named an install state (HERMES_INSTALL_STATE_DIR, inherited
    by the child) chose this interpreter itself: under it bootstrap selects no recorded
    environment. And an install with nothing committed under the daemon's home has no environment
    to select: a checkout that runs on its own environment, on a computer whose tool store records
    a Python.
    """
    from hermes_cli.gateway import get_python_path
    pm_env = importlib.import_module("pm.environments")
    if pm_env.named_install_state_dir() is not None:
        return sys.executable
    try:
        committed_under = getattr(pm_env, "committed_venv_under", None)
        if committed_under is not None:
            venv = committed_under(root, home)
        else:
            # v0.23.6 processes cache pm.environments at boot before committed_venv_under existed.
            from hermes_constants import get_default_hermes_root
            state = get_default_hermes_root(home=home) / "installs" / pm_env.install_key(root)
            venv = pm_env._read_recorded_venv(state) or pm_env.payload_venv(root)
        if venv is None:
            return sys.executable
    except (OSError, RuntimeError):
        pass  # a record that cannot be read: the daemon's own start reports it with its remedy
    return get_python_path()


#: What makes a ``gateway run`` an on-demand one: no console output, and it ends by itself once idle. The
#: update's restart of such a gateway (``gateway._gateway_run_args_for_profile``) keeps both.
ON_DEMAND_RUN_FLAGS = ("--quiet", "--idle-exit")
#: An on-demand gateway the dashboard's session relay starts: sessions only (``gateway.run_sessions_only``).
SESSIONS_ONLY_RUN_FLAG = "--sessions-only"


def unmanaged_run_flags(*, idle_exit: bool, sessions_only: bool = False, force: bool = False) -> list[str]:
    """The ``gateway run`` flags of a detached daemon a client starts (host-independent)."""
    return [*(on_demand_run_flags(sessions_only) if idle_exit else ON_DEMAND_RUN_FLAGS[:1]), *(["--force"] if force else [])]


def on_demand_run_flags(sessions_only: bool = False) -> tuple[str, ...]:
    """An on-demand ``gateway run``'s flags; a sessions-only one keeps that mode across restarts too."""
    return (*ON_DEMAND_RUN_FLAGS, *((SESSIONS_ONLY_RUN_FLAG,) if sessions_only else ()))


def spawn_unmanaged_gateway(profile_home: Path, *, deadline: float, idle_exit: bool = False,
                            force: bool = False, sessions_only: bool = False) -> subprocess.Popen | GatewayJob:
    """Request a daemon, not readiness. Refuse Windows no-breakaway fallback.

    No --replace, persistence, login changes, elevation, shell, or inherited stdio.
    The gateway runtime's own exclusive ownership fence arbitrates racing starts.
    ``idle_exit``: the daemon ends itself once idle (a chat/TUI/cron client's own start; never
    Desktop's ``gateway ensure``, which keeps its attached gateway for the app's lifetime).
    ``force``: a ``gateway restart --force --detach`` replacement keeps the ``--force`` its old owner
    needed (a named profile under a multiplexer), or it exits on the run-side guard.
    ``sessions_only``: with ``idle_exit``, the daemon starts no messaging platform and no cron ticker
    (the dashboard's session relay; ``gateway.run_sessions_only``).
    """
    from hermes_dir_acl import TOKEN_ELEVATION_TYPE_DEFAULT, process_elevation_type, process_is_elevated
    # Only a split (UAC) token has a normal twin to lock out. With none (UAC off, the built-in
    # Administrator) every window of this user is elevated and attaches to this gateway.
    if process_is_elevated() and process_elevation_type() != TOKEN_ELEVATION_TYPE_DEFAULT:
        raise RuntimeStartError("client_elevated", detail=CLIENT_ELEVATED_REMEDY)
    home = profile_home.resolve()
    root = Path(project_root_str())
    # A root home is only pinned by an explicit selector: without one the child's
    # _apply_profile_override follows the sticky active_profile and boots the wrong
    # profile's daemon. A <root>/profiles/<name> home is already trusted as-is.
    selector = [] if home.parent.name == "profiles" else ["--profile", "default"]
    command = [_daemon_python(root, home), "-m", "hermes_cli.main", *selector, "gateway", "run",
               *unmanaged_run_flags(idle_exit=idle_exit, sessions_only=sessions_only, force=force)]
    # The target profile's own secrets, never the launching client's: a `hermes -p work` client's
    # dotenv would otherwise become the default daemon's frozen launch env (host_gateway_child_env).
    from terminal_backends.local import gateway_child_env
    env = gateway_child_env(home, base=dict(os.environ))
    if sys.platform == "win32":
        from hermes_cli.gateway_windows import windowless_gateway_restart_spec
        command, _, overlay = windowless_gateway_restart_spec(command)
        if not overlay:
            raise RuntimeStartError("windows_interpreter_unavailable")
        env.update(overlay)
        env[_WINDOWS_GATEWAY_BREAKAWAY_ENV] = "1"
    env.update(HERMES_HOME=str(home), HERMES_GATEWAY_DETACHED="1", PYTHONIOENCODING="utf-8")
    # Profile selection is the explicit home, not the invoking client's display
    # name. Launch-only approval/context/config flags ride the launching session's frozen
    # policy, not the shared daemon or every later session.
    from gateway.session_context import _VAR_MAP  # the launching turn's session identity, too
    from terminal_backends.local_env_policy import carry_gateway_profile_pin
    carry_gateway_profile_pin(env)  # the supervisor markers go; the daemon's tools keep their pin
    for key in (*DAEMON_STRIPPED_ENV, *_VAR_MAP):
        env.pop(key, None)
    remaining(deadline)
    logs = home / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":  # LAN access must outlive the app that asked for the gateway
        if job := start_gateway_job(command, env=env, cwd=root, log_path=logs / "gateway-stdio.log",
                                    deadline=deadline):
            return job
    try:
        output = (logs / "gateway-stdio.log").open("ab", buffering=0)
    except OSError as exc:
        raise RuntimeStartError("stdio_log_unavailable", detail=os_refusal(exc)) from exc
    with output:
        remaining(deadline)  # a spent deadline is the caller's "deadline", not a refusal
        try:
            child = subprocess.Popen(command, cwd=root, env=env, close_fds=True,
                                     stdin=subprocess.DEVNULL, stdout=output, stderr=output,
                                     # detached-spawn: ok — a gateway daemon launch must outlive its launcher
                                     **windows_detach_popen_kwargs())
        except OSError as exc:
            # Only CreateProcess's own refusal is the job's verdict.
            reason = "windows_breakaway_unavailable" if sys.platform == "win32" else "spawn_failed"
            raise RuntimeStartError(reason, detail=os_refusal(exc)) from exc
    # The caller only polls the daemon while it starts. A dashboard or attached client can outlive
    # an idle-exit daemon, which would then stay a zombie of that client.
    reap_in_background(child)
    return child


def os_refusal(exc: OSError) -> str | None:
    """The OS's own code and message (``WinError 5: Access is denied``), never the filename: it can
    name a profile home."""
    winerror = getattr(exc, "winerror", None)
    code = f"WinError {winerror}" if winerror is not None else (
        f"errno {exc.errno}" if exc.errno is not None else None)
    return ": ".join(part for part in (code, exc.strerror) if part) or None


def start_detached_replacement(profile_home: Path, *, force: bool = False) -> int:
    """``gateway restart --detach`` with no service: start the stopped owner's replacement the way
    ``gateway ensure`` starts an absent one. In the foreground, the restarting client (Desktop's
    bounded, piped call) would itself become the long-lived gateway it only meant to restart."""
    import time
    try:
        spawn_unmanaged_gateway(profile_home, deadline=time.monotonic() + 30, force=force)
    except RuntimeStartError as exc:
        print(f"✗ Could not start the gateway in the background: {exc}"
              + (f". {exc.detail}" if exc.detail else ""), file=sys.stderr)
        return 1
    except TimeoutError:  # spawn_unmanaged_gateway leaves a spent budget to its caller (ensure's "deadline")
        print("✗ Could not start the gateway in the background: deadline", file=sys.stderr)
        return 1
    print("✓ Started the gateway in the background")
    return 0


def stdio_log_path(profile_home: Path) -> Path:
    return profile_home / "logs" / "gateway-stdio.log"


def stdio_log_size(profile_home: Path) -> int:
    """Where this launch's output will start in the append-only stdio log."""
    try:
        return stdio_log_path(profile_home).stat().st_size
    except OSError:
        return 0


_BANNER_PREFIXES = ("┌", "│", "├", "└")
_TAIL_LINES = 15
_TAIL_BYTES = 64 * 1024


def startup_failure_report(profile_home: Path, offset: int, status: int, pid: int | None = None) -> str:
    """What a client prints when the gateway it started died before serving: the exit status, the
    redacted tail of THIS launch's stdio (the traceback lives there, written before logging is up and
    before the detached-stdio redactor is installed) and the command that shows the whole log."""
    path = stdio_log_path(profile_home)
    try:
        with path.open("rb") as log:
            log.seek(max(offset, path.stat().st_size - _TAIL_BYTES))
            text = log.read().decode("utf-8", errors="replace")
    except OSError:
        text = ""
    from agent.redact import redact_sensitive_text
    from agent.redaction.cut import hidden_head  # health: allow PLC0415 -- lazy like the redact import above
    lines = [line.rstrip() for line in text.splitlines()
             if line.strip() and not line.lstrip().startswith(_BANNER_PREFIXES)][-_TAIL_LINES:]
    if not lines:
        # A clean refusal (config/credential verdict, exit 78) is logged, not printed: the runtime
        # status file names it.
        from gateway.status import read_runtime_status
        status_file = read_runtime_status(profile_home / "gateway_state.json") or {}
        if status_file.get("exit_reason") and pid is not None and status_file.get("pid") == pid:
            lines = [hidden_head(str(status_file["exit_reason"]), 2000,
                                 partial(redact_sensitive_text, force=True, redact_url_credentials=True))]
            path = profile_home / "logs" / "gateway.log"
    tail = redact_sensitive_text("\n".join(lines), force=True, redact_url_credentials=True)
    see = f'type "{path}"' if sys.platform == "win32" else f"tail -n 200 '{path}'"
    body = "\n".join("  " + line for line in tail.splitlines()) if tail else "  (it wrote no output)"
    return f"the gateway exited with status {status} before it could serve:\n{body}\nFull log: {see}"
