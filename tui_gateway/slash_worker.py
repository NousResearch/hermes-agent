"""Persistent slash-command worker — one HermesCLI per TUI session.

Protocol: reads JSON lines from stdin {id, command}, writes {id, ok, output|error} to stdout.
"""

# Stop a ``utils/`` (or ``proxy/``, ``ui/``) package in the launch directory from shadowing Hermes's own
# top-level modules: this worker is spawned as ``-m tui_gateway.slash_worker`` with the user's CWD, so
# ``import cli`` would otherwise resolve ``utils`` to a colliding local package and crash the child in a
# retry loop. ``hermes_bootstrap`` lives at the repo root (no collision risk), so importing it first is safe.
# ``hermes_bootstrap`` lives at the repo root, so importing it is safe before the guard runs (its name won't
# collide with a user package), and it owns the canonical path-hardening logic shared with the other entry
# points — #51693 added the guard to ``entry.py``/``acp_adapter/entry.py`` but missed this child.
import hermes_bootstrap

hermes_bootstrap.harden_import_path()

import argparse
import contextlib
from collections.abc import Mapping, MutableMapping
from typing import Any
import io
import json
import logging
import os
import sys
import threading
import time
from typing import TYPE_CHECKING

from tui_gateway._stdin_recovery import handle_spurious_eof

if TYPE_CHECKING:
    from cli import HermesCLI

logger = logging.getLogger(__name__)


_in_flight = threading.Event()  # set while a command executes (the legacy watchdog's grace)


def _start_legacy_parent_watchdog(parent_pid: int, *, poll_s: float = 2.0, grace_s: float = 5.0) -> None:
    """Keep the old death guard for a worker launched by a pre-update gateway.

    A gateway started before the owned-child change still runs its old code. That code starts this
    (updated) worker with a plain Popen and ``--parent-pid`` and never registers it with an
    owner-death supervisor. If that gateway dies while the worker is inside a command, stdin EOF is
    never read and nothing stops the worker. The watchdog compares the kernel's live ppid with the
    pid passed at spawn, so a reused pid can never pass for the parent. An in-flight command gets
    ``grace_s`` to finish. POSIX only: Windows never reparents, so the check could not fire there.
    Current gateways don't pass ``--parent-pid`` (spawn_owned covers the worker), so it never starts.
    """
    if not parent_pid or os.name != "posix":
        return

    def _loop():
        while os.getppid() == parent_pid:
            time.sleep(poll_s)
        deadline = time.monotonic() + grace_s
        while _in_flight.is_set() and time.monotonic() < deadline:
            time.sleep(0.05)
        from hermes_cli.observability.shared_metrics_process import flush_before_hard_exit
        flush_before_hard_exit()  # os._exit skips the opt-in metrics runtimes' atexit flush (bounded)
        os._exit(0)

    # health: allow HX012 -- the loop reads getppid(), flushes the opt-in metrics and calls os._exit
    threading.Thread(target=_loop, daemon=True, name="slash-legacy-parent-watchdog").start()


def _prepare_slash_worker_runtime() -> None:
    """Start bounded MCP discovery before HermesCLI snapshots tools: each slash_worker child is its
    own process — the parent ``hermes serve`` discovery thread does not populate this registry.

    See #61891.
    """
    from hermes_cli.mcp_startup import start_background_mcp_discovery, wait_for_mcp_discovery
    start_background_mcp_discovery(logger=logger, thread_name="slash-worker-mcp-discovery")
    wait_for_mcp_discovery()


def _slash_base(command: str) -> str:
    cmd = (command or "").strip()
    cmd = cmd.removeprefix("/")
    return (cmd.split(maxsplit=1)[0] if cmd else "").lower()


class SkillSlashRefused(RuntimeError):
    """Skill slash parks the prompt on ``_pending_input``; this worker has no reader."""

    def __init__(self, base: str):
        self.base = base
        super().__init__(f"skill command refused before process: /{base}")


def _refuse_skill_slash(command: str) -> None:
    """Refuse a skill command before ``process_command`` prints the loading banner.

    A scan failure here is not a miss the parent already handled: only a positive
    hit is refused, so a broken skill index does not block ``/status``.
    """
    base = _slash_base(command)
    if not base:
        return
    try:
        from cli import get_skill_commands
        commands = get_skill_commands()
    except Exception:
        return
    if f"/{base}" in commands:
        raise SkillSlashRefused(base)


def _run(cli: "HermesCLI", command: str) -> str:
    """Run one command; return its captured, ANSI-stripped output.

    A command like /prompt or /blueprint parks the composed text on the one-shot
    ``_pending_agent_seed`` for the interactive REPL loop (cli.py) — but this
    worker has no REPL, so the seed is harvested here onto ``cli._harvested_seed``
    and routed back to the gateway, which sends it as the next turn (#107800).
    """
    import cli as cli_mod
    from rich.console import Console

    cli._harvested_seed = ""  # one-shot: a fresh run never re-sends a stale seed
    cmd = (command or "").strip()
    if not cmd:
        return ""
    _refuse_skill_slash(cmd)
    buf = io.StringIO()
    # Rich Console captures its file handle at construction, so redirect_stdout won't affect it; swap
    # the console's file so self.console.print() is captured. cli._cprint is likewise redirected.
    cli.console = Console(file=buf, force_terminal=True, width=120)
    old = getattr(cli_mod, "_cprint", None)
    cli_mod_any: Any = cli_mod
    if old is not None:
        cli_mod_any._cprint = lambda text, *, raw="": print(text)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            cli.process_command(cmd if cmd.startswith("/") else f"/{cmd}")
    finally:
        if old is not None:
            cli_mod_any._cprint = old
    # Desktop chat bubbles render plain text, not ANSI. A command that emits Rich color (e.g. /journey
    # under the gateway's inherited COLORTERM) would leak raw escapes; strip at this single choke point.
    from utils.text import strip_ansi
    output = strip_ansi(buf.getvalue().rstrip())
    cli._harvested_seed, cli._pending_agent_seed = getattr(cli, "_pending_agent_seed", None) or "", None
    return output


def _sw_log(reason: str) -> None:
    print(f"[slash-worker] {reason}", file=sys.stderr, flush=True)


def _reply(**fields) -> None:
    sys.stdout.write(json.dumps(fields) + "\n")
    sys.stdout.flush()


def _pin_session_cwd(session_cwd: str) -> None:
    """Re-pin the session's project after the ``cli`` import (below). ``import cli`` runs
    ``load_hermes_dotenv`` -> ``_reapply_terminal_config_bridge`` -> ``apply_terminal_config_to_env``,
    which with an explicit ``terminal.cwd`` in config.yaml REWRITES ``TERMINAL_CWD`` — clobbering
    the spawn pin this process was launched with, so the stdio MCP children it parents would
    resolve every session to the configured cwd instead of the session's project (#151827 port,
    review finding 7). Both halves are load-bearing: ``resolve_agent_cwd`` reads the session
    ContextVar before ``TERMINAL_CWD`` on the worker's main thread (commands), while the MCP
    loop/discovery threads cannot see ContextVars and read the restored env var.

    The pin alone is not enough: the clobberers fire AGAIN after it — MCP discovery's dotenv
    reload in ``_prepare_slash_worker_runtime``, and terminal_tool's once-per-process launcher
    bridge — so the wrapper below guards the ONE seam they all funnel through."""
    if not session_cwd:
        return
    global _PINNED_SESSION_CWD
    os.environ["TERMINAL_CWD"] = session_cwd
    _PINNED_SESSION_CWD = session_cwd
    from agent.runtime_cwd import set_session_cwd
    set_session_cwd(session_cwd)
    _keep_pin_through_terminal_bridges()


_PINNED_SESSION_CWD: str = ""


def _keep_pin_through_terminal_bridges() -> None:
    """Keep the session's ``TERMINAL_CWD`` pin alive across every later terminal-config bridge
    call. ``apply_terminal_config_to_env`` is the single shared bridge — the dotenv reload's
    re-assert, terminal_tool's launcher bridge and the TUI/dashboard launchers all funnel
    through it, and all its consumers late-import the module attribute — so wrapping it here
    re-asserts the pin after every one of them instead of chasing clobber sites. The bridge
    still writes its other ``terminal.*`` keys; only ``cwd`` is re-asserted (this process was
    explicitly launched for one session's project). The re-assert reads the module-level pin,
    so a later ``_pin_session_cwd`` call (not a production shape: session cwd moves restart
    this process) retargets the existing wrapper instead of leaving it re-asserting the old
    project."""
    import functools

    import hermes_cli.config as config_mod
    real_bridge = config_mod.apply_terminal_config_to_env
    if getattr(real_bridge, "_keeps_session_cwd_pin", False):
        return

    @functools.wraps(real_bridge)
    def _bridge_keeps_pin(*, env: MutableMapping[str, str] | None = None,
                          config: Mapping[str, Any] | None = None,
                          override: bool | None = None):
        try:
            return real_bridge(env=env, config=config, override=override)
        finally:
            # In a finally: a bridge that writes the env and then raises must not leak the clobber.
            if _PINNED_SESSION_CWD and os.environ.get("TERMINAL_CWD") != _PINNED_SESSION_CWD:
                os.environ["TERMINAL_CWD"] = _PINNED_SESSION_CWD

    _bridge_keeps_pin._keeps_session_cwd_pin = True  # ty: ignore[unresolved-attribute]  # marker attr on the wrapped function
    config_mod.apply_terminal_config_to_env = _bridge_keeps_pin  # ty: ignore[invalid-assignment]  # signature-identical guard wrapper; ty cannot see through functools.wraps


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--session-key", required=True)
    p.add_argument("--session-cwd", default="")
    p.add_argument("--model", default="")
    p.add_argument("--provider", default="")
    p.add_argument("--base-url", default="")
    # Passed only by a gateway started before the owned-child update (see the legacy watchdog).
    p.add_argument("--parent-pid", type=int, default=0, help=argparse.SUPPRESS)
    args = p.parse_args()
    os.environ["HERMES_SESSION_KEY"] = args.session_key
    os.environ["HERMES_INTERACTIVE"] = "1"
    # Before the heavy cli import, so a legacy parent dying during startup is still noticed.
    _start_legacy_parent_watchdog(args.parent_pid)
    # Import cli ahead of MCP discovery: importing it loads ~/.hermes/.env and sets HERMES_QUIET,
    # which MCP ``${VAR}`` interpolation in the runtime prep depends on. The import also re-applies
    # the terminal config, so the session project must be re-pinned right after it.
    from cli import HermesCLI
    _pin_session_cwd(args.session_cwd)
    _prepare_slash_worker_runtime()

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        # --provider pins the CLI to the parent agent's resolved provider (a MoA session's virtual
        # "moa" provider included). Without it HermesCLI re-resolves from config and dispatches the
        # MoA preset NAME to the configured real provider (#57283).
        cli = HermesCLI(model=args.model or None, provider=args.provider or None,
                        compact=True, resume=args.session_key, verbose=False)
    if args.base_url:  # a seed, not launch policy: HermesCLI seeds the default provider's model.base_url (#141953)
        cli.base_url = args.base_url
    cli._slash_metrics_surface = None  # the TUI/Desktop client already counted the typed command
    cli.is_slash_worker = True
    # Spurious stdin-EOF recovery (same shared-file-description O_NONBLOCK issue as the gateway entry
    # point — any child inheriting fd 0 can flip the flag).
    _sw_recovery_times: list[float] = []
    while True:
        raw = sys.stdin.readline()
        if not raw:
            if not handle_spurious_eof(_sw_recovery_times, _sw_log):
                break
            continue
        line = raw.strip()
        if not line:
            continue
        _in_flight.set()
        rid = None
        try:
            req = json.loads(line)
            rid = req.get("id")
            output = _run(cli, req.get("command", ""))
            _reply(id=rid, ok=True, output=output, seed=getattr(cli, "_harvested_seed", "") or "")
        except Exception as e:
            _reply(id=rid, ok=False, error=str(e))
        finally:
            _in_flight.clear()
            # Workers persist for the TUI session: release allocator pages at the command boundary like
            # other long-lived gateway processes (trim_memory's shared cooldown coalesces nearby activity).
            try:
                from hermes_cli.mem_trim import trim_memory
                trim_memory(reason="slash worker command completion")
            except Exception as exc:
                # debug, not warning — a persistent failure would repeat every command.
                logger.debug("slash worker memory trim failed: %s: %s", type(exc).__name__, exc)


if __name__ == "__main__":
    main()
