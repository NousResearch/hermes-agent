"""CLI entry point for the hermes-agent ACP adapter.

Loads ``~/.hermes/.env``, routes logging to stderr (stdout is reserved for ACP
JSON-RPC), and starts the ACP agent server.

Usage::

    python -m acp_adapter.entry   # or: hermes acp / hermes-acp
"""

# IMPORTANT: hermes_bootstrap must be the very first import — UTF-8 stdio
# on Windows.  No-op on POSIX.  See hermes_bootstrap.py for full rationale.
try:
    import hermes_bootstrap
except ModuleNotFoundError as exc:
    # Partial ``hermes update`` (git-reset landed, ``uv pip install -e .`` did not).
    if exc.name != "hermes_bootstrap" and not "hermes_bootstrap".startswith(f"{exc.name}."):
        raise  # the bootstrap exists but cannot load: skipping it would skip PM activation
else:
    # Stop a ``utils/``/``proxy/``/``ui/`` package in the launch cwd from shadowing Hermes modules.
    hermes_bootstrap.harden_import_path()

# `hermes-acp` runs without hermes_cli.main: repair a `hermes update` killed mid-pull here, before
# importing anything else from the checkout (a no-op under `hermes acp`, which already did).
from hermes_cli import _early_recovery

if _early_recovery.restore_interrupted_pull():
    _early_recovery.relaunch_after_restore()

import argparse
import asyncio
import logging
import os
import sys
from hermes_constants import get_hermes_home
from hermes_cli._startup_fast import project_root_str


# Liveness-probe methods outside the ACP schema. The router correctly answers JSON-RPC -32601
# (clients treat that as "agent alive"), but the dispatching supervisor task also logs
# ``"Background task failed"`` with a traceback every probe. Keep the response; silence the noise.
_BENIGN_PROBE_METHODS = frozenset({"ping", "health", "healthcheck"})


class _BenignProbeMethodFilter(logging.Filter):
    """Suppress acp 'Background task failed' tracebacks caused by unknown liveness-probe methods
    (e.g. ``ping``); every other background-task error, incl. method_not_found for non-probe
    methods, stays visible."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.getMessage() != "Background task failed" or not record.exc_info:
            return True
        # Lazy import keeps this module importable without ``agent-client-protocol``.
        try:
            from acp.exceptions import RequestError
        except ImportError:
            return True
        exc = record.exc_info[1]
        if not isinstance(exc, RequestError) or getattr(exc, "code", None) != -32601:
            return True
        data = getattr(exc, "data", None)
        return not (isinstance(data, dict) and data.get("method") in _BENIGN_PROBE_METHODS)


def _setup_logging() -> None:
    """Route all logging to stderr so stdout stays clean for ACP stdio."""
    from agent.redact import RedactingFormatter

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(RedactingFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                                            datefmt="%Y-%m-%d %H:%M:%S"))
    handler.addFilter(_BenignProbeMethodFilter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _load_env() -> None:
    """Load .env from HERMES_HOME (default ``~/.hermes``)."""
    from hermes_cli.env_loader import load_hermes_dotenv

    hermes_home = get_hermes_home()
    loaded = load_hermes_dotenv(hermes_home=hermes_home)
    log = logging.getLogger(__name__)
    for env_file in loaded or ():
        log.info("Loaded env from %s", env_file)
    if not loaded:
        log.info("No .env found at %s, using system env", hermes_home / ".env")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hermes-acp", description="Run Hermes Agent as an ACP stdio server.")
    parser.add_argument("--version", action="store_true", help="Print Hermes version and exit")
    parser.add_argument("--check", action="store_true", help="Verify ACP dependencies and adapter imports, then exit")
    parser.add_argument("--setup", action="store_true",
                        help="Run interactive Hermes provider/model setup for ACP terminal auth")
    parser.add_argument("--setup-browser", action="store_true",
                        help="Prepare PM's pinned Chromium for browser_exec.")
    parser.add_argument("--yes", "-y", action="store_true", dest="assume_yes",
                        help="Accept setup prompts.")
    return parser


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _build_parser().parse_args(argv)


def _apply_sticky_profile_home() -> bool:
    """Apply the sticky ``active_profile`` exactly as the full CLI's pre-import override does.

    The lean ACP entry bypasses ``hermes_cli.main`` (whose module-level
    ``_apply_profile_override`` normally does this), so a worker spawned with a non-default
    sticky profile would otherwise serve the wrong HERMES_HOME. Only the sticky file is
    handled here: an explicit ``-p``/``--profile`` is an unknown flag to this module's parser
    and still re-enters the full CLI. Supervisor-pinned children keep the root home.
    Returns False when the full CLI must take over (a deleted/invalid sticky profile), so its
    own profile check prints the friendly error instead of a traceback.
    """
    if "hermes_cli.main" in sys.modules:
        return True  # full CLI already applied -p/active_profile (incl. an explicit `-p default`)
    if os.environ.get("HERMES_SUPERVISED_CHILD") or os.environ.get("HERMES_S6_SUPERVISED_CHILD"):
        return True
    if any(os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}
           for name in ("HERMES_GATEWAY_EXTERNAL_SUPERVISOR", "HERMES_GATEWAY_PROFILE_PIN")):
        return True
    from pathlib import Path

    from hermes_constants import get_default_hermes_root, profile_layout_root
    home_env = os.environ.get("HERMES_HOME", "")
    if home_env and profile_layout_root(Path(home_env)) != Path(home_env):
        return True  # already pinned to a specific profile dir (<root>/profiles/<name>)
    try:
        active_path = get_default_hermes_root() / "active_profile"
        name = active_path.read_text(encoding="utf-8-sig").strip() if active_path.exists() else ""
    except (UnicodeDecodeError, OSError):
        return True  # corrupted file: same tolerance as the CLI
    if not name or name == "default":
        return True
    from hermes_cli._startup_fast import live_profile_home
    try:
        home = live_profile_home(name)
    except (OSError, ValueError):
        return False  # deleted/invalid sticky profile: let the full CLI report it cleanly
    if home is None:
        return False
    os.environ["HERMES_HOME"] = home
    return True


def _reenter_full_cli(argv):
    """Hand this invocation back to the full CLI (unknown flags, a deleted sticky profile)."""
    sys.argv = [sys.argv[0] if sys.argv else "hermes-acp", "acp", *argv]
    from hermes_cli.main import main as hermes_main

    return hermes_main()


def _print_acp_missing_hint(exc: ImportError) -> None:
    """The ACP protocol packages are missing: print the same install hint cmd_acp uses."""
    from pm import install_hint

    print("The ACP server can't start: its protocol packages are missing from this install.",
          file=sys.stderr)
    print(f"From the Hermes environment, run: {install_hint('acp')}", file=sys.stderr)
    print("Then restart Hermes.", file=sys.stderr)
    print(f"Details: {exc}", file=sys.stderr)


def _print_version() -> None:
    from hermes_cli.version_info import get_version_info

    print(get_version_info().derived_version)


def _run_check() -> None:
    import acp
    from acp_adapter.gateway_server import GatewayACPAgent

    print("Hermes ACP check OK")


def _run_setup() -> None:
    from hermes_cli.main import main as hermes_main

    old_argv = sys.argv[:]
    try:
        sys.argv = [old_argv[0] if old_argv else "hermes", "model"]
        hermes_main()
    finally:
        sys.argv = old_argv

    # Terminal auth is the first-run UX for registry installs, so offer the browser-tools
    # install here. Skip silently without a TTY.
    if not sys.stdin.isatty():
        return
    try:
        reply = input("\nInstall browser tools? Downloads the pinned "
                      "Chromium through PM. [y/N] ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return
    if reply in {"y", "yes"}:
        _run_setup_browser(assume_yes=False)


def _run_setup_browser(assume_yes: bool = False) -> int:
    """The setup command is an explicit request for PM's Chromium (browser_exec's local browser)."""
    import pm

    try:
        pm.ensure("chromium", explicit=True)
    except (pm.InstallError, OSError) as exc:
        print(f"Browser setup failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _warm_memory_provider_import(logger: logging.Logger) -> None:
    """Import ``memory.provider``'s module + numpy (no provider instance) before the ACP threads start."""
    from plugins.memory import import_memory_provider_module

    if not import_memory_provider_module():
        logger.debug("memory provider not warmed (none configured or import failed; agent init reports that)")


def main(argv: list[str] | None = None) -> None:
    """Entry point: load env, configure logging, run the ACP agent.

    ``hermes-acp`` (argv is None) stays on this module's lean path for flag-free and
    ACP-only invocations: re-entering ``hermes_cli.main`` there would pay the full CLI
    import chain on every ACP worker spawn, before ``initialize`` can even be answered.
    Flags this module does not parse (``-p``/``--profile``, ``--safe-mode``, ...) still
    re-enter the full CLI, whose flag handling is unchanged. The ``hermes acp`` CLI path
    already arrived through ``cmd_acp`` and passes explicit flags.
    """
    if argv is None:
        argv = sys.argv[1:]
        _, unknown = _build_parser().parse_known_args(argv)
        if unknown and "hermes_cli.main" not in sys.modules:
            return _reenter_full_cli(argv)
    args = _parse_args(argv)
    for flag, action in (("version", _print_version), ("check", _run_check), ("setup", _run_setup)):
        if getattr(args, flag):
            return action()
    if args.setup_browser:
        if rc := _run_setup_browser(assume_yes=args.assume_yes):
            sys.exit(rc)
        return

    # The full CLI applies -p/active_profile before any home-reading import; the lean path
    # must do the same before _load_env and the background agent construction read HERMES_HOME.
    if not _apply_sticky_profile_home():
        return _reenter_full_cli(argv)
    _setup_logging()
    _load_env()

    logger = logging.getLogger(__name__)
    logger.info("Starting hermes-agent ACP adapter")

    # Ensure the project root is on sys.path so ``from run_agent import AIAgent`` works
    project_root = project_root_str()
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # One TLS authority: trust the OS store before any outbound call (bare
    # requests/urllib included) resolves a CA bundle — see agent/ssl_verify.py.
    # This console script bypasses hermes_cli.main, which does the same.
    from agent.ssl_verify import install_truststore

    install_truststore()

    try:
        import acp
    except ImportError as exc:
        _print_acp_missing_hint(exc)
        sys.exit(1)
    from .lazy_agent import LazyACPAgent

    # The real GatewayACPAgent (heavy import chain + construction) is built on LazyACPAgent's
    # single background thread — including the Windows memory-provider/numpy warm-up as that
    # thread's first step, so no native-extension import can race the ACP threads (#58083).
    # ``initialize`` is answered immediately from the shim; every later method awaits the real
    # agent and delegates. MCP discovery and execution belong to the gateway daemon; this
    # process is a viewer.
    agent = LazyACPAgent()

    async def serve():
        # MCP and execution belong to the daemon. Close only this viewer, while
        # its event loop is still alive, including on protocol/transport errors.
        try:
            await acp.run_agent(agent, use_unstable_protocol=True)
        finally:
            await agent.aclose()

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        logger.info("Shutting down (KeyboardInterrupt)")
    except Exception:
        logger.exception("ACP agent crashed")
        sys.exit(1)
    # No ended_at stamp here: sessions are daemon-owned and may have other viewers or queued work.
    # The owner ends an ACP session when its last viewer detaches with an idle FIFO, and at gateway
    # stop (gateway/session_acp_lifecycle.py, #118216).


if __name__ == "__main__":
    main()
