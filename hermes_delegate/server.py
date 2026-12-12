"""FastMCP wiring and the ``main()`` entry point for ``hermes-delegate``.

Run: ``python -m hermes_delegate [--url URL] [--token-env NAME] [--allow-insecure]
[--allow-agent-host HOST] [-v]`` (or the ``hermes-delegate`` console script).

stdio is the MCP transport, so **stdout belongs to the protocol**: every log line goes to stderr.
The bootstrap, exit codes and logger setup follow ``agent/transports/hermes_tools_mcp_server.py``,
the repo's other stdio MCP server.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Any, Optional

from . import SERVER_NAME, __version__
from .client import (
    DEFAULT_MAX_RESULT_CHARS,
    DEFAULT_URL,
    A2AClient,
    DelegateError,
    redact,
    resolve_allow_agent_hosts,
    resolve_endpoint,
    resolve_token,
)
from .tools import TOOL_SPECS, DelegateTools

logger = logging.getLogger("hermes_delegate")

INSTRUCTIONS = (
    "Delegate work to Hermes agents running on a local Hermes gateway.\n\n"
    "Start with hermes_agents to see which agents are available. Then use hermes_delegate to send "
    "one agent a task and get its answer back. Hermes agents differ from simple chat: they run "
    "tools (shell, files, browser, web search, sub-agents) on the gateway host, so they can "
    "inspect a system, run tests or change files — delegate that kind of work here instead of "
    "trying to do it in this conversation.\n\n"
    "Long jobs: if hermes_delegate comes back with state 'working', the work continues inside "
    "Hermes. Poll with hermes_task rather than sending the task again. If it comes back with "
    "'input-required', the agent asked a question: answer with hermes_reply.\n\n"
    "Sessions: passing `session` (or keep=true) keeps a conversation alive across tasks. The "
    "session handle is what carries Hermes's context — this MCP connection is not the session, so "
    "pass the handle back explicitly. Always keep the request_id returned by hermes_delegate: "
    "retrying with the same request_id is safe and will not run the task twice."
)


def _redaction_filter(secrets: tuple[str, ...]) -> logging.Filter:
    """Scrub the bearer token out of every log record (nothing may print it, ever)."""

    class _Redact(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            try:
                message = record.getMessage()
            except (TypeError, ValueError):  # malformed %-args: nothing to scrub, keep the record
                return True
            scrubbed = redact(message, secrets)
            if scrubbed != message:
                record.msg, record.args = scrubbed, ()
            return True

    return _Redact()


def _install_redaction(secrets: tuple[str, ...]) -> None:
    """Scrub the token from every log line, including records propagated from child loggers.

    A filter on the root *logger* is not applied to propagated records, so it also goes on each
    root *handler* — which is where the records are finally formatted.
    """
    if not secrets:
        return
    scrub = _redaction_filter(secrets)
    root = logging.getLogger()
    root.addFilter(scrub)
    for handler in root.handlers:
        handler.addFilter(scrub)


def _server_class() -> Any:
    """FastMCP under whichever name the installed ``mcp`` SDK uses.

    mcp 2.0 renamed ``mcp.server.fastmcp.FastMCP`` to ``mcp.server.MCPServer`` (same surface);
    both names resolve here so the server works on either release.
    """
    try:
        import mcp.server as server_module
    except ImportError as exc:  # pragma: no cover - install hint
        raise ImportError(f"the hermes-delegate MCP server requires the 'mcp' package: {exc}") from exc
    if cls := getattr(server_module, "MCPServer", None):  # mcp >= 2.0
        return cls
    import mcp.server.fastmcp as fastmcp_module  # mcp 1.x
    for attr in ("FastMCP", "MCPServer"):
        if cls := getattr(fastmcp_module, attr, None):
            return cls
    raise ImportError("the installed 'mcp' package exposes neither MCPServer nor FastMCP")


def _pin_version(mcp: Any) -> None:
    """Report ``serverInfo.version`` as this bridge's version, not the mcp SDK's release.

    ``FastMCP`` (1.x) has no ``version`` argument and leaves ``serverInfo.version`` to the SDK, so
    the low-level server it wraps is set directly. Best-effort: a future SDK may not expose it.
    """
    inner = getattr(mcp, "_mcp_server", None)
    if inner is not None and not getattr(inner, "version", None):
        try:
            inner.version = __version__
        except (AttributeError, TypeError):  # pragma: no cover - read-only in some release
            pass


def _annotation(read_only: bool) -> Any:
    if not read_only:
        return None
    try:
        from mcp.types import ToolAnnotations
    except ImportError:  # pragma: no cover - very old SDK
        return None
    return ToolAnnotations(readOnlyHint=True)


def build_server(client: Optional[A2AClient] = None, **client_kwargs: Any) -> Any:
    """Create the MCP server with the delegate tools attached."""
    tools = DelegateTools(client or A2AClient(**client_kwargs))
    mcp = _server_class()(SERVER_NAME, instructions=INSTRUCTIONS)
    _pin_version(mcp)
    for name, method, description, read_only in TOOL_SPECS:
        fn = getattr(tools, method)
        try:
            mcp.add_tool(fn, name=name, description=description, annotations=_annotation(read_only))
        except TypeError:  # older SDK: no annotations kwarg
            mcp.add_tool(fn, name=name, description=description)
    logger.info("hermes-delegate %s: registered %d tools", __version__, len(TOOL_SPECS))
    return mcp


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="hermes-delegate",
        description="Stdio MCP server that delegates work to Hermes agents over A2A.",
    )
    parser.add_argument("--url", default=None,
                        help="A2A endpoint of the Hermes gateway (default: $HERMES_DELEGATE_A2A_URL, "
                             "else http://127.0.0.1:$A2A_PORT when the gateway sets one, else "
                             f"{DEFAULT_URL}).")
    parser.add_argument("--token-env", default="HERMES_DELEGATE_TOKEN", metavar="NAME",
                        help="Env var holding the bearer token (default: HERMES_DELEGATE_TOKEN). "
                             "The token is never accepted as a flag value.")
    parser.add_argument("--allow-insecure", action="store_true",
                        help="Allow plain http:// to a non-loopback host (the token would cross the "
                             "network in the clear).")
    parser.add_argument("--allow-agent-host", action="append", default=[], metavar="HOST",
                        dest="allow_agent_hosts",
                        help="Also allow served-agent URLs on HOST or HOST:PORT, on top of the "
                             "configured A2A origin. Agent URLs are followed only when they stay on "
                             "this endpoint; repeat the flag per host "
                             "(env: HERMES_DELEGATE_ALLOW_AGENT_HOSTS).")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="Seconds per HTTP round-trip to the gateway (default: 60, clamped to "
                             "the remaining budget of the tool call, ~55s in total).")
    parser.add_argument("--max-result-chars", type=int, default=DEFAULT_MAX_RESULT_CHARS,
                        help=f"Truncate tool results past this many characters "
                             f"(default: {DEFAULT_MAX_RESULT_CHARS}).")
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging on stderr.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point for ``python -m hermes_delegate``."""
    args = _parse_args(list(argv if argv is not None else sys.argv[1:]))
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        stream=sys.stderr,  # MCP owns stdout
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # Keep Hermes' own banners off stdout (the MCP wire).
    os.environ.setdefault("HERMES_QUIET", "1")
    os.environ.setdefault("HERMES_REDACT_SECRETS", "true")

    url = (args.url or "").strip() or resolve_endpoint()
    token = resolve_token(args.token_env)
    _install_redaction((token,) if token else ())
    if not token:
        logger.info("no token in $%s — only a loopback gateway in no-token mode will accept this "
                    "connection", args.token_env)

    try:
        client = A2AClient(base_url=url, token=token, allow_insecure=args.allow_insecure,
                           timeout=args.timeout, max_result_chars=args.max_result_chars,
                           allow_agent_hosts=tuple(args.allow_agent_hosts) + resolve_allow_agent_hosts())
    except DelegateError as exc:
        sys.stderr.write(f"hermes-delegate: {exc}\n")
        return 2

    if client.allow_agent_hosts:
        logger.info("hermes-delegate: agent URLs may also reach %s",
                    ", ".join(client.allow_agent_hosts))

    logger.info("hermes-delegate %s: A2A endpoint %s (token: %s)", __version__, client.base_url,
                "set" if token else "none")
    try:
        server = build_server(client)
    except ImportError as exc:
        sys.stderr.write(f"hermes-delegate cannot start: {exc}\n")
        return 2
    try:
        server.run()  # stdio transport, the default — the client spawned us on it
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # pragma: no cover - transport-level crash
        logger.exception("hermes-delegate crashed")
        sys.stderr.write(f"hermes-delegate error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via __main__.py / subprocess
    raise SystemExit(main())
