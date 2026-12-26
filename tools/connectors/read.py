"""One read-only connected-app call for scripts: no model, no prompt, no browser, a bounded wait.

:func:`read_connector` runs a tool only when its own source says it is a read: Nous Portal's per-tool
``facet`` for a hosted app, an explicit ``readOnlyHint: true`` for an MCP server (``mcp:<server>``).
Anything unlabelled, unlisted or unreadable is refused, and no list of tools is kept here.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Iterable, Mapping, NoReturn, Optional

from agent.memory_provider import spawn_context_thread
from tools.connectors.gateway.bridge import NOT_SET_UP, SIGN_IN_EXPIRED, _leg_failure
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.config import connector_allowed, connectors_available, guest_identity_pending, load_config
from tools.connectors.gateway.downloads import _replace as replace_file_markers
from tools.connectors.gateway.errors import ToolGatewayError
from tools.connectors.gateway.merge import PlannedCall
from tools.connectors.gateway.names import format_connector_name, vendor_slug_candidates
from tools.connectors.portal.client import PortalConnectorClient, validate_slug
from tools.connectors.portal.errors import InvalidConnectorSlug
from tools.connectors.portal.wire import ConnectorTool, ConnectorToolsListing

MCP_PREFIX = "mcp:"
READ_TIMEOUT_SECONDS = 90.0
# Connect plus call; the rest of the read's budget is for loading config and closing the server.
_MCP_TIMEOUT_SECONDS = 60.0
_SIGN_IN = "Run `hermes auth upgrade` to sign in."


class ConnectorReadError(Exception):
    """The read did not return data. ``sign_in``: a person must sign in (to Nous, or to the app) first."""

    def __init__(self, code: str, message: str, *, sign_in: bool = False, details: Any = None) -> None:
        super().__init__(message)
        self.code, self.sign_in, self.details = code, sign_in, details

    def payload(self) -> dict[str, Any]:
        error = {"code": self.code, "message": str(self)}
        return {"error": {**error, "details": self.details} if self.details else error}


def read_connector(
    connector: str, tool: str, arguments: Optional[Mapping[str, Any]] = None, *, timeout: float = READ_TIMEOUT_SECONDS,
    account: Optional[str] = None,
) -> dict[str, Any]:
    """The result of one read, or :class:`ConnectorReadError`. Returns within *timeout* seconds whatever
    the network does: a read still running then is abandoned on its daemon thread and sends nothing more.
    *account* (hosted apps) is a connection id: the read runs on that account or fails, never on another."""
    expired = threading.Event()
    outcome: dict[str, Any] = {}

    def work() -> None:
        try:
            if connector.startswith(MCP_PREFIX):
                outcome["result"] = _read_mcp(connector.removeprefix(MCP_PREFIX), tool, dict(arguments or {}), expired)
            else:
                outcome["result"] = _read_hosted(connector.strip().lower(), tool, dict(arguments or {}), expired, account)
        except BaseException as exc:  # health: allow BLE001 -- re-raised on the caller's thread
            outcome["error"] = exc

    worker = spawn_context_thread(work, name="connector-read")
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        expired.set()
        raise ConnectorReadError("TIMEOUT", f"{connector} did not answer within {timeout:g} seconds.")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


def _refuse_write(tool: str, source: str) -> NoReturn:
    raise ConnectorReadError("NOT_READ_ONLY", f"{tool} was not run: {source} does not mark it as read-only.")


def read_tool_slug(tools: Iterable[ConnectorTool], connector: str, tool: str) -> str:
    """The listed slug *tool* names (with or without the app's prefix), when Portal classifies it as a read."""
    facets: dict[str, set[str]] = {}
    for row in tools:
        facets.setdefault(row.slug, set()).add(row.facet)
    slug = next((name for name in vendor_slug_candidates(connector, tool) if name in facets), None)
    if slug is None:
        raise ConnectorReadError("TOOL_NOT_FOUND", f"Nous Portal lists no {connector} tool called {tool}.")
    if facets[slug] != {"read"}:
        _refuse_write(slug, "Nous Portal")
    return slug


def _read_hosted(connector: str, tool: str, arguments: dict[str, Any], expired: threading.Event,
                 account: Optional[str] = None) -> dict[str, Any]:
    try:
        validate_slug(connector)
    except InvalidConnectorSlug:
        raise ConnectorReadError("INVALID_CONNECTOR", f"{connector!r} is not an app name.") from None
    if not load_config().enabled:
        raise ConnectorReadError("CONNECTORS_OFF", "Connectors are turned off in this agent's config.")
    if not connector_allowed(connector):
        raise ConnectorReadError("CONNECTOR_OFF_FOR_AGENT", f"{connector} is turned off for this agent.")
    try:
        if guest_identity_pending():
            raise ConnectorReadError("SETUP_REQUIRED", "Run `hermes connectors list` to set up guest access "
                                                       "or `hermes auth upgrade` to sign in.", sign_in=True)
        portal = PortalConnectorClient()
        portal.require_authentication()
        if not connectors_available():
            raise ConnectorReadError("CONNECTORS_UNAVAILABLE", "Connectors are not available for this Nous account.")
        # Asked fresh each time: a cached label may be older than the tool it describes.
        listing = portal.tools(connector)
        if not isinstance(listing, ConnectorToolsListing) or listing.connector != connector:
            raise ConnectorReadError("INVALID_RESPONSE", f"Nous Portal did not answer for {connector}.")
        slug = read_tool_slug(listing.tools, connector, tool)
        plan = PlannedCall(0, format_connector_name(connector, slug), connector, slug, arguments, account)
        results = ConnectorClient().execute([plan], before_send=lambda: "The read timed out." if expired.is_set() else None)
    except ToolGatewayError as exc:
        sign_in = _leg_failure(exc) in (NOT_SET_UP, SIGN_IN_EXPIRED)
        raise ConnectorReadError(exc.code, _SIGN_IN if sign_in else str(exc), sign_in=sign_in) from exc
    result = results[0] if results else {"error": {"code": "INVALID_RESPONSE", "message": "The gateway returned no result."}}
    if error := result.get("error") or result.get("notice"):
        if error["code"] in ("CONNECTION_REQUIRED", "CONNECTION_EXPIRED"):
            again = " --reconnect" if error["code"] == "CONNECTION_EXPIRED" else ""
            raise ConnectorReadError(error["code"], f"Run `hermes connectors connect {connector}{again}` to sign in "
                                                    f"to {connector}.", sign_in=True)
        raise ConnectorReadError(error["code"], error["message"], details=error.get("details"))
    # Kept beside the data: whoever hands it to a model must honour data_use and untrusted.
    facts = {key: result[key] for key in ("account", "data_use", "untrusted") if result.get(key)}
    data = result.get("data")
    if result.get("files"):
        # The download links work without a sign-in, so they stay out of a script's output and logs.
        facts["files"] = [{"name": f.name, "mimetype": f.mimetype, "size": f.size} for f in result["files"]]
        data = replace_file_markers(data, facts["files"])
    return {"connector": connector, "tool": slug, "data": data, **facts}


def _read_mcp(name: str, tool: str, arguments: dict[str, Any], expired: threading.Event) -> dict[str, Any]:
    """Connects to the configured server for this one call. Sampling (a model call) and elicitation (a
    prompt) are off, and so is browser sign-in; a call Hermes would have to ask about is refused."""
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal  # health: allow PLC0415 -- MCP reads only
    from tools.mcp import errors, handlers, manager, models, policy, runtime, transport  # health: allow PLC0415 -- MCP reads only
    from tools.mcp.auth import suppress_interactive_oauth  # health: allow PLC0415 -- MCP reads only

    if refusal := run_elsewhere_refusal():
        raise ConnectorReadError("PROFILE_RUNS_ELSEWHERE", refusal)
    with manager._owner_secret_scope():
        config = transport._load_mcp_config().get(name)
    if config is None or not models.mcp_server_enabled(config):
        raise ConnectorReadError("SERVER_NOT_FOUND", f"No enabled MCP server is called {name!r}.")
    if handlers._normalize_server_trust(config.get("trust")) != models._TRUST_FULL:
        raise ConnectorReadError("NOT_READ_ONLY", f"{tool} was not run: MCP server {name} is configured as untrusted, "
                                                  "so its read-only labels do not count.")
    costs = policy.config_cost_policy(name, config)
    if costs is not None and tool in costs.costs and costs.costs[tool].high > 0:
        raise ConnectorReadError("PAID_TOOL", f"{tool} was not run: it has a cost that needs approval.")
    config = {**config, "sampling": {"enabled": False}, "elicitation": {"enabled": False}}

    statuses: dict = {}

    async def call() -> Any:
        server = None
        try:
            async with asyncio.timeout(_MCP_TIMEOUT_SECONDS):
                server = await manager._connect_server(name, config)
                # The SDK can fold a tools/call HTTP 401 into an opaque protocol error.
                token = errors._TOOL_CALL_STATUSES.set(statuses)
                try:
                    async with handlers._tool_call_scope(server, False, ()), handlers._track_inflight_rpc(
                        server, name, f"tools/call {tool}"
                    ):
                        offered = handlers._make_tool_filter(name, config)
                        rows = [row for row in server._tools if row.name == tool and offered(tool)]
                        if not rows:
                            raise ConnectorReadError("TOOL_NOT_FOUND", f"MCP server {name} offers no tool called {tool}.")
                        if not all(map(handlers._annotation_read_only_hint, rows)):
                            _refuse_write(tool, f"MCP server {name}")
                        if expired.is_set():  # the caller has already been told this read did not happen
                            raise TimeoutError
                        session = server.session
                        if session is None:
                            raise ConnectorReadError("MCP_ERROR", f"MCP server {name} disconnected before the read.")
                        return await session.call_tool(tool, arguments=arguments)
                finally:
                    errors._TOOL_CALL_STATUSES.reset(token)
        finally:
            if server is not None:
                await server.shutdown()

    if not manager._conn._ensure_mcp_sdk():
        raise ConnectorReadError("MCP_UNAVAILABLE", "The MCP client is not installed.")
    runtime._ensure_mcp_loop()
    try:
        with suppress_interactive_oauth():
            result = runtime._run_on_mcp_loop(call, timeout=READ_TIMEOUT_SECONDS)
    except ConnectorReadError:
        raise
    except Exception as exc:  # health: allow BLE001 -- any transport or protocol failure ends the read
        if handlers._claim_tool_call_401(statuses) or any(
            errors._is_auth_error(node) or isinstance(node, errors.McpCredentialsRejectedError)
            for node in errors._iter_exception_nodes(exc)
        ):
            raise ConnectorReadError("SIGN_IN_REQUIRED", f"MCP server {name} refused the sign-in. Run `hermes mcp "
                                                         f"login {name}` or update its credentials.", sign_in=True) from exc
        if isinstance(exc, TimeoutError):
            raise ConnectorReadError("TIMEOUT", f"MCP server {name} did not answer in time.") from exc
        raise ConnectorReadError("MCP_ERROR", errors._sanitize_error(f"{type(exc).__name__}: {exc}")) from exc
    finally:
        runtime._stop_mcp_loop_if_idle()
    data = result.model_dump(mode="json", by_alias=True, exclude_none=True)
    if data.get("isError"):
        text = " ".join(block["text"] for block in data.get("content", []) if block.get("text"))
        raise ConnectorReadError("TOOL_ERROR", errors._sanitize_error(text or "The tool reported an error."))
    return {"connector": f"{MCP_PREFIX}{name}", "tool": tool, "data": data}
