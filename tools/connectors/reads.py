"""One read-only connected-app call for scripts: ``hermes connectors call`` and execute_code's
``hermes_tools.connector_call``.

Read-only is never the caller's say-so. An MCP tool passes only when the server declared
``readOnlyHint: true`` for it and the server is not ``trust: untrusted`` (the same classification the
MCP client uses to decide a call is safe to replay). Hosted tools carry no such hint, so a hosted tool
passes only when it is in ``read_allowlist.READ_ALLOWLIST`` AND the Portal tools listing still marks it
``facet: read``. Anything else is refused.

Failures come in three classes so a watcher script can tell "this check is broken, fix the sign-in"
from "this call can never work" from "try again later"; the CLI maps them to exit statuses 3, 2, 1.
The call runs under whatever profile scope is bound when it runs: the CLI's ``HERMES_HOME``, or the
execute_code cell's turn scope, so it always uses that profile's connector identity and MCP config.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from typing import Any, Callable, Mapping, Optional, TypedDict, Unpack

from approval.context import unattended_call
from hermes_cli.nous_billing import BillingLookupFailure
from tools.connectors.gateway import config as gateway_config
from tools.connectors.gateway.bridge import gateway_auth_code
from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, ToolGatewayError
from tools.connectors.gateway.names import format_connector_name, vendor_slug_candidates
from tools.connectors.portal import client as portal_client
from tools.connectors.portal import tools_cache
from tools.connectors.portal.errors import InvalidConnectorSlug
from tools.connectors.read_allowlist import READ_ALLOWLIST
from tools.connectors.read_request import ACCOUNT_ARGUMENT, CONNECTION_ARGUMENT, ConnectorReadError, Failure, ReadRequest, error_payload, raise_failure
from tools.context import CallIds
from tools.mcp import manager as mcp_manager
from tools.mcp.policy import READ_ONLY_REFUSED, read_only_call
from tools.mcp.stderr_cause import BARE_TOOL_ERROR, StderrMark, logged_cause, stderr_mark
from tools.registry import registry

__all__ = ["connector_read", "hosted_is_read", "rpc_read"]

_SIGN_IN = "Run `hermes auth upgrade` to sign in to Nous Portal."


class ReadIdentity(TypedDict, total=False):
    """The caller's call ids a read passes on to the tool pipeline (:class:`CallIds`)."""

    task_id: Optional[str]
    session_id: Optional[str]
    turn_id: Optional[str]
    conversation_id: Optional[str]


def connector_read(request: ReadRequest, *, connect_mcp: bool = False, attended: bool = False,
                   cell_active: Optional[Callable[[], bool]] = None, **identity: Unpack[ReadIdentity]) -> dict[str, Any]:
    """Run one read; ``{"response": ..., "account"?: ...}`` or :class:`ConnectorReadError`.

    ``connect_mcp`` starts the named MCP server first (a one-shot CLI process has none running);
    ``identity`` is the caller's call ids (task_id, session_id, turn_id, conversation_id).
    ``attended``: the read is part of a chat turn (execute_code), so whatever would ask before an ordinary call
    asks there. Otherwise (a command, a watch) every such question is refused, wherever the caller runs.
    ``cell_active``: whether the execute_code cell that made the read is still running; an MCP read approved
    after it ended is neither sent nor charged."""
    with nullcontext() if attended else unattended_call():
        return _read(request, connect_mcp=connect_mcp, cell_active=cell_active, identity=identity)


def _read(request: ReadRequest, *, connect_mcp: bool, cell_active: Optional[Callable[[], bool]],
          identity: ReadIdentity) -> dict[str, Any]:
    if request.mcp:
        # Over the connect and discovery too: nothing this read makes the server ask for reaches a model.
        with read_only_call(request.app, cell_active=cell_active):
            return _mcp_read(request, connect=connect_mcp, identity=identity)
    return _hosted_read(request, identity=identity)


# ---- hosted (Nous Portal) connectors --------------------------------------------------------

# Codes the user fixes by signing in or connecting the account; a watcher reports them as broken.
_SIGN_IN_CODES = frozenset({"CONNECTION_REQUIRED", "CONNECTION_EXPIRED", "ALIAS_UNKNOWN"})
# The profile's Nous Portal sign-in itself failed: fixed by signing in again, not by reconnecting the app.
_PORTAL_SIGN_IN_CODES = frozenset({"SIGN_IN_EXPIRED", "NOT_SET_UP"})
# Codes no retry fixes: the call itself is wrong.
_REFUSED_CODES = frozenset({"TOOL_NOT_FOUND", "ALIAS_REQUIRED", "INVALID_ARGUMENTS", "TOOL_NOT_ALLOWED",
                            "CONNECTOR_OFF_FOR_AGENT"})


def _hosted_read(request: ReadRequest, *, identity: ReadIdentity) -> dict[str, Any]:

    if not gateway_config.load_config().enabled:
        raise_failure(Failure.refused, "Hosted connectors are turned off (tools.connectors.enabled is false).")
    # A read never creates the identity a first connect would: no identity means not signed in.
    app = request.app.lower()
    # The per-agent switch (hermes connectors disable APP) refuses here too, before any Portal I/O.
    if not gateway_config.connector_allowed(app):
        raise_failure(Failure.refused, f"The {app} app is turned off for this agent.")
    if gateway_config.guest_identity_pending():
        raise_failure(Failure.not_signed_in, f"Hosted connectors are not set up for this profile. {_SIGN_IN}")
    availability = gateway_config.connectors_availability()
    if availability.lookup_failure is BillingLookupFailure.RETRYABLE:
        # The account lookup failed (outage, timeout): that says nothing about the sign-in.
        raise_failure(Failure.failed, "Could not check this profile's Nous Portal account; try again later.")
    if not availability.available:
        raise_failure(Failure.not_signed_in, f"Hosted connectors are not set up for this profile. {_SIGN_IN}")
    slug = _hosted_read_slug(app, request.tool)
    arguments = {k: v for k, v in request.arguments.items() if k not in (ACCOUNT_ARGUMENT, CONNECTION_ARGUMENT)}
    if request.connection_id:
        # By id, never by name: the gateway resolves an id only to that owned account (a name would win
        # over it, so none is sent), and a retry re-resolves the same id.
        arguments[CONNECTION_ARGUMENT] = request.connection_id
    elif request.account:
        arguments[ACCOUNT_ARGUMENT] = request.account
    value, blocked = _dispatch(format_connector_name(app, slug), arguments, identity, vendor_slug=slug)
    error = value.get("error")
    if blocked:
        raise_failure(Failure.refused, str(error or "The call was blocked."))
    if isinstance(error, Mapping):
        code = str(error.get("code") or "")
        message = str(error.get("message") or code or "The connector call failed.")
        if code in _PORTAL_SIGN_IN_CODES:
            raise_failure(Failure.not_signed_in, f"{message} {_SIGN_IN}")
        if code in _SIGN_IN_CODES:
            alias = f" --alias {request.account}" if request.account else ""
            repair = " --reconnect" if code == "CONNECTION_EXPIRED" else ""
            raise_failure(Failure.not_signed_in, f"{message} Fix it: hermes connectors connect {app}{alias}{repair}")
        raise_failure(Failure.refused if code in _REFUSED_CODES else Failure.failed, message)
    if error is not None:
        raise_failure(Failure.failed, str(error))
    if "response" not in value:
        raise_failure(Failure.failed, f"{app} {slug} gave no response (a plugin hook may have replaced its result).")
    result: dict[str, Any] = {"response": value["response"]}
    if value.get("account"):
        result["account"] = value["account"]
    return result


def hosted_is_read(app: str, tool: str) -> bool:
    """Whether a hosted tool passes the same read rule ``hermes connectors call`` applies."""
    try:
        _hosted_read_slug(app, tool)
    except ConnectorReadError:
        return False
    return True


def _hosted_read_slug(app: str, tool: str) -> str:
    """The vendor slug of ``tool`` when it is allow-listed and the Portal listing marks it read."""

    try:
        # Revalidated on every read (a conditional request: 304 when unchanged), so a tool the Portal
        # stopped marking read is refused now, not after the 24 h listing cache expires.
        listing = tools_cache.read_tools(app, client=portal_client.PortalConnectorClient(), refresh=True)
    except InvalidConnectorSlug:
        raise_failure(Failure.refused, f"{app!r} is not a connector name.")
    except GatewayAuthError as exc:
        if exc.retryable:
            # The sign-in's refresh failed for a reason that may pass (outage): not a broken sign-in.
            raise_failure(Failure.failed, "Could not refresh this profile's Nous Portal sign-in; try again later.")
        if gateway_auth_code(exc) in _PORTAL_SIGN_IN_CODES:
            raise_failure(Failure.not_signed_in, f"Nous Portal did not accept this profile's sign-in. {_SIGN_IN}")
        raise_failure(Failure.refused, f"Nous Portal refused access to {app}: {exc}")
    except GatewayUnavailable:
        raise_failure(Failure.refused, f"No hosted connector is called {app!r}. List them: hermes connectors list")
    except ToolGatewayError as exc:
        raise_failure(Failure.failed, f"Could not read the {app} tool list: {exc}")
    if listing.stale:
        # The refresh failed and only an old copy is left: its read marks are not proof enough.
        raise_failure(Failure.failed, f"Could not refresh the {app} tool list from Nous Portal; try again later.")
    allowed = READ_ALLOWLIST.get(app, frozenset())
    reads = sorted(t.slug for t in listing.tools if t.facet == "read" and t.slug in allowed)
    shown = ", ".join(reads) or "none yet"
    wanted = {slug.lower() for slug in vendor_slug_candidates(app, tool)}
    match = next((t for t in listing.tools if t.slug.lower() in wanted), None)
    if match is None:
        raise_failure(Failure.refused, f"{app} has no tool called {tool!r}. Tools scripts can read: {shown}.")
    if match.slug not in allowed:
        raise_failure(Failure.refused, f"{app} {match.slug} is not on Hermes' list of read-only {app} tools. "
                                f"Tools scripts can read: {shown}.")
    if match.facet != "read":
        raise_failure(Failure.refused, f"{app} {match.slug} is marked {match.facet!r} by Nous Portal, not read.")
    return match.slug


# ---- MCP servers configured in this profile -------------------------------------------------

def _mcp_read(request: ReadRequest, *, connect: bool, identity: ReadIdentity) -> dict[str, Any]:
    name = request.grant_key
    # The profile's configured servers have a status row; a server an editor added to this session
    # (ACP) has none, but its registered tools are just as callable, so the registration decides.
    server = _mcp_status_row(request.app)
    owner = _mcp_tool_owner(name)
    if server is None and owner is None:
        raise_failure(Failure.refused, f"This profile has no MCP server called {request.app!r} (see hermes mcp list).")
    if server is not None:
        if server.get("disabled"):
            raise_failure(Failure.refused,
                          f"MCP server {request.app!r} is disabled. Enable it: hermes mcp enable {request.app}")
        if connect and server.get("status") not in ("connected", "lazy"):
            mcp_manager.discover_mcp_tools(allowed_mcp_names=[request.app])
            mcp_manager.reconnect_for_sign_in(request.app)
            server, owner = _mcp_status_row(request.app) or server, _mcp_tool_owner(name)
        # Parked because a watch could not be asked: this caller can, so the call itself asks.
        if owner is None or not mcp_manager.sign_in_can_be_asked(request.app):
            _raise_if_sign_in_failed(request.app, server)
    # A parked server's tools leave the registry; the normal call path revives them after hooks
    # (tools.calls -> try_revive_parked_tool), so a known parked tool goes to dispatch like any call.
    if owner is None:
        server = server or {}
        if server.get("status") in ("connected", "lazy"):
            raise_failure(Failure.refused, f"MCP server {request.app!r} has no tool called {request.tool!r}.")
        reason = server.get("error") or server.get("status") or "not connected"
        raise_failure(Failure.failed, f"MCP server {request.app!r} is not connected ({reason}).")
    if owner == "":
        raise_failure(Failure.refused, f"{name} is not a tool of MCP server {request.app!r} in this session.")
    if owner != request.app:
        # Server names that normalize alike (work-mail, work_mail) share one tool name, and the first
        # to register keeps it: calling it would read the other server, with its credentials.
        raise_failure(Failure.refused, f"{name} belongs to MCP server {owner!r}, not {request.app!r} (their names "
                                       f"normalize to the same tool name); rename one of the servers to read it.")
    # The MCP handler decides read-only on the live session, after hooks and the call path's connect
    # (a lazy server's cached hints may be stale either way), and refuses before the server is reached.
    mark = stderr_mark(request.app)
    value, blocked = _dispatch(name, request.arguments, identity)
    if blocked:
        raise_failure(Failure.refused, str(value.get("error") or "The call was blocked."))
    if "error" in value:
        if not value.get(READ_ONLY_REFUSED) and not value.get("needs_reauth"):
            # A lazy server's first connect happens inside the call: its rejection shows in the status row.
            _raise_if_sign_in_failed(request.app, _mcp_status_row(request.app) or {}, fallback=str(value["error"]))
        raise_failure(_mcp_failure_class(value), _with_logged_cause(str(value["error"]), mark))
    if "structuredContent" not in value and "result" not in value:
        raise_failure(Failure.failed, f"{name} gave no result (a plugin hook may have replaced it).")
    return {"response": _mcp_response(value)}


def _mcp_tool_owner(name: str) -> Optional[str]:
    """The MCP server that owns tool ``name`` in this session: its registration's ``mcp-<server>``
    toolset, else the server a parked copy belongs to. "" when a non-MCP tool holds the name."""
    entry = registry.get_entry(name)
    if entry is not None:
        toolset = getattr(entry, "toolset", "") or ""
        return toolset[len("mcp-"):] if toolset.startswith("mcp-") else ""
    return mcp_manager.lookup_parked_mcp_tool(name)


def _mcp_failure_class(value: Mapping[str, object]) -> Failure:
    """A call the server rejected after the connect: 401 (or a failed re-auth) is the user's sign-in,
    403 is an access refusal no retry fixes; anything else may pass (an outage, a 429, the tool's error)."""
    status = value.get("http_status")
    if value.get(READ_ONLY_REFUSED) or status == 403:
        return Failure.refused
    if value.get("needs_reauth") or status == 401:
        return Failure.not_signed_in
    return Failure.failed


def _with_logged_cause(error: str, mark: StderrMark) -> str:
    """A crash the SDK reported as only "Error executing tool X", with the reason its server logged."""
    if not BARE_TOOL_ERROR.match(error.strip()):
        return error
    cause = logged_cause(mark)
    return f"{error}: {cause}" if cause else error


def _raise_if_sign_in_failed(app: str, server: Mapping[str, object], *, fallback: str = "") -> None:
    """Exit 3 when the server is parked on its sign-in: OAuth needing a login, or configured header
    credentials the server rejected (or none sent where it needs some). The header case keeps the
    MCP client's own guidance (which names config.yaml / .env, or OAuth, and never a header value)."""
    if server.get("needs_auth"):
        raise_failure(Failure.not_signed_in, f"MCP server {app!r} needs sign-in: hermes mcp login {app}")
    if server.get("credentials_rejected"):
        raise_failure(Failure.not_signed_in, str(server.get("error") or fallback
                                                 or f"MCP server {app!r} rejected its configured credentials: "
                                                    f"check mcp_servers.{app} in config.yaml or .env."))


def _mcp_response(value: Mapping[str, object]) -> object:
    """The tool's structured result when it gave one, else its text: JSON text is parsed for the script."""
    if "structuredContent" in value:
        return value["structuredContent"]
    result = value.get("result")
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except ValueError:
            return result
        return parsed if isinstance(parsed, (dict, list)) else result
    return result


def _mcp_status_row(name: str) -> Optional[dict[str, object]]:
    """The configured server's status row, or None (not configured: unknown, or an editor's server)."""
    return next((row for row in mcp_manager.get_mcp_status() if row.get("name") == name), None)


def _dispatch(name: str, arguments: dict[str, Any], identity: ReadIdentity, *,
              vendor_slug: Optional[str] = None) -> tuple[dict[str, Any], bool]:
    """Through the normal tool pipeline, so plugin hooks and middleware see the call like any other.
    Returns the result and whether the pipeline blocked the call (a pre_tool_call hook or plugin,
    ``approvals.tools``, or a scope the tool is not in): a block is a refusal no retry fixes, though its
    result is a plain error. ``vendor_slug`` is the verified slug a hosted call is sent as, and no other."""
    # health: allow PLC0415 -- tools.calls scans the tool registry, which imports code_execution_tool -> this module
    from tools import calls as tool_calls

    outcome = tool_calls.dispatch_call(name, arguments, CallIds(**identity), vendor_slug=vendor_slug)
    raw, blocked = outcome.result, outcome.blocked is not None
    if isinstance(raw, Mapping) and raw.get("_multimodal"):
        # On a native-vision route an MCP result carrying images is the model-facing envelope; its
        # text_summary is the handler's ordinary JSON result, which _mcp_response then reads as usual.
        raw = raw.get("text_summary") or ""
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return {"result": raw}, blocked
    return (value if isinstance(value, dict) else {"result": value}), blocked


def rpc_read(raw_args: object, *, cell_active: Optional[Callable[[], bool]] = None,
             **identity: Unpack[ReadIdentity]) -> str:
    """The RPC host's answer to one granted ``connector_call``: the result JSON or the error class."""
    try:
        result = connector_read(ReadRequest.parse(raw_args), attended=True, cell_active=cell_active, **identity)
        return json.dumps(result, ensure_ascii=False, default=str)
    except ConnectorReadError as exc:
        return error_payload(exc)
