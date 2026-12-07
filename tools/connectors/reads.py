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
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, NoReturn, Optional

from tools import calls as tool_calls
from tools.connectors.gateway import config as gateway_config
from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, ToolGatewayError
from tools.connectors.gateway.names import format_connector_name, vendor_slug_candidates
from tools.connectors.portal import client as portal_client
from tools.connectors.portal import tools_cache
from tools.connectors.portal.errors import InvalidConnectorSlug
from tools.connectors.read_allowlist import READ_ALLOWLIST
from tools.mcp import manager as mcp_manager
from tools.mcp.policy import RetrySafety, classify_retry_safety
from tools.mcp.schema import mcp_prefixed_tool_name
from tools.registry import registry

__all__ = [
    "CONNECTOR_CALL",
    "GRANT_PREFIX",
    "HOSTED_GRANT",
    "ConnectorReadError",
    "Failure",
    "ReadRequest",
    "connector_read",
    "rpc_grant_refusal",
    "rpc_read",
    "sandbox_grants",
]

# The hermes_tools helper's RPC name; not a model tool and not in the registry.
CONNECTOR_CALL = "connector_call"
# What an execute_code session grants a script: the hosted connectors as a whole (the session has
# manage_connections) and each MCP tool by its registry name.
HOSTED_GRANT = "hosted"
# Grant entries ride the sandbox's RPC allow-list under this prefix; the host never dispatches one.
GRANT_PREFIX = f"{CONNECTOR_CALL}:"

_ACCOUNT_ARGUMENT = "connector_alias"
_SIGN_IN = "Run `hermes auth upgrade` to sign in to Nous Portal."


class Failure(str, Enum):
    not_signed_in = "not_signed_in"
    refused = "refused"
    failed = "failed"


_EXIT_STATUS = {Failure.not_signed_in: 3, Failure.refused: 2, Failure.failed: 1}


class ConnectorReadError(Exception):
    def __init__(self, failure: Failure, message: str) -> None:
        super().__init__(message)
        self.failure = failure

    @property
    def exit_status(self) -> int:
        return _EXIT_STATUS[self.failure]


def _raise(failure: Failure, message: str) -> NoReturn:
    raise ConnectorReadError(failure, message)


@dataclass(frozen=True)
class ReadRequest:
    app: str
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)
    account: Optional[str] = None
    mcp: bool = False

    @classmethod
    def parse(cls, raw: Any) -> ReadRequest:
        """The request a script sent; any malformed field is a refusal, never a guess."""
        if not isinstance(raw, Mapping):
            _raise(Failure.refused, "connector_call needs app and tool.")
        app, tool, account = raw.get("app"), raw.get("tool"), raw.get("account")
        arguments = raw.get("arguments")
        if not isinstance(app, str) or not app.strip() or not isinstance(tool, str) or not tool.strip():
            _raise(Failure.refused, "connector_call needs app and tool as non-empty strings.")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            _raise(Failure.refused, "connector_call arguments must be an object.")
        if account is not None and (not isinstance(account, str) or not account.strip()):
            _raise(Failure.refused, "account must be a non-empty string.")
        mcp = raw.get("mcp", False)
        if not isinstance(mcp, bool):
            _raise(Failure.refused, "mcp must be true or false.")
        request = cls(app=app.strip(), tool=tool.strip(), arguments=dict(arguments),
                      account=account.strip() if account else None, mcp=mcp)
        if request.mcp and request.account:
            _raise(Failure.refused, "account names a hosted connector account; an MCP server has none.")
        if _ACCOUNT_ARGUMENT in request.arguments:
            _raise(Failure.refused, f"Pick the account with account, not the {_ACCOUNT_ARGUMENT} argument.")
        return request

    @property
    def grant_key(self) -> str:
        """The execute_code grant this call needs: no I/O, so the RPC host checks it before dispatch."""
        if not self.mcp:
            return HOSTED_GRANT
        return mcp_prefixed_tool_name(self.app, self.tool)


def connector_read(request: ReadRequest, *, connect_mcp: bool = False, **identity: Any) -> dict[str, Any]:
    """Run one read; ``{"response": ..., "account"?: ...}`` or :class:`ConnectorReadError`.

    ``connect_mcp`` starts the named MCP server first (a one-shot CLI process has none running);
    ``identity`` is the caller's call ids (task_id, session_id, turn_id, conversation_id)."""
    if request.mcp:
        return _mcp_read(request, connect=connect_mcp, identity=identity)
    return _hosted_read(request, identity=identity)


# ---- hosted (Nous Portal) connectors --------------------------------------------------------

# Codes the user fixes by signing in or connecting the account; a watcher reports them as broken.
_SIGN_IN_CODES = frozenset({"CONNECTION_REQUIRED", "CONNECTION_EXPIRED", "ALIAS_UNKNOWN"})
# Codes no retry fixes: the call itself is wrong.
_REFUSED_CODES = frozenset({"TOOL_NOT_FOUND", "ALIAS_REQUIRED"})


def _hosted_read(request: ReadRequest, *, identity: Mapping[str, Any]) -> dict[str, Any]:

    if not gateway_config.load_config().enabled:
        _raise(Failure.refused, "Hosted connectors are turned off (tools.connectors.enabled is false).")
    # A read never creates the identity a first connect would: no identity means not signed in.
    if gateway_config.guest_identity_pending() or not gateway_config.connectors_available():
        _raise(Failure.not_signed_in, f"Hosted connectors are not set up for this profile. {_SIGN_IN}")
    app = request.app.lower()
    slug = _hosted_read_slug(app, request.tool)
    arguments = dict(request.arguments)
    if request.account:
        arguments[_ACCOUNT_ARGUMENT] = request.account
    value = _dispatch(format_connector_name(app, slug), arguments, identity)
    error = value.get("error")
    if isinstance(error, Mapping):
        code = str(error.get("code") or "")
        message = str(error.get("message") or code or "The connector call failed.")
        if code in _SIGN_IN_CODES:
            alias = f" --alias {request.account}" if request.account else ""
            repair = " --reconnect" if code == "CONNECTION_EXPIRED" else ""
            _raise(Failure.not_signed_in, f"{message} Fix it: hermes connectors connect {app}{alias}{repair}")
        _raise(Failure.refused if code in _REFUSED_CODES else Failure.failed, message)
    if error is not None:
        _raise(Failure.failed, str(error))
    result: dict[str, Any] = {"response": value.get("response")}
    if value.get("account"):
        result["account"] = value["account"]
    return result


def _hosted_read_slug(app: str, tool: str) -> str:
    """The vendor slug of ``tool`` when it is allow-listed and the Portal listing marks it read."""

    try:
        listing = tools_cache.read_tools(app, client=portal_client.PortalConnectorClient())
    except InvalidConnectorSlug:
        _raise(Failure.refused, f"{app!r} is not a connector name.")
    except GatewayAuthError:
        _raise(Failure.not_signed_in, f"Nous Portal did not accept this profile's sign-in. {_SIGN_IN}")
    except GatewayUnavailable:
        _raise(Failure.refused, f"No hosted connector is called {app!r}. List them: hermes connectors list")
    except ToolGatewayError as exc:
        _raise(Failure.failed, f"Could not read the {app} tool list: {exc}")
    allowed = READ_ALLOWLIST.get(app, frozenset())
    reads = sorted(t.slug for t in listing.tools if t.facet == "read" and t.slug in allowed)
    shown = ", ".join(reads) or "none yet"
    wanted = {slug.lower() for slug in vendor_slug_candidates(app, tool)}
    match = next((t for t in listing.tools if t.slug.lower() in wanted), None)
    if match is None:
        _raise(Failure.refused, f"{app} has no tool called {tool!r}. Tools scripts can read: {shown}.")
    if match.slug not in allowed:
        _raise(Failure.refused, f"{app} {match.slug} is not on Hermes' list of read-only {app} tools. "
                                f"Tools scripts can read: {shown}.")
    if match.facet != "read":
        _raise(Failure.refused, f"{app} {match.slug} is marked {match.facet!r} by Nous Portal, not read.")
    return match.slug


# ---- MCP servers configured in this profile -------------------------------------------------

def _mcp_read(request: ReadRequest, *, connect: bool, identity: Mapping[str, Any]) -> dict[str, Any]:

    server = _mcp_status(request.app)
    if server.get("disabled"):
        _raise(Failure.refused, f"MCP server {request.app!r} is disabled. Enable it: hermes mcp enable {request.app}")
    if connect and server.get("status") not in ("connected", "lazy"):
        mcp_manager.discover_mcp_tools(allowed_mcp_names=[request.app])
        server = _mcp_status(request.app)
    if server.get("needs_auth"):
        _raise(Failure.not_signed_in, f"MCP server {request.app!r} needs sign-in: hermes mcp login {request.app}")
    if server.get("status") not in ("connected", "lazy"):
        reason = server.get("error") or server.get("status") or "not connected"
        _raise(Failure.failed, f"MCP server {request.app!r} is not connected ({reason}).")
    name = request.grant_key
    if registry.get_entry(name) is None:
        _raise(Failure.refused, f"MCP server {request.app!r} has no tool called {request.tool!r}.")
    if classify_retry_safety(request.app, request.tool) is not RetrySafety.SAFE_READ_ONLY:
        _raise(Failure.refused, f"{request.app} {request.tool} is not marked read-only (no readOnlyHint: true, or "
                                "the server is trust: untrusted); only read-only tools run here.")
    value = _dispatch(name, request.arguments, identity)
    if "error" in value:
        _raise(Failure.failed, str(value["error"]))
    return {"response": _mcp_response(value)}


def _mcp_response(value: dict[str, Any]) -> Any:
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


def _mcp_status(name: str) -> dict[str, Any]:

    entry = next((row for row in mcp_manager.get_mcp_status() if row.get("name") == name), None)
    if entry is None:
        _raise(Failure.refused, f"This profile has no MCP server called {name!r} (see hermes mcp list).")
    return entry


def _dispatch(name: str, arguments: dict[str, Any], identity: Mapping[str, Any]) -> dict[str, Any]:
    """Through the normal tool pipeline, so plugin hooks and middleware see the call like any other."""

    raw = tool_calls.handle_function_call(name, arguments, **identity)
    try:
        value = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return {"result": raw}
    return value if isinstance(value, dict) else {"result": value}


# ---- execute_code: what a script may read, and the RPC host's two steps ---------------------

def sandbox_grants(enabled_tools: Any) -> frozenset[str]:
    """``connector_call`` plus a grant per thing the session itself can call: the hosted connectors
    when it has ``manage_connections``, each of its MCP tools by name. Empty when none, so no stub."""
    names = {name for name in enabled_tools if isinstance(name, str)}
    grants = {f"{GRANT_PREFIX}{name}" for name in names if name.startswith("mcp__")}
    if "manage_connections" in names:
        grants.add(f"{GRANT_PREFIX}{HOSTED_GRANT}")
    return frozenset(grants | {CONNECTOR_CALL}) if grants else frozenset()


def _error_payload(exc: ConnectorReadError) -> str:
    return json.dumps({"error": str(exc), "connector_error": exc.failure.value}, ensure_ascii=False)


def rpc_grant_refusal(raw_args: Any, allowed: frozenset[str]) -> Optional[str]:
    """The refusal for a script reading past its session's grant, else None. No I/O."""
    try:
        request = ReadRequest.parse(raw_args)
    except ConnectorReadError as exc:
        return _error_payload(exc)
    if f"{GRANT_PREFIX}{request.grant_key}" in allowed:
        return None
    what = f"the MCP tool {request.grant_key}" if request.mcp else "hosted connectors"
    return _error_payload(ConnectorReadError(Failure.refused, f"This session has no access to {what}."))


def rpc_read(raw_args: Any, **identity: Any) -> str:
    """The RPC host's answer to one granted ``connector_call``: the result JSON or the error class."""
    try:
        return json.dumps(connector_read(ReadRequest.parse(raw_args), **identity), ensure_ascii=False, default=str)
    except ConnectorReadError as exc:
        return _error_payload(exc)
