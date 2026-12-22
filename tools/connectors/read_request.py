"""The parsed request of a read-only connector call and the execute_code grant that admits it.

The lower half of ``reads``: no tool pipeline, gateway or MCP runtime here, so the execute_code
modules (which the tool registry imports) can import it without pulling ``tools.calls`` back in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, NoReturn, Optional

from tools.mcp.schema import mcp_prefixed_tool_name

__all__ = [
    "ACCOUNT_ARGUMENT",
    "CONNECTION_ARGUMENT",
    "CONNECTOR_CALL",
    "CONNECTOR_CALL_STUB",
    "GRANT_PREFIX",
    "HOSTED_GRANT",
    "ConnectorReadError",
    "Failure",
    "ReadRequest",
    "cell_tools",
    "error_payload",
    "kernel_tools",
    "raise_failure",
    "rpc_grant_refusal",
    "sandbox_grants",
]

# The hermes_tools helper's RPC name; not a model tool and not in the registry.
CONNECTOR_CALL = "connector_call"
# What an execute_code session grants a script: the hosted connectors as a whole (the session has
# manage_connections) and each MCP tool by its registry name.
HOSTED_GRANT = "hosted"
# Grant entries ride the sandbox's RPC allow-list under this prefix; the host never dispatches one.
GRANT_PREFIX = f"{CONNECTOR_CALL}:"

ACCOUNT_ARGUMENT = "connector_alias"
# Hermes-internal: pins a hosted call to one connection id. ``tools.connectors.gateway.merge`` lifts it
# out of the tool arguments into the execute call's top-level ``account``, which the gateway matches
# against the caller's own account ids and sends to the vendor as that exact account (a name can move
# to another connection on a reconnect; an id never does). Never a tool input.
CONNECTION_ARGUMENT = "connector_connection_id"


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


def raise_failure(failure: Failure, message: str) -> NoReturn:
    raise ConnectorReadError(failure, message)


@dataclass(frozen=True)
class ReadRequest:
    app: str
    tool: str
    arguments: dict[str, Any] = field(default_factory=dict)
    account: Optional[str] = None
    mcp: bool = False
    # A watched account's connection id: the read runs on exactly that connection or not at all.
    connection_id: Optional[str] = None

    @classmethod
    def parse(cls, raw: object) -> ReadRequest:
        """The request a script sent; any malformed field is a refusal, never a guess."""
        if not isinstance(raw, Mapping):
            raise_failure(Failure.refused, "connector_call needs app and tool.")
        app, tool, account = raw.get("app"), raw.get("tool"), raw.get("account")
        arguments = raw.get("arguments")
        if not isinstance(app, str) or not app.strip() or not isinstance(tool, str) or not tool.strip():
            raise_failure(Failure.refused, "connector_call needs app and tool as non-empty strings.")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            raise_failure(Failure.refused, "connector_call arguments must be an object.")
        if account is not None and (not isinstance(account, str) or not account.strip()):
            raise_failure(Failure.refused, "account must be a non-empty string.")
        mcp = raw.get("mcp", False)
        if not isinstance(mcp, bool):
            raise_failure(Failure.refused, "mcp must be true or false.")
        request = cls(app=app.strip(), tool=tool.strip(), arguments=dict(arguments),
                      account=account.strip() if account else None, mcp=mcp)
        if request.mcp and request.account:
            raise_failure(Failure.refused, "account names a hosted connector account; an MCP server has none.")
        # Reserved for picking a hosted account only; an MCP tool keeps every input name its schema has.
        if not request.mcp and (picked := {ACCOUNT_ARGUMENT, CONNECTION_ARGUMENT} & set(request.arguments)):
            raise_failure(Failure.refused, f"Pick the account with account, not the {min(picked)} argument.")
        return request

    @property
    def grant_key(self) -> str:
        """The execute_code grant this call needs: no I/O, so the RPC host checks it before dispatch."""
        if not self.mcp:
            return HOSTED_GRANT
        return mcp_prefixed_tool_name(self.app, self.tool)


# ---- execute_code: what a script may read, and the RPC host's two steps ---------------------

def sandbox_grants(enabled_tools: Iterable[object]) -> frozenset[str]:
    """``connector_call`` plus a grant per thing the session itself can call: the hosted connectors
    when it has ``manage_connections``, each of its MCP tools by name. Empty when none, so no stub."""
    names = {name for name in enabled_tools if isinstance(name, str)}
    grants = {f"{GRANT_PREFIX}{name}" for name in names if name.startswith("mcp__")}
    if "manage_connections" in names:
        grants.add(f"{GRANT_PREFIX}{HOSTED_GRANT}")
    return frozenset(grants | {CONNECTOR_CALL}) if grants else frozenset()


def kernel_tools(sandbox_tools: frozenset[str]) -> frozenset[str]:
    """The tool set a session kernel is keyed and built on: *sandbox_tools* without the connector
    grants, which change whenever the session's MCP tools do (a refresh between cells) and so are
    bound per cell instead (``cell_tools``); keying on them hid the kernel's state on every refresh."""
    return frozenset(t for t in sandbox_tools if t != CONNECTOR_CALL and not t.startswith(GRANT_PREFIX))


def cell_tools(sandbox_tools: frozenset[str]) -> frozenset[str]:
    """One cell's RPC allow-list in a session kernel. A kernel always carries the ``connector_call``
    helper, since grants come and go while it lives, so the helper's name is always admitted and
    ``rpc_grant_refusal`` refuses (by class) a read this cell's session has no grant for."""
    return frozenset(sandbox_tools) | {CONNECTOR_CALL}


def error_payload(exc: ConnectorReadError) -> str:
    return json.dumps({"error": str(exc), "connector_error": exc.failure.value}, ensure_ascii=False)


def rpc_grant_refusal(raw_args: object, allowed: frozenset[str]) -> Optional[str]:
    """The refusal for a script reading past its session's grant, else None. No I/O."""
    try:
        request = ReadRequest.parse(raw_args)
    except ConnectorReadError as exc:
        return error_payload(exc)
    if f"{GRANT_PREFIX}{request.grant_key}" in allowed:
        return None
    what = f"the MCP tool {request.grant_key}" if request.mcp else "hosted connectors"
    return error_payload(ConnectorReadError(Failure.refused, f"This session has no access to {what}."))


# The script helper's hermes_tools source; code_execution_tool's generator appends it. Not a _TOOL_STUBS
# row: a failed read raises (by class) instead of returning an error dict, so a
# check script cannot mistake "not signed in" for "nothing new".
CONNECTOR_CALL_STUB = '''
class ConnectorError(Exception):
    """A connector_call that did not return data; ``kind`` is not_signed_in, refused or failed."""

    def __init__(self, message, kind="failed"):
        super().__init__(message)
        self.kind = kind


class ConnectorNotSignedIn(ConnectorError):
    """Not signed in, the account is not connected, or its sign-in expired: the user must fix it."""


class ConnectorRefused(ConnectorError):
    """Not a read-only tool, an unknown app/tool, or bad arguments: no retry fixes it."""


class ConnectorCallFailed(ConnectorError):
    """Any other failure (network, the app's own error); a later retry may work."""


_CONNECTOR_ERRORS = {"not_signed_in": ConnectorNotSignedIn, "refused": ConnectorRefused}


def connector_call(app: str, tool: str, account: str = None, mcp: bool = False, arguments: dict = None, **args):
    """One READ-ONLY call to a connected app tool (mcp=True: a tool of an MCP server in this profile).
    Tool inputs go as keywords, or in ``arguments`` (a dict) when one is named app, tool, account, mcp
    or arguments. Only read-only tools run (MCP readOnlyHint, or Hermes' hosted read list). Returns
    {"response", "account"}; raises ConnectorNotSignedIn / ConnectorRefused / ConnectorCallFailed."""
    if arguments is not None and not isinstance(arguments, dict):
        raise TypeError("connector_call arguments must be a dict")
    tool_args = dict(arguments or {})
    if both := sorted(set(tool_args) & set(args)):
        raise TypeError(f"connector_call got {', '.join(both)} both in arguments and as keywords")
    tool_args.update(args)
    result = _call("connector_call", {"app": app, "tool": tool, "account": account, "mcp": mcp, "arguments": tool_args})
    if isinstance(result, dict) and "error" in result:
        kind = result.get("connector_error") or "failed"
        raise _CONNECTOR_ERRORS.get(kind, ConnectorCallFailed)(str(result["error"]), kind)
    return result
'''
