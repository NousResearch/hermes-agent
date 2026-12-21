"""The parsed request of a read-only connector call and the execute_code grant that admits it.

The lower half of ``reads``: no tool pipeline, gateway or MCP runtime here, so the execute_code
modules (which the tool registry imports) can import it without pulling ``tools.calls`` back in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, NoReturn, Optional

from tools.mcp.schema import mcp_prefixed_tool_name

__all__ = [
    "ACCOUNT_ARGUMENT",
    "CONNECTOR_CALL",
    "GRANT_PREFIX",
    "HOSTED_GRANT",
    "ConnectorReadError",
    "Failure",
    "ReadRequest",
    "error_payload",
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

    @classmethod
    def parse(cls, raw: Any) -> ReadRequest:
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
        if not request.mcp and ACCOUNT_ARGUMENT in request.arguments:
            raise_failure(Failure.refused, f"Pick the account with account, not the {ACCOUNT_ARGUMENT} argument.")
        return request

    @property
    def grant_key(self) -> str:
        """The execute_code grant this call needs: no I/O, so the RPC host checks it before dispatch."""
        if not self.mcp:
            return HOSTED_GRANT
        return mcp_prefixed_tool_name(self.app, self.tool)


# ---- execute_code: what a script may read, and the RPC host's two steps ---------------------

def sandbox_grants(enabled_tools: Any) -> frozenset[str]:
    """``connector_call`` plus a grant per thing the session itself can call: the hosted connectors
    when it has ``manage_connections``, each of its MCP tools by name. Empty when none, so no stub."""
    names = {name for name in enabled_tools if isinstance(name, str)}
    grants = {f"{GRANT_PREFIX}{name}" for name in names if name.startswith("mcp__")}
    if "manage_connections" in names:
        grants.add(f"{GRANT_PREFIX}{HOSTED_GRANT}")
    return frozenset(grants | {CONNECTOR_CALL}) if grants else frozenset()


def error_payload(exc: ConnectorReadError) -> str:
    return json.dumps({"error": str(exc), "connector_error": exc.failure.value}, ensure_ascii=False)


def rpc_grant_refusal(raw_args: Any, allowed: frozenset[str]) -> Optional[str]:
    """The refusal for a script reading past its session's grant, else None. No I/O."""
    try:
        request = ReadRequest.parse(raw_args)
    except ConnectorReadError as exc:
        return error_payload(exc)
    if f"{GRANT_PREFIX}{request.grant_key}" in allowed:
        return None
    what = f"the MCP tool {request.grant_key}" if request.mcp else "hosted connectors"
    return error_payload(ConnectorReadError(Failure.refused, f"This session has no access to {what}."))
