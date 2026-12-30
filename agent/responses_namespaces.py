"""Opt-in Responses namespace projection over the already permitted local tool list.

Only eager, unambiguous MCP function names are grouped. The local dispatcher
continues to use the original registry name; no namespace field grants a tool.
"""
from __future__ import annotations

from copy import deepcopy
import re
import uuid
from typing import Any

_MARKER = "hermes_namespaced_tools"
_WIRE_CONTRACT = frozenset({"tools", "input", "tool_choice", "parallel_tool_calls", "previous_response_id", "store",
                            _MARKER})
_COMPONENT = re.compile(r"[A-Za-z0-9_-]{1,64}")


def namespace_overrides(overrides: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Consume a local-only opt-in; reject body overrides that could replace the offered catalog."""
    remaining = dict(overrides)
    extra = remaining.get("extra_body")
    if not isinstance(extra, dict) or _MARKER not in extra:
        return remaining, False
    body = dict(extra)
    enabled = body.pop(_MARKER)
    if not isinstance(enabled, bool):
        raise ValueError("Responses namespace opt-in must be boolean")
    if body:
        remaining["extra_body"] = body
    else:
        remaining.pop("extra_body", None)
    if enabled:
        if set(remaining) & _WIRE_CONTRACT or set(body) & _WIRE_CONTRACT:
            raise ValueError("Responses namespace mode cannot override tools or input")
        try:
            # The pinned SDK exposes this typed wire shape. Older SDKs may silently discard it.
            from openai.types.responses.namespace_tool_param import NamespaceToolParam
        except ImportError as exc:
            raise ValueError("Responses namespace mode requires an SDK that supports namespace tools") from exc
    return remaining, enabled


def _split_mcp_name(name: Any) -> tuple[str, str] | None:
    # Ambiguous separator boundaries (and names compressed across them) stay
    # flat instead of inventing an MCP server/tool attribution.
    if not isinstance(name, str) or not _COMPONENT.fullmatch(name):
        return None
    parts = name.split("__")
    if len(parts) != 3 or parts[0] != "mcp" or not all(_COMPONENT.fullmatch(p) for p in parts[1:]):
        return None
    return f"mcp__{parts[1]}", parts[2]


def _namespaced_tools(tools: Any) -> list[dict]:
    return [t for t in tools or [] if isinstance(t, dict) and t.get("type") == "namespace"]


class NamespaceBindings:
    """Wire namespace/member pairs bound to exact offered local registry names."""

    def __init__(self, tools: list[dict] | None) -> None:
        self.by_wire: dict[tuple[str, str], str] = {}
        self.by_local: dict[str, tuple[str, str]] = {}
        names = {t.get("name") for t in tools or [] if t.get("type") == "function"}
        groups: dict[str, dict] = {}
        self.tools: list[dict] = []
        for tool in tools or []:
            name = tool.get("name")
            pair = _split_mcp_name(name) if tool.get("type") == "function" else None
            if not isinstance(name, str) or pair is None or pair[0] in names:
                self.tools.append(deepcopy(tool))
                continue
            ns, member = pair
            if pair in self.by_wire:
                raise ValueError("Duplicate offered Responses namespace function")
            self.by_wire[pair] = name
            self.by_local[name] = pair
            if ns not in groups:
                groups[ns] = {"type": "namespace", "name": ns, "description": "", "tools": []}
                self.tools.append(groups[ns])
            groups[ns]["tools"].append({**deepcopy(tool), "name": member})
        self.flat_names: frozenset[str] = frozenset()
        self._expected: list[dict] = []
        self._normalized: list[dict] | None = None
        self._history: list[dict] = []
        self._normalized_history: list[dict] | None = None
        self._preflighted = False
        self._token = uuid.uuid4().hex
        self._attested_response: Any = None
        self.history_call_ids: set[str] = set()
        self._controls: tuple[Any, Any] = (None, None)

    def attest_response(self, response: Any) -> Any:
        """The actual provider opener's binding stamps one local response, never the wire request."""
        if not self._preflighted or (self._attested_response is not None and self._attested_response is not response):
            raise ValueError("Responses namespace request has no unique preflighted response")
        self._attested_response = response
        response._hermes_namespace_binding_token = self._token
        return response

    def require_response(self, response: Any) -> None:
        if response is not self._attested_response or getattr(response, "_hermes_namespace_binding_token", None) != self._token:
            raise ValueError("Stale or unbound Responses namespace response")

    def pin_request(self, kwargs: dict) -> None:
        self._expected = deepcopy(kwargs.get("tools") or [])
        self.flat_names = frozenset(t["name"] for t in self._expected if t.get("type") == "function")
        self._history = deepcopy(_namespace_history(kwargs.get("input")))
        self.history_call_ids = _history_call_ids(kwargs.get("input"))
        self._controls = (kwargs.get("tool_choice"), kwargs.get("parallel_tool_calls"))

    def validate_request(self, kwargs: dict) -> None:
        """Reject a catalog replacement late in middleware/preflight, including flat impersonation."""
        raw_tools = kwargs.get("tools") or []
        if raw_tools != self._expected and raw_tools != self._normalized:
            raise ValueError("Responses namespace catalog changed after construction")
        if any(isinstance(t, dict) and t.get("name") in self.by_local for t in raw_tools):
            raise ValueError("Responses namespace member must not also be offered as a flat function")
        extra = kwargs.get("extra_body") or {}
        if not isinstance(extra, dict) or set(extra) & _WIRE_CONTRACT:
            raise ValueError("Responses namespace mode cannot override tools or input")
        if "previous_response_id" in kwargs or kwargs.get("store") is not False:
            raise ValueError("Responses namespace continuation/storage contract changed")
        if (kwargs.get("tool_choice"), kwargs.get("parallel_tool_calls")) != self._controls:
            raise ValueError("Responses namespace tool dispatch contract changed")
        history = _namespace_history(kwargs.get("input"))
        if history != self._history and history != self._normalized_history:
            raise ValueError("Responses namespace history changed after construction")
        for item in kwargs.get("input") or []:
            if not isinstance(item, dict) or item.get("type") != "function_call":
                continue
            ns, name = item.get("namespace"), item.get("name")
            if ns is not None and (not is_namespace_name(ns) or not is_namespace_name(name)
                                   or (ns, name) not in self.by_wire):
                raise ValueError("Responses namespace history has an unoffered function")
            if ns is None and name in self.by_local:
                raise ValueError("Responses namespace history lost its qualified identity")

    def record_normalized(self, kwargs: dict) -> None:
        """Preflight can sanitize strings on the OAuth backend; accept that exact normalized catalog too."""
        self._normalized = deepcopy(kwargs.get("tools") or [])
        self._normalized_history = deepcopy(_namespace_history(kwargs.get("input")))
        self.history_call_ids.update(_history_call_ids(kwargs.get("input")))
        self._preflighted = True


def bind_namespace_tools(tools: list[dict] | None, enabled: bool) -> tuple[Any, NamespaceBindings | None]:
    if not enabled:
        return tools, None
    bindings = NamespaceBindings(tools)
    return bindings.tools, bindings


def pin_namespace_request(kwargs: dict, bindings: NamespaceBindings | None) -> None:
    if bindings is not None:
        bindings.pin_request(kwargs)


def replay_namespace_identity(stored_call: dict, local_name: str, call_id: str, wire_id: str) -> dict:
    """Never retroactively qualify a flat call or flatten a previously qualified call."""
    identity = stored_call.get("_responses_namespace")
    if identity is None:
        return {}
    pair = _split_mcp_name(local_name)
    if (not isinstance(identity, dict) or pair is None or identity != {"namespace": pair[0], "name": pair[1]}
            or not is_namespace_name(call_id) or stored_call.get("call_id") != call_id or wire_id != call_id):
        raise ValueError("Responses namespace recorded call identity is invalid or changed")
    return dict(identity)


def _history_call_ids(items: Any) -> set[str]:
    return {row["call_id"] for row in items or [] if isinstance(row, dict)
            and row.get("type") == "function_call" and isinstance(row.get("call_id"), str)}


def _namespace_history(items: Any) -> list[dict]:
    """Select exactly the qualified calls and their result receipts, in original order."""
    rows = [row for row in items or [] if isinstance(row, dict)]
    calls = [row for row in rows if row.get("type") == "function_call"]
    ids = {row.get("call_id") for row in calls if row.get("namespace") is not None
           and is_namespace_name(row.get("call_id"))}
    if any(row.get("namespace") is not None and not is_namespace_name(row.get("call_id")) for row in calls):
        raise ValueError("Responses namespace history requires exact call IDs")
    if not ids:
        return []
    selected = [row for row in rows if isinstance(row.get("call_id"), str) and row.get("call_id") in ids
                and row.get("type") in {"function_call", "function_call_output"}]
    pairs = {(row["call_id"], row["type"]) for row in selected}
    if len(pairs) != 2 * len(ids) or len(selected) != len(pairs):
        raise ValueError("Responses namespace history has duplicate or missing receipt IDs")
    return selected


def _has_namespace_shape(body: dict) -> bool:
    return bool(_namespaced_tools(body.get("tools"))) or any(
        isinstance(item, dict) and item.get("type") == "function_call" and item.get("namespace") is not None
        for item in body.get("input") or []
    )


def validate_namespace_request(kwargs: dict, bindings: NamespaceBindings | None) -> NamespaceBindings | None:
    if bindings is not None:
        bindings.validate_request(kwargs)
    else:
        extra = kwargs.get("extra_body")
        if _has_namespace_shape(kwargs) or (isinstance(extra, dict) and _has_namespace_shape(extra)):
            raise ValueError("Responses namespace requires an explicitly authorized catalog")
    return bindings


def validate_final_namespace_request(agent: Any, kwargs: dict) -> NamespaceBindings | None:
    """Revalidate at the final provider opener, including a relay that deleted the catalog."""
    get_transport = getattr(agent, "_get_transport", None)
    transport = get_transport() if callable(get_transport) else None
    validate = getattr(transport, "validate_namespace_request", None)
    if callable(validate):
        binding = validate(kwargs)
        return binding if isinstance(binding, NamespaceBindings) else None
    return validate_namespace_request(kwargs, None)


def attest_namespace_response(response: Any, bindings: NamespaceBindings | None) -> Any:
    return bindings.attest_response(response) if bindings is not None else response


def require_namespace_response(response: Any, bindings: NamespaceBindings | None) -> None:
    if bindings is not None:
        bindings.require_response(response)
    elif getattr(response, "_hermes_namespace_binding_token", None) is not None:
        raise ValueError("Stale Responses namespace response on a flat route")


def _item_field(item: Any, name: str) -> Any:
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def _namespace_call_identity(item: Any) -> tuple:
    caller = _item_field(item, "caller")
    return (_item_field(item, "namespace"), _item_field(item, "name"), _item_field(item, "call_id"),
            _item_field(caller, "type") or "direct", _item_field(caller, "caller_id"))


def verify_stream_namespace_identity(announced: Any, done: Any) -> None:
    """A settled item cannot replace either the flat or qualified identity of the announced call."""
    if (_item_field(announced, "namespace") or _item_field(done, "namespace")) and (
        _namespace_call_identity(announced) != _namespace_call_identity(done)
    ):
        raise ValueError("Responses namespace call identity changed during streaming")


def verify_terminal_namespace_identity(response: Any, observed: list[Any]) -> None:
    """A terminal item's identity must not contradict a settled or pending qualified call."""
    output = _item_field(response, "output")
    if not isinstance(output, list):
        return
    for key in ("call_id", "id"):
        known = {_item_field(item, key): item for item in observed
                 if _item_field(item, "type") == "function_call" and isinstance(_item_field(item, key), str)}
        for item in output:
            identity = _item_field(item, key)
            if _item_field(item, "type") != "function_call" or not isinstance(identity, str) or identity not in known:
                continue
            previous = known[identity]
            verify_stream_namespace_identity(previous, item)


def response_namespace_identity(item: Any) -> dict | None:
    namespace = getattr(item, "namespace", None)
    return {"namespace": namespace, "name": getattr(item, "name", None)} if namespace else None


def response_local_name(item: Any, bindings: NamespaceBindings | None) -> str:
    """Never collapse a namespaced response to a bare function, even in flat mode."""
    name = getattr(item, "name", "") or ""
    namespace = getattr(item, "namespace", None)
    if namespace is None or namespace == "":
        if bindings is not None and (not isinstance(name, str) or name not in bindings.flat_names):
            raise ValueError("Unbound Responses namespace/flat function call")
        return name
    if not isinstance(namespace, str) or not isinstance(name, str) or bindings is None or not bindings._preflighted:
        raise ValueError("Unbound Responses namespace function call")
    local_name = bindings.by_wire.get((namespace, name))
    if not local_name:
        raise ValueError("Unbound Responses namespace function call")
    caller = getattr(item, "caller", None)
    if caller is not None and _item_field(caller, "type") != "direct":
        raise ValueError("Unsupported Responses namespace programmatic function call")
    call_id = getattr(item, "call_id", None)
    if not isinstance(call_id, str) or not _COMPONENT.fullmatch(call_id):
        raise ValueError("Responses namespace function requires an exact call ID")
    return local_name


def is_namespace_name(value: Any) -> bool:
    """Wire namespace/member components must not be silently coerced or truncated."""
    return isinstance(value, str) and bool(_COMPONENT.fullmatch(value))
