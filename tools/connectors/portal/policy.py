from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from tools.connectors.portal.client import validate_slug
from tools.connectors.portal.errors import InvalidConnectorSlug
from tools.connectors.portal.wire import PolicyBody, UnrestrictedPolicyBody

if TYPE_CHECKING:
    from tui_gateway.contracts.connectors import ConnectorChange, ToolsChange


class InvalidMemberPolicy(ValueError):
    pass


_LAYERS: dict[str, tuple[bool, Callable[[Any], list[str]]]] = {
    "unrestricted": (False, lambda _body: []),
    "deny-all": (True, lambda _body: []),
    "allow": (True, lambda body: list(body.connectors)),
    "deny": (False, lambda body: list(body.disabled_connectors)),
}


def _layer(member_body: PolicyBody | None) -> tuple[str, list[str], bool]:
    body = member_body or UnrestrictedPolicyBody(mode="unrestricted")
    allow, values_of = _LAYERS[body.mode]
    return "connectors" if allow else "disabledConnectors", values_of(body), allow


def _slug(connector: str) -> str:
    try:
        validate_slug(connector)
    except InvalidConnectorSlug as exc:
        raise InvalidMemberPolicy("connector must be a slug") from exc
    return connector


def _validated_tools(tools: list[str]) -> list[str]:
    if any(not tool or len(tool) > 256 for tool in tools):
        raise InvalidMemberPolicy("disabled_tools must contain non-empty tool slugs up to 256 characters")
    return tools


def compose_connector_write(member_body: PolicyBody | None, change: ConnectorChange) -> dict[str, Any]:
    connector = _slug(change.connector)
    key, values, allow = _layer(member_body)
    retained = [item for item in values if item != connector]
    return {"scope": "member", key: [*retained, connector] if change.enabled == allow else retained}


def member_allows(member_body: PolicyBody | None, connector: str) -> bool:
    """Whether the member layer leaves this app on (org and role layers are not the member's to edit)."""
    connector = _slug(connector)
    _key, values, allow = _layer(member_body)
    return (connector in values) == allow


def _tag_verdict(tags: Any, hints: list[str] | None) -> tuple[str, str] | None:
    disable, enable = (tags.disable or [], tags.enable or []) if tags else ([], [])
    if not disable and not enable:
        return None
    if hints is None:
        return "unknown", "it has rules by action tag, and this action's tags could not be read"
    if blocked := [tag for tag in disable if tag in hints]:
        return "blocks", f"it turns off actions tagged {', '.join(blocked)}"
    if enable and not set(enable) & set(hints):
        return "blocks", f"it allows only actions tagged {', '.join(enable)}"
    return None


def _scoped_verdict(body: Any, connector: str, tool: str, hints: list[str] | None) -> tuple[str, str]:
    app_off = (connector not in body.connectors) if body.mode == "allow" else (connector in body.disabled_connectors)
    if app_off:
        return "blocks", ("this app is not on its allowed list" if body.mode == "allow" else "it turns this app off")
    rule = body.tools.get(connector)
    if rule and tool in rule.disable:
        return "blocks", "it turns this action off"
    return _tag_verdict(body.tags, hints) or ("allows", "")


_EXPLAIN: dict[str, Callable[[Any, str, str, list[str] | None], tuple[str, str]]] = {
    "unrestricted": lambda _b, _c, _t, _h: ("allows", ""),
    "deny-all": lambda _b, _c, _t, _h: ("blocks", "it turns every app off"),
    "allow": _scoped_verdict,
    "deny": _scoped_verdict,
}


def explain_layers(layers: list[Any], connector: str, tool: str,
                   hints: list[str] | None) -> list[tuple[str, str | None, str, str]]:
    """Each policy layer's verdict on one action: ``(kind, id, "allows"|"blocks"|"unknown", reason)``.

    Read-only, mirroring the Desktop Connectors page. ``hints`` is None when the action's tags could not
    be read; a layer whose answer depends on them says ``unknown`` instead of guessing."""
    return [(layer.kind, layer.id, *_EXPLAIN[layer.body.mode](layer.body, connector, tool, hints))
            for layer in layers]


def compose_tools_write(member_body: PolicyBody | None, change: ToolsChange) -> dict[str, Any]:
    connector = _slug(change.connector)
    key, values, allow = _layer(member_body)
    if (connector in values) != allow:
        raise InvalidMemberPolicy("connector is off in the member policy")
    return {"scope": "member", key: values, "tools": {connector: _validated_tools(change.disabled_tools)}}
