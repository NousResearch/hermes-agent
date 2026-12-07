"""Tolerant ``outputSchema`` revalidation for MCP tool results (#101330).

``mcp`` 2.x ``ClientSession.call_tool`` re-validates every non-``isError`` result against the tool's
declared ``outputSchema`` and raises ``RuntimeError`` when ``structuredContent`` is missing or does
not conform. The RPC has already completed by then: the server is reachable and answered, and the
result's ``content`` blocks usually carry the same data as text. Raising discards that text, the
call handler counts a transport-style breaker strike, and after ``_CIRCUIT_BREAKER_THRESHOLD`` calls
every tool on the server reports "unreachable" for the cooldown. Three real shapes:

* a server that declares a schema but answers some calls with text only (Semrush MCP v2 returns
  its ``no_api_units`` quota notice as a bare text block on every tool);
* a server whose ``structuredContent`` violates its own schema (``required`` fields returned as
  ``null``; the Bonusly case in #101330);
* a server whose ``outputSchema`` is itself not valid JSON Schema (``"anyOf": null``), which the
  SDK refuses to compile on every call, so no result of that tool ever validates.

:func:`install_lenient_output_validation` shadows a session's revalidator so that, for a tool with
a declared schema, any of these logs one WARNING per (server, tool) (DEBUG afterwards) and the
result is returned intact; ``_render_call_tool_result`` then serves ``content`` and the success
path resets the breaker. Tools without a schema, and tools the session has not listed, go to the
SDK untouched (its no-op, or its own ``list_tools()`` refresh and "not listed" warning).
"""
import logging
from typing import Any

logger = logging.getLogger("tools.mcp.client")

_HOOK_MARKER = "_hermes_lenient_output_validation"
# (server, tool) pairs already warned about: one WARNING per pair, DEBUG afterwards.
_warned: set[tuple[str, str]] = set()


def _declared_schema(session: Any, name: str) -> Any:
    """The session's cached ``outputSchema`` for *name*, or None (no schema, or never listed).
    Read at call time: a complete ``tools/list`` rebinds the SDK's cache dict."""
    schemas = getattr(session, "_tool_output_schemas", None)
    return schemas.get(name) if isinstance(schemas, dict) else None


def _log_degraded(server_name: str, tool: str, problem: str) -> None:
    """One line naming the server, tool and failure category. Never the result or the SDK's
    exception text: both carry the returned data (the validation error quotes the offending value)."""
    key = (server_name, tool)
    level = logging.DEBUG if key in _warned else logging.WARNING
    _warned.add(key)
    logger.log(level, "MCP server '%s': tool '%s' %s; serving its content unvalidated", server_name, tool, problem)


def _validation_problem(exc: RuntimeError) -> str:
    """Failure category from the SDK's own message prefix (the rest of the message is server data)."""
    if str(exc).startswith("Invalid schema for tool"):
        return "declares an outputSchema that cannot be used for validation"
    return "returned structuredContent that fails its outputSchema"


def install_lenient_output_validation(session: Any, server_name: str) -> None:
    """Shadow *session*'s ``validate_tool_result`` with a tolerant one (sessions without it are left
    alone). Idempotent per session."""
    original = getattr(session, "validate_tool_result", None)
    if original is None or getattr(original, _HOOK_MARKER, False):
        return

    async def _lenient_validate(name: str, result: Any) -> None:
        if _declared_schema(session, name) is None:
            return await original(name, result)
        # Same test as the SDK: an explicit ``"structuredContent": null`` is validated, not "missing".
        if result.structured_content is None and "structured_content" not in result.model_fields_set:
            _log_degraded(server_name, name, "declares an outputSchema but returned no structuredContent")
            return None
        try:
            return await original(name, result)
        except RuntimeError as exc:
            # With the schema cached the SDK never refreshes, so every RuntimeError here is a
            # validation verdict (non-conforming content, or an invalid/unresolvable schema).
            _log_degraded(server_name, name, _validation_problem(exc))
            return None

    setattr(_lenient_validate, _HOOK_MARKER, True)
    session.validate_tool_result = _lenient_validate
