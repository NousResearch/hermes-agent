"""Schema-guided projection of tool-call arguments.

This module is deliberately registry-free: ``ToolRegistry.dispatch`` already owns the
scope-resolved entry and passes its schema here, while higher-level helpers may add a
registry fallback without creating an import cycle.
"""

import logging
from typing import Any

# Logger name kept as "model_tools": these messages were always emitted under
# that name and log-based tooling filters on it.
logger = logging.getLogger("model_tools")


def project_tool_args_against_schema(
    tool_name: str, args: dict[str, Any], *, schema: dict | None,
    compat_args: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Strip arguments not declared in *schema*.

    Schemas that explicitly set ``additionalProperties: true`` on the top-level
    parameters object are respected — unknown arguments are preserved for tools
    that intentionally accept them. Explicit compatibility arguments from the
    same scope-resolved entry remain accepted, including legacy aliases and
    wrong-tool guards.
    """
    if not args or not isinstance(args, dict):
        return args
    if not schema:
        return args

    params = schema.get("parameters")
    if not isinstance(params, dict):
        return args
    properties = params.get("properties", {})
    if not isinstance(properties, dict):
        return args

    # JSON Schema: missing additionalProperties defaults to True (allow extra).
    # Only strip when a schema explicitly forbids them.
    if params.get("additionalProperties") is not False:
        return args

    declared = set(properties.keys()).union(compat_args)
    unknown = set(args.keys()) - declared
    if not unknown:
        return args

    logger.warning(
        "project_tool_args: stripped unknown arguments for %s: %s",
        tool_name, ", ".join(sorted(unknown)),
    )
    return {k: v for k, v in args.items() if k in declared}
