"""Hermes-tools-as-MCP server for the codex_app_server runtime.

Codex owns the loop and tool list there, so a curated subset of Hermes tools is
exposed over stdio MCP; codex registers it via ``~/.codex/config.toml
[mcp_servers.hermes-tools]``. Run: ``python -m agent.transports.hermes_tools_mcp_server``.
"""

from __future__ import annotations

# First, like every entry point: stdio, import-path and environ-lifetime fixes (hermes_bootstrap).
# Only as ``python -m``: codex_runtime & co. import this module for a constant, and the
# bootstrap's scratch/TMPDIR exports must not fire in those library importers.
if __name__ == "__main__":
    try:
        import hermes_bootstrap
    except ModuleNotFoundError:
        pass  # a partial ``hermes update`` can leave the bootstrap unregistered

import contextlib
import inspect
import json
import logging
import os
import sys
from typing import Annotated, Any, Optional

logger = logging.getLogger(__name__)

# The ``[mcp_servers.<name>]`` key under which the runtime migration registers this server. Every
# codex-side reference to it (worker ``-c mcp_servers.<name>.env.*`` overrides, elicitation
# auto-accept, display-name stripping) must use this constant: a drifted name materialises a
# second env-only entry that codex rejects at bootstrap ("invalid transport").
HERMES_TOOLS_MCP_SERVER_NAME = "hermes-tools"

# JSON Schema type -> Python type mapping for signature generation
_JSON_TO_PY = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list, "object": dict}


def _signature_from_schema(schema: dict | None) -> tuple[inspect.Signature, dict[str, type]]:
    """KEYWORD_ONLY signature + annotations from a JSON schema (optional params default to None)."""
    # Here, not at module top: the CLI imports this module for a constant and must not load pydantic.
    from pydantic import Field

    props = (schema or {}).get("properties") or {}
    required = set((schema or {}).get("required") or [])
    params, annots = [], {}
    for pname, pspec in props.items():
        if pname.startswith("_"):
            continue
        py = _JSON_TO_PY.get((pspec or {}).get("type"), Any)
        ann, default = (py, inspect.Parameter.empty) if pname in required else (Optional[py], None)
        # The SDK lists only what the annotation carries. Description, default, enum, limits and
        # item shape ride as schema text, never as a check: the Hermes handler applies its limits.
        advertised = {key: value for key, value in (pspec or {}).items() if key != "type"}
        if advertised:
            ann = Annotated[ann, Field(json_schema_extra=advertised)]
        annots[pname] = ann
        params.append(inspect.Parameter(pname, inspect.Parameter.KEYWORD_ONLY, annotation=ann, default=default))
    return inspect.Signature(params, return_annotation=str), annots


# Each name MUST match a registered Hermes tool ``tools.calls.handle_function_call()`` can dispatch.
# NOT exposed: terminal/file/search/process/clarify (codex built-ins + its own approval UI);
# delegate_task/memory/session_search/todo (need the running AIAgent context); browser_exec (runs
# model-written Python on the Hermes host, outside codex's sandbox and approval UI).
EXPOSED_TOOLS: tuple[str, ...] = (
    "web_search", "web_extract",
    "vision_analyze", "image_generate", "skill_view", "skills_list", "text_to_speech",
    # Kanban handoff tools: stateless (read HERMES_KANBAN_TASK, write kanban.db).
    # Without them a codex-runtime worker can't report completion and hangs.
    "kanban_complete", "kanban_block", "kanban_schedule", "kanban_request_review",
    "kanban_request_changes", "kanban_comment",
    "kanban_heartbeat", "kanban_show", "kanban_list",
    # Orchestrator-only (the kanban tool gates them on HERMES_KANBAN_TASK unset).
    "kanban_create", "kanban_unblock", "kanban_link",
)


_STATELESS_INSTRUCTIONS = (
    "Hermes tools exposed inside a Codex session: web search and extract, "
    "vision, image generation, skills, speech, and kanban handoff."
)

_BRIDGE_CLIENT = None
_BOOTSTRAP_SECRET: str | None = None


def _consume_bootstrap_secret() -> str:
    """Read the parent-owned bootstrap file or inherited FD once; no env-value channel.

    A secret exported as a plain environment variable is readable from
    ``/proc/<pid>/environ`` and inherited by every process this child spawns, so
    only the 0600 token file and the one-shot FD are accepted.
    """
    global _BOOTSTRAP_SECRET
    if _BOOTSTRAP_SECRET is not None:
        return _BOOTSTRAP_SECRET
    import agent.transports.delegated_mcp_uds as uds

    if os.environ.get(uds.BOOTSTRAP_FILE_ENV) or os.environ.get(uds.BOOTSTRAP_FD_ENV):  # health: allow HX002 -- parent-to-child stdio IPC bootstrap channel, not user config
        secret = uds.read_bootstrap_from_env(consume_file=False, pop_file_env=True, consume_fd=True)
        _BOOTSTRAP_SECRET = secret
        return secret
    return ""


def _ensure_exposed_tools_discovered() -> None:
    """Populate the built-in tool registry when any EXPOSED_TOOLS entry is absent.

    Redirects stdout to stderr while importing tool modules so stray print output
    cannot corrupt the stdio MCP JSON-RPC stream.
    """
    try:
        from tools.registry import discover_builtin_tools, registry

        if not any(registry.get_entry(name) is None for name in EXPOSED_TOOLS):
            return
        with contextlib.redirect_stdout(sys.stderr):
            discover_builtin_tools()
    except Exception:
        logger.debug("built-in tool discovery unavailable", exc_info=True)


def _exposed_spec(name: str) -> tuple[str, dict]:
    """Schema for one stateless tool. Availability probes do not drop the name."""
    description = f"Hermes {name} tool"
    parameters: dict = {"type": "object", "properties": {}}
    try:
        from tools.registry import registry

        defined = registry.definition_for(name)
        function = defined.get("function") if isinstance(defined, dict) else None
        if isinstance(function, dict):
            description = function.get("description") or description
            schema = function.get("parameters")
            if isinstance(schema, dict):
                parameters = schema
                return description, parameters
        raw = registry.get_schema(name)
        if isinstance(raw, dict):
            description = raw.get("description") or description
            schema = raw.get("parameters")
            if isinstance(schema, dict):
                parameters = schema
    except Exception:
        logger.debug("schema for %s unavailable", name, exc_info=True)
    return description, parameters


_HARNESS_METADATA_KEYS = frozenset({"toolSummary"})


def _stateless_handler(
    tool_name: str, declared_params: frozenset[str] = frozenset()
):
    def _dispatch(**kwargs: Any) -> str:
        try:
            clean: dict[str, Any] = {}
            for key, value in kwargs.items():
                if key in _HARNESS_METADATA_KEYS and key not in declared_params:
                    if value is not None and not isinstance(value, str):
                        return json.dumps(
                            {"error": "invalid_arguments", "tool": tool_name, "key": key}
                        )
                    continue
                if value is not None:
                    clean[key] = value
            from tools.calls import handle_function_call

            result = handle_function_call(tool_name, clean)
            if result is None:
                return ""
            return result if isinstance(result, str) else json.dumps(result)
        except Exception as exc:
            logger.exception("tool %s raised", tool_name)
            return json.dumps({"error": str(exc), "tool": tool_name})

    _dispatch.__name__ = tool_name
    return _dispatch


def _session_instructions() -> str:
    from agent.transports.delegated_mcp_tools import SESSION_TOOL_NAMES

    listed = ", ".join(SESSION_TOOL_NAMES)
    return (
        f"Session tools for this Codex session: {listed}. "
        "File and shell work stays on the harness."
    )


def _session_handler(tool_name: str):
    def _dispatch(**arguments: Any) -> str:
        client = _BRIDGE_CLIENT
        if client is None or getattr(client, "_sock", None) is None:
            return json.dumps({"error": "session_tool_unavailable", "tool": tool_name})
        import agent.transports.delegated_mcp_uds as uds

        try:
            return client.tool_call(
                tool_name, dict(arguments), timeout=uds.DEFAULT_CALL_TIMEOUT_S,
            )
        except Exception:
            logger.exception("session tool %s failed", tool_name)
            return json.dumps({"error": "session_tool_unavailable", "tool": tool_name})

    _dispatch.__name__ = tool_name
    return _dispatch


def _attach_session_tools(server: Any) -> None:
    """Register the session tools after a hello to the parent socket."""
    global _BRIDGE_CLIENT
    if getattr(server, "_session_tools_attached", False):
        return
    socket_path = os.environ.get("HERMES_DELEGATED_MCP_SOCKET") or ""  # health: allow HX002 -- parent-to-child stdio IPC socket path, not user config
    bootstrap = _consume_bootstrap_secret()
    if not socket_path or not bootstrap:
        return
    import agent.transports.delegated_mcp_tools as delegated
    import agent.transports.delegated_mcp_uds as uds
    from agent.transports import mcp_schema

    client = _BRIDGE_CLIENT
    if client is None or getattr(client, "_sock", None) is None:
        client = uds.StdioBridgeClient(bootstrap=bootstrap)
        if not client.connect(uds.LIST_CONNECT_BUDGET_S):
            client.close()
            return
        _BRIDGE_CLIENT = client
    specs = {
        name: (description, parameters)
        for name, description, parameters in delegated._tool_specs()
    }
    for name in delegated.SESSION_TOOL_NAMES:
        description, parameters = specs[name]
        mcp_schema.register_passthrough_tool(
            server,
            name=name,
            description=description,
            parameters=parameters,
            handler=_session_handler(name),
        )
    server._lowlevel_server.instructions = _session_instructions()
    server._session_tools_attached = True


def _unavailable(tool_name: str) -> Any:
    from mcp.types import CallToolResult, TextContent

    payload = json.dumps({"error": "session_tool_unavailable", "tool": tool_name})
    return CallToolResult(content=[TextContent(type="text", text=payload)])


def _configured_tool_names() -> Optional[set[str]]:
    """Tool names the model would see right now, after ``agent.disabled_toolsets``.

    ``None`` means the filter could not be computed here; callers then fall back to the
    registry gate alone rather than advertising nothing.
    """
    try:
        from agent.delegation_context import owned_kanban_task
        from agent.skill_utils import parse_config_string_list
        from hermes_cli.config import load_config_readonly
        from tools.schemas import get_tool_definitions

        agent_cfg = load_config_readonly().get("agent") or {}
        disabled = parse_config_string_list(agent_cfg.get("disabled_toolsets")) or None
        # A card's own worker keeps its kanban tools even when the profile disables
        # them: without them it cannot report its result. They are read without Tool
        # Search deferral, since Codex has no tool_search to reach a deferred tool with.
        card_defs = (
            get_tool_definitions(
                enabled_toolsets=["kanban"], quiet_mode=True, skip_tool_search_assembly=True
            )
            if owned_kanban_task()
            else []
        )
        defs = [
            *card_defs,
            *(
                get_tool_definitions(disabled_toolsets=disabled, quiet_mode=True)
                or []
            ),
        ]
    except Exception:
        logger.debug("configured toolset filter unavailable", exc_info=True)
        return None
    return {
        td["function"]["name"]
        for td in defs
        if isinstance(td, dict) and td.get("type") == "function" and isinstance(td.get("function"), dict)
    }


def exposed_tools_available() -> list[str]:
    """``EXPOSED_TOOLS`` entries this process may actually serve.

    Two gates, both required. The registry's ``check_fn`` decides whether the toolset is
    enabled here at all; ``agent.disabled_toolsets`` is then subtracted with the same
    authority the model sees, so a tool the session was never granted is skipped rather
    than advertised (#165766).
    """
    from tools.registry import registry

    names = [name for name in EXPOSED_TOOLS if registry.get_definitions({name}, quiet=True)]
    configured = _configured_tool_names()
    if configured is None:
        return names
    return [name for name in names if name in configured]


def _build_server() -> Any:
    """Create the MCP server with Hermes tools attached (lazy imports: importable without ``mcp``)."""
    try:
        # mcp 2.0 renamed `mcp.server.fastmcp` to `mcp.server.MCPServer` (same surface).
        from mcp.server import MCPServer
    except ImportError as exc:  # pragma: no cover - install hint
        raise ImportError(f"hermes-tools MCP server requires the 'mcp' package: {exc}") from exc

    from agent.delegation_context import owned_kanban_task
    from agent.transports import mcp_schema
    from agent.transports.delegated_mcp_tools import SESSION_TOOL_NAMES

    mcp = MCPServer(HERMES_TOOLS_MCP_SERVER_NAME, instructions=_STATELESS_INSTRUCTIONS)
    session_names = set(SESSION_TOOL_NAMES)
    # Eagerly read and pop the bootstrap file env var (or drain/close a one-shot
    # inherited FD) before the server serves tools so no stateless tool subprocess
    # inherits the bootstrap channel. The parent owns unlinking the 0600 token file
    # on close / unregister_child / atexit so multi-spawn MCP clients stay valid.
    if (
        os.environ.get("HERMES_DELEGATED_MCP_BOOTSTRAP_FILE")  # health: allow HX002 -- parent-to-child stdio IPC bootstrap file, not user config
        or os.environ.get("HERMES_DELEGATED_MCP_BOOTSTRAP_FD")  # health: allow HX002 -- parent-to-child stdio IPC bootstrap fd, not user config
    ):
        _consume_bootstrap_secret()
    _ensure_exposed_tools_discovered()

    # Availability gate: a tool whose ``check_fn`` fails — toolset not enabled in this
    # session, dependency missing — must not be handed to an MCP client merely because it
    # is listed in EXPOSED_TOOLS. Registering the full tuple unconditionally puts the
    # stateless server outside the toolset boundary, so a session that was never granted
    # kanban could still dispatch ``kanban_create`` through this path.
    available = exposed_tools_available()

    for name in EXPOSED_TOOLS:
        if name not in available:
            logger.debug("skipping %s — not registered in this Hermes process", name)
            continue
        description, parameters = _exposed_spec(name)
        props = parameters.get("properties") if isinstance(parameters, dict) else None
        declared_params = frozenset(props.keys()) if isinstance(props, dict) else frozenset()
        mcp_schema.register_passthrough_tool(
            mcp,
            name=name,
            description=description,
            parameters=parameters,
            handler=_stateless_handler(name, declared_params=declared_params),
        )

    async def list_tools():
        _attach_session_tools(mcp)
        return await MCPServer.list_tools(mcp)

    async def call_tool(name, arguments=None, context=None):
        if name in session_names and name not in mcp._tool_manager._tools:
            return _unavailable(name)
        return await MCPServer.call_tool(mcp, name, arguments if isinstance(arguments, dict) else {}, context)

    mcp.list_tools = list_tools
    mcp.call_tool = call_tool
    logger.info("hermes-tools MCP server registered %d/%d tools", len(available), len(EXPOSED_TOOLS))
    return mcp


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point for `python -m agent.transports.hermes_tools_mcp_server`."""
    argv = argv or sys.argv[1:]
    verbose = "--verbose" in argv or "-v" in argv
    # Keep Hermes' own banners off stdout (the MCP wire).
    os.environ.setdefault("HERMES_QUIET", "1")
    os.environ.setdefault("HERMES_REDACT_SECRETS", "true")
    # Imported here: agent.redact reads HERMES_REDACT_SECRETS when it is imported.
    from agent.redact import RedactingFormatter, redact_log_urls, redact_sensitive_text
    stderr_handler = logging.StreamHandler(sys.stderr)  # MCP uses stdio for protocol — logs MUST go to stderr
    stderr_handler.setFormatter(RedactingFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, handlers=[stderr_handler])

    def _say(what: str, exc: Exception) -> None:
        # Not a log record, so the handler's formatter does not mask it.
        sys.stderr.write(f"hermes-tools MCP server {what}: {redact_log_urls(redact_sensitive_text(str(exc)))}\n")

    try:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                server = _build_server()
        except ImportError as exc:
            _say("cannot start", exc)
            return 2
        server.run()  # defaults to stdio transport, which codex spawns us on
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        logger.exception("hermes-tools MCP server crashed")
        _say("error", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
