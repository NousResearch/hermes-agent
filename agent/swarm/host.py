"""The parent agent a swarm's children hang from, in a process that is not a chat.

Subagents inherit their model, credentials and tools from a parent agent, and a stop reaches them through it. A
swarm process has no chat, so this builds that parent from the profile's own settings, the way a new CLI chat
would. It never runs a turn.
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any, Mapping

logger = logging.getLogger(__name__)

# Chat identity a swarm process must not inherit from the chat whose terminal started it: with it, results and
# approval cards would be addressed to that chat. ``HERMES_CRON_SESSION`` stays: its stricter approval rules apply.
_CHAT_ENV_PREFIXES = ("HERMES_SESSION_", "HERMES_UI_SESSION_")


def process_env(base: Mapping[str, str]) -> dict[str, str]:
    """The environment of a process that will run swarm agents, from the starting shell's *base*.

    ``HERMES_INTERACTIVE`` makes a dangerous command reach the subagent approval callback
    (``delegation.subagent_auto_approve``, deny by default). Without it a headless process approves the command.
    """
    from hermes_cli.gateway_runtime_start import DAEMON_STRIPPED_ENV
    from hermes_constants import get_hermes_home

    dropped = {*DAEMON_STRIPPED_ENV, "HERMES_EXEC_ASK"}
    env = {k: v for k, v in base.items() if k not in dropped and not k.startswith(_CHAT_ENV_PREFIXES)}
    env.update(HERMES_HOME=str(get_hermes_home()), HERMES_INTERACTIVE="1")
    return env


def prepare_process() -> None:
    """Once per swarm process, before the first agent: terminal settings, plugins and MCP servers."""
    from gateway.session_context import declare_stateless_channel
    from hermes_cli import mcp_startup
    from hermes_cli.config import apply_terminal_config_to_env
    from hermes_cli.plugins import discover_plugins

    declare_stateless_channel()  # no chat here: a nested delegation joins instead of waiting for a later turn
    apply_terminal_config_to_env()
    if (os.environ.get("TERMINAL_ENV") or "local").strip().lower() == "local":
        os.environ.pop("TERMINAL_CWD", None)  # each agent's own ``cwd`` decides, as in the CLI
    discover_plugins()
    mcp_startup.ensure_mcp_discovery_before_agent_build(logger=logger, thread_name="swarm-mcp-discovery")


def build_host(cwd: str) -> Any:
    """A parent agent on the profile's default model and CLI tools, whose children start in *cwd*."""
    from agent.custom_entry_pool import load_route_pool
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd
    from hermes_cli.config import load_config_readonly
    from hermes_cli.fallback_config import get_fallback_chain
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from hermes_constants import resolve_reasoning_config
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tools.terminal_tool import record_session_cwd
    from tools.toolsets import _get_platform_tools

    cfg = dict(load_config_readonly() or {})
    main = cfg.get("model")
    main = main if isinstance(main, dict) else {"default": main}
    model = str(main.get("default") or main.get("model") or "")
    runtime = resolve_runtime_provider(requested=main.get("provider"), target_model=model or None)
    model = str(runtime.get("model") or model)
    pool = runtime.get("credential_pool") or load_route_pool(
        str(runtime.get("provider") or "").lower(), runtime.get("base_url"), runtime.get("requested_provider"))
    routing = cfg.get("provider_routing") or {}
    fallbacks: Any = get_fallback_chain(cfg)  # the agent takes the whole chain; its annotation names one entry
    store = open_persistence(profile_scope(), eager=True)
    token = set_session_cwd(cwd)
    try:
        host: Any = AIAgent(
            model=model, api_key=runtime.get("api_key"), base_url=runtime.get("base_url"),
            provider=runtime.get("provider"), requested_provider=runtime.get("requested_provider"),
            api_mode=runtime.get("api_mode"), request_overrides=runtime.get("request_overrides"),
            acp_command=runtime.get("command"), acp_args=runtime.get("args"),
            credential_pool=pool if pool is not None and pool.has_credentials() else None,
            reasoning_config=resolve_reasoning_config(cfg, model), fallback_model=fallbacks,
            providers_allowed=routing.get("only"), providers_ignored=routing.get("ignore"),
            providers_order=routing.get("order"), provider_sort=routing.get("sort"),
            provider_require_parameters=routing.get("require_parameters", False),
            provider_data_collection=routing.get("data_collection"),
            openrouter_min_coding_score=(cfg.get("openrouter") or {}).get("min_coding_score"),
            enabled_toolsets=sorted(_get_platform_tools(cfg, "cli")),
            disabled_toolsets=(cfg.get("agent") or {}).get("disabled_toolsets"),
            quiet_mode=True, platform="subagent", skip_context_files=True, skip_memory=True,
            session_id=f"swarm_{uuid.uuid4().hex[:12]}", session_db=store, persistence=store,
        )
    finally:
        reset_session_cwd(token)
    host._owns_session_db = True  # its close() releases the store opened above
    host._print_fn = lambda *_a, **_k: None  # a script's output is the script's own
    host.session_cwd = cwd
    host._current_task_id = host.session_id
    record_session_cwd(host.session_id, cwd)
    host._ensure_db_session()  # its children's rows name it as their parent
    return host
