"""The parent agent a swarm's children hang from, in a process that is not a chat.

Subagents inherit their model, credentials and tools from a parent agent, and a stop reaches them through it. A
swarm process has no chat, so this builds that parent from the profile's own settings, with the tools of the surface
(terminal, messaging platform, cron) that started the swarm. It never runs a turn.
"""

from __future__ import annotations

import logging
import os
import uuid
from typing import Any, Mapping

logger = logging.getLogger(__name__)

# Chat identity a swarm process must not inherit from the chat whose terminal started it: with it, results and
# approval cards would be addressed to that chat.
_CHAT_ENV_PREFIXES = ("HERMES_SESSION_", "HERMES_UI_SESSION_")
# What is kept of it: whose ``platform_toolsets`` the agents get.
PLATFORM_ENV = "HERMES_SWARM_PLATFORM"


def starting_platform(env: Mapping[str, str]) -> str:
    """The tool settings (a ``platform_toolsets`` key) that hold where a swarm is started from *env*."""
    from utils import is_truthy_value
    if carried := env.get(PLATFORM_ENV):
        return carried
    if is_truthy_value(env.get("HERMES_CRON_SESSION", "")):
        return "cron"
    platform = env.get("HERMES_SESSION_PLATFORM", "").strip().lower()
    if platform in ("", "local"):  # a terminal, the TUI or Desktop; an editor has settings of its own
        return "acp" if env.get("HERMES_SESSION_SOURCE", "").strip().lower() == "acp" else "cli"
    return platform


# A ``-q`` turn that the gateway runs marks its commands with a name of its own.
_LIMIT_MARKERS = {"HERMES_CRON_SESSION": "HERMES_CRON_SESSION",
                  "HERMES_SINGLE_QUERY_SESSION": "HERMES_SINGLE_QUERY_SESSION",
                  "HERMES_SESSION_SINGLE_QUERY": "HERMES_SINGLE_QUERY_SESSION"}


def approval_limits(env: Mapping[str, str]) -> dict[str, str]:
    """The markers in *env* that say nobody is there to approve (cron, ``-q``, webhook and API sessions).

    The approval rules for such places are stricter than for a person's terminal, so a swarm started there keeps
    them for as long as it exists. Empty for a person's own start.
    """
    from agent.turn_lineage import TURN_LINEAGE_ENV
    from approval.context import _UNATTENDED_APPROVAL_PLATFORMS
    from utils import is_truthy_value
    limits = {limit: "1" for name, limit in _LIMIT_MARKERS.items() if is_truthy_value(env.get(name, ""))}
    if "HERMES_SINGLE_QUERY_SESSION" in limits and TURN_LINEAGE_ENV in env:
        limits[TURN_LINEAGE_ENV] = env[TURN_LINEAGE_ENV]  # a turn, not a person, asked: stricter still
    if (platform := env.get("HERMES_SESSION_PLATFORM", "").strip().lower()) in _UNATTENDED_APPROVAL_PLATFORMS:
        limits["HERMES_SESSION_PLATFORM"] = platform
    return limits


def with_saved_limits(env: Mapping[str, str], saved: Mapping[str, str]) -> dict[str, str]:
    """*env* under the approval limits a run was started with. They replace those of the place that resumes it: with
    both set, the guard would follow whichever it reads first. A person's run resumed by a cron job or webhook keeps
    that place's limits."""
    from agent.turn_lineage import TURN_LINEAGE_ENV
    own = {*_LIMIT_MARKERS, TURN_LINEAGE_ENV, "HERMES_SESSION_PLATFORM"} if saved else set()
    return {**{k: v for k, v in env.items() if k not in own}, **saved}


def process_env(base: Mapping[str, str]) -> dict[str, str]:
    """The environment of a process that will run swarm agents, from the starting shell's *base*.

    The chat identity is dropped; :func:`starting_platform` and :func:`approval_limits` are read from it first and
    carried along.

    ``HERMES_INTERACTIVE`` makes a dangerous command reach the subagent approval callback
    (``delegation.subagent_auto_approve``, deny by default). Without it a headless process approves the command,
    unless the approval limits decide: there it must stay off, or a webhook's run would pass as a person's.
    """
    from hermes_cli.gateway_runtime_start import DAEMON_STRIPPED_ENV
    from hermes_constants import get_hermes_home

    dropped = {*DAEMON_STRIPPED_ENV, "HERMES_EXEC_ASK"}
    env = {k: v for k, v in base.items() if k not in dropped and not k.startswith(_CHAT_ENV_PREFIXES)}
    env.update(HERMES_HOME=str(get_hermes_home()), **{PLATFORM_ENV: starting_platform(base)})
    env.update(approval_limits(base) or {"HERMES_INTERACTIVE": "1"})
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
    """A parent agent on the profile's default model and the starting surface's tools; its children start in *cwd*."""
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
            enabled_toolsets=sorted(_get_platform_tools(cfg, starting_platform(os.environ))),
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
