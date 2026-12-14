"""Expose granted device names on fresh delegate_task definitions, never on the shared registry."""
from __future__ import annotations

from copy import deepcopy

from agent.delegation_registry import DEFAULT_BACKEND, configured_backend
from agent.subagents.cluster.store import database
from agent.subagents.config import _get_max_spawn_depth, _get_orchestrator_enabled, _load_config


def _task_properties(tool: dict) -> dict:
    params = tool["function"].get("parameters") or {}
    tasks = (params.get("properties") or {}).get("tasks") or {}
    return (tasks.get("items") or {}).get("properties") or {}


def _delegate(tools) -> dict | None:
    return next((t for t in tools if (t.get("function") or {}).get("name") == "delegate_task"), None)


def offered_devices(parent) -> tuple[tuple[str, ...], bool]:
    """Names on the actual session pin, local first. A pin limits but never grants access."""
    tool = _delegate(getattr(parent, "tools", None) or ())
    if not tool:
        return (), False
    prop = _task_properties(tool).get("device", {})
    names = prop.get("enum")
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        return (), False
    return tuple(names), "default" not in prop


def _plain_route(config: dict) -> bool:
    # Model selection is independent of the execution host. Other backends may own dispatch.
    return (configured_backend(config) == DEFAULT_BACKEND
            and not any(config.get(k) for k in ("profile", "label", "command")))


def apply_delegation_devices(agent, tools: list[dict]) -> list[dict]:
    tool = _delegate(tools)
    if not tool or not _task_properties(tool) or getattr(agent, "_delegate_depth", 0):
        return tools
    cfg = _load_config()
    if not cfg.get("cluster") and not database().is_file():
        return tools
    if not _plain_route(cfg) or (_get_orchestrator_enabled() and _get_max_spawn_depth() > 1):
        return tools
    from agent.subagents.cluster.policy import effective_tools, membership  # health: allow PLC0415 -- policy imports toolsets
    cluster = membership()
    if not cluster or not cluster.outgoing or not cluster.tools.issubset(effective_tools(agent, tools)):
        return tools
    balance = cfg.get("balance_linked_devices") is True
    default = "balance across eligible devices" if balance else "run locally"
    # Detach only delegate_task: the registry's cached definitions serve other profiles and sessions.
    linked = deepcopy(tool)
    _task_properties(linked)["device"] = {
        "type": "string", "enum": [cluster.name, *sorted(cluster.outgoing)],
        **({} if balance else {"default": cluster.name}),
        "description": (
            f"Run only on this device ({cluster.name} is local). Omit to {default}. "
            f"Choose a peer for work specific to it. The model stays here. Peers run {', '.join(cluster.toolsets)} "
            "tools on the same clean Git revision. Omit output_schema and images on peers. "
            "No file sync or fallback; keep local-only data here."
        ),
    }
    return [linked if t is tool else t for t in tools]
