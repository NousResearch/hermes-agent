"""``monitor_tool``: a cron monitor source that dispatches ONE registered tool, no LLM.

The ``tool:<name> {json args}`` grammar, its stored shape, its one-line rendering and the dispatch
itself. ``cron.monitor`` hashes the result like any other monitor source.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Optional

MONITOR_TOOL_PREFIX = "tool:"


def parse_monitor_tool_spec(text: str) -> dict:
    """``"<tool_name> {json args}"`` (the ``tool:`` prefix optional) → ``{"name", "args"}``.

    Args are optional and must be a JSON object; anything else raises ValueError."""
    value = str(text or "").strip()
    if value.lower().startswith(MONITOR_TOOL_PREFIX):
        value = value[len(MONITOR_TOOL_PREFIX):].strip()
    name, _, raw_args = value.partition(" ")
    name = name.strip()
    if not name:
        raise ValueError("monitor_tool needs a tool name: 'tool:<tool_name> {\"arg\": ...}'.")
    raw_args = raw_args.strip()
    if not raw_args:
        return {"name": name, "args": {}}
    try:
        args = json.loads(raw_args)
    except ValueError as exc:
        raise ValueError(f"monitor_tool args for {name!r} must be a JSON object: {exc}") from None
    if not isinstance(args, dict):
        raise ValueError(f"monitor_tool args for {name!r} must be a JSON object, got {type(args).__name__}.")
    return {"name": name, "args": args}


def normalize_monitor_tool(value: Any) -> Optional[dict]:
    """Stored shape for a job's ``monitor_tool``: ``{"name": str, "args": dict}`` or None.

    Accepts the string grammar of :func:`parse_monitor_tool_spec` or a dict; empty clears."""
    if value in (None, "", {}, False):
        return None
    if isinstance(value, str):
        return parse_monitor_tool_spec(value)
    if isinstance(value, dict):
        name = str(value.get("name") or "").strip()
        if not name:
            raise ValueError("monitor_tool.name is required.")
        args = value.get("args")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError(f"monitor_tool.args for {name!r} must be a JSON object.")
        return {"name": name, "args": args}
    raise ValueError("monitor_tool must be 'tool:<name> {json}' or {\"name\": ..., \"args\": {...}}.")


def monitor_tool_display(spec: Any) -> str:
    """One-line ``tool:<name> {args}`` rendering for listings; '' when not a monitor_tool job."""
    if not isinstance(spec, dict) or not spec.get("name"):
        return ""
    args = spec.get("args") or {}
    suffix = f" {json.dumps(args, sort_keys=True)}" if args else ""
    return f"{MONITOR_TOOL_PREFIX}{spec['name']}{suffix}"


def run_monitor_tool(job: dict, spec: dict) -> tuple[bool, str]:
    """Dispatch the monitor tool through the same hooks/approval/toolset path the cron agent
    uses, so it can reach connectors and MCP servers but never widens what a cron run may do.

    A tool error (``{"error": ...}``, headless approval refusal included) is a source FAILURE,
    never a change; JSON results are re-serialized with sorted keys so key order cannot fake a
    change."""
    # health: allow PLC0415 -- cron.scheduler and the tool stack both import the cron store, which imports this module
    from cron.scheduler import _init_cron_mcp_tools, _resolve_cron_disabled_toolsets
    from gateway.session_context import _VAR_MAP
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_constants import get_hermes_home
    from tools.calls import handle_function_call
    from tools.registry import registry

    job_id = str(job.get("id") or "")
    name = str(spec.get("name") or "")
    args = dict(spec.get("args") or {})
    _init_cron_mcp_tools(job_id)  # idempotent; MCP tools only exist in the registry after this
    disabled = _resolve_cron_disabled_toolsets(load_user_config_effective(get_hermes_home() / "config.yaml"))
    toolset = registry.get_toolset_for_tool(name)
    if toolset and toolset in disabled:
        # handle_function_call only scopes the search bridge by toolset; a cron run's denylist
        # (messaging/clarify/cronjob + agent.disabled_toolsets) has to hold here too.
        return False, f"monitor_tool {name!r} belongs to toolset {toolset!r}, which cron runs may not use."
    # Fresh task_id per tick: tools keep per-task state (read_file's "unchanged since last read"
    # dedup, browser sessions), which would make an unchanged source LOOK changed on tick two.
    task_id = f"cron_monitor_{job_id}_{uuid.uuid4().hex[:8]}"
    # The gate runs before the run's own cron scope is entered. Without the marker nothing here reads as
    # unattended, and a flagged command would run without consulting ``approvals.cron_mode``.
    cron_session = _VAR_MAP["HERMES_CRON_SESSION"]
    token = cron_session.set("1")
    try:
        raw = handle_function_call(name, args, task_id=task_id, disabled_toolsets=disabled)
    finally:
        cron_session.reset(token)
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return True, str(raw)
    if isinstance(parsed, dict) and parsed.get("error"):
        return False, f"monitor_tool {name!r} failed: {parsed['error']}"
    return True, json.dumps(parsed, sort_keys=True, indent=2, ensure_ascii=False)
