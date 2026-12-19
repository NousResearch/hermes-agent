"""Toolset policy for cron-spawned agents.

This module owns the allowlist/denylist rules used when a scheduled job creates
an agent. Imports of the tool registry stay lazy because the registry is a heavy
startup surface and can depend on optional integrations.
"""


def _resolve_cron_disabled_toolsets(cfg: dict) -> list[str]:
    """Toolsets a cron-spawned agent must never receive: ``messaging``/``clarify`` always
    (interactive); ``cronjob`` by default (loop prevention, not a security boundary —
    ``cron.allow_agent_scheduling: true`` lifts only that); ``agent.disabled_toolsets`` layered on
    top so per-job ``enabled_toolsets`` cannot widen past config.yaml's denylist.

    See #25752. Keep this denylist separate from the per-job allowlist: the
    denylist is policy, while the allowlist is job configuration.
    """
    cron_cfg = (cfg or {}).get("cron") or {}
    if cron_cfg.get("allow_agent_scheduling"):
        disabled = ["messaging", "clarify"]
    else:
        disabled = ["cronjob", "messaging", "clarify"]
    agent_cfg = (cfg or {}).get("agent") or {}
    from agent.skill_utils import parse_config_string_list

    user_disabled = parse_config_string_list(agent_cfg.get("disabled_toolsets"))
    for name in user_disabled:
        name = str(name).strip()
        if name and name not in disabled:
            disabled.append(name)
    return disabled


def _merge_mcp_into_per_job_toolsets(per_job: list[str], cfg: dict) -> list[str]:
    """Layer enabled MCP servers onto a per-job ``enabled_toolsets`` allowlist (else a per-job list
    silently drops every MCP server). Mirrors ``_get_platform_tools``: ``no_mcp`` sentinel -> none
    (stripped); any MCP server already listed -> allowlist, add nothing; else union all enabled.

    A job names an MCP server by its TOOLSET name (``mcp-<server>``) or by the bare alias the
    registry registers for it; compare against BOTH, or a job that named one server never matched
    and the fallback below unioned EVERY enabled server into its allowlist (#141468).
    A server that is CONFIGURED but disabled still counts as named: it is the user's selection, it
    stays off, and it must not fall through to every enabled server either — the same rule the
    interactive resolver follows (``hermes_cli.tools_config._merge_mcp_servers``).
    """
    result = [toolset for toolset in per_job if toolset != "no_mcp"]
    if "no_mcp" in per_job:
        return result

    # Keep the tool registry lazy; it is a heavy import at cron module load.
    from tools.toolsets import enabled_mcp_server_names

    enabled_mcp = {str(name) for name in (enabled_mcp_server_names(cfg) or set())}
    configured = cfg.get("mcp_servers") if isinstance(cfg.get("mcp_servers"), dict) else {}
    known = enabled_mcp | {str(name) for name in configured}
    named_mcp = known | {f"mcp-{name}" for name in known}
    if set(result) & named_mcp:
        return result

    for name in sorted(enabled_mcp):
        if name not in result:
            result.append(name)
    return result


def _resolve_cron_enabled_toolsets(job: dict, cfg: dict) -> list[str]:
    """Toolset list for a cron job. Precedence: per-job ``enabled_toolsets`` (+ MCP merge) >
    ``cron`` platform config (``_get_platform_tools``, which strips _DEFAULT_OFF_TOOLSETS so fresh
    installs run without ``moa``). A lookup failure fails CLOSED: the run errors out.

    1. Per-job ``enabled_toolsets`` (set via ``cronjob`` tool on create/update). Keeps the agent's
    job-scoped toolset override intact — #6130. Enabled MCP servers are layered on per
    ``_merge_mcp_into_per_job_toolsets`` so a native-toolset allowlist does not silently strip MCP tools.
    An explicitly-set EMPTY list is a zero-toolset allowlist, not a clear to the platform default —
    it is falsy, so it must be compared with ``is not None``, else it fell through to the config
    default and widened an unattended job back to every toolset (#82010). 2.
    Mirrors gateway behavior (``_get_platform_tools(cfg, platform_key)``) so users can gate cron toolsets
    globally without recreating every job. 3. Never ``None``: AIAgent reads ``None`` as "every
    toolset", so an unreadable ``platform_toolsets.cron`` restriction would hand an unattended job
    the full default set (#111380). The raise reaches ``run_job``'s failure path, which records the
    error on the job and opens an incident, so the operator sees it instead of a widened run.
    """
    per_job = job.get("enabled_toolsets")
    if per_job is not None:
        if not per_job:
            return []
        return _merge_mcp_into_per_job_toolsets(list(per_job), cfg or {})

    try:
        from tools.toolsets import _get_platform_tools

        return sorted(_get_platform_tools(cfg or {}, "cron"))
    except Exception as exc:
        raise RuntimeError(
            "Cron toolset resolution failed, so this run was refused rather than given every "
            f"tool. Check `platform_toolsets.cron` in config.yaml (`hermes cron doctor`): {exc}"
        ) from exc
