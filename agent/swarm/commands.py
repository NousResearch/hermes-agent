"""Single owner for ``/swarm [on|off|status]`` slash-command parsing and replies."""

from __future__ import annotations

from typing import Any

from agent.swarm.runtime import load_state, toggle_session

_USAGE = "Usage: /swarm [on|off|status]"


def _delegation_allowed_by_toolsets(enabled: Any, disabled: Any) -> bool:
    if disabled and "delegation" in disabled:
        return False
    if enabled is not None:
        return "delegation" in enabled or "all" in enabled or "hermes-cli" in enabled
    return True


def _delegation_available(agent: Any) -> bool:
    """Check whether ``delegate_task`` is reachable (direct OR deferred via ``tool_call``)."""
    if agent is not None:
        names = getattr(agent, "valid_tool_names", None)
        deferred = getattr(agent, "_deferred_tool_names", None)
        if (names and "delegate_task" in names) or (deferred and "delegate_task" in deferred):
            return True
        if names is not None:
            return False
        return _delegation_allowed_by_toolsets(
            getattr(agent, "enabled_toolsets", None),
            getattr(agent, "disabled_toolsets", None),
        )
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
        agent_cfg = cfg.get("agent") if isinstance(cfg, dict) else None
        if isinstance(agent_cfg, dict):
            return _delegation_allowed_by_toolsets(
                agent_cfg.get("enabled_toolsets"),
                agent_cfg.get("disabled_toolsets"),
            )
    except (OSError, ValueError, RuntimeError):
        return True
    return True


def _unsupported_runtime_reason(agent: Any) -> str | None:
    """Swarm dispatch gating only governs Hermes-dispatched tools, not external-process/ACP runtimes."""
    from hermes_cli.runtime_provider_backends import _is_external_process_provider

    if agent is not None:
        api_mode = getattr(agent, "api_mode", None)
        provider = getattr(agent, "provider", None)
        if api_mode == "codex_app_server" or (isinstance(provider, str) and _is_external_process_provider(provider)):
            return "Cannot enable Swarm mode on external-process/ACP runtimes (tools run outside Hermes dispatch)."
        return None
    try:
        from hermes_cli.config import load_config

        cfg = load_config()
        model_cfg = cfg.get("model") if isinstance(cfg, dict) else None
        provider = model_cfg.get("provider") if isinstance(model_cfg, dict) else None
        if isinstance(provider, str) and _is_external_process_provider(provider):
            return "Cannot enable Swarm mode on external-process/ACP runtimes (tools run outside Hermes dispatch)."
    except (OSError, ValueError, RuntimeError):
        return None
    return None


def handle_swarm_command(
    db: Any,
    session_id: str | None,
    arg: str,
    *,
    persistence: Any = None,
    agent: Any = None,
) -> str:
    """Single owner for ``/swarm [on|off|status]`` across CLI and gateway."""
    if not session_id:
        return "Swarm mode requires an active session."
    sub = (arg or "").strip().lower()
    if sub in ("", "status"):
        state = load_state(db, session_id, persistence=persistence)
        return f"Swarm mode is {'ON' if state.role == 'swarm' else 'OFF'}."
    if sub in ("on", "enable", "true"):
        if (runtime_err := _unsupported_runtime_reason(agent)) is not None:
            return runtime_err
        if not _delegation_available(agent):
            return "Cannot enable Swarm mode: delegate_task is disabled in this session."
        res, saved = toggle_session(db, session_id, True, persistence=persistence)
        if not saved:
            return "Could not save Swarm mode (send a first message or connect to a writable session store)."
        return (
            "Swarm mode enabled for this session (takes effect on the next turn; workers keep full tools)."
            if res.changed
            else "Swarm mode is already ON for this session."
        )
    if sub in ("off", "disable", "false"):
        res, saved = toggle_session(db, session_id, False, persistence=persistence)
        if not saved:
            return "Could not save Swarm mode change (session store is not writable)."
        return (
            "Swarm mode disabled for this session (takes effect on the next turn; running workers continue)."
            if res.changed
            else "Swarm mode is already OFF for this session."
        )
    return _USAGE
