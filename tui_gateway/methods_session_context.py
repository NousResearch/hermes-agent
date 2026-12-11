"""``session.context_inspect`` for a session this TUI gateway holds: the system prompt and tool definitions
its model receives, for Desktop's context inspector. The shared owner serves the same method from
``gateway/session_tui_reads.py::context_inspect``.

Bodies are rebound onto server.py's globals at install time (``method_ctx.bind_module``), so they use
server helpers (``_sess_nowait``, ``_ok``, ``_err``, ``_session_db``, ``_persistence_for``) bare.
"""

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped


@method("session.context_inspect")
def _(rid, params: dict) -> dict:
    """The resident agent's cached prompt and tools[] as sent; agentless, the stored row's frozen prompt
    and tools pin. Nothing is rebuilt, so the provider's cached prefix is untouched."""
    session, err = _sess_nowait(params, rid)
    if err:
        return err
    from agent.compaction.ui.display import context_prelude
    from agent.tool_snapshot import pinned_tool_defs
    agent = session.get("agent")
    if agent is not None and (prompt := getattr(agent, "_cached_system_prompt", None)):
        return _ok(rid, context_prelude(prompt, list(getattr(agent, "tools", None) or []), source="live"))
    try:
        with _session_db(session) as db, _persistence_for(db) as persistence:
            row = persistence.sessions.get(session["session_key"]) if persistence is not None else None
    except Exception as exc:  # health: allow BLE001 -- an unreadable store is a refusal, not a crash
        return _err(rid, 5000, f"Could not read the session's stored prompt: {exc}")
    if row is not None and row.system_prompt:
        return _ok(rid, context_prelude(row.system_prompt, pinned_tool_defs(row.tool_pin), source="stored"))
    return _ok(rid, context_prelude("", list(getattr(agent, "tools", None) or []), source="none"))


def register(server) -> None:
    """Rebind this module's handlers onto the server namespace."""
    bind_module(globals(), server, skip=("_",))
