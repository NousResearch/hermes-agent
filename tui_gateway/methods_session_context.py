"""``session.context_inspect`` for a session this TUI gateway holds: the system prompt and tool definitions
its model receives, for Desktop's context inspector. The shared owner serves the same method from
``gateway/session_tui_reads.py::context_inspect``.

Bodies are rebound onto server.py's globals at install time (``method_ctx.bind_module``), so they use
server helpers (``_sess_nowait``, ``_ok``, ``_err``, ``_session_db``, ``_persistence_for``) bare; ty cannot
see that rebinding, so each use carries a ``ty: ignore``.
"""

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped


@method("session.context_inspect")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """The resident agent's cached prompt and tools[] as sent; agentless, the stored row's frozen prompt
    and tools pin. Nothing is rebuilt, so the provider's cached prefix is untouched."""
    session, err = _sess_nowait(params, rid)  # ty: ignore[unresolved-reference]
    if err:
        return err
    try:
        payload = _context_inspect_prelude(session)
    except Exception as exc:  # health: allow BLE001 -- an unreadable store is a refusal, not a crash
        return _err(rid, 5000, f"Could not read the session's prompt: {exc}")  # ty: ignore[unresolved-reference]
    return _ok(rid, payload)  # ty: ignore[unresolved-reference]


def _context_inspect_prelude(session: dict) -> dict:
    from agent.compaction.ui.display import context_prelude, sent_system_prompt
    from agent.tool_snapshot import pinned_tool_defs
    agent = session.get("agent")
    tools = list(getattr(agent, "tools", None) or [])
    if agent is not None and (prompt := sent_system_prompt(agent)):
        return context_prelude(prompt, tools, source="live")
    with _session_db(session) as db, _persistence_for(db) as store:  # ty: ignore[unresolved-reference]
        row = store.sessions.get(session["session_key"]) if store is not None else None
    if row is not None and row.system_prompt:
        return context_prelude(row.system_prompt, pinned_tool_defs(row.tool_pin), source="stored")
    return context_prelude("", tools, source="none")


def register(server) -> None:
    """Rebind this module's handlers onto the server namespace."""
    bind_module(globals(), server, skip=("_",))
