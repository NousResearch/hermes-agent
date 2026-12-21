"""``reload.all`` (``/reload``, #159205) for the chats this sidecar hosts.

``.env`` → plugins → MCP servers → skills (:mod:`hermes_cli.chat_reload`), then one rebuild of
the live sessions' tool snapshots with ``preserve_prefix=False`` (the consented cache break; the
MCP pool and the plugin registry are process-global, as for ``reload.mcp``). The whole pass holds
``_mcp_reload_lock``, so a ``reload.mcp`` (or a second ``/reload``) never tears the registry down
mid-pass. Lock order: ``_mcp_reload_lock`` → the plugin go-live lock → the plugin manager's
discovery lock; nothing takes ``_mcp_reload_lock`` under either of the other two.

Bodies are rebound onto ``server.py``'s globals (``method_ctx.bind_module``) and reference them bare.
"""

from __future__ import annotations

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method


def _reload_all_mcp_pass(target_home) -> dict:
    """``reload.mcp``'s full pass for *target_home* (plus every other hosted profile home), returning
    *target_home*'s server diff and updating the loaded revision so ``reload.mcp`` callers coalesce."""
    from hermes_constants import hermes_home_key

    global _mcp_reload_gen, _mcp_reload_loaded_rev, _mcp_reload_loaded_scope
    chat_reload = _tools_mod("hermes_cli.chat_reload")  # ty: ignore[unresolved-reference]  # rebound from server.py
    refresh_home = target_home or get_process_hermes_home()  # ty: ignore[unresolved-reference]  # rebound from server.py
    with _session_profile_runtime_scope({"profile_home": target_home}):  # ty: ignore[unresolved-reference]  # rebound from server.py
        diff = chat_reload.reload_mcp_servers()
        loaded = _compute_mcp_rev()  # ty: ignore[unresolved-reference]  # rebound from server.py
    with _sessions_lock:  # ty: ignore[unresolved-reference]  # rebound from server.py
        homes = {sess.get("profile_home") for sess in _sessions.values() if sess.get("agent") is not None}  # ty: ignore[unresolved-reference]
    for home in sorted(homes - {None, target_home}, key=str):
        try:
            with _session_profile_runtime_scope({"profile_home": home}):  # ty: ignore[unresolved-reference]
                _tools_mod("tools.mcp.manager").reconcile_mcp_servers_with_config()  # ty: ignore[unresolved-reference]
        except Exception:  # health: allow BLE001 -- another hosted profile failing does not abort this reload
            logger.warning("MCP reconcile failed for profile %s", home, exc_info=True)  # ty: ignore[unresolved-reference]
    _mcp_reload_loaded_rev = loaded
    _mcp_reload_loaded_scope = hermes_home_key(refresh_home)
    _mcp_reload_gen += 1  # ty: ignore[unresolved-reference]
    return diff


@method("reload.all")
def _reload_all_rpc(rid, params: dict) -> dict:
    t = _tools_mod("agent.i18n").t  # ty: ignore[unresolved-reference]  # rebound from server.py
    chat_reload = _tools_mod("hermes_cli.chat_reload")  # ty: ignore[unresolved-reference]
    slash_confirm = _tools_mod("approval.slash_confirm")  # ty: ignore[unresolved-reference]
    session = _sessions.get(str(params.get("session_id") or ""))  # ty: ignore[unresolved-reference]
    if isinstance(session, dict):
        target_home = session.get("profile_home") or None
    else:
        from tui_gateway.ws_legacy_fallback import connection_profile_home

        target_home = connection_profile_home() or None
    with _session_profile_runtime_scope({"profile_home": target_home}, hydrate_secrets=False):  # ty: ignore[unresolved-reference]
        consent = slash_confirm.mcp_reload_choice(params)
        refusal = slash_confirm.reload_all_refusal(consent, answer=params.get("answer"))
    if refusal is not None:
        return _ok(rid, refusal)  # ty: ignore[unresolved-reference]
    if session is not None and session.get("running"):
        with _session_profile_runtime_scope({"profile_home": target_home}, hydrate_secrets=False):  # ty: ignore[unresolved-reference]
            return _ok(rid, {"status": "busy", "message": t("cli.reload_all.busy")})  # ty: ignore[unresolved-reference]
    if session is not None and _session_uses_compute_host(session):  # ty: ignore[unresolved-reference]
        return _err(rid, 5019, "/reload is not available for compute-host sessions; use /reload mcp")  # ty: ignore[unresolved-reference]
    agent = (session or {}).get("agent")
    report = chat_reload.ReloadReport()
    before = chat_reload.tool_names(agent)
    refresh_home = target_home or get_process_hermes_home()  # ty: ignore[unresolved-reference]
    with _mcp_reload_lock:  # ty: ignore[unresolved-reference]
        chat_reload.run_steps(
            report,
            mcp=lambda: _reload_all_mcp_pass(target_home),
            scope=lambda: _session_profile_runtime_scope(session or {"profile_home": target_home}),  # ty: ignore[unresolved-reference]
        )
        _refresh_live_sessions(refresh_home, preserve_prefix=False)  # ty: ignore[unresolved-reference]
    if agent is not None:
        chat_reload.record_tools(report, agent, before)
        if note := chat_reload.model_note(report):
            _tools_mod("agent.plugin_live_notes").queue_plugin_notice(agent, "reload", note)  # ty: ignore[unresolved-reference]
    with _session_profile_runtime_scope({"profile_home": target_home}):  # ty: ignore[unresolved-reference]
        opted_out, opt_line = slash_confirm.reload_all_opt_out(consent)
        output = "\n".join(chat_reload.summary_lines(report))
    return _ok(  # ty: ignore[unresolved-reference]
        rid,
        {
            "status": "reloaded",
            "output": output,
            "report": report.to_dict(),
            **({"opted_out": True} if opted_out else {}),
            **({"message": opt_line} if opt_line and not opted_out else {}),
        },
    )


def register(server) -> None:
    bind_module(globals(), server)
