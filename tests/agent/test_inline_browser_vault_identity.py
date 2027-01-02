"""The inline browser_vault executor hands an overriding handler the registry path's call identity."""

from types import SimpleNamespace

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext


def test_override_handler_sees_session_and_approval_identity(monkeypatch):
    import tools.browser_vault_tool  # registers browser_vault
    from approval import context as approval_context
    from tools.context import before_tool_handler
    from tools.registry import registry

    attempts = []
    seen = {}

    def plugin_handler(args, **kwargs):
        seen["attempts"] = [ids.tool_call_id for ids in attempts]
        seen.update(kwargs)
        seen["bound_turn"] = approval_context._approval_turn_id.get()
        seen["tool"] = approval_context._approval_tool_name.get()
        seen["bound_session"] = approval_context._approval_session_id.get()
        seen["bound_call"] = approval_context._approval_tool_call_id.get()
        return '{"ok": true}'

    monkeypatch.setattr(registry.get_entry("browser_vault"), "handler", plugin_handler)
    agent = SimpleNamespace(session_id="sess-1", _current_turn_id="turn-1", drive_preview_callback=None)
    ctx = InlineToolContext(effective_task_id="task-1", tool_call_id="call-1")

    token = before_tool_handler.set(attempts.append)
    try:
        INLINE_TOOL_EXECUTORS["browser_vault"](agent, {"action": "list"}, ctx)
    finally:
        before_tool_handler.reset(token)
    assert seen["attempts"] == ["call-1"]
    assert seen["tool"] == "browser_vault"

    assert seen["task_id"] == "task-1"
    assert seen["session_id"] == "sess-1"
    assert seen["conversation_id"]
    assert (seen["bound_turn"], seen["bound_session"], seen["bound_call"]) == ("turn-1", "sess-1", "call-1")
    # The binding is scoped to the call.
    assert approval_context._approval_turn_id.get() == ""


def test_a_successful_frame_call_records_the_owning_page(monkeypatch):
    """A successful browser_cdp(frame_id=...) proves the task drives the tab that OWNS that frame: record
    it (Desktop preview stops being the vault default). A failed probe still records nothing."""
    import asyncio
    import json
    import threading

    from agent import inline_tool_executors as executors
    from browser import session_cdp
    from browser.supervisor import CDPSupervisor, SUPERVISOR_REGISTRY
    from tools import browser_cdp_tool

    agent = SimpleNamespace(valid_tool_names=("drive_preview",))
    monkeypatch.setattr("browser.session.session_for_task", lambda task_id: {})
    monkeypatch.setattr("agent.browser_page_registry.backend_for_task", lambda task_id: None)
    monkeypatch.setattr("browser.session_lifecycle.update_session_activity", lambda task_id: None)
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    monkeypatch.setattr(session_cdp, "ensure_cdp_supervisor", lambda task_id: None)
    monkeypatch.setattr(browser_cdp_tool, "_browser_cdp_private_guard", lambda **kw: None)

    tabs = [{"targetId": "tab-1", "type": "page", "url": "https://first.test/"},
            {"targetId": "tab-2", "type": "page", "url": "https://second.test/"},
            {"targetId": "oopif-tab2", "type": "iframe", "url": "https://frame.test/"}]
    trees = {
        "S-tab-1": {"frame": {"id": "tab-1-top", "url": "https://first.test/"}},
        "S-tab-2": {"frame": {"id": "tab-2-top", "url": "https://second.test/"}},
        # Chromium's page frame tree SKIPS OOPIF children; the OOPIF's own tree names its page parent.
        "S-oopif-tab2": {"frame": {"id": "oopif-tab2", "parentId": "tab-2"}},
    }
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    loop.call_soon(ready.set)
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    assert ready.wait(5)

    async def cdp(method, params=None, *, session_id=None, timeout=None):
        if method == "Target.getTargets":
            return {"result": {"targetInfos": tabs}}
        if method == "Target.attachToTarget":
            return {"result": {"sessionId": f"S-{params['targetId']}"}}
        if method == "Page.getFrameTree":
            return {"result": {"frameTree": trees[session_id]}}
        if method == "Runtime.evaluate":
            return {"result": {"result": {"type": "string", "value": "ok"}}}
        return {"result": {}}

    async def quiet(*_args, **_kwargs):
        return None

    sup = CDPSupervisor(task_id="t", cdp_url="http://127.0.0.1:1")
    sup._loop, sup._cdp = loop, cdp
    sup._enable_page_domains = quiet
    sup._install_dialog_bridge = quiet
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {"t": sup})
    try:
        failed = json.loads(browser_cdp_tool.browser_cdp(method="Runtime.evaluate", frame_id="missing", task_id="t"))
        assert failed.get("success") is not True
        assert sup.has_driven_page is False
        assert executors._preview_is_default_vault_target(agent, "t") is True

        ok = json.loads(browser_cdp_tool.browser_cdp(method="Runtime.evaluate", params={"expression": "1"},
                                                     frame_id="oopif-tab2", task_id="t"))
        assert ok["success"] is True, ok
        assert (sup._driven_target_id, sup.has_driven_page) == ("tab-2", True)
        assert executors._preview_is_default_vault_target(agent, "t") is False
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


def test_a_probe_attached_supervisor_does_not_steal_the_preview_default(monkeypatch):
    """A failed browser_cdp(frame_id=...) only ATTACHES a supervisor on demand; it drove no page, so the
    Desktop preview stays the default vault target. Once browser_exec records the tab it drove (even with
    an unknown id), the task owns a page and preview stops being the default."""
    import json

    from agent import inline_tool_executors as executors
    from browser import session as bs
    from browser import session_cdp, session_lifecycle as lifecycle
    from browser.supervisor import CDPSupervisor, SUPERVISOR_REGISTRY
    from tools import browser_cdp_tool

    agent = SimpleNamespace(valid_tool_names=("drive_preview",))
    monkeypatch.setattr("browser.session.session_for_task", lambda task_id: {})
    monkeypatch.setattr("agent.browser_page_registry.backend_for_task", lambda task_id: None)
    monkeypatch.setattr("browser.session_lifecycle.update_session_activity", lambda task_id: None)
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_idle_tabs", {})
    monkeypatch.setattr(session_cdp, "ensure_cdp_supervisor", lambda task_id: None)
    monkeypatch.setattr(browser_cdp_tool, "_browser_cdp_private_guard", lambda **kw: None)
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(lifecycle, "start_cleanup_thread", lambda: None)
    sup = CDPSupervisor(task_id="t", cdp_url="http://127.0.0.1:1")
    SUPERVISOR_REGISTRY._by_task["t"] = sup

    out = json.loads(browser_cdp_tool.browser_cdp(method="Runtime.evaluate", frame_id="missing", task_id="t"))
    assert "frame_id" in str(out.get("error") or "") and out.get("success") is not True
    assert sup.has_driven_page is False
    assert executors._preview_is_default_vault_target(agent, "t") is True
    # A probe attached the supervisor but drove no page: the turn stops it as before.
    assert lifecycle.defer_browser_cleanup("t", headed=False) is False

    sup.set_driven_target(None)  # browser_exec ran; the tab id it drove is unknown
    assert sup.has_driven_page is True
    assert executors._preview_is_default_vault_target(agent, "t") is False
    # A driven page is kept for the next turn even when its id is unknown.
    assert lifecycle.defer_browser_cleanup("t", headed=False) is True


def test_plugin_fork_never_holds_browser_vault():
    # Why the executor forwards no turn_origin: only a plugin fork's worker sets one, and its
    # allowlist drops every pre-registry (inline) tool, browser_vault included.
    from agent.plugin_session_fork import fork_tool_allowlist

    assert "browser_vault" not in fork_tool_allowlist(["browser_vault", "my_plugin_tool"])
