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


def test_a_probe_attached_supervisor_does_not_steal_the_preview_default(monkeypatch):
    """A failed browser_cdp(frame_id=...) only ATTACHES a supervisor on demand; it drove no page, so the
    Desktop preview stays the default vault target. Once browser_exec records the tab it drove (even with
    an unknown id), the task owns a page and preview stops being the default."""
    import json

    from agent import inline_tool_executors as executors
    from browser import session_cdp
    from browser.supervisor import CDPSupervisor, SUPERVISOR_REGISTRY
    from tools import browser_cdp_tool

    agent = SimpleNamespace(valid_tool_names=("drive_preview",))
    monkeypatch.setattr("browser.session.session_for_task", lambda task_id: {})
    monkeypatch.setattr("agent.browser_page_registry.backend_for_task", lambda task_id: None)
    monkeypatch.setattr("browser.session_lifecycle.update_session_activity", lambda task_id: None)
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    monkeypatch.setattr(session_cdp, "ensure_cdp_supervisor", lambda task_id: None)
    monkeypatch.setattr(browser_cdp_tool, "_browser_cdp_private_guard", lambda **kw: None)
    sup = CDPSupervisor(task_id="t", cdp_url="http://127.0.0.1:1")
    SUPERVISOR_REGISTRY._by_task["t"] = sup

    out = json.loads(browser_cdp_tool.browser_cdp(method="Runtime.evaluate", frame_id="missing", task_id="t"))
    assert "frame_id" in str(out.get("error") or "") and out.get("success") is not True
    assert sup.has_driven_page is False
    assert executors._preview_is_default_vault_target(agent, "t") is True

    sup.set_driven_target(None)  # browser_exec ran; the tab id it drove is unknown
    assert sup.has_driven_page is True
    assert executors._preview_is_default_vault_target(agent, "t") is False


def test_plugin_fork_never_holds_browser_vault():
    # Why the executor forwards no turn_origin: only a plugin fork's worker sets one, and its
    # allowlist drops every pre-registry (inline) tool, browser_vault included.
    from agent.plugin_session_fork import fork_tool_allowlist

    assert "browser_vault" not in fork_tool_allowlist(["browser_vault", "my_plugin_tool"])
