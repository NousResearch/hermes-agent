"""Browser tools fence the browser they actually drive, including standalone CDP clients."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from agent.runtime_scope import bind_profile_scope
from bots.desktop import lease, runtime
from browser import session
from browser.screen import lease as screen_lease
from browser.supervisor import SUPERVISOR_REGISTRY
from tools import browser_cdp_tool, browser_dialog_tool, browser_vault_tool


@pytest.fixture(autouse=True)
def _profile(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":37"})
    with bind_profile_scope(tmp_path, hydrate_secrets=False):
        yield


@pytest.mark.parametrize("tool", ["cdp", "frame", "dialog", "vault"])
@pytest.mark.parametrize("local", [False, True])
def test_desktop_lease_follows_the_endpoint_not_the_task_cache(monkeypatch, tool, local):
    """A named browser may be local even when the task has no local session, and a configured
    remote endpoint may replace the task's local browser without creating a session record."""
    launched = "ws://127.0.0.1:9222/devtools/browser/local"
    endpoint = launched if local else "wss://remote.example.test/browser"
    monkeypatch.setattr(session, "_active_sessions", {
        "bu-named-work" if local else "task": {"cdp_url": launched, "features": {"local": True}},
    })
    send = AsyncMock(return_value={"targetInfos": []})
    frame = Mock(return_value=json.dumps({"success": True}))
    dialog = Mock(return_value={"ok": True})
    fill = Mock(return_value=json.dumps({"success": True}))
    supervisor = SimpleNamespace(cdp_url=endpoint, respond_to_dialog=dialog)
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {"task": supervisor})
    monkeypatch.setattr(browser_cdp_tool, "_resolve_cdp_endpoint", lambda: endpoint)
    monkeypatch.setattr(browser_cdp_tool, "_cdp_call", send)
    monkeypatch.setattr(browser_cdp_tool, "_browser_cdp_via_supervisor", frame)
    monkeypatch.setattr(browser_vault_tool, "browser_vault_fill", fill)

    lease.acquire("person")
    call = {
        "cdp": lambda: browser_cdp_tool.browser_cdp("Target.getTargets", task_id="task"),
        "frame": lambda: browser_cdp_tool.browser_cdp("Browser.getVersion", frame_id="frame", task_id="task"),
        "dialog": lambda: browser_dialog_tool.browser_dialog("accept", task_id="task"),
        "vault": lambda: browser_vault_tool._handle_vault({"action": "fill", "handle": "item"}, task_id="task"),
    }[tool]
    result = json.loads(call())
    if local:
        assert result.get("code") == "human_has_control"
        assert not any(op.called for op in (send, frame, dialog, fill))
    else:
        assert result.get("success"), result


@pytest.mark.parametrize("control", [screen_lease, lease])
@pytest.mark.parametrize("prompts", [False, True])
def test_corrupt_lease_discards_a_result_even_at_epoch_zero(control, prompts):
    def command():
        path = control._path(None)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{", encoding="utf-8")
        return {"success": True, "output": "human input"}

    result = session.run_fenced({"features": {"local": True}}, command, prompts=prompts)
    assert result.get("code") == "human_has_control"
    assert "human input" not in json.dumps(result)


def test_vault_preserves_retryable_gate_refusal_before_evaluation(monkeypatch):
    from tools import browser_harness_lease as calls

    supervisor = Mock()
    monkeypatch.setattr(browser_vault_tool, "_ensure_supervisor", lambda task: supervisor)
    monkeypatch.setattr(calls, "acquire", Mock(side_effect=calls.GateBusy("browser still active")))

    def evaluate():
        return json.dumps(browser_vault_tool._eval_js_secret("task", "void 0"))

    result = json.loads(browser_vault_tool._fenced_page_op("task", evaluate))
    supervisor.evaluate_runtime.assert_not_called()
    assert not result["success"] and result.get("retryable")
