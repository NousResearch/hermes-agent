"""A stalled tab must not hide another tab's secure OTP form."""
import asyncio
from types import SimpleNamespace

from tools import browser_supervisor as mod


def test_focus_page_skips_unresponsive_tab(monkeypatch):
    supervisor = mod.CDPSupervisor(task_id="focus-test", cdp_url="ws://localhost:1")
    supervisor._loop = SimpleNamespace(is_running=lambda: True)
    calls = []

    async def fake_cdp(method, params=None, *, session_id=None, timeout=10):
        calls.append((method, session_id, timeout))
        if method == "Target.getTargets":
            return {"result": {"targetInfos": [
                {"type": "page", "targetId": "stalled", "url": "https://example.com/"},
                {"type": "page", "targetId": "otp", "url": "https://example.org/apply"},
            ]}}
        if method == "Target.attachToTarget":
            return {"result": {"sessionId": params["targetId"]}}
        if method == "Runtime.evaluate":
            if session_id == "stalled":
                raise TimeoutError("tab JS is paused")
            return {"result": {"result": {"value": True}}}
        return {"result": {}}

    async def noop(*args, **kwargs):
        return None

    monkeypatch.setattr(supervisor, "_cdp", fake_cdp)
    monkeypatch.setattr(supervisor, "_enable_page_domains", noop)
    monkeypatch.setattr(supervisor, "_install_dialog_bridge", noop)
    monkeypatch.setattr(mod, "_schedule", lambda coro, loop, timeout: asyncio.run(coro))
    result = supervisor.focus_page("", accept="!!document.querySelector('input[id^=security-input]')")
    assert result.get("ok"), result
    assert result["url"] == "https://example.org/apply"
    assert supervisor._page_session_id == "otp"
    probes = [c for c in calls if c[0] == "Runtime.evaluate"]
    assert all(c[2] <= 2 for c in probes)
    assert any(c[0] == "Target.detachFromTarget" for c in calls)
