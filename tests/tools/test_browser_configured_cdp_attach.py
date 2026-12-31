"""#179925: with ``browser.cdp_url`` set, the vault and browser_cdp reach the page before any browser_exec."""
from types import SimpleNamespace

import pytest


@pytest.fixture
def registry(monkeypatch):
    from browser import session, session_cdp, supervisor

    class Registry(dict):
        def get_or_start(self, task_id, cdp_url, **_kw):
            return self.setdefault(task_id, SimpleNamespace(cdp_url=cdp_url))

        def stop(self, task_id):
            self.pop(task_id, None)

    fake = Registry()
    monkeypatch.setattr(supervisor, "SUPERVISOR_REGISTRY", fake)
    monkeypatch.setattr(session, "_active_sessions", {})
    monkeypatch.setattr(session_cdp, "resolve_cdp_override", lambda url: url)
    return fake


def test_the_configured_browser_is_attached_and_the_tasks_cleanup_lets_go_of_it(registry, monkeypatch):
    from browser import session_cdp
    from browser.session_lifecycle import cleanup_browser
    from tools import browser_vault_tool

    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: "ws://127.0.0.1:9222/devtools/browser/abc")
    assert browser_vault_tool._ensure_supervisor("chat").cdp_url == "ws://127.0.0.1:9222/devtools/browser/abc"
    cleanup_browser("chat")
    assert not registry


def test_a_long_wait_for_the_user_keeps_the_configured_browser_attached(registry, monkeypatch):
    """The idle cleanup must not close the connection while enter_code waits for the user's code."""
    from browser import session, session_cdp
    from browser.session_lifecycle import cleanup_browser, cleanup_inactive_sessions
    from tools import browser_vault_tool

    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: "ws://127.0.0.1:9222/devtools/browser/abc")
    supervisor = browser_vault_tool._ensure_supervisor("chat")
    session._session_last_activity["chat"] -= session.BROWSER_SESSION_INACTIVITY_TIMEOUT + 60
    cleanup_inactive_sessions()
    assert registry.get("chat") is supervisor
    cleanup_browser("chat")
    assert not registry


def test_no_browser_is_started_when_none_is_configured(registry, monkeypatch):
    from browser import session, session_cdp
    from tools import browser_vault_tool

    monkeypatch.setattr(session_cdp, "get_cdp_override_raw", lambda: "")
    monkeypatch.setattr(session, "_create_session_for_key", lambda *a: pytest.fail("started a browser"))
    assert browser_vault_tool._ensure_supervisor("chat") is None
