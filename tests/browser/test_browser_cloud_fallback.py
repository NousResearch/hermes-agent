"""Tests for cloud browser provider runtime fallback to local Chromium.

Covers the fallback logic in ``browser_session.get_session_info()`` when a cloud provider
is configured but fails at runtime (issue #10883).
"""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from bots.desktop import placement
from browser import launcher as browser_launcher
from browser import session as bs
from browser import session_cloud as bs_cloud

_LOCAL_CDP = "ws://127.0.0.1:9333/devtools/browser/local"


def _reset_session_state(monkeypatch):
    """Clear caches so each test starts fresh; the local browser is a stub launcher browser."""
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr("browser.session_lifecycle.start_cleanup_thread", lambda: None)
    monkeypatch.setattr("browser.session_lifecycle.update_session_activity", lambda t: None)
    monkeypatch.setattr("browser.session_cdp.ensure_cdp_supervisor", lambda task_id: None)
    monkeypatch.setattr("bots.desktop.runtime.tool_placement", lambda: placement.GATEWAY)  # host browser
    monkeypatch.setattr(browser_launcher, "launch_chromium",
                        lambda key, **kw: (SimpleNamespace(cdp_url=_LOCAL_CDP, pid=4242), None))


class TestCloudProviderRuntimeFallback:
    """Tests for get_session_info cloud -> local fallback."""

    def test_cloud_failure_falls_back_to_local(self, monkeypatch):
        """When cloud provider.create_session raises, fall back to local."""
        _reset_session_state(monkeypatch)

        provider = Mock()
        provider.create_session.side_effect = RuntimeError("401 Unauthorized")
        monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: provider)
        monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: None)

        session = bs.get_session_info("task-1")

        assert session["fallback_from_cloud"] is True
        assert "401 Unauthorized" in session["fallback_reason"]
        assert session["fallback_provider"] == "Mock"
        assert session["features"]["local"] is True
        assert session["cdp_url"] == _LOCAL_CDP


    def test_no_provider_uses_local_directly(self, monkeypatch):
        """When no cloud provider is configured, local mode is used with no fallback markers."""
        _reset_session_state(monkeypatch)

        monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: None)
        monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: None)

        session = bs.get_session_info("task-4")

        assert session["features"]["local"] is True
        assert "fallback_from_cloud" not in session


    def test_cloud_returns_invalid_session_triggers_fallback(self, monkeypatch):
        """Cloud provider returning None or empty dict triggers fallback."""
        _reset_session_state(monkeypatch)

        provider = Mock()
        provider.create_session.return_value = None
        monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: provider)
        monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: None)

        session = bs.get_session_info("task-7")

        assert session["fallback_from_cloud"] is True
        assert "invalid session" in session["fallback_reason"]


def _failing_provider(monkeypatch, cloud_fallback):
    """A cloud provider that cannot start a session, ``browser.cloud_fallback`` as given, and the local
    launches that were attempted."""
    _reset_session_state(monkeypatch)
    launched = []

    def launch(key, **kw):
        launched.append(key)
        return SimpleNamespace(cdp_url=_LOCAL_CDP, pid=4242), None

    monkeypatch.setattr(browser_launcher, "launch_chromium", launch)
    provider = Mock()
    provider.create_session.side_effect = RuntimeError("429 quota exceeded")
    monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: provider)
    monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: None)
    monkeypatch.setattr(bs_cloud, "browser_section", lambda: {"cloud_fallback": cloud_fallback})
    return launched


class TestCloudFallbackSetting:
    """``browser.cloud_fallback: fail`` returns the provider's error and starts no local browser."""

    @pytest.mark.parametrize("value", ["fail", "FAIL ", "never", False, 0])
    def test_fail_returns_the_provider_error_and_starts_no_local_browser(self, monkeypatch, value):
        from tools import browser_use_cli as bu_cli
        launched = _failing_provider(monkeypatch, value)
        env = {}

        err = bu_cli._resolve_backend_cdp(env, "task-fail")

        assert err and "429 quota exceeded" in err and "browser.cloud_fallback" in err
        assert launched == []
        assert "BU_CDP_WS" not in env and "BU_CDP_URL" not in env
        assert "task-fail" not in bs._active_sessions

    @pytest.mark.parametrize("value", ["local", " Local", None, ""])
    def test_local_keeps_the_fallback(self, monkeypatch, value):
        launched = _failing_provider(monkeypatch, value)

        session = bs.get_session_info("task-local")

        assert session["fallback_from_cloud"] is True and session["cdp_url"] == _LOCAL_CDP
        assert launched

    def test_fail_covers_a_provider_that_returns_no_session(self, monkeypatch):
        launched = _failing_provider(monkeypatch, "fail")
        bs_cloud.get_cloud_provider().create_session.side_effect = None
        bs_cloud.get_cloud_provider().create_session.return_value = None

        with pytest.raises(RuntimeError, match="invalid session.*browser.cloud_fallback"):
            bs.get_session_info("task-none")
        assert launched == []

    def test_fail_leaves_the_private_url_sidecar_local(self, monkeypatch):
        """LAN and localhost pages have their own setting (``browser.auto_local_for_private_urls``)."""
        launched = _failing_provider(monkeypatch, "fail")

        session = bs.get_session_info("task-lan" + bs.LOCAL_SUFFIX)

        assert session["features"]["local"] is True and "fallback_from_cloud" not in session
        assert launched
