"""Task teardown also owns CDP supervisors started without a cached browser session."""

from unittest.mock import patch

import pytest

from browser import session as bs
from browser import session_lifecycle as lifecycle
from browser.supervisor import SUPERVISOR_REGISTRY


@pytest.mark.parametrize(
    ("requested", "remaining"),
    [
        ("example", {"example-other"}),
        ("example::local", {"example", "example@home", "example-other"}),
    ],
)
def test_cleanup_supervisor_without_cached_session(monkeypatch, requested, remaining):
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    keys = ["example", "example::local", "example@home", "example-other"]
    with patch("browser.supervisor.CDPSupervisor.start"), patch("browser.supervisor.CDPSupervisor.stop") as stop:
        for key in keys:
            SUPERVISOR_REGISTRY.get_or_start(key, "ws://127.0.0.1:9222")
        lifecycle.cleanup_browser(requested)
        assert {key for key in keys if SUPERVISOR_REGISTRY.get(key)} == remaining
        assert stop.call_count == len(keys) - len(remaining)


def test_tagged_supervisor_without_session_clears_bare_task_activity(monkeypatch):
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs, "_session_last_activity", {"task": 123, "other": 456})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_by_task", {})
    monkeypatch.setattr(SUPERVISOR_REGISTRY, "_home_by_task", {})
    with patch("browser.supervisor.CDPSupervisor.start"), patch("browser.supervisor.CDPSupervisor.stop") as stop:
        SUPERVISOR_REGISTRY.get_or_start("task@home", "ws://127.0.0.1:9222")
        lifecycle.cleanup_browser("task")
        stop.assert_called_once()
    assert bs._session_last_activity == {"other": 456}
