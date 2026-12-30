"""Tests for cloud browser provider runtime fallback to local Chromium.

Covers the fallback logic in ``browser_session.get_session_info()`` when a cloud provider
is configured but fails at runtime (issue #10883).
"""
import json
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from bots.desktop import lease, placement, runtime
from browser import launcher as browser_launcher
from browser import session as bs
from browser import session_cloud as bs_cloud
from tools import browser_use_cli as bu_cli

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


def _cloud_provider_fails(monkeypatch, error: str) -> Mock:
    """``browser_exec`` with a cloud provider that refuses to start a session, and a stub local browser."""
    _reset_session_state(monkeypatch)
    provider = Mock()
    provider.name = "acme-cloud"
    provider.create_session.side_effect = RuntimeError(error)
    monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: provider)
    monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: None)
    monkeypatch.setattr(browser_launcher, "get_browser", lambda key: SimpleNamespace(cdp_url=_LOCAL_CDP, headless=False))
    monkeypatch.setattr("browser.supervisor.SUPERVISOR_REGISTRY", Mock(get=lambda task_id: None))
    return provider


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("times_out", [False, True])
def test_browser_exec_reports_the_fallback(monkeypatch, tmp_path, times_out):
    """The user picked a cloud browser: a call that ran in a local one says so, every time, without the provider's
    secrets, and the note stays out of the harness's environment. A script that timed out may have acted there too."""
    provider = _cloud_provider_fails(
        monkeypatch, "429 for key sk-" + "a1B2" * 12 + " url: /v1/sessions?token=abc123def456 "
        "wss://host.example/cdp?apiKey=opaquevalue123 " + "x" * 2000)
    cli = tmp_path / "browser-use"
    end = "sleep 30" if times_out else "exit 0"
    cli.write_text(f"#!/bin/sh\ncat > /dev/null\nenv | grep -c CLOUD_FALLBACK\n{end}\n", encoding="utf-8")
    cli.chmod(0o755)
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [str(cli)])
    monkeypatch.setattr(bu_cli, "_MIN_TIMEOUT_S", 1)

    for _call in range(2):  # the second call reuses the session
        result = json.loads(bu_cli.browser_exec("print(1)", task_id="task-note", timeout_s=1 if times_out else 60))
        if times_out:
            assert "timed out" in result["error"]
        else:
            assert result["success"] is True and result["output"].strip() == "0"
        note = result["cloud_fallback"]
        assert "acme-cloud" in note and "local browser" in note and "429" in note
        assert "a1B2a1B2a1B2" not in note and len(note) < 600
        assert "/v1/sessions" in note and "abc123def456" not in note and "opaquevalue123" not in note
    assert provider.create_session.call_count == 1


@pytest.mark.parametrize("taken_over", ["while the script runs", "before the call"])
def test_a_human_takeover_keeps_the_fallback_note_of_a_script_that_ran(monkeypatch, taken_over):
    """The takeover discards the script's result, not what it did: pages may have loaded from the local network. A
    call refused before its script started did nothing there, so it carries no note."""
    _cloud_provider_fails(monkeypatch, "429 rate limited")
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":99"})
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: ["browser-use"])
    ran = []

    def run_cli(*_args):
        ran.append(True)
        lease.acquire("human-viewer")
        return subprocess.CompletedProcess([], 0, "what the human typed", "")

    monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", run_cli)
    if taken_over == "before the call":
        lease.acquire("human-viewer")
    try:
        result = json.loads(bu_cli.browser_exec("print(1)", task_id="task-takeover"))
    finally:
        lease.release("human-viewer")

    assert result["code"] == "human_has_control" and "what the human typed" not in json.dumps(result)
    assert bool(ran) == (taken_over == "while the script runs")
    assert ("cloud_fallback" in result) == bool(ran)
    assert not ran or "429" in result["cloud_fallback"]
