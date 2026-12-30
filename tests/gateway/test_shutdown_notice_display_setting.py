"""Verify profile display settings against the real shutdown notice delivery paths."""
import json
from unittest.mock import AsyncMock

import pytest

from gateway.config import HomeChannel, Platform
from gateway.session import SessionSource, build_session_key
from gateway.warning_notifications import present_notification
from tests.gateway.restart_test_helpers import make_restart_runner


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mute_warnings", "show_shutdown", "expected_diagnostics", "expected_targets"),
    [
        (False, False, 1, ["active", "home"]),
        (True, None, 0, []),
        (True, True, 0, ["active", "home"]),
    ],
)
async def test_profile_shutdown_notices_are_independent_of_warnings(
    tmp_path, monkeypatch, mute_warnings, show_shutdown, expected_diagnostics, expected_targets,
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    display = {"suppress_warning_notifications": mute_warnings}
    if show_shutdown is not None:
        display["show_shutdown_notifications"] = show_shutdown
    (tmp_path / "config.yaml").write_text(
        json.dumps({"display": {"platforms": {"telegram": display}}}), encoding="utf-8",
    )
    runner, adapter = make_restart_runner()
    platform = Platform.TELEGRAM
    source = SessionSource(platform=platform, chat_id="active", user_id="fixture", chat_type="dm")
    session_key = build_session_key(source)
    runner._running_agents = {session_key: object()}
    runner._cache_session_source(session_key, source)
    runner.config.platforms[platform].home_channel = HomeChannel(platform=platform, chat_id="home", name="Home")

    diagnostic = AsyncMock()
    await present_notification(diagnostic, platform=platform)
    await runner._notify_active_sessions_of_shutdown()

    assert diagnostic.await_count == expected_diagnostics
    assert sorted(chat for chat, _, _ in adapter.sent_calls) == expected_targets
