"""``/autolearn`` from a messaging chat: a profile-wide setting, so only admins may change it."""

from types import SimpleNamespace

import pytest

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


def _event(text, user_id):
    return MessageEvent(text=text, source=SessionSource(
        platform=Platform.TELEGRAM, user_id=user_id, chat_id="chat-1", chat_type="dm"))


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = SimpleNamespace(platforms={Platform.TELEGRAM: SimpleNamespace(
        extra={"allow_admin_from": ["admin-1"], "user_allowed_commands": ["autolearn"]})})
    return runner


@pytest.mark.asyncio
async def test_non_admin_may_read_but_not_change_the_level(runner, tmp_path):
    assert "high" in await runner._handle_autolearn_command(_event("/autolearn", "user-1"))
    assert "admin" in (await runner._handle_autolearn_command(_event("/autolearn low", "user-1"))).lower()
    assert not (tmp_path / "config.yaml").exists()


@pytest.mark.asyncio
async def test_admin_change_is_saved(runner, tmp_path):
    assert "low" in await runner._handle_autolearn_command(_event("/autolearn low", "admin-1"))
    assert "level: low" in (tmp_path / "config.yaml").read_text(encoding="utf-8")


def test_command_is_dispatched_and_runs_for_local_sessions():
    from gateway.session_commands import command_verdict

    assert "autolearn" in gateway_run.GatewayRunner._IDLE_COMMANDS
    assert command_verdict("autolearn", "low") == command_verdict("approvals", "smart")
