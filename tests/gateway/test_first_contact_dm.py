"""A messaging gateway's first-ever DM carries the baseline profile-build offer."""

import asyncio
import threading
from unittest.mock import AsyncMock, patch

import hermes_yaml as yaml
import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore


def _runner(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "home")
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner.session_store = SessionStore(sessions_dir=tmp_path / "sessions", config=runner.config)
    runner._deliver_platform_notice = AsyncMock()
    return runner


@pytest.mark.asyncio
async def test_first_dm_gets_the_profile_build_offer_once(tmp_path, monkeypatch):
    from agent.onboarding import PROFILE_BUILD_FLAG, profile_build_directive

    (tmp_path / "config.yaml").write_text("model: test\n", encoding="utf-8")
    runner = _runner(tmp_path, monkeypatch)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="dm", user_id="u", chat_type="dm")

    first: list[str] = []
    await runner._hmwa_first_contact_notes(source, [], first)
    second: list[str] = []
    await runner._hmwa_first_contact_notes(source, [], second)

    assert first == [profile_build_directive().strip()]
    assert len(second) == 1 and second[0] != first[0]
    seen = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))["onboarding"]["seen"]
    assert seen[PROFILE_BUILD_FLAG] is True


@pytest.mark.asyncio
async def test_concurrent_first_dms_issue_the_offer_once(tmp_path, monkeypatch):
    """Two first contacts load, check and latch the offer in worker threads; when both would read
    before either writes, only one may get the one-time offer."""
    import gateway.run as gateway_run
    from agent.onboarding import profile_build_directive

    (tmp_path / "config.yaml").write_text("model: test\n", encoding="utf-8")
    runner = _runner(tmp_path, monkeypatch)
    load, entered, both_in = gateway_run._load_gateway_config, [], threading.Event()

    def racing_load():
        # Each worker waits (bounded) for the other to start loading too: the widest race window.
        entered.append(threading.get_ident())
        if len(entered) >= 2:
            both_in.set()
        both_in.wait(timeout=1.0)
        return load()

    def source(user):
        return SessionSource(platform=Platform.TELEGRAM, chat_id=user, user_id=user, chat_type="dm")

    notes_a, notes_b = [], []
    with patch.object(gateway_run, "_load_gateway_config", racing_load):
        await asyncio.gather(runner._hmwa_first_contact_notes(source("a"), [], notes_a),
                             runner._hmwa_first_contact_notes(source("b"), [], notes_b))

    assert (notes_a + notes_b).count(profile_build_directive().strip()) == 1


@pytest.mark.asyncio
async def test_service_relay_first_contact_never_sends_operator_onboarding(tmp_path, monkeypatch):
    """A brokered customer turn must reach the agent, not an unanchored setup send."""
    runner = _runner(tmp_path, monkeypatch)
    runner._deliver_platform_notice.side_effect = RuntimeError("unanchored billable send")
    source = SessionSource(platform=Platform.RELAY, chat_id="conversation", user_id="buyer", chat_type="dm")
    notes = []
    await runner._hmwa_first_contact_notes(source, [], notes)
    assert notes == []
    runner._deliver_platform_notice.assert_not_awaited()
    assert not (tmp_path / "config.yaml").exists()
