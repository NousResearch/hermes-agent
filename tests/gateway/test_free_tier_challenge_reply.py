"""A bot turn blocked by the free tier's browser check names the one place that can finish it.

The gateway opens nothing and never waits on the check, so "/login" and "/retry" are both dead ends."""
import asyncio

import pytest

from agent.auxiliary_unavailable import ProviderNotConfiguredError
from agent.i18n import t
from gateway import status
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner, _resolve_runtime_agent_kwargs
from gateway.run_turn_runner import _resolution_failure_reply
from gateway.session import SessionSource
from hermes_constants import get_hermes_home
from run_agent import AIAgent
from tests.hermes_cli.anon_portal import claimed_trial, install_portal, off_local_desktop


@pytest.fixture
def portal(monkeypatch, tmp_path):
    portal = install_portal(monkeypatch, tmp_path)
    claimed_trial(monkeypatch)
    off_local_desktop(monkeypatch)
    monkeypatch.setattr(status, "owns_gateway_runtime_lock", lambda: True)
    return portal


def _reply(error, platform=Platform.TELEGRAM):
    async def stop_typing(_event, _source):
        return None

    runner = object.__new__(GatewayRunner)
    runner._hmwa_stop_typing_for_turn = stop_typing
    source = SessionSource(platform=platform, chat_id="c", user_id="u")
    prepared = runner._PreparedTurn([], "", None, None, None, None)
    return asyncio.run(runner._hmwa_agent_error_reply(
        error, MessageEvent(text="x", source=source), source, None, "k", prepared))


def test_auto_route_blocked_by_the_check_points_at_desktop(portal):
    """``provider: auto`` swallows the check into a keyless route, so the turn dies building the agent."""
    assert t("gateway.errors.free_tier_check_pending") not in _reply(ProviderNotConfiguredError("none"))

    portal.challenge_required = True
    runtime = _resolve_runtime_agent_kwargs()
    with pytest.raises(ProviderNotConfiguredError) as failed:
        AIAgent(**{k: runtime[k] for k in ("api_key", "base_url", "provider", "requested_provider", "api_mode")},
                model="m", quiet_mode=True, skip_memory=True, skip_context_files=True)

    assert _reply(failed.value) == t("gateway.errors.free_tier_check_pending")
    assert _reply(failed.value, Platform.LOCAL) != t("gateway.errors.free_tier_check_pending")
    assert _reply(RuntimeError("unrelated")) != t("gateway.errors.free_tier_check_pending")


def test_selected_nous_provider_blocked_by_the_check_points_at_desktop(portal):
    """An explicit Nous selection raises the check itself, before any agent is built."""
    (get_hermes_home() / "config.yaml").write_text("model:\n  provider: nous\n", encoding="utf-8")
    portal.challenge_required = True
    with pytest.raises(RuntimeError) as failed:
        _resolve_runtime_agent_kwargs()

    text, _reason, retryable = _resolution_failure_reply(failed.value, Platform.TELEGRAM)
    assert (text, retryable) == (t("gateway.errors.free_tier_check_pending"), True)
