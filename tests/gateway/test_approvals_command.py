"""Gateway contract and live dispatch for /approvals."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import hermes_yaml as yaml

import gateway.run as gateway_run
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource


def _event(text: str = "/approvals") -> MessageEvent:
    return MessageEvent(
        text=text,
        source=SessionSource(
            platform=Platform.TELEGRAM,
            user_id="user-1",
            chat_id="chat-1",
            chat_type="dm",
        ),
    )


def _runner():
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = SimpleNamespace(platforms={})
    runner.hooks = MagicMock(loaded_hooks=[])
    runner.hooks.emit = AsyncMock(return_value=[])
    runner._running_agents = {}
    runner._is_user_authorized = lambda _source: True
    runner.session_store = SimpleNamespace(get_or_create_session=lambda _source: None)
    return runner


@pytest.mark.asyncio
async def test_gateway_rejects_non_admin_persistent_approval_change():
    runner = _runner()
    runner.config = SimpleNamespace(
        platforms={
            Platform.TELEGRAM: SimpleNamespace(
                extra={
                    "allow_admin_from": ["admin-1"],
                    "user_allowed_commands": ["approvals"],
                }
            )
        }
    )

    with patch("hermes_cli.approval_mode.run_approval_mode_command") as run:
        output = await runner._handle_approvals_command(_event("/approvals off"))

    assert "admin" in output.lower()
    run.assert_not_called()




@pytest.fixture
def chat(monkeypatch):
    """A manual-mode profile with no process --yolo; the route's mode and bypass are cleared afterwards."""
    from approval import context as approval_context
    from approval import gate, preapproved
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual"})
    runner = _runner()
    key = runner._session_key_for_source(_event().source)
    yield runner, key
    preapproved.disable(key)
    gate.disable_session_yolo(key)
    gate._launch_yolo_applied.discard(key)


def _store(entry):
    return SimpleNamespace(lookup_by_session_key=lambda _key: entry)


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [None, _store(None)], ids=["no-session-store", "missing-entry"])
async def test_gateway_preapproved_turns_on_for_this_chat_without_a_persisted_route(chat, store):
    from approval import preapproved
    runner, key = chat
    runner.session_store = store

    output = await runner._handle_approvals_command(_event("/approvals preapproved"))

    assert "only preapproved actions" in output
    assert preapproved.is_active(key)


@pytest.mark.asyncio
@pytest.mark.parametrize(("entry", "launch_yolo"), [(SimpleNamespace(yolo=True), False), (None, True)],
                         ids=["persisted-yolo", "launch-yolo"])
async def test_gateway_preapproved_is_refused_under_the_bypass_the_next_turn_runs_with(chat, entry, launch_yolo):
    """Between turns the route's bypass is not armed yet; the command arms it first (persisted /yolo,
    else the --yolo launch policy) so it cannot claim a mode the next turn would ignore."""
    from approval import preapproved
    runner, key = chat
    runner.session_store = _store(entry)

    with patch("gateway.session_policy.policy_for_source", return_value=SimpleNamespace(yolo=launch_yolo)):
        output = await runner._handle_approvals_command(_event("/approvals preapproved"))

    assert "bypassed" in output
    assert not preapproved.is_active(key)
