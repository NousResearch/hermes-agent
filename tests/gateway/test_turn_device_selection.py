"""A turn's device="user" calls reach only the computer its agent was built for (#165743 review)."""

from types import SimpleNamespace

import pytest

from gateway import user_device_bridge as bridge
from gateway.config import Platform
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from tests.gateway.test_agent_cache import _make_runner
from tests.gateway.test_user_device_bridge import _descriptor
from tools.user_device.binding import route_for_task
from tools.user_device.descriptor import current_build_device


def _local_owner(tmp_path):
    return SimpleNamespace(
        profile_id=str(tmp_path),
        sessions={"chat": SimpleNamespace(source=SessionSource(platform=Platform.LOCAL, chat_id="local-chat", user_id="op"))},
    )


def _turn(owner):
    runner = _make_runner()
    runner._idle_compact_after_for_source = lambda *_: 0
    ctx = SimpleNamespace(
        session_key="desktop",
        session_id="chat",
        source=None,
        _interrupt_depth=0,
        user_config={},
        enabled_toolsets=[],
        interim_assistant_messages_enabled=False,
    )
    turn = TurnRunner(runner, ctx)
    turn._approval_owner = (owner, ctx.session_id, 1)
    return turn


def _build_with(turn, during_build):
    def build(*args):
        during_build()
        return SimpleNamespace(device=current_build_device())

    turn._build_fresh_agent = build
    agent, _ = turn._resolve_turn_agent(
        {"model": "m", "runtime": {}}, "desktop", "", 10, None, {}
    )
    return agent


@pytest.mark.parametrize("initial_device", [True, False])
def test_another_computer_attaching_during_the_build_gets_none_of_this_turn(
    tmp_path, initial_device
):
    owner = _local_owner(tmp_path)
    first, second = SimpleNamespace(), SimpleNamespace()
    descriptor = _descriptor(tmp_path, tmp_path)
    bridge.declare(first, descriptor)
    bridge.declare(second, {**descriptor, "device_id": "testdevice02"})
    turn = _turn(owner)
    if initial_device:
        bridge.note_connection(owner, "chat", first)
    try:
        agent = _build_with(turn, lambda: bridge.note_connection(owner, "chat", second))
        assert agent.device == (descriptor if initial_device else None)
        token = bridge.bind_turn(turn)
        try:
            assert (
                route_for_task("chat") is None
            )  # the agent never described the second computer
            following = bridge.session_route(owner, "chat")
            assert (
                following is not None and following.transport is second
            )  # the next turn gets it
        finally:
            bridge.release_turn(token)
    finally:
        bridge.release_session_devices(owner, ["chat"])


def test_the_same_computer_reconnecting_during_the_build_stays_live(tmp_path):
    owner = _local_owner(tmp_path)
    first, reconnected = SimpleNamespace(), SimpleNamespace()
    descriptor = _descriptor(tmp_path, tmp_path)
    bridge.declare(first, descriptor)
    bridge.declare(reconnected, descriptor)
    turn = _turn(owner)
    bridge.note_connection(owner, "chat", first)
    try:
        agent = _build_with(
            turn, lambda: bridge.note_connection(owner, "chat", reconnected)
        )
        assert agent.device == descriptor
        token = bridge.bind_turn(turn)
        try:
            bound = route_for_task("chat")
            live = bridge.session_route(owner, "chat")
            assert live is not None and bound is live and live.transport is reconnected
            bridge.declare(reconnected, None)  # Off mid-turn reaches the bound route
            assert live.withdrawn
        finally:
            bridge.release_turn(token)
    finally:
        bridge.release_session_devices(owner, ["chat"])
