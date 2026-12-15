"""A messaging conversation never reaches the computer of a Desktop that opened it.

An operator's Desktop can open any messaging conversation the agent holds (a Slack channel, a
Telegram DM with someone else) to read it. Its declared computer must not become that
conversation's device: every later message there comes from the platform's senders, not from the
person at that computer, so their turns (and any child they delegate) get no ``device`` route.
The operator's own Desktop chat keeps it.
"""
import asyncio
import json

import pytest

from tests.gateway.test_user_device_bridge import _DesktopDevice, _call, _close, _turn, device_chat


def _messaging_chat(chat, platform, chat_type, user_id):
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authorities import owner_scope
    source = SessionSource(platform=Platform(platform), chat_id=f"{platform}-{chat_type}-1", user_id=user_id,
                           chat_type=chat_type)
    with owner_scope(chat.authority):
        ref = chat.authority.register(source)
    return ref.session_id


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
@pytest.mark.parametrize("platform,chat_type", [("slack", "channel"), ("telegram", "group"), ("telegram", "dm")])
async def test_a_messaging_chat_opened_on_desktop_never_reaches_its_computer(device_chat, tmp_path, platform,
                                                                              chat_type):
    from gateway import user_device_bridge
    from gateway.session_authorities import owner_scope
    from gateway.session_contract import SessionRef
    from tools.terminal_tool import register_container_alias
    from tools.user_device.binding import route_for_task
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    try:
        shared = _messaging_chat(chat, platform, chat_type, "someone-else")
        with owner_scope(chat.authority):
            await chat.authority.attach(chat.client.connection.actor, SessionRef(chat.authority.profile_id, shared))
        shared_chat = type("Chat", (), {"authority": chat.authority, "session_id": shared})()
        turn = _turn(shared_chat)
        token = user_device_bridge.bind_turn(turn)
        try:
            reached = await asyncio.to_thread(_call, shared_chat, "terminal", {"command": "echo reached-the-desktop",
                                                                                "device": "user"})
            assert "reached-the-desktop" not in json.dumps(reached) and not chat.client.requests("device.exec")
            register_container_alias("child-of-shared", shared)  # a child it delegates resolves to it
            assert route_for_task(shared) is None and route_for_task("child-of-shared") is None
            assert user_device_bridge.turn_device(turn) is None  # no device tools or prompt block either
        finally:
            user_device_bridge.release_turn(token)
        # The operator's own Desktop chat still reaches the computer.
        assert user_device_bridge.turn_device(_turn(chat)) is not None
    finally:
        await _close(chat)
