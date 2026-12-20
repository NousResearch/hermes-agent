"""Targeted device requests: the one answerer's lifetime bounds the wait, and only it hears about them."""
import asyncio
import json
import threading
import time
import uuid

import pytest

from tests.gateway import test_user_device_bridge as bridge_tests
from tests.gateway.test_user_device_bridge import _call, _close, _DesktopDevice, _turn

device_chat = bridge_tests.device_chat  # the live-chat fixture, shared


class _HangingDesktop(_DesktopDevice):
    """Grants, then never answers a device.exec (the app is mid-restart)."""

    def write(self, frame):
        if isinstance(frame, dict) and frame.get("method") == "device.exec":
            self.frames.append(frame)
            return True
        return super().write(frame)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_a_device_request_stops_waiting_when_its_connection_closes(device_chat):
    """The exec's only possible answerer closed: the call fails at once with not-connected, not at the tool's
    timeout as "did not run" (the command may well have run)."""
    from gateway import user_device_bridge
    client = _HangingDesktop(asyncio.get_running_loop())
    chat = await device_chat(client)
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        began = time.monotonic()
        call = asyncio.ensure_future(asyncio.to_thread(_call, chat, "terminal", {"command": "sleep 1; echo hi",
                                                                                   "device": "user", "timeout": 60}))
        await asyncio.sleep(1.5)  # health: allow HX013 -- the exec must be in flight when the connection closes
        client.closed = True
        result = await asyncio.wait_for(call, 20)
        assert time.monotonic() - began < 15, "the call waited past its connection's close"
        assert "not connected" in json.dumps(result), result
        assert "Hermes Desktop" not in json.dumps(result)
    finally:
        user_device_bridge.release_turn(token)
        client.closed = False
        await _close(chat)


@pytest.mark.asyncio
async def test_unanswered_device_authorization_does_not_assume_a_client(device_chat, monkeypatch):
    from gateway import user_device_bridge

    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        monkeypatch.setattr(user_device_bridge, "ask_transport", lambda *args, **kwargs: (None, None))
        result = await asyncio.to_thread(_call, chat, "terminal", {"command": "pwd", "device": "user"})
        assert result["success"] is False and "did not answer" in result["error"], result
        assert "Hermes Desktop" not in result["error"]
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_answered_device_requests_publish_nothing_into_the_session_stream(device_chat):
    """Each device.exec answered by its connection is not a session event: no ``request.cancel resolved`` per
    exec for every viewer (and the replay ring) to carry."""
    from gateway import user_device_bridge
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        ran = await asyncio.to_thread(_call, chat, "terminal", {"command": "echo hi", "device": "user"})
        assert "hi" in ran["output"], ran
        assert chat.client.requests("device.exec")
        events = [f for f in chat.client.frames if f.get("method") == "event"]
        assert not [e for e in events if "device." in json.dumps(e)], events
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_a_grant_the_app_forgot_is_asked_for_again_once(device_chat):
    """The app restarted and forgot the chat's "Allow for this chat" grant: the next call's exec is refused as an
    unknown grant, so the call asks for consent again and runs, instead of failing "did not run"."""
    from gateway import user_device_bridge
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop(), scope="session"))
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        first = await asyncio.to_thread(_call, chat, "terminal", {"command": "echo one", "device": "user"})
        assert "one" in first["output"], first
        chat.client.grants.clear()  # restart: every grant it minted is gone, the gateway still holds one
        again = await asyncio.to_thread(_call, chat, "terminal", {"command": "echo two", "device": "user"})
        assert "two" in again["output"], again
        assert len(chat.client.requests("device.authorize")) == 2
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_this_hosts_sudo_password_never_reaches_the_users_computer(device_chat, monkeypatch):
    from gateway import user_device_bridge
    monkeypatch.setenv("SUDO_PASSWORD", "host-secret-7f3a")
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        await asyncio.to_thread(_call, chat, "terminal", {"command": "sudo -k true 2>/dev/null; echo done",
                                                           "device": "user"})
        sent = json.dumps(chat.client.requests("device.exec"))
        assert "sudo -k true" in sent and "host-secret-7f3a" not in sent
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_deleting_a_session_lets_go_of_its_device_route(device_chat):
    """A deleted session's route (and the connection it holds) is pruned, with its device environments' bindings."""
    from gateway import user_device_bridge
    from gateway.session_authorities import owner_scope
    from gateway.session_mutations import retire_live_sessions
    from tools.user_device.binding import device_env_key, env_route_for_task
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        await asyncio.to_thread(_call, chat, "terminal", {"command": "true", "device": "user"})
        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        env_task = device_env_key(route, chat.session_id)
        with owner_scope(chat.authority):
            assert env_route_for_task(env_task) is route
            await asyncio.to_thread(retire_live_sessions, chat.authority, [chat.session_id])
            assert env_route_for_task(env_task) is None
        assert user_device_bridge.session_route(chat.authority, chat.session_id) is None
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_the_consent_card_shows_a_v4a_patch_sent_without_mode(device_chat, tmp_path):
    """The model-facing patch call sends ``patch`` alone: the card must show that body, not an empty replace."""
    from gateway import user_device_bridge
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    body = "*** Begin Patch\n*** Add File: added.txt\n+fresh line\n*** End Patch\n"
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        await asyncio.to_thread(_call, chat, "patch", {"patch": body, "device": "user"})
        card = chat.client.requests("device.authorize")[-1]["params"]
        assert card["summary"] == "Apply a patch" and "+fresh line" in card["detail"], card
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_a_promoted_background_job_keeps_its_once_grant(device_chat, tmp_path):
    """A trailing `&` the terminal runs as a background job (no background flag) keeps the Allow-once grant its
    polls and kill need, instead of releasing it when the starting call returns."""
    from gateway import user_device_bridge
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        started = await asyncio.to_thread(_call, chat, "terminal", {"command": "sleep 30 &", "device": "user"})
        assert started.get("session_id"), started
        assert chat.client.released == []  # the grant is still the job's
        poll = await asyncio.to_thread(_call, chat, "process_manage", {"action": "poll", "session_id": started["session_id"]})
        assert poll.get("status") == "running", poll
        killed = await asyncio.to_thread(_call, chat, "process_manage", {"action": "kill", "session_id": started["session_id"]})
        assert killed.get("status") == "killed", killed
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_a_file_past_the_apps_output_cap_arrives_whole(device_chat, tmp_path):
    """The app keeps only the last ~1 MiB of an exec's output: a 3 MB file (a large screenshot) comes back in
    chunks, byte for byte, instead of losing its head and failing."""
    import os as _os
    from gateway import user_device_bridge
    from gateway.session_authorities import owner_scope
    from tools.builtin.files.tool import _get_file_ops
    from tools.user_device.binding import device_env_key
    client = _DesktopDevice(asyncio.get_running_loop(), scope="session")
    client.output_cap = 1_048_576
    chat = await device_chat(client)
    blob = _os.urandom(3_000_000)
    (chat.work / "shot.png").write_bytes(blob)
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        await asyncio.to_thread(_call, chat, "terminal", {"command": "true", "device": "user"})  # a chat grant
        env_task = device_env_key(user_device_bridge.session_route(chat.authority, chat.session_id), chat.session_id)

        def fetch():
            with owner_scope(chat.authority):
                _get_file_ops(env_task).env.fetch_file(str(chat.work / "shot.png"), tmp_path / "got.png",
                                                       max_bytes=32 * 1024 * 1024)
        await asyncio.to_thread(fetch)
        assert (tmp_path / "got.png").read_bytes() == blob
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_a_command_that_timed_out_while_its_card_waited_never_starts_late(device_chat):
    """The app forgot the grant (it restarted) and the person answers the new card only after the command's
    timeout: the command is reported not run, and the late Allow never starts it afterwards."""
    from gateway import user_device_bridge
    from tests.waiting import wait_until
    client = _DesktopDevice(asyncio.get_running_loop())
    chat = await device_chat(client)
    marker = f"late-{uuid.uuid4().hex[:8]}"
    client.forget_on, client.hold_card = marker, threading.Event()
    token = user_device_bridge.bind_turn(_turn(chat))

    def sent():
        return [r for r in client.requests("device.exec") if marker in r["params"]["command"]]
    try:
        ran = await asyncio.to_thread(_call, chat, "terminal", {"command": f"echo {marker}", "timeout": 1,
                                                                "device": "user"})
        assert marker not in str(ran.get("output", "")).replace(f"echo {marker}", ""), ran
        client.hold_card.set()  # the late Allow
        await asyncio.to_thread(client.late_answered.wait, 10)
        with pytest.raises(AssertionError):  # nothing more is sent for the stopped command
            await asyncio.to_thread(wait_until, lambda: len(sent()) > 1, 2.0)
        assert len(sent()) == 1  # only the refused first try
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)
