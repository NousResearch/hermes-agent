"""``/setup-files`` is handled inside the Google Chat adapter, before the runner's allowlist
check. It must only run for a sender that check accepts; anyone else goes on to
``handle_message`` so the runner's normal deny or pairing path answers them."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig

ALLOWED = "alice@example.com"


def _adapter(auth_check):
    from plugins.platforms.google_chat.adapter import GoogleChatAdapter

    adapter = GoogleChatAdapter(PlatformConfig(enabled=True, extra={"project_id": "p"}))
    adapter.replies = []
    adapter._create_message = AsyncMock(side_effect=lambda _chat, body: adapter.replies.append(body["text"]))
    adapter.handle_message = AsyncMock()
    adapter.set_authorization_check(auth_check)
    return adapter


def _allowlist(user_id, _chat_type=None, _chat_id=None, **_kwargs):
    return user_id == ALLOWED


def _dm(text, email):
    space = {"name": "spaces/S", "spaceType": "DIRECT_MESSAGE"}
    msg = {
        "name": "spaces/S/messages/M",
        "sender": {"name": "users/1", "email": email, "displayName": "User", "type": "HUMAN"},
        "text": text,
        "argumentText": text,
        "thread": {"name": "spaces/S/threads/T"},
        "space": space,
    }
    return msg, {"space": space}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [None, "relay-123"])
async def test_restored_relay_reply_keeps_asker(tmp_path, name):
    from gateway.session_envelope import restore_native, snapshot_native
    from gateway.session_ingress import _adapter_turn

    adapter = _adapter(_allowlist)
    adapter._acquire_user_chat_api = AsyncMock(return_value=(None, None))
    runner = MagicMock()
    runner.config.multiplex_profiles = False
    runner._adapter_for_source.return_value = adapter
    runner.session_store._generate_session_key.return_value = "route"
    relay = {"space_name": "spaces/S", "sender_email": ALLOWED, "text": "report"}
    if name is not None:
        relay["message_name"] = name
    event = await adapter._build_message_event(*adapter._prepare_inbound(relay))
    restored = restore_native(snapshot_native(runner, event))
    await adapter._build_message_event(*_dm("hello", "bob@example.com"))
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF")
    with _adapter_turn(adapter, restored):
        await adapter.send_document("spaces/S", str(report))
    adapter._acquire_user_chat_api.assert_awaited_once_with(ALLOWED)


@pytest.mark.asyncio
@pytest.mark.parametrize("photo", [True, False])
async def test_busy_reply_keeps_sender_when_another_message_flushes_it(tmp_path, photo):
    from tests.waiting import async_wait_until

    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF")
    adapter = _adapter(lambda *_args, **_kwargs: True)
    del adapter.handle_message
    adapter._download_attachment = AsyncMock(return_value=(str(tmp_path / "photo.png"), "image/png"))
    adapter._acquire_user_chat_api = AsyncMock(return_value=(None, None))

    class Runner:
        session_authority = object()

        async def handle(self, event):
            if event.source.user_id == ALLOWED:
                return f"MEDIA:{report}"

    adapter.set_message_handler(Runner().handle)
    adapter._busy_text_debounce_seconds = adapter._busy_text_hard_cap_seconds = 60
    adapter._busy_text_mode = "queue"
    first, envelope = _dm("" if photo else "report", ALLOWED)
    first["space"]["spaceType"] = "SPACE"
    if photo:
        first["attachment"] = [{"contentType": "image/png"}]
    alice = await adapter._build_message_event(first, envelope)
    key = adapter._event_session_key(alice)
    adapter._active_sessions[key] = asyncio.Event()
    held = asyncio.create_task(adapter.handle_message(alice))
    await async_wait_until(lambda: key in getattr(adapter, "_shared_bursts", {}))
    adapter._busy_text_debounce_seconds = adapter._busy_text_hard_cap_seconds = 0.01
    text, _ = _dm("hello", "bob@example.com")
    text.update(name="spaces/S/messages/B", space=first["space"])
    text["sender"]["name"] = "users/2"
    await adapter.handle_message(await adapter._build_message_event(text, envelope))
    await held
    adapter._acquire_user_chat_api.assert_awaited_once_with(ALLOWED)


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["/setup-files", "/setup-files start", "/setup-files revoke"])
async def test_sender_outside_the_allowlist_is_not_served_by_setup_files(text):
    adapter = _adapter(_allowlist)

    await adapter._dispatch_message(*_dm(text, "mallory@example.com"))

    assert adapter.replies == []
    adapter.handle_message.assert_awaited_once()
    assert adapter.handle_message.await_args.args[0].source.user_id == "mallory@example.com"


@pytest.mark.asyncio
async def test_allowlisted_sender_still_gets_setup_files():
    adapter = _adapter(_allowlist)

    await adapter._dispatch_message(*_dm("/setup-files", ALLOWED))

    assert len(adapter.replies) == 1
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_setup_files_is_not_served_when_no_authorization_check_is_wired():
    adapter = _adapter(None)

    await adapter._dispatch_message(*_dm("/setup-files", ALLOWED))

    assert adapter.replies == []
    adapter.handle_message.assert_awaited_once()
