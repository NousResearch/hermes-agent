"""A file sent outside a turn (cron, a late notification) is uploaded with the per-user token of the
space's latest sender. That slot belongs to senders the gateway serves: a member it denies must
not take it from the owner by posting in the same space."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig

OWNER, GUEST = "owner@example.com", "guest@example.com"


def _adapter(tmp_path):
    from plugins.platforms.google_chat.adapter import GoogleChatAdapter, _ThreadCountStore

    adapter = GoogleChatAdapter(PlatformConfig(enabled=True, extra={"project_id": "p"}))
    adapter._thread_count_store = _ThreadCountStore(tmp_path / "thread_counts.json")
    adapter._acquire_user_chat_api = AsyncMock(return_value=(None, None))
    adapter._post_attachment_fallback = AsyncMock(return_value=MagicMock(success=True))
    return adapter


def _group_message(email):
    space = {"name": "spaces/S", "spaceType": "SPACE"}
    msg = {
        "name": f"spaces/S/messages/{email}",
        "sender": {"name": "users/1", "email": email, "displayName": "User", "type": "HUMAN"},
        "text": "hi",
        "argumentText": "hi",
        "thread": {"name": "spaces/S/threads/T"},
        "space": space,
    }
    return msg, {"space": space}


@pytest.mark.asyncio
@pytest.mark.parametrize("guest_verdict, uploads_as", [(False, OWNER), (True, GUEST), (None, GUEST)])
async def test_only_a_sender_the_gateway_does_not_deny_becomes_the_spaces_uploader(
        tmp_path, guest_verdict, uploads_as):
    adapter = _adapter(tmp_path)
    verdicts = {}

    def check(user_id, *_args, **_kwargs):
        return verdicts.get(user_id)  # unknown until the policy has loaded

    async def load_policy():
        verdicts.update({OWNER: True, GUEST: guest_verdict})

    check.prepare = load_policy
    adapter.set_authorization_check(check)
    for sender in (OWNER, GUEST):
        verdicts.clear()
        await adapter._build_message_event(*_group_message(sender))
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF")

    await adapter._send_file("spaces/S", str(report), caption=None, mime_hint="application/pdf")

    adapter._acquire_user_chat_api.assert_awaited_once_with(uploads_as)


@pytest.mark.asyncio
async def test_messages_waiting_for_the_policy_are_dispatched_in_arrival_order(tmp_path):
    """A message that arrives just after the policy loaded must not overtake one still waking from
    that wait: a ``/stop`` would run before its target and the older sender would keep the slot."""
    adapter = _adapter(tmp_path)
    loaded = asyncio.Event()

    async def load_policy():
        if not loaded.is_set():
            await loaded.wait()

    def check(*_args, **_kwargs):
        return True

    check.prepare = load_policy
    adapter.set_authorization_check(check)
    dispatched = []
    adapter.handle_message = AsyncMock(side_effect=lambda event: dispatched.append(event.source.user_id))

    first = asyncio.create_task(adapter._dispatch_message(*_group_message(OWNER)))
    await asyncio.sleep(0)  # the first message now waits for the policy
    loaded.set()
    await adapter._dispatch_message(*_group_message(GUEST))
    await first

    assert dispatched == [OWNER, GUEST]
    assert adapter._last_sender_by_chat["spaces/S"] == GUEST


@pytest.mark.asyncio
async def test_a_config_outage_in_the_sender_check_does_not_leave_the_message_task(tmp_path):
    """``ConfigBackendUnavailable`` is a ``SystemExit``: out of a task it ends the event loop, and so
    every profile's bots. The sender is refused by the adapter instead, which keeps the slot, and the
    runner answers the message."""
    from hermes_cli.config_backend import ConfigBackendUnavailable

    adapter = _adapter(tmp_path)
    adapter.set_authorization_check(MagicMock(side_effect=ConfigBackendUnavailable("refused"), spec=["__call__"]))
    adapter.handle_message = AsyncMock()
    adapter._last_sender_by_chat["spaces/S"] = OWNER

    await adapter._dispatch_message(*_group_message(GUEST))

    adapter.handle_message.assert_awaited_once()
    assert adapter._last_sender_by_chat["spaces/S"] == OWNER


@pytest.mark.asyncio
async def test_a_config_outage_in_the_activity_check_ends_the_turn_not_the_loop(tmp_path):
    """The typing indicator asks the runner before the turn's own containment starts. An outage there
    shows no activity, and the turn still runs (and is refused) where the outage is contained."""
    from types import SimpleNamespace

    from hermes_cli.config_backend import ConfigBackendUnavailable

    adapter = _adapter(tmp_path)
    adapter.send_typing = AsyncMock()
    outage = ConfigBackendUnavailable("refused")
    event = await adapter._build_message_event(*_group_message(GUEST))
    adapter.gateway_runner = SimpleNamespace(_is_user_authorized_for_source=MagicMock(side_effect=outage))
    adapter._message_handler = AsyncMock(side_effect=outage)
    adapter._session_tasks["session"] = asyncio.current_task()  # as handle_message registers the turn's task

    await adapter._process_message_background(event, "session")

    adapter._message_handler.assert_awaited_once()
    adapter.send_typing.assert_not_awaited()
    assert "session" not in adapter._active_sessions


@pytest.mark.asyncio
@pytest.mark.parametrize("later_verdict, notices", [(True, 1), (False, 0), ("outage", 0)])
async def test_an_admitted_turn_is_finished_after_a_passing_outage_in_the_activity_check(
        tmp_path, later_verdict, notices):
    """The activity verdict also gates the error notice and the completion step. An outage is not a
    denial: once the config is readable again, a turn the runner admitted still reports its failure."""
    from types import SimpleNamespace

    from hermes_cli.config_backend import ConfigBackendUnavailable

    adapter = _adapter(tmp_path)
    adapter.send_typing, adapter.send = AsyncMock(), AsyncMock(return_value=MagicMock(success=True))
    adapter.on_processing_complete = AsyncMock()
    event = await adapter._build_message_event(*_group_message(GUEST))
    outage = ConfigBackendUnavailable("refused")
    check = MagicMock(side_effect=outage)
    adapter.gateway_runner = SimpleNamespace(_is_user_authorized_for_source=check)

    async def admitted_then_fails(_event):
        check.side_effect = outage if later_verdict == "outage" else None
        check.return_value = later_verdict
        raise RuntimeError("unrelated")

    adapter._message_handler = admitted_then_fails
    adapter._session_tasks["session"] = asyncio.current_task()

    await adapter._process_message_background(event, "session")

    adapter.send_typing.assert_not_awaited()
    assert adapter.send.await_count == adapter.on_processing_complete.await_count == notices
