"""The chat wake for tests: one turn for each chat with all that waits, and its promises on every model call."""

import dataclasses

import pytest

from approval.context import _UNATTENDED_TURN_STARTERS
from gateway.app_events import AppItems, take_app_items
from gateway.config import GatewayConfig
from gateway.platforms.event import MessageEvent
from gateway.response_filters import display_metadata_for_event
from gateway.run import GatewayRunner
from gateway.session_authority import initialize_session_authority
from gateway.session_contract import SessionActor
from gateway.session_envelope import restore_native
from gateway.session_local import create_local_session
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import Text
from tests.gateway.test_automation_compression_media import _admit_human, _discord_owner
from tests.gateway.test_events_client import INCARNATION, event
from tests.waiting import async_wait_until
from tools.connectors.data_use import session_data_use
from tools.connectors.event_inbox import EventInbox


def _events(tmp_path, *raws):
    inbox = EventInbox(tmp_path / "event_inbox.db")
    inbox.save("agent_1", INCARNATION, len(raws), raws)
    return AppItems("default", None, inbox.waiting("default", "agent_1"))


def _of_chat(waiting, session_key):
    return dataclasses.replace(waiting, items=tuple(
        dataclasses.replace(item, session_key=session_key if item.chat else None) for item in waiting.items))


@pytest.mark.asyncio
async def test_a_chat_gets_one_turn_with_all_that_waits_and_nothing_twice(tmp_path, monkeypatch):
    runner, _, authority, source = await _discord_owner(tmp_path, monkeypatch)
    root = (await _admit_human(runner, authority, MessageEvent(text="hi", source=source, message_id="h"))).ref.session_id
    key = runner.session_store._generate_session_key(source)
    mail, issue = event(1, app="gmail", chat="c_1", data_use=["no_training"]), event(2, chat="c_1")
    waiting = _of_chat(_events(tmp_path, mail, issue, event(3)), key)
    assert await take_app_items(runner, waiting)
    # The gateway stops before the inbox notes it, and one more arrives.
    again = _of_chat(_events(tmp_path, mail, issue, event(3), event(4, chat="c_1")), key)
    assert await take_app_items(runner, again)
    assert await take_app_items(runner, again)

    _human, first, second = authority.persistence.admissions.list(session_id=root, pending_only=False)
    assert "2 events" in first.payload["text"] and "Issue 1" in first.payload["text"] and "Issue 2" in first.payload["text"]
    assert "Issue 4" in second.payload["text"] and "Issue 1" not in second.payload["text"]
    turns = [restore_native(row.payload, runner) for row in (first, second)]
    assert [display_metadata_for_event(turn).get("data_use") for turn in turns] == [["no_training"], None]
    assert {turn.turn_origin() for turn in turns} <= _UNATTENDED_TURN_STARTERS.keys()


@pytest.mark.asyncio
async def test_a_terminal_chat_that_nobody_looks_at_gets_its_turn(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    viewer = SessionActor("me", "default", frozenset({"session:create", "session:submit", "session:read"}), "viewer")
    chat = create_local_session(authority, viewer, {"request_id": "cli", "source": "cli", "model": "m", "toolsets": []})
    turns = []

    async def turn(turn_event):
        turns.append(turn_event)
        return "[SILENT]"

    monkeypatch.setattr(runner, "_handle_message", turn)
    waiting = _of_chat(_events(tmp_path, event(1, chat="c_1", data_use=["no_training"])),
                       authority.sessions[chat.session_id].route)
    assert await take_app_items(runner, waiting)
    await async_wait_until(lambda: turns, what="the turn")
    assert turns[0].metadata["data_use"] == ["no_training"] and "Issue 1" in turns[0].text


@pytest.mark.parametrize("data_use, provider", [(["no_training"], {"data_collection": "deny"}), (None, None)])
def test_every_model_call_of_the_turn_carries_the_promise(fake_llm, tmp_path, monkeypatch, data_use, provider):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    fake_llm.push(Text("ok"))
    agent = AIAgent(api_key="x", base_url=fake_llm.base_url, provider="nous", model="fake-model",
                    api_mode="chat_completions", quiet_mode=True, skip_context_files=True, skip_memory=True)
    side_calls = []
    agent.run_conversation("[App events] ...", stream_callback=lambda *_args: side_calls.append(session_data_use()),
                           persist_user_display_metadata={"data_use": data_use} if data_use else {"presentation": "notice"})
    [body] = fake_llm.main_requests()
    assert body.get("provider") == provider and "data_use" not in body["messages"][-1]
    assert set(side_calls) == {frozenset(data_use or ())}
