"""One card, driven over every way Hermes reaches a person."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway import run_turn_cards, session_server_requests
from gateway.local_desktop_ui import _card_channel as viewer_channel
from gateway.run_turn_cards import messaging_card_channel
from tools.cards.model import CardAction, CardDefinition, CardLink, CardModel, CardState, CardView
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_telegram_fifo_grace import _busy_telegram_turn
from tools.cards.run import Card, run_card
from tui_gateway import server_requests
from tui_gateway.connection_capabilities import apply_client_capabilities


class Note(CardModel):
    url: str | None = None


NOTE = CardDefinition("note", Note, lambda data: CardView(
    title="Let this agent use your Gmail?", detail="To find the invoice",
    actions=[CardAction(id="allow", label="Allow", role="primary"), CardAction(id="no", label="Not now", role="decline")],
    link=CardLink(label="Review", url=data.url) if data.url else None))


def _run(channel, data=Note(), **options):
    return run_card(Card(NOTE, data, timeout_seconds=5), channel, tick_seconds=0,
                    on_answer=lambda card, _answer: card.change(state=CardState.done), **options)


class Client:
    """A connected app. It draws cards once it says so."""

    auth_identity = None
    closed = False

    def __init__(self):
        self.frames = []

    def presses(self, frame, action):
        answer = {"id": frame["id"], "result": {"rev": frame["params"]["rev"], "action": action}}
        threading.Thread(target=session_server_requests.resolve, args=(answer,), kwargs={"transport": self}).start()


@pytest.fixture
def session():
    server_requests.reset_for_tests()
    client, events = Client(), []
    viewers = [client]

    def write(frame):
        client.frames.append(frame)
        client.presses(frame, "allow")

    stream = SimpleNamespace(fanout=SimpleNamespace(transports=lambda: viewers, write=write),
                             publish=lambda _sid, payload, *, event_type: events.append((event_type, payload)))
    running = [1]

    def check_generation(_session_id, generation):
        if generation != running[0]:
            raise AuthorityRefusal("stale_generation")

    authority = SimpleNamespace(sessions={"s1": SimpleNamespace(event_stream=stream)},
                                check_approval_generation=check_generation)
    turn = SimpleNamespace(_approval_owner=(authority, "s1", 1),
                           _publish_execution=lambda kind, payload: events.append((kind, payload)))
    yield SimpleNamespace(client=client, events=events, stream=stream, turn=turn, running=running, viewers=viewers)
    server_requests.reset_for_tests()


def test_an_attached_app_answers_the_card_and_every_window_sees_it_settle(session):
    assert viewer_channel(session.turn) is None, "an app that never said it draws cards must not be sent one"
    apply_client_capabilities(session.client, {"cards": True})

    assert _run(viewer_channel(session.turn)).state == "done"
    (frame,) = session.client.frames
    assert (frame["method"], frame["params"]["session_id"]) == ("card", "s1")
    assert [kind for kind, _ in session.events] == ["request.cancel", "card.update", "card.update"]
    assert session.events[-1][1]["state"] == "done"
    assert session_server_requests.open_requests(session.stream, "s1") == []


def test_a_window_that_cannot_draw_cards_keeps_the_link_for_everyone(session):
    apply_client_capabilities(session.client, {"cards": True})
    session.viewers.append(Client())
    assert viewer_channel(session.turn) is None


def test_a_turn_that_is_over_opens_no_card_in_the_next_one(session):
    apply_client_capabilities(session.client, {"cards": True})
    channel = viewer_channel(session.turn)
    session.running[0] = 2
    assert _run(channel).state == "withdrawn"
    assert session.client.frames == []


def test_the_older_sidecar_shows_a_card_or_leaves_the_link(monkeypatch):
    from tui_gateway import server
    from tui_gateway.session_cards import session_card_channel
    client = Client()
    server_requests.reset_for_tests()
    monkeypatch.setitem(server._sessions, "s1", {"transport": client})
    monkeypatch.setattr(server, "_transport_is_live_peer", lambda _peer: True)
    assert session_card_channel("s1") is None
    apply_client_capabilities(client, {"cards": True})
    assert session_card_channel("s1") is not None
    server_requests.reset_for_tests()


def test_a_window_that_reconnects_is_handed_the_open_card_again(session):
    apply_client_capabilities(session.client, {"cards": True})
    session.stream.fanout.write = session.client.frames.append
    replayed = []

    def reconnect(card):
        waiting = session_server_requests.open_requests(session.stream, "s1")
        if waiting and not replayed:
            replayed.extend(waiting)
            session.client.presses(waiting[0], "no")

    assert _run(viewer_channel(session.turn), observe=reconnect).state == "declined"
    assert replayed[0]["params"]["view"]["title"] == "Let this agent use your Gmail?"


@pytest.fixture
def chat():
    """A messaging chat on a running loop; ``delivered`` is what the platform says about each message."""
    messages, delivered = [], [True]

    async def send(*, chat_id, content, metadata):
        messages.append((content, metadata))
        return SimpleNamespace(success=delivered[0])

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    turn = SimpleNamespace(
        _ctx=SimpleNamespace(_status_adapter=SimpleNamespace(send=send), _status_chat_id="42", _status_thread_metadata=None,
                             session_key="telegram:42"),
        _schedule=lambda coroutine, _problem: asyncio.run_coroutine_threadsafe(coroutine, loop))
    yield SimpleNamespace(channel=messaging_card_channel(turn), messages=messages, delivered=delivered)
    loop.call_soon_threadsafe(loop.stop)


LINK = Note(url="https://portal.test/grants/gr_1")


def test_a_messaging_chat_gets_the_link_once_and_the_tool_resumes(chat):
    looks = iter([CardState.open, CardState.working, CardState.done])
    assert _run(chat.channel, LINK, observe=lambda card: card.change(state=next(looks))).state == "done"
    ((text, metadata),) = chat.messages
    assert "Gmail" in text and LINK.url in text
    assert metadata["is_approval_prompt"] is True, "a muted chat must still ring for a question"


def test_a_message_sent_instead_frees_the_agent(chat):
    card = _run(chat.channel, LINK, observe=lambda _card: run_turn_cards.dismiss_cards("telegram:42"))
    assert card.state == "dismissed"


@pytest.mark.parametrize("handler", ["_hm_busy_preempt", "_handle_active_session_busy_message"])
@pytest.mark.parametrize("internal, state", [(False, "dismissed"), (True, "expired")], ids=["the person wrote", "a wake-up"])
def test_a_message_that_only_queues_still_frees_the_agent(chat, handler, internal, state):
    runner, event, source, _key = _busy_telegram_turn()
    event.internal = internal
    runner._effective_busy_text_mode = lambda _source: "queue"
    runner._authorize_source_prepared = AsyncMock(return_value=True)
    runner._admit_bot_message_for_source = runner._admit_bot_chain = lambda _event: True
    runner._mute_drops = lambda _event: False
    runner._busy_command_turn = AsyncMock(return_value=(False, None))
    runner._queue_or_replace_pending_event = lambda _key, _event: None
    args = (event, source, "telegram:42") if handler == "_hm_busy_preempt" else (event, "telegram:42")
    arrives = iter([lambda: asyncio.run(getattr(runner, handler)(*args))])
    card = run_card(Card(NOTE, LINK, timeout_seconds=0.8), chat.channel, tick_seconds=0, on_answer=lambda *_: None,
                    observe=lambda _card: next(arrives, lambda: None)())
    assert card.state == state


@pytest.mark.parametrize("data, delivered", [(LINK, False), (Note(), True)], ids=["the platform refused it", "no link to press"])
def test_a_card_nobody_can_see_is_not_waited_for(chat, data, delivered):
    chat.delivered[0] = delivered
    assert _run(chat.channel, data).state == "withdrawn"
