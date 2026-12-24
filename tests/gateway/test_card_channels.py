"""One card, driven over every way Hermes reaches a person."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway import session_server_requests
from gateway.platforms.card_links import CardLinksMixin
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


LINK = Note(url="https://portal.test/grants/gr_1")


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
    assert not viewer_channel(session.turn).draws("note"), "an app that never said it draws cards must not be sent one"
    apply_client_capabilities(session.client, {"cards": True})

    assert _run(viewer_channel(session.turn)).state == "done"
    (frame,) = session.client.frames
    assert (frame["method"], frame["params"]["session_id"]) == ("card", "s1")
    assert [kind for kind, _ in session.events] == ["request.cancel", "card.update", "card.update"]
    assert session.events[-1][1]["state"] == "done"
    assert session_server_requests.open_requests(session.stream, "s1") == []


@pytest.mark.parametrize("code", [-32601, 4404])
def test_a_viewer_without_cards_gets_the_link_and_never_closes_the_card_of_the_one_that_draws_it(session, code):
    """A phone or Tern on the same chat as Desktop."""
    apply_client_capabilities(session.client, {"cards": True})
    other = Client()
    other.write = other.frames.append
    session.viewers.append(other)
    session.stream.fanout.write = session.client.frames.append

    def answer(card):
        (question,) = session.client.frames
        refusal = {"id": question["id"], "error": {"code": code, "message": "no"}}
        if session_server_requests.resolve(refusal, transport=other):
            session.client.presses(question, "allow")

    assert _run(viewer_channel(session.turn), LINK, observe=answer).state == "done"
    told = [frame["params"]["payload"]["message"] for frame in other.frames]
    assert [LINK.url in text for text in told] == [True]


def test_a_connect_card_waits_for_any_viewer_but_a_phone(session):
    """Tern follows it by events. A phone shows nothing, so alone on a chat it gets the links at once."""
    channel = viewer_channel(session.turn)
    assert channel.draws("connect")
    session.client.client_identity = {"name": "hermes-ios", "kind": "mobile"}
    assert not channel.draws("connect")
    session.viewers.append(Client())
    assert channel.draws("connect") and not channel.draws("note")
def test_a_turn_that_is_over_opens_no_card_in_the_next_one(session):
    apply_client_capabilities(session.client, {"cards": True})
    channel = viewer_channel(session.turn)
    session.running[0] = 2
    assert _run(channel).state == "withdrawn"
    assert session.client.frames == []


@pytest.fixture
def sidecar(monkeypatch):
    """Two apps on one sidecar session, both drawing cards."""
    from tui_gateway import server
    from tui_gateway.session_cards import SessionCards
    server_requests.reset_for_tests()
    clients, sent = [Client(), Client()], []
    monkeypatch.setitem(server._sessions, "s1", {})
    monkeypatch.setattr(server, "_session_live_transports", lambda _session: clients)
    monkeypatch.setattr(server_requests, "_clients", lambda _sid: clients)
    monkeypatch.setattr(server_requests, "_write", sent.append)
    monkeypatch.setattr(server_requests, "_emit", lambda kind, _sid, payload: sent.append({"event": kind, **payload}))
    monkeypatch.setattr(server, "_emit", lambda kind, _sid, payload: sent.append({"event": kind, **payload}))
    for client in clients:
        apply_client_capabilities(client, {"cards": True, "server_requests": True})
    yield SimpleNamespace(channel=SessionCards("s1"), clients=clients, sent=sent)
    server_requests.reset_for_tests()


def test_an_app_that_cannot_draw_a_card_leaves_it_to_the_other_and_the_answer_closes_it_everywhere(sidecar):
    unable, able = sidecar.clients

    def answer(card):
        (question,) = [frame for frame in sidecar.sent if frame.get("method") == "card"]
        if not server_requests._open:
            return
        server_requests.resolve_response({"id": question["id"], "error": {"code": -32601}}, unable)
        result = {"rev": question["params"]["rev"], "action": "allow"}
        assert server_requests.resolve_response({"id": question["id"], "result": result}, able)

    assert _run(sidecar.channel, observe=answer).state == "done"
    events = [frame["event"] for frame in sidecar.sent if "event" in frame]
    assert events == ["request.cancel", "card.update", "card.update"]


def test_a_card_no_app_can_draw_is_not_waited_for(sidecar):
    def decline(_card):
        for request in list(server_requests._open):
            for client, code in zip(sidecar.clients, (4404, -32601), strict=True):
                server_requests.resolve_response({"id": request, "error": {"code": code}}, client)

    assert _run(sidecar.channel, observe=decline).state == "withdrawn"
    assert len([frame for frame in sidecar.sent if frame.get("method") == "card"]) == 1


def test_a_terminal_that_cannot_draw_a_card_leaves_it_to_a_desktop_that_joined_after_it_opened(session):
    apply_client_capabilities(session.client, {"cards": True})
    session.stream.fanout.write = session.client.frames.append
    desktop = Client()

    def answer(_card):
        (question,) = session.client.frames
        if desktop not in session.viewers:
            apply_client_capabilities(desktop, {"cards": True})
            session.viewers.append(desktop)
            session_server_requests.resolve({"id": question["id"], "error": {"code": -32601}}, transport=session.client)
            desktop.presses(question, "allow")

    assert _run(viewer_channel(session.turn), observe=answer).state == "done"
    server_requests.forget(desktop)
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

    class Adapter(CardLinksMixin):
        async def send_card_link(self, _chat_id, text, *, label, url, metadata=None):
            assert (label, url) == ("Review", LINK.url)
            messages.append((text, metadata))
            return SimpleNamespace(success=delivered[0])

    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    adapter = Adapter()
    steps = []
    turn = SimpleNamespace(
        _ctx=SimpleNamespace(_status_adapter=adapter, _status_chat_id="42", _status_thread_metadata=None,
                             session_key="telegram:42", source=SimpleNamespace(is_bot=False)),
        make_way_for_prompt=lambda _reason: steps.append(("make way", len(messages))),
        resume_after_prompt=lambda: steps.append(("resume", len(messages))),
        _schedule=lambda coroutine, _problem: asyncio.run_coroutine_threadsafe(coroutine, loop))
    yield SimpleNamespace(turn=turn, channel=messaging_card_channel(turn), messages=messages, delivered=delivered, steps=steps)
    loop.call_soon_threadsafe(loop.stop)


def test_a_messaging_chat_gets_the_link_once_and_the_tool_resumes(chat):
    looks = iter([CardState.open, CardState.working, CardState.done])
    assert _run(chat.channel, LINK, observe=lambda card: card.change(state=next(looks))).state == "done"
    ((text, metadata),) = chat.messages
    assert "Gmail" in text and LINK.url in text
    assert metadata["is_approval_prompt"] is True, "a muted chat must still ring for a question"
    assert "reply here does not allow it" in text, "the natural answer to the question is a yes"
    assert chat.steps == [("make way", 0), ("resume", 1)], "Slack locks its typing box while the agent types"


@pytest.mark.parametrize("where", ["another program", "a bot"])
def test_a_card_nobody_would_see_is_not_waited_for(chat, where):
    chat.turn._ctx._status_adapter.reaches_person = where != "another program"
    chat.turn._ctx.source.is_bot = where == "a bot"
    assert messaging_card_channel(chat.turn) is None


def _types(adapter, chat_id="42"):
    """Whether a turn's typing loop shows typing in the chat now."""
    async def tick():
        shown = AsyncMock()
        adapter.send_typing, adapter._stop_typing_quietly = shown, AsyncMock()
        held = set(adapter._typing_paused)
        loop = asyncio.create_task(adapter._keep_typing(chat_id, interval=0.3))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        loop.cancel()
        await loop
        adapter._typing_paused.update(held)  # the end of a loop clears the chat's shared pause
        return shown.await_count > 0
    return asyncio.run(tick())


@pytest.mark.parametrize("still_waits", ["another card", "an approval", "nothing"])
def test_a_card_that_ends_shows_typing_again_only_when_nothing_else_waits(chat, still_waits):
    """Slack locks the reply box of every thread in a chat while the agent types."""
    from tests.gateway.test_slack_clarify_buttons import _make_adapter

    adapter = chat.turn._ctx._status_adapter = _make_adapter()
    adapter.send_card_link = AsyncMock(return_value=SimpleNamespace(success=True))
    other = SimpleNamespace(**{**vars(chat.turn), "_ctx": SimpleNamespace(**{**vars(chat.turn._ctx), "session_key": "telegram:42:2"})})
    second = messaging_card_channel(other)
    typing = {}

    def first_ends(card):
        typing["while it waits"] = _types(adapter)
        if still_waits == "an approval":
            adapter.pause_typing_for_chat("42")
        card.change(state=CardState.done)

    def second_waits(card):
        _run(chat.channel, LINK, observe=first_ends)
        typing["after it ended"] = _types(adapter)
        card.change(state=CardState.done)

    if still_waits == "another card":
        _run(second, LINK, observe=second_waits)
    else:
        _run(chat.channel, LINK, observe=first_ends)
        typing["after it ended"] = _types(adapter)
    assert typing == {"while it waits": False, "after it ended": still_waits == "nothing"}


def test_an_approval_answered_in_another_thread_leaves_the_card_its_typing_box(chat):
    from tests.gateway.test_slack_clarify_buttons import _make_adapter

    adapter = chat.turn._ctx._status_adapter = _make_adapter()
    adapter.send_card_link = AsyncMock(return_value=SimpleNamespace(success=True))
    typing = []

    def approval_ends(card):
        adapter.pause_typing_for_chat("42")
        adapter.resume_typing_for_chat("42")
        typing.append(_types(adapter))
        card.change(state=CardState.done)

    _run(chat.channel, LINK, observe=approval_ends)
    assert typing == [False]


def test_an_adapter_a_plugin_built_on_its_own_gets_the_link_through_the_agent(chat):
    chat.turn._ctx._status_adapter = SimpleNamespace(send=AsyncMock())
    assert messaging_card_channel(chat.turn) is None


def test_the_adapters_that_answer_a_program_say_so():
    from gateway.platforms.api_server import APIServerAdapter
    from gateway.platforms.msgraph_webhook import MSGraphWebhookAdapter
    from gateway.platforms.webhook import WebhookAdapter
    from plugins.platforms.a2a.adapter import A2AAdapter
    from plugins.platforms.raft.adapter import RaftAdapter
    from plugins.platforms.telegram.adapter import TelegramAdapter

    programs = (APIServerAdapter, WebhookAdapter, MSGraphWebhookAdapter, A2AAdapter, RaftAdapter)
    assert [adapter.reaches_person for adapter in (*programs, TelegramAdapter)] == [False] * 5 + [True]


@pytest.mark.parametrize("handler", ["_hm_busy_preempt", "_handle_active_session_busy_message"])
@pytest.mark.parametrize("internal, state", [(False, "dismissed"), (True, "expired")], ids=["the person wrote", "a wake-up"])
def test_a_message_that_only_queues_still_frees_the_agent(chat, monkeypatch, handler, internal, state):
    monkeypatch.setattr("tools.cards.run._WAIT_SLICE_SECONDS", 0.01)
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
    card = run_card(Card(NOTE, LINK, timeout_seconds=0.05), chat.channel, tick_seconds=0, on_answer=lambda *_: None,
                    observe=lambda _card: next(arrives, lambda: None)())
    assert card.state == state


@pytest.mark.parametrize("data, delivered", [(LINK, False), (Note(), True)], ids=["the platform refused it", "no link to press"])
def test_a_card_nobody_can_see_is_not_waited_for(chat, data, delivered):
    chat.delivered[0] = delivered
    assert _run(chat.channel, data).state == "withdrawn"


CONNECT_CARD = {"card_id": "card_1", "rev": 1, "card": {"type": "connect", "data": {"op_id": "op", "targets": []}},
                "state": "open", "deadline_at": 9e9, "view": {"title": "Connect"}}


def test_a_connect_card_every_window_refused_waits_for_tern_and_is_there_for_a_window_opened_later(session):
    apply_client_capabilities(session.client, {"cards": True})
    session.stream.fanout.write = session.client.frames.append
    session.viewers.append(Client())  # Tern: it follows the card by events
    answers = []
    withdraw = viewer_channel(session.turn).ask(CONNECT_CARD, answers.append)
    (question,) = session.client.frames
    session_server_requests.resolve({"id": question["id"], "error": {"code": 4404}}, transport=session.client)
    assert (answers, [r["id"] for r in session_server_requests.open_requests(session.stream, "s1")]) == ([], [question["id"]])
    answer = {"id": question["id"], "result": {"rev": 1, "action": "continue"}}
    assert session_server_requests.resolve(answer, transport=session.client)
    withdraw("resolved")
    assert answers == [answer["result"]]

    session.viewers.pop()
    viewer_channel(session.turn).ask(CONNECT_CARD, answers.append)
    session_server_requests.resolve({"id": session.client.frames[-1]["id"], "error": {"code": 4404}}, transport=session.client)
    assert answers[-1] is None, "nobody else can answer"


@pytest.mark.parametrize("attached", ["Desktop, then Tern", "only Tern"])
def test_a_sidecar_connect_card_is_there_for_a_window_opened_later(sidecar, monkeypatch, attached):
    desktop, tern = sidecar.clients
    apply_client_capabilities(tern, {"cards": False, "server_requests": False})
    if attached == "only Tern":
        sidecar.clients.remove(desktop)
        monkeypatch.setattr(server_requests, "_answerable", lambda _sid: False)
    answers = []
    sidecar.channel.ask(CONNECT_CARD, answers.append)
    (question,) = server_requests.open_requests("s1")
    if attached == "only Tern":
        assert sidecar.sent == [], "it would not know the request"
        sidecar.clients.append(desktop)
    else:
        server_requests.resolve_response({"id": question["id"], "error": {"code": 4404}}, desktop)
    assert (answers, len(server_requests.open_requests("s1"))) == ([], 1)
    server_requests.resolve_response({"id": question["id"], "result": {"rev": 1, "action": "continue"}}, desktop)
    assert answers == [{"rev": 1, "action": "continue"}]


def test_a_card_of_the_compute_host_that_desktop_refused_waits_for_tern(sidecar, monkeypatch):
    from tui_gateway import server

    desktop, tern = sidecar.clients
    apply_client_capabilities(tern, {"cards": False, "server_requests": False})
    session = {"history_lock": threading.Lock(), "_compute_host_open_request": {"id": "srq-1", "method": "card", "params": CONNECT_CARD}}
    monkeypatch.setitem(server._sessions, "s1", session)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda _session: True)
    child = []
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda: SimpleNamespace(
        respond=lambda _sid, params: child.append(params["frame"])))
    server.dispatch({"id": "srq-1", "error": {"code": 4404}}, desktop)
    assert child == [] and session["_compute_host_open_request"]["id"] == "srq-1"


@pytest.mark.parametrize("code", [-32601, 4404])
def test_a_phone_leaves_the_card_of_a_turn_in_the_compute_host_to_desktop(sidecar, monkeypatch, code):
    from tui_gateway import server

    phone, desktop = sidecar.clients
    apply_client_capabilities(phone, {"cards": False, "server_requests": True})
    session = {"history_lock": threading.Lock(), "_compute_host_open_request": {"id": "srq-1", "method": "card"}}
    monkeypatch.setitem(server._sessions, "s1", session)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda _session: True)
    child = []
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda: SimpleNamespace(
        respond=lambda _sid, params: child.append(params["frame"])))

    server.dispatch({"id": "srq-1", "error": {"code": code}}, phone)
    assert child == []
    answer = {"id": "srq-1", "result": {"rev": 1, "action": "allow"}}
    server.dispatch(answer, desktop)
    assert child == [answer]

    session["_compute_host_open_request"] = {"id": "srq-2", "method": "card"}
    refusal = {"id": "srq-2", "error": {"code": code}}
    server.dispatch(refusal, desktop)
    assert child == [answer, refusal], "nobody is left to answer"
