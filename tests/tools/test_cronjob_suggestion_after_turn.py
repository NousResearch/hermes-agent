"""A turn's job suggestion never holds the turn (review of 88efed60, finding 1).

Before: ``finish`` asked the turn-end card inside ``run_conversation``, so the reply and the chat waited up
to ``approvals.timeout`` for a suggestion nobody asked for. Now a messaging chat's turn returns at once and
its card is shown under the delivered reply, answerable across later turns; where the card cannot outlive
the turn (a local viewer), the reply is on screen before the card and new input dismisses it.
"""

import contextvars
import os
import queue
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import model_tools  # discovery registers cronjob_manage
from agent.context_engine import ContextEngine
from tests.tools.cronjob_approval_support import _CREATE, _in_turn, cron_store_env
from tests.waiting import wait_until

_TWO = [{**_CREATE, "name": "Check-in", "schedule": "in 3h", "repeat": None},
        {**_CREATE, "name": "Pack", "schedule": "in 5h", "repeat": None}]


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """A messaging chat's turn: the notifier publishes the after-turn transport and the reply hook."""
    from approval import gate
    from approval.context import reset_current_session_key, set_current_session_key
    yield_from = cron_store_env(tmp_path, monkeypatch)
    store = next(yield_from)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    shown, hooks = [], []

    def notify(_data):
        raise AssertionError("a suggestion is never shown through the finished turn's own notifier")
    notify.background_notify = shown.append
    notify.after_reply = lambda callback: hooks.append(callback) or True

    def turn(*creates, session="sess-chat"):
        gate.register_gateway_notify("chat", notify)
        token = set_current_session_key("chat")
        try:
            return _in_turn(*creates, session=session)
        finally:  # the turn ends: its notifier goes, as the gateway's turn runner does
            reset_current_session_key(token)
            gate.unregister_gateway_notify("chat")
    yield SimpleNamespace(store=store, shown=shown, hooks=hooks, turn=turn)
    gate.clear_session("chat")
    next(yield_from, None)


def _note(session="sess-chat"):
    from cron.session_notes import pop_session_notes
    return wait_until(lambda: pop_session_notes(session), what="the note for the model's next turn")


def test_a_messaging_turn_returns_first_and_its_card_lands_under_the_reply(chat):
    from approval import gate
    results = chat.turn(*_TWO)
    assert all(r.get("proposed") for r in results)
    # The turn returned with nothing shown: the card waits for the reply's delivery, not the other way round.
    assert chat.shown == [] and len(chat.hooks) == 1 and chat.store.load_jobs() == []
    chat.hooks[0]()  # the reply went out
    card = wait_until(lambda: chat.shown and chat.shown[0], what="the card under the reply")
    assert [job["name"] for job in card["jobs"]] == ["Check-in", "Pack"]
    assert gate.resolve_gateway_approval("chat", "once", request_id=card["request_id"], include=[2]) == 1
    note = _note()
    assert [j["name"] for j in chat.store.load_jobs()] == ["Pack"]
    assert 'saved "Pack"' in note and 'left out "Check-in"' in note


def test_a_card_shown_after_a_newer_message_quotes_the_one_that_led_to_it(chat, monkeypatch):
    """The agent is reused: by the time the card (or a kept job's own card) is shown, it holds a later message."""
    from agent.subagent_lifecycle import bind_subagent_parent
    from approval import gate, smart
    from tools import cronjob_consent
    monkeypatch.setattr(smart, "smart_job_review", lambda msg, job: "escalate")
    agent = SimpleNamespace(_turn_user_request="I fly to Lisbon tonight", session_id="sess-chat")
    with bind_subagent_parent(agent):
        chat.turn(_TWO[0])
    agent._turn_user_request = "what is 2+2?"
    chat.hooks[0]()
    card = wait_until(lambda: chat.shown and chat.shown[0], what="the card under the reply")
    assert 'you said "I fly to Lisbon tonight"' in card["description"], card["description"]
    # The job came to act outward while the card waited, so its save asks again, about the same request.
    monkeypatch.setattr(cronjob_consent, "outward_reasons", lambda job: ["it posts to #eng"])
    gate.resolve_gateway_approval("chat", "once", request_id=card["request_id"])
    own = wait_until(lambda: len(chat.shown) > 1 and chat.shown[1], what="the kept job's own card")
    assert 'you said "I fly to Lisbon tonight"' in own["description"], own["description"]
    gate.resolve_gateway_approval("chat", "deny", request_id=own["request_id"])
    assert "Check-in" in _note() and chat.store.load_jobs() == []


def test_typing_past_the_cli_panel_tells_the_model_it_was_dismissed_not_declined(tmp_path, monkeypatch):
    from hermes_cli.cli_approval_panel import approval_enter
    from tests.tools.cronjob_approval_support import _asking
    gen = cron_store_env(tmp_path, monkeypatch)
    store = next(gen)
    try:
        answers = queue.Queue()
        cli = SimpleNamespace(_approval_state={"kind": "schedule", "choices": ["once", "session", "deny"],
                                               "response_queue": answers})
        app = SimpleNamespace(current_buffer=SimpleNamespace(text="and book a taxi too"),
                              loop=SimpleNamespace(call_soon=lambda fn, *args: fn(*args)))
        assert approval_enter(cli, SimpleNamespace(app=app)) is False
        _asking(monkeypatch, answers.get_nowait())
        _in_turn(*_TWO, session="sess-cli")
        note = _note("sess-cli")
        assert "sent a new message" in note and "declined" not in note and store.load_jobs() == []
    finally:
        next(gen, None)


def test_a_later_suggestion_waits_behind_the_open_one_so_a_typed_selection_names_one_card(chat):
    from approval import gate
    chat.turn(*_TWO)
    chat.turn({**_CREATE, "name": "Water plants", "schedule": "in 7h", "repeat": None})
    for hook in chat.hooks:
        hook()
    first = wait_until(lambda: chat.shown and chat.shown[0], what="the first card")
    assert len(chat.shown) == 1 and len(gate.list_gateway_approvals("chat")) == 1
    gate.resolve_gateway_approval("chat", "deny", request_id=first["request_id"])
    second = wait_until(lambda: len(chat.shown) > 1 and chat.shown[1], what="the next card, once the first settled")
    assert "Water plants" in second["description"] and chat.store.load_jobs() == []


@pytest.mark.parametrize("ending, said", [
    ("timeout", "did not answer the schedule card in time"),
    ("reset_open", "Nobody could answer the schedule card"),
    ("reset_before", "reset before the card"),
])
def test_a_card_nobody_answers_saves_nothing_and_says_why(chat, monkeypatch, ending, said):
    from approval import context as approval_context, gate
    monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 1 if ending == "timeout" else 300)
    chat.turn(*_TWO)
    if ending == "reset_before":  # the chat was reset (/new, a disconnect) before the reply went out
        gate.clear_session("chat")
    chat.hooks[0]()
    if ending == "reset_open":
        wait_until(lambda: chat.shown, what="the card")
        gate.clear_session("chat")
    assert said in _note() and chat.store.load_jobs() == []


def test_where_the_card_cannot_outlive_the_turn_the_reply_comes_first_and_new_input_dismisses_it(
        tmp_path, monkeypatch):
    """A local viewer's prompts ride the turn's own stream: the card stays at the turn's end, after the reply
    is on screen, and the person's next message withdraws it (never an allow, never a deny), while a required
    approval waiting beside it stays open."""
    from approval import gate
    from approval.context import reset_current_session_key, set_current_session_key
    from approval.gateway_wait import _ApprovalEntry
    from gateway.session_busy_controls import dismiss_job_suggestions
    from tools.cronjob_turn_proposals import turn_job_proposals
    from tools.registry import registry
    gen = cron_store_env(tmp_path, monkeypatch)
    store = next(gen)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    order, cards = [], []

    def notify(data):  # no ``background_notify``: nothing outlives this turn
        order.append("card")
        cards.append(data)
    agent = SimpleNamespace(session_id="sess-local", _has_stream_consumers=lambda: True,
                            _interim_content_was_streamed=lambda _text: False,
                            _fire_stream_delta=lambda text: order.append(("reply", text)))
    required = _ApprovalEntry({"command": "rm -rf /srv/data", "request_id": "cmd"})
    gate.register_gateway_notify("chat", notify)
    done = threading.Event()

    def turn():
        token = set_current_session_key("chat")
        try:
            with turn_job_proposals(agent) as proposals:
                for create in _TWO:
                    registry.dispatch("cronjob_manage", create)
                proposals.result = {"completed": True, "final_response": "Here is your trip plan."}
        finally:
            reset_current_session_key(token)
            done.set()
    threading.Thread(target=contextvars.copy_context().run, args=(turn,), daemon=True).start()
    try:
        card = wait_until(lambda: cards and cards[0], what="the turn-end card")
        assert order == [("reply", "Here is your trip plan."), "card"]  # the answer is on screen first
        gate._gateway_queues["chat"].append(required)
        live = SimpleNamespace(controls=SimpleNamespace(pending={card["request_id"]: ("chat", {}), "cmd": ("chat", {})}))
        assert dismiss_job_suggestions(SimpleNamespace(sessions={"s": live}), SimpleNamespace(session_id="s")) == 1
        assert done.wait(10), "the turn still waits on a dismissed suggestion"
        assert gate.list_gateway_approvals("chat") == [required.data] and required.result is None
        from cron.session_notes import pop_session_notes
        assert "sent a new message" in pop_session_notes("sess-local") and store.load_jobs() == []
    finally:
        gate.unregister_gateway_notify("chat")
        gate.clear_session("chat")
        next(gen, None)


@pytest.mark.asyncio
async def test_a_message_the_desktop_composer_queues_reaches_the_owner_and_dismisses_the_suggestion(tmp_path, monkeypatch):
    """Desktop's composer, with an approval card open on its session, sends a typed message as a queued
    ``prompt.submit`` (``use-composer-submit.ts::submitWhileBusy`` -> ``queueCurrentDraft`` -> the canonical
    FIFO). That admission is the owner's signal: the open job suggestion is withdrawn (the turn ends and the
    message runs next), and a required approval shown beside it stays open."""
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry
    from approval.schedule_card import DISMISSED_BY_INPUT
    from tests.gateway.test_session_authority_cancel_settlement import _authority, _submit
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)
    suggestion = _ApprovalEntry({"command": "<cronjob_manage>", "kind": "schedule", "pattern_key": "cron_create",
                                 "request_id": "jobs"})
    command = _ApprovalEntry({"command": "rm -rf /srv/data", "request_id": "cmd"})
    gate._gateway_queues["route"] = [suggestion, command]
    authority.sessions["s"].controls.pending.update({"jobs": ("route", {}), "cmd": ("route", {})})
    try:
        with db:
            receipt = await _submit(authority, "typed-while-the-card-shows", "and book a taxi too")
        assert receipt.admission_id  # admitted to the FIFO: nothing typed is lost
        assert suggestion.event.is_set() and suggestion.cancelled == DISMISSED_BY_INPUT and suggestion.result is None
        assert not command.event.is_set() and gate.list_gateway_approvals("route") == [command.data]
    finally:
        gate._gateway_queues.pop("route", None)


def _card(prompt_id, *, optional=True, once_only=False):
    """A schedule card's data: a suggestion, or a job that acts outward (required, asked once only)."""
    return {"command": "<cronjob_manage>", "description": "Pack", "kind": "schedule", "request_id": prompt_id,
            "pattern_key": "cron_create" if optional else "cron_create_outward",
            "allow_session": optional and not once_only, "allow_permanent": optional and not once_only}


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["redirect", "steer"])
async def test_typing_past_a_turn_end_card_returns_the_message_for_readmission(tmp_path, monkeypatch, verb):
    from types import SimpleNamespace
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry
    from approval.schedule_card import DISMISSED_BY_INPUT
    from gateway.session_busy_controls import correct
    from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority

    db, authority = _authority(tmp_path, monkeypatch)
    authority.executing["s"] = 1
    authority.adopt_agent("s", 1, object())  # the loop is over: no agent method can take more input
    suggestion = _ApprovalEntry(_card("jobs"))
    authority.sessions["s"].controls.pending["jobs"] = ("route", suggestion.data)
    gate._gateway_queues["route"] = [suggestion]
    try:
        with db:
            reply = await correct(SimpleNamespace(authority=authority, actor=ACTOR), REF,
                                  {"text": "and book a taxi", "execution_generation": 1}, verb=verb)
        assert suggestion.cancelled == DISMISSED_BY_INPUT
        assert reply == {"status": "rejected", "delivered": False, "text": "and book a taxi",
                         "execution_generation": 1, "authority_epoch": authority.epoch}
    finally:
        gate._gateway_queues.pop("route", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["submit", "steer"])
async def test_input_past_an_open_question_dismisses_only_the_suggestion(tmp_path, monkeypatch, verb):
    """A clarification waits in the same table as the cards, under its own entry instead of an approval
    route. Input sent past it is accepted (it failed after its commit as an internal error), the question
    stays open, and a suggestion beside it is still withdrawn."""
    from approval import gate
    from approval.clarify_gateway import _ClarifyEntry
    from approval.gateway_wait import _ApprovalEntry
    from approval.schedule_card import DISMISSED_BY_INPUT
    from gateway.session_busy_controls import correct
    from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit

    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)
    authority.executing["s"] = 1
    authority.adopt_agent("s", 1, object())
    question = _ClarifyEntry(clarify_id="ask", session_key="route", question="Pick a color", choices=["BLUE", "GREEN"])
    suggestion = _ApprovalEntry(_card("jobs"))
    controls = authority.sessions["s"].controls
    controls.register_clarify("s", 1, question)
    controls.pending["jobs"] = ("route", suggestion.data)
    gate._gateway_queues["route"] = [suggestion]
    try:
        with db:
            if verb == "submit":
                assert (await _submit(authority, "typed-past-the-question")).admission_id
            else:
                reply = await correct(SimpleNamespace(authority=authority, actor=ACTOR), REF,
                                      {"text": "and book a taxi", "execution_generation": 1}, verb=verb)
                assert (reply["status"], reply["delivered"]) == ("rejected", False)
        assert suggestion.cancelled == DISMISSED_BY_INPUT
        assert not question.event.is_set() and "ask" in controls.pending
    finally:
        gate._gateway_queues.pop("route", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["redirect", "steer"])
async def test_a_second_message_before_the_dismissed_cards_turn_returns_is_handed_back_too(tmp_path, monkeypatch, verb):
    """The first message closed the card, but the turn is still writing its outcome: its loop is over, so no
    drain will read a steer and no request is left to redirect. The second message comes back for
    readmission as well, and the same cached agent takes a correction again in its next turn."""
    import asyncio
    from approval import gate
    from approval.context import reset_current_session_key, set_current_session_key
    from gateway.session_busy_controls import correct
    from tests.agent.test_steer import _bare_agent
    from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority
    from tests.waiting import async_wait_until
    from tools.cronjob_turn_proposals import turn_job_proposals
    from tools.registry import registry

    gen = cron_store_env(tmp_path / "cron", monkeypatch)
    store = next(gen)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "desktop")
    db, authority = _authority(tmp_path, monkeypatch)
    settling, let_return = threading.Event(), threading.Event()
    agent = _bare_agent()
    agent.session_id = "s"
    agent._emit_status_kind = lambda *_a, **_k: (settling.set(), let_return.wait(30))
    authority.executing["s"] = 1
    authority.adopt_agent("s", 1, agent)
    gate.register_gateway_notify("route", lambda data: authority.register_approval("s", 1, "route", data))

    def turn():
        token = set_current_session_key("route")
        try:
            with turn_job_proposals(agent) as proposals:
                registry.dispatch("cronjob_manage", _TWO[0])
                proposals.result = {"completed": True, "final_response": "Here is your trip plan."}
        finally:
            reset_current_session_key(token)

    def send(text, generation, how=verb):
        return correct(SimpleNamespace(authority=authority, actor=ACTOR), REF,
                       {"text": text, "execution_generation": generation}, verb=how)
    worker = threading.Thread(target=contextvars.copy_context().run, args=(turn,), daemon=True)
    try:
        with db:
            worker.start()
            await async_wait_until(lambda: authority.sessions["s"].controls.pending, what="the turn-end card")
            first = await send("and book a taxi", 1)
            assert await asyncio.to_thread(settling.wait, 10), "the dismissed card did not settle"
            assert gate.list_gateway_approvals("route") == [] and worker.is_alive()
            second = await send("for two people", 1)
            assert [(r["status"], r.get("delivered"), r["text"]) for r in (first, second)] == [
                ("rejected", False, "and book a taxi"), ("rejected", False, "for two people")]
            assert agent._pending_steer is None  # not also buffered: readmitting it runs it once
            let_return.set()
            await asyncio.to_thread(worker.join, 10)
            authority.executing["s"] = 2  # the next turn reuses the cached agent
            authority.adopt_agent("s", 2, agent)
            assert (await send("window seat", 2, "steer"))["status"] == "queued"
            assert agent._pending_steer == "window seat" and store.load_jobs() == []
    finally:
        let_return.set()
        gate.unregister_gateway_notify("route")
        gate.clear_session("route")
        next(gen, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("once_only", [False, True])  # True: an offered job that can act beyond the chat
@pytest.mark.parametrize("queued_by, dismissed", [("person", True), ("automation", False)])
async def test_a_follow_up_queued_before_the_card_opens_dismisses_the_suggestion(
        tmp_path, monkeypatch, queued_by, dismissed, once_only):
    """The message was committed while the reply was still being written, so its own dismissal found no card.
    The card that opens after it must not hold it; a required card, and a queue holding only Hermes' own
    notices, are left alone, and the queued row is untouched."""
    import asyncio
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry
    from approval.schedule_card import INPUT_CAME_FIRST
    from tests.gateway.test_session_authority_cancel_settlement import _authority, _submit
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)
    suggestion, outward = _ApprovalEntry(_card("jobs", once_only=once_only)), _ApprovalEntry(_card("outward", optional=False))
    try:
        with db:
            if queued_by == "person":
                await _submit(authority, "typed-first", "and book a taxi too")
            else:
                authority.persistence.admissions.admit(
                    epoch=authority.epoch, principal_id="human", session_id="s", request_id="notice",
                    payload={"text": "a process finished", "local_automation_v1": {"kind": "process"}})
            authority.executing["s"] = 1  # the turn that proposed the jobs still runs
            gate._gateway_queues["route"] = [suggestion, outward]
            for entry in (outward, suggestion):  # the agent thread, inside the gate's notify
                await asyncio.to_thread(authority.register_approval, "s", 1, "route", entry.data)
            assert suggestion.event.is_set() is dismissed and suggestion.result is None
            assert suggestion.cancelled == (INPUT_CAME_FIRST if dismissed else None)
            assert not outward.event.is_set() and outward.data in gate.list_gateway_approvals("route")
            assert [row.status for row in authority.persistence.admissions.list(session_id="s")] == ["queued"]
    finally:
        gate._gateway_queues.pop("route", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("sender", ["person", "hosted_room"])
@pytest.mark.parametrize("order", ["card_first", "input_first"])
async def test_only_a_persons_message_dismisses_the_suggestion_whichever_came_first(
        tmp_path, monkeypatch, order, sender):
    """A hosted room's task goes through the same ``submit`` as a typed message, but nobody moved on from the
    card: it waits its turn, and the card stays answerable, whether the task or the card came first."""
    import asyncio
    from approval import gate
    from approval.gateway_wait import _ApprovalEntry
    from tests.gateway.test_session_authority_cancel_settlement import _authority, _submit
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)
    suggestion, outward = _ApprovalEntry(_card("jobs")), _ApprovalEntry(_card("outward", optional=False))
    request_id = "typed" if sender == "person" else 'hosted:[{"task_id": "t"}, 1]'

    async def show_cards():
        gate._gateway_queues["route"] = [suggestion, outward]
        for entry in (outward, suggestion):  # the agent thread, inside the gate's notify
            await asyncio.to_thread(authority.register_approval, "s", 1, "route", entry.data)
    try:
        with db:
            authority.executing["s"] = 1  # the turn that proposed the jobs still runs
            if order == "card_first":
                await show_cards()
            receipt = await _submit(authority, request_id, "next piece of work")
            if order == "input_first":
                await show_cards()
            assert suggestion.event.is_set() is (sender == "person") and suggestion.result is None
            assert not outward.event.is_set() and outward.data in gate.list_gateway_approvals("route")
            rows = authority.persistence.admissions.list(session_id="s")
            assert [(row.admission_id, row.status) for row in rows] == [(receipt.admission_id, "queued")]
    finally:
        gate._gateway_queues.pop("route", None)


@pytest.mark.parametrize("leftover", ["result", "buffer"])
def test_a_steer_the_turn_never_read_runs_next_instead_of_waiting_behind_a_card(tmp_path, monkeypatch, leftover):
    """A steer that landed on the final answer is handed back as the next turn (``pending_steer``), or stays
    buffered for the queue it came from: either way the person already wrote, so no card is shown."""
    from approval import gate
    from approval.context import reset_current_session_key, set_current_session_key
    from cron.session_notes import pop_session_notes
    from tools.cronjob_turn_proposals import turn_job_proposals
    from tools.registry import registry
    gen = cron_store_env(tmp_path, monkeypatch)
    store = next(gen)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")
    cards = []

    def notify(data):
        cards.append(data)
        gate.withdraw_gateway_approval("chat", data["request_id"], "the test saw a card")
    gate.register_gateway_notify("chat", notify)
    token = set_current_session_key("chat")
    try:
        agent = SimpleNamespace(session_id="sess-steer", _pending_steer="use the train" if leftover == "buffer" else None)
        with turn_job_proposals(agent) as proposals:
            registry.dispatch("cronjob_manage", _TWO[0])
            proposals.result = {"completed": True, "final_response": "Done.",
                                **({"pending_steer": "use the train"} if leftover == "result" else {})}
        assert cards == [] and store.load_jobs() == []
        assert "sent a new message" in pop_session_notes("sess-steer")
    finally:
        reset_current_session_key(token)
        gate.unregister_gateway_notify("chat")
        gate.clear_session("chat")
        next(gen, None)


def _agent_with_stub_engine(db, session_id: str, platform: str = "telegram"):
    """A real agent on ``db`` whose context engine returns a fixed two-row compaction without a model call."""
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            platform=platform,
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )

    # A context engine: the boundary hook is only offered to ContextEngine instances.
    compressor = MagicMock(spec=ContextEngine)
    compressor.compress.return_value = [
        {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
        {"role": "user", "content": "tail"},
    ]
    compressor.compression_count = 1
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_summary_auth_failure = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    agent.context_compressor = compressor
    return agent


def _user_rows(n=20):
    return [{"role": "user", "content": f"m{i}"} for i in range(n)]


def test_an_answer_after_compaction_reaches_that_conversation_once(chat, tmp_path):
    """The card outlives compactions, which keep the session id its note is queued under."""
    from agent.turn_context import consume_cron_session_notes
    from approval import gate
    from cron.session_notes import _path
    from tests.fixtures.storage_seed import seed_session
    from tests.gateway.fixtures.storage_handles import storage_handle
    db = storage_handle(tmp_path / "store")
    seed_session(db, "sess-chat", "telegram")
    agent = _agent_with_stub_engine(db, "sess-chat", platform="telegram")
    chat.turn(*_TWO)
    chat.hooks[0]()
    card = wait_until(lambda: chat.shown and chat.shown[0], what="the card under the reply")
    for _ in range(2):
        before = agent.session_id
        agent._compress_context(_user_rows(), "sys", approx_tokens=120_000)
        assert agent.session_id == before
    seed_session(db, "branch", "telegram", parent_session_id="sess-chat", model_config={"_branched_from": "sess-chat"})
    seed_session(db, "after-new", "telegram", parent_session_id="sess-chat", model_config={"_reset_from": "sess-chat"})
    seed_session(db, "stranger", "telegram")

    def reader(session_id):
        return SimpleNamespace(session_id=session_id, _session_db=db, persistence=db)
    assert consume_cron_session_notes(agent) == ""  # a turn before the answer
    gate.resolve_gateway_approval("chat", "once", request_id=card["request_id"], include=[2])
    wait_until(lambda: _path().exists(), what="the answer's note")
    assert [consume_cron_session_notes(reader(sid)) for sid in ("branch", "after-new", "stranger")] == ["", "", ""]
    note = consume_cron_session_notes(agent)
    assert 'saved "Pack"' in note and 'left out "Check-in"' in note
    assert consume_cron_session_notes(agent) == ""
