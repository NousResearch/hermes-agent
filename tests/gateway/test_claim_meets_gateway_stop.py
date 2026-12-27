"""An accepted message whose claim meets a gateway stop is never lost, never runs twice and never answers in the
wrong place.

The claim commits, then the stop begins before the turn passed the drain gate: the gate used to answer the row
with its "not accepting new work" notice and settle it ``completed``, with the message in no transcript. Real
GatewayRunner, adapter, SessionAuthority and viewer connection over SQLite; the restart is a second runner and
authority over the same state DB.
"""
import asyncio
import random
import threading
import uuid

import pytest

from gateway.platforms.event import MessageEvent
from gateway.run_runtime import recover_profile_native_sessions, settle_gateway_runtime
from gateway.session_contract import SessionRef
from persistence.core.errors import STORE_FAILURES
from tests.gateway.test_wake_admitted_before_drain_authority import authority_route
from tests.waiting import async_wait_until


class Chat:
    """One Discord chat a person also types into from an app (``viewer``)."""

    def __init__(self, runner, authority, source):
        from gateway.session_controls import AuthorityConnection
        self.runner, self.authority = runner, authority
        store = runner.session_store
        self.ref = SessionRef("default", store.peek_session_id(store._generate_session_key(source)))
        self.viewer = AuthorityConnection(authority, object(), {"user_id": source.user_id})
        self.viewer.subscriptions[self.ref.session_id] = "attached"

    async def call(self, method, **params):
        reply = await self.viewer.dispatch(
            {"id": 1, "method": method, "params": {"session_id": self.ref.session_id, **params}})
        return reply.get("result") or reply

    async def type(self, text, **params):
        return await self.call("prompt.submit", text=text, submission_id=text, **params)

    def rows(self):
        return {row.payload["text"]: row for row in self.authority.persistence.admissions.list(
            session_id=self.ref.session_id, pending_only=False)}

    def state(self, text):
        return (row := self.rows()[text]).status, row.outcome


async def open_chat(monkeypatch, name, executed, chat_id="42"):
    """A gateway whose chat already had one turn."""
    runner, adapter, authority, _ = await authority_route(monkeypatch, name, executed)
    source = adapter.build_source(chat_id=chat_id, chat_type="dm", user_id="42")
    if not runner.session_store.peek_session_id(runner.session_store._generate_session_key(source)):
        return runner, adapter, authority, await another_chat(runner, adapter, authority, executed, chat_id)
    return runner, adapter, authority, Chat(runner, authority, source)


async def another_chat(runner, adapter, authority, executed, chat_id):
    source = adapter.build_source(chat_id=chat_id, chat_type="dm", user_id="42")
    await adapter.handle_message(MessageEvent(text="hi", source=source, message_id="hi"))
    await async_wait_until(lambda: executed and not adapter._background_tasks, what="the opening turn")
    executed.clear()
    return Chat(runner, authority, source)


async def restart(monkeypatch, executed, chat_id="42"):
    runner, _adapter, authority, chat = await open_chat(monkeypatch, "successor", executed, chat_id)
    await recover_profile_native_sessions(runner, authority)  # a real gateway's startup step
    return chat


async def idle(chat):
    """Everything ran or was cancelled, or a Stop's hold keeps the rest."""
    def rests():
        live = chat.authority.sessions.get(chat.ref.session_id)
        return all(row.status == "terminal" for row in chat.rows().values()) or (
            live is not None and live.held_requests and live.task is not None and live.task.done())
    await async_wait_until(rests, what="the queue to rest")


def stop_in_the_gap(monkeypatch, runner, text, before=None):
    """The gateway stop begins once the turn of *text* started and before it reached the drain gate."""
    handle = runner._handle_message

    async def turn(event):
        if event.text == text and not runner._draining:
            if before is not None:
                await before()
            runner._draining = True
        return await handle(event)
    monkeypatch.setattr(runner, "_handle_message", turn)


async def returned(chat, text="A"):
    live = chat.authority.sessions[chat.ref.session_id]
    await async_wait_until(lambda: chat.state(text)[0] == "queued" and live.task.done(), what="the claim to go back")


@pytest.mark.asyncio
@pytest.mark.parametrize("sender", ["a person", "another agent"])
@pytest.mark.usefixtures("authority_cwd_in_tmp")
async def test_a_typed_message_claimed_just_before_a_stop_runs_once_after_the_restart(monkeypatch, sender):
    """Another agent's message gets the notice instead: its sender sends again, and would be answered twice."""
    from gateway import run
    monkeypatch.setattr(run, "_load_gateway_config",
                        lambda: {"model": {"default": "fixture"}, "platform_toolsets": {"cli": []}})
    monkeypatch.setattr(run, "_resolve_gateway_model", lambda config: "fixture")
    executed = []
    runner, _adapter, _authority, chat = await open_chat(monkeypatch, "owner", executed)
    stop_in_the_gap(monkeypatch, runner, "A")
    if sender == "a person":
        await chat.type("A")
        await returned(chat)
    else:
        sent = await chat.viewer.dispatch({"id": 1, "method": "a2a.forward", "params": {
            "agent": "dev", "tenant": "team", "peer": "alice", "context_id": "c", "input_id": "1", "text": "A"}})
        assert "error" not in sent, sent
        chat.ref = SessionRef("default", sent["result"]["session_id"])
        await async_wait_until(lambda: chat.state("A") == ("terminal", "completed"), what="the notice")
    await settle_gateway_runtime(runner)
    assert executed == []
    after = await restart(monkeypatch, executed)
    after.ref = chat.ref
    await async_wait_until(lambda: after.state("A") == ("terminal", "completed"), what="the message to run")
    assert executed == ([("successor", "A")] if sender == "a person" else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("hold_queue", [True, False])
@pytest.mark.parametrize("moment", ["before the turn exists", "while it goes back"])
async def test_a_stop_right_after_the_claim_committed_is_kept(monkeypatch, moment, hold_queue):
    """Viewers see the committed claim as running before the owner's loop does. A gateway stop beginning there
    returned the claim, and dropped a person's Stop that had just been accepted for it."""
    executed, stops, landed = [], [], threading.Event()
    runner, _adapter, authority, chat = await open_chat(monkeypatch, "owner", executed)
    admissions, loop = authority.persistence.admissions, asyncio.get_running_loop()
    claim, give_back, interrupt = admissions.claim, authority._return_claim, authority.interrupt

    def stop_lands(*args, **kwargs):
        loop.call_soon(landed.set)  # after the step that latches it
        return interrupt(*args, **kwargs)

    def stop():
        stops.append(asyncio.ensure_future(chat.call(
            "session.interrupt", execution_generation=chat.rows()["A"].generation, hold_queue=hold_queue)))

    def committed(**kwargs):
        claimed = claim(**kwargs)
        if claimed is not None and not runner._draining:
            if moment == "before the turn exists":
                loop.call_soon_threadsafe(stop)
                assert landed.wait(60)
            runner._draining = True
        return claimed

    async def going_back(store, claimed):
        if moment == "while it goes back":
            stop()
            await async_wait_until(landed.is_set, what="the Stop to land")
        await give_back(store, claimed)
    monkeypatch.setattr(authority, "interrupt", stop_lands)
    monkeypatch.setattr(admissions, "claim", committed)
    monkeypatch.setattr(authority, "_return_claim", going_back)
    await chat.type("A")
    await async_wait_until(lambda: stops, what="the person's Stop")
    assert "error" not in await stops[0]
    await settle_gateway_runtime(runner)

    after = await restart(monkeypatch, executed)
    await idle(after)
    assert executed == [] and after.state("A")[0] == "terminal"


@pytest.mark.asyncio
@pytest.mark.parametrize("moment", ["while it goes back", "once it went back"])
@pytest.mark.parametrize("choice", [{"hold_queue": True}, {"hold_queue": False}, {}], ids=["hold", "false", "omitted"])
async def test_a_stop_of_a_returned_message_ends_it_and_holds_the_rest_only_when_asked(monkeypatch, choice, moment):
    from gateway import session_claim_return
    executed, stops, landed, take = [], [], asyncio.Event(), session_claim_return.stop_returned

    async def stop_lands(*args):
        landed.set()
        return await take(*args)
    monkeypatch.setattr(session_claim_return, "stop_returned", stop_lands)
    runner, _adapter, authority, chat = await open_chat(monkeypatch, "owner", executed)
    stop_in_the_gap(monkeypatch, runner, "A", before=lambda: chat.type("B"))
    give_back = authority._return_claim

    async def going_back(store, claimed):
        stop = chat.call("session.interrupt", execution_generation=claimed.generation, **choice)
        if moment == "while it goes back":
            stops.append(asyncio.ensure_future(stop))
            await landed.wait()
            await give_back(store, claimed)
        else:
            await give_back(store, claimed)

            async def later():
                await returned(chat)
                return await stop
            stops.append(asyncio.ensure_future(later()))
    monkeypatch.setattr(authority, "_return_claim", going_back)
    await chat.type("A")
    await async_wait_until(lambda: stops, what="the person's Stop")
    assert "error" not in await stops[0]
    assert (chat.state("A"), chat.state("B")) == (("terminal", "cancelled"), ("queued", None))
    await settle_gateway_runtime(runner)

    after = await restart(monkeypatch, executed)
    await idle(after)
    held = choice.get("hold_queue") is True
    assert executed == ([] if held else [("successor", "B")])
    if held:
        await after.call("prompt.resume_queue")
        await async_wait_until(lambda: executed, what="the resumed message to run")
    assert [text for _name, text in executed] == ["B"]


@pytest.mark.asyncio
async def test_a_hold_that_could_not_be_saved_warns_also_behind_a_returned_message(monkeypatch):
    executed = []
    runner, _adapter, authority, chat = await open_chat(monkeypatch, "owner", executed)
    stop_in_the_gap(monkeypatch, runner, "A", before=lambda: chat.type("B"))
    receipt = await chat.type("A")
    await returned(chat)

    def full(*_args, **_kwargs):
        raise STORE_FAILURES[0]("disk full")
    monkeypatch.setattr(authority.persistence.admissions, "hold_queue", full)
    generation = authority.sessions[chat.ref.session_id].returned_generation
    reply = await chat.call("session.interrupt", execution_generation=generation, hold_queue=True)
    assert reply.get("hold_stored") is False, (receipt, reply)


@pytest.mark.asyncio
async def test_a_batch_cancel_that_read_the_turn_as_running_cancels_the_returned_message(monkeypatch):
    """The receipt says ``started``, the row is back in the queue by the time the cancel looks at it."""
    executed = []
    runner, _adapter, authority, chat = await open_chat(monkeypatch, "owner", executed)
    at_the_gate, go_on = asyncio.Event(), asyncio.Event()

    async def wait():
        at_the_gate.set()
        await go_on.wait()
    stop_in_the_gap(monkeypatch, runner, "A", before=wait)
    admitted = await chat.type("A")
    await at_the_gate.wait()
    receipt = authority.receipt

    async def receipt_then_return(actor, ref, admission_id):
        read = await receipt(actor, ref, admission_id)
        if not go_on.is_set():
            assert read.status == "started"
            go_on.set()
            await returned(chat)
        return read
    monkeypatch.setattr(authority, "receipt", receipt_then_return)
    reply = await chat.call("prompt.cancel", input_ids=["A"])
    assert reply["cancelled_input_ids"] == ["A"], (admitted, reply)
    await settle_gateway_runtime(runner)
    await idle(await restart(monkeypatch, executed))
    assert executed == []


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [{"input_id": "A"}, {"input_ids": ["A"]}], ids=["single", "batch"])
async def test_a_cancel_refused_by_a_claim_that_goes_back_still_cancels_the_message(monkeypatch, named):
    """Queued when the cancel reads it, claimed when the cancel writes, queued again when it looks why."""
    executed = []
    runner, _adapter, authority, chat = await open_chat(monkeypatch, "owner", executed)
    at_the_gate, go_on = asyncio.Event(), asyncio.Event()

    async def wait():
        at_the_gate.set()
        await go_on.wait()
    stop_in_the_gap(monkeypatch, runner, "A", before=wait)
    schedule, commit = authority._schedule, authority._commit_cancel
    monkeypatch.setattr(authority, "_schedule", lambda ref: None)
    await chat.type("A")

    async def claimed_then_returned(*args):
        if go_on.is_set():
            return await commit(*args)
        monkeypatch.setattr(authority, "_schedule", schedule)
        schedule(chat.ref)
        await at_the_gate.wait()
        try:
            return await commit(*args)
        finally:
            go_on.set()
            await returned(chat)
    monkeypatch.setattr(authority, "_commit_cancel", claimed_then_returned)
    reply = await chat.call("prompt.cancel", **named)
    assert "error" not in reply and chat.state("A") == ("terminal", "cancelled"), reply
    await settle_gateway_runtime(runner)
    await idle(await restart(monkeypatch, executed))
    assert executed == []


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(8))
async def test_a_stop_at_any_moment_keeps_every_message_once_and_every_choice_of_the_person(monkeypatch, seed):
    """Four chats and one gateway stop at a random moment, among Stops with each ``hold_queue`` choice, single and
    batch cancels, Send now and rewind. ``ended``: the messages an accepted Stop or cancel named."""
    rng, executed, ended, held = random.Random(seed), [], {}, {}
    runner, discord, authority, first = await open_chat(monkeypatch, "owner", executed, "0")
    chats = [first, *[await another_chat(runner, discord, authority, executed, str(n)) for n in range(1, 4)]]

    async def slow(event, *_args):
        _authority, ref, row = event._drain_claim
        if authority.pending_stops.get(ref.session_id) == row["generation"]:
            return "stopped"  # as the agent this turn adopts takes that Stop
        executed.append(("owner", event.text))
        for _ in range(rng.choice([0, 5, 50])):
            await asyncio.sleep(0)
        return "reply"
    monkeypatch.setattr(runner, "_handle_message_with_agent", slow)
    stop_at, claims, stamp = rng.randint(1, 10), [], authority._stamp_claim

    def runs(text):
        return sum(text in line.split() for _name, line in executed)

    def count_claims(ref, live, row):
        row = stamp(ref, live, row)
        if row:
            claims.append(row)
            if len(claims) == stop_at:
                asyncio.get_running_loop().create_task(begin_stop(rng.choice([0, 1, 3, 8, 20])))
        return row

    async def begin_stop(steps):
        for _ in range(steps):
            await asyncio.sleep(0)
        runner._draining = True
    monkeypatch.setattr(authority, "_stamp_claim", count_claims)

    async def act(chat, sent):
        started = {text: row for text, row in chat.rows().items() if row.status == "started"}
        verb = rng.choice(["stop", "stop", "stop", "cancel", "batch", "now", "rewind"])
        if verb in ("cancel", "batch") and sent:
            text = rng.choice(sent)
            reply = await chat.call("prompt.cancel", **({"input_id": text} if verb == "cancel" else {"input_ids": [text]}))
            # Refused only for a message that ended between the cancel's own reads: nothing is left to cancel.
            assert "error" not in reply or (reply["error"]["message"], chat.state(text)[0]) == (
                "stale_generation", "terminal"), (reply, chat.state(text))
            # A turn already running is stopped with every message it took from the queue together.
            rows = chat.rows()
            ended.update({other: runs(other) for other, row in rows.items() if other == text or (
                row.generation is not None and row.generation == rows[text].generation)})
        elif started and verb == "now":
            text = f"now{uuid.UUID(int=rng.getrandbits(128)).hex[:6]}"
            reply = await chat.type(text, interrupt_admission_id=next(iter(started.values())).admission_id)
            if "error" not in reply:
                sent.append(text)
                ended.update({text: None for text in started})
        elif started:
            choice = {} if verb == "rewind" else rng.choice([{"hold_queue": True}, {"hold_queue": False}, {}])
            queued = [text for text, row in chat.rows().items() if row.status == "queued"]
            reply = await chat.call("session.interrupt", **choice,
                                    execution_generation=next(iter(started.values())).generation)
            if "error" not in reply:
                ended.update({text: runs(text) for text in started})
                if choice.get("hold_queue"):
                    held[chat.ref] = [text for text in queued if text not in ended]
                    return True  # the person's next input would lift it
            if verb == "rewind":
                await chat.call("session.mutate", request_id=uuid.uuid4().hex, expected_revision=1,
                                expected_generation=1, operation="rewind", payload={"target_message_id": 1})
        return False

    async def person(n, chat):
        sent = []
        for i in range(6):
            text = f"c{n}m{i}"
            if "error" not in await chat.type(text):
                sent.append(text)
            for _ in range(rng.choice([0, 3, 10, 30])):
                await asyncio.sleep(0)
            if rng.random() < 0.5 and await act(chat, sent):
                break
        return sent
    accepted = [text for sent in await asyncio.gather(*(person(n, chat) for n, chat in enumerate(chats))) for text in sent]
    runner._draining = True
    await settle_gateway_runtime(runner)

    successor, discord, owner, _ = await authority_route(monkeypatch, "successor", executed)
    await recover_profile_native_sessions(successor, owner)
    after = [Chat(successor, owner, discord.build_source(chat_id=str(n), chat_type="dm", user_id="42")) for n in range(4)]
    for chat in after:
        await idle(chat)
    before_resume = len(executed)
    later = " ".join(line for name, line in executed if name == "successor").split()
    assert not [text for texts in held.values() for text in texts if text in later]
    for chat in after:
        await chat.call("prompt.resume_queue")
        await idle(chat)
    assert {text: runs(text) for text in accepted if text not in ended} == {
        text: 1 for text in accepted if text not in ended}, (executed, before_resume)
    assert not [text for text, before in ended.items() if runs(text) > (1 if before is None else before)]
    assert not [text for text in ended if text in " ".join(
        line for name, line in executed if name == "successor").split()]
    assert {status for chat in after for status, _outcome in map(chat.state, chat.rows())} == {"terminal"}


@pytest.mark.asyncio
async def test_a_message_claimed_again_after_the_stop_was_called_off_takes_a_stop(monkeypatch):
    """A restart whose helper fails to launch leaves this gateway serving, and the row comes back to it."""
    executed = []
    runner, _adapter, authority, chat = await open_chat(monkeypatch, "owner", executed)
    handle = runner._handle_message
    stop_in_the_gap(monkeypatch, runner, "A")
    await chat.type("A")
    await returned(chat)

    at_the_gate, go_on = asyncio.Event(), asyncio.Event()

    async def turn(event):
        at_the_gate.set()
        await go_on.wait()
        return await handle(event)
    monkeypatch.setattr(runner, "_handle_message", turn)
    runner._draining = False
    authority._schedule(chat.ref)
    await at_the_gate.wait()
    generation = chat.rows()["A"].generation
    try:
        await asyncio.wait_for(chat.call("session.interrupt", execution_generation=generation), 30)
        assert authority.pending_stops.get(chat.ref.session_id) == generation
    finally:
        go_on.set()
    await idle(chat)
