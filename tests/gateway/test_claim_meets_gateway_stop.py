"""An accepted message whose claim meets a gateway stop is never lost and never runs twice.

The claim commits, then the stop begins before the turn passed the drain gate: the gate used to answer the row
with its "not accepting new work" notice and settle it ``completed``, with the message in no transcript. Real
GatewayRunner, DiscordAdapter and SessionAuthority over SQLite; the restart is a second runner and authority
over the same state DB.
"""
import asyncio
import random

import pytest

from gateway.platforms.event import MessageEvent
from gateway.run_runtime import recover_profile_native_sessions, settle_gateway_runtime
from gateway.session_contract import SessionActor, SessionRef
from tests.gateway.test_wake_admitted_before_drain_authority import admissions, authority_route
from tests.waiting import async_wait_until

PERSON = SessionActor("viewer", "default", frozenset({"session:read", "session:control"}), "viewer")


def session_ref(runner, source):
    store = runner.session_store
    return SessionRef("default", store.peek_session_id(store._generate_session_key(source)))


async def restart(monkeypatch, executed, settled):
    successor, _adapter, authority, _source = await authority_route(monkeypatch, "successor", executed)
    await recover_profile_native_sessions(successor, authority)  # a real gateway's startup step
    await async_wait_until(lambda: settled(successor, authority), what="the next gateway to run what was left")
    return successor, authority


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", [None, "before", "after"])
async def test_a_message_claimed_just_before_a_stop_runs_once_unless_the_person_stopped_it(monkeypatch, stop):
    """``stop``: the person's own Stop of that turn lands before the drain gate, or once the claim went back."""
    executed, sent = [], []
    runner, adapter, authority, source = await authority_route(monkeypatch, "owner", executed)

    async def send(chat_id, content, reply_to=None, metadata=None):
        from gateway.platforms.base import SendResult
        sent.append(content)
        return SendResult(success=True, message_id="sent")
    monkeypatch.setattr(adapter, "send", send)
    stamp, returned = authority._stamp_claim, authority._return_claim

    def stop_begins_after_the_claim(ref, live, row):
        row = stamp(ref, live, row)
        if row:
            runner._draining = True
            if stop == "before":
                asyncio.get_running_loop().create_task(authority.interrupt(PERSON, ref, row["generation"]))
        return row

    async def stop_after_the_return(store, claimed):
        await returned(store, claimed)
        if stop == "after":
            await authority.interrupt(PERSON, session_ref(runner, source), claimed.generation)
    monkeypatch.setattr(authority, "_stamp_claim", stop_begins_after_the_claim)
    monkeypatch.setattr(authority, "_return_claim", stop_after_the_return)

    await adapter.handle_message(MessageEvent(text="A", source=source, message_id="A"))
    await async_wait_until(lambda: sent, what="the chat to hear what happens to the message")
    await settle_gateway_runtime(runner)
    if stop == "before":  # the turn takes the Stop and ends here
        assert executed == [("owner", "A")]
    else:
        assert executed == [] and admissions(runner, authority, source) == [("messaging", "queued", None)]
        assert "saved" in sent[0]

    def settled(successor, owner):
        live = owner.sessions.get(session_ref(successor, source).session_id)
        rows = admissions(successor, owner, source)
        return rows[0][1] == "terminal" or (stop == "after" and live and live.held_requests and live.task.done())
    await restart(monkeypatch, executed, settled)
    assert [text for _owner, text in executed] == ([] if stop == "after" else ["A"])


@pytest.mark.asyncio
async def test_a_message_claimed_again_after_the_stop_was_called_off_takes_a_stop(monkeypatch, tmp_path):
    """A restart whose helper fails to launch leaves this gateway serving, and the row comes back to it."""
    from gateway.session_authority import admission_row
    from gateway.session_claim_return import ClaimReturned, claim_outlives_drain, release_returned
    from gateway.session_queue_batch import claim_ready
    from tests.gateway.test_prompt_queued_controls import interactive
    from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit
    db, authority = _authority(tmp_path, monkeypatch)
    interactive(db)
    live, authority._schedule = authority.sessions["s"], lambda ref: None
    authority.runner._cached_agent_for = lambda *_a, **_kw: None
    receipt = await _submit(authority, "m1")

    async def claim():
        return await claim_ready(authority, db, REF, live, admission_row(
            db.admissions.get(admission_id=receipt.admission_id)), [])
    event = MessageEvent(text="m1")
    event._drain_claim = (authority, REF, await claim())
    authority.runner._draining = True
    with pytest.raises(ClaimReturned):
        await claim_outlives_drain(event)
    authority.executing.clear()
    release_returned(authority, REF, live)
    authority.runner._draining = False

    again = await claim()
    await authority.interrupt(ACTOR, REF, again["generation"])
    assert authority.pending_stops.get("s") == again["generation"]


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(8))
async def test_a_stop_at_any_moment_keeps_every_accepted_message_exactly_once(monkeypatch, seed):
    rng, executed = random.Random(seed), []
    runner, adapter, authority, _source = await authority_route(monkeypatch, "owner", executed)
    sources = [adapter.build_source(chat_id=str(chat), chat_type="dm", user_id="42") for chat in range(4)]
    stop_at, claims, stamp = rng.randint(1, 8), [], authority._stamp_claim

    def count_claims(ref, live, row):
        row = stamp(ref, live, row)
        if row:
            claims.append(row["admission_id"])
            if len(claims) == stop_at:  # some loop steps into that turn's start, or right at it
                asyncio.get_running_loop().create_task(begin_stop(rng.choice([0, 1, 5, 20])))
        return row

    async def begin_stop(steps):
        for _ in range(steps):
            await asyncio.sleep(0)
        runner._draining = True
    monkeypatch.setattr(authority, "_stamp_claim", count_claims)

    for n in range(12):
        await adapter.handle_message(MessageEvent(text=f"m{n}", source=rng.choice(sources), message_id=f"m{n}"))
        for _ in range(rng.choice([0, 0, 3, 30])):
            await asyncio.sleep(0)
    await async_wait_until(lambda: runner._draining, what="the stop to begin")
    await async_wait_until(lambda: not adapter._background_tasks, what="every sender to be answered")
    await settle_gateway_runtime(runner)

    def rows(owner):
        return [row for source in sources if (sid := session_ref(runner, source).session_id)
                for row in owner.persistence.admissions.list(session_id=sid, pending_only=False)]
    await restart(monkeypatch, executed, lambda _runner, owner: all(row.status == "terminal" for row in rows(owner)))
    ran = " ".join(text for _owner, text in executed).split()
    assert sorted(ran) == sorted(row.payload["text"] for row in rows(authority))
