"""``SessionRecord.turn_started_at``: the start of the turn now running on the conversation, ``None`` while it is idle.

Runs against every registered backend. A claimed turn is timed by its admission; a turn without one by the start its
agent sends with each heartbeat.
"""

from __future__ import annotations

import time

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from tests.fixtures.storage_seed import settle_claim

SID = SessionId("clock")
T0 = 1_790_000_000.0


def _store(backend, scope):
    store = backend.open(scope)
    store.sessions.create(NewSession(session_id=SID, source="cli"))
    return store


def _clock(store, session_id=SID):
    return store.sessions.get(session_id).turn_started_at


def _claim(store, epoch, request_id="r"):
    store.admissions.admit(epoch=epoch, principal_id="p", session_id=SID, request_id=request_id, payload={"text": "hi"})
    return store.admissions.claim(epoch=epoch, session_id=SID)


def test_heartbeats_of_one_turn_keep_its_start_and_its_end_clears_it(backend, scope_a):
    store = _store(backend, scope_a)
    assert _clock(store) is None
    store.sessions.touch_activity(SID, T0 + 1, description="starting", turn_started_at=T0)
    for beat in (60, 120):
        store.sessions.touch_activity(SID, T0 + beat, description="tool", turn_started_at=T0)
    row = store.sessions.get(SID)
    assert (row.turn_started_at, row.last_activity_at) == (T0, T0 + 120)
    # CONTRACT: a stamp from outside a turn (a review fork, a compaction) starts no clock and stops none.
    store.sessions.touch_activity(SID, T0 + 130, description="aside")
    assert _clock(store) == T0
    store.sessions.clear_activity_labels(SID)
    row = store.sessions.get(SID)
    assert (row.turn_started_at, row.last_activity_at) == (None, T0 + 130)
    store.sessions.touch_activity(SID, T0 + 140, description="aside")
    assert _clock(store) is None


def test_a_turn_after_a_crash_reads_its_own_start(backend, scope_a):
    store = _store(backend, scope_a)
    store.sessions.touch_activity(SID, T0, description="tool", turn_started_at=T0)  # killed here: nothing clears it
    store.sessions.touch_activity(SID, T0 + 9000, description="starting", turn_started_at=T0 + 8999)
    assert _clock(store) == T0 + 8999


@pytest.mark.parametrize("end", ["end", "promote_to_reset"])
def test_an_ended_session_has_no_clock_and_gets_none(backend, scope_a, end):
    store = _store(backend, scope_a)
    store.sessions.touch_activity(SID, T0, description="tool", turn_started_at=T0)
    getattr(store.sessions, end)(SID, "session_reset")
    assert _clock(store) is None
    store.sessions.touch_activity(SID, T0 + 60, description="late", turn_started_at=T0)
    assert _clock(store) is None
    store.sessions.reopen(SID)
    assert _clock(store) is None


def test_a_claim_times_the_turn_until_it_settles(backend, scope_a):
    store = _store(backend, scope_a)
    epoch = store.runtime.begin_epoch(instance_id="owner")
    queued, _created = store.admissions.admit(epoch=epoch, principal_id="p", session_id=SID, request_id="r", payload={"text": "hi"})
    assert (queued.started_at, _clock(store)) == (None, None)
    before = time.time()
    claimed = store.admissions.claim(epoch=epoch, session_id=SID)
    assert before <= claimed.started_at <= time.time()
    [ref] = store.sessions.live_listing_facts([SID]).pending[SID]
    assert (ref.status, ref.started_at, _clock(store)) == ("started", claimed.started_at, claimed.started_at)
    # CONTRACT: neither the agent's own (later) start nor its end moves the clock of a claim still started.
    store.sessions.touch_activity(SID, claimed.started_at + 60, description="tool", turn_started_at=claimed.started_at + 5)
    assert _clock(store) == claimed.started_at
    store.sessions.clear_activity_labels(SID)
    assert _clock(store) == claimed.started_at
    settle_claim(store, claimed)
    assert _clock(store) is None
    second = _claim(store, epoch, "r2")
    assert _clock(store) == second.started_at > claimed.started_at


def test_a_returned_claim_starts_over(backend, scope_a):
    store = _store(backend, scope_a)
    epoch = store.runtime.begin_epoch(instance_id="owner")
    claimed = _claim(store, epoch)
    returned = store.admissions.return_claim(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation,
                                             queued_owner_epoch=claimed.queued_owner_epoch)
    assert (returned.status, returned.started_at, _clock(store)) == ("queued", None, None)
    assert store.admissions.claim(epoch=epoch, session_id=SID).started_at > claimed.started_at


@pytest.mark.parametrize("how", ["mark_unknown", "recover"])
def test_a_lost_turn_stops_the_clock(backend, scope_a, how):
    store = _store(backend, scope_a)
    epoch = store.runtime.begin_epoch(instance_id="owner")
    claimed = _claim(store, epoch)
    assert _clock(store) == claimed.started_at
    if how == "recover":
        assert store.admissions.recover(epoch=store.runtime.begin_epoch(instance_id="successor")) == 1
    else:
        store.admissions.mark_unknown(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation)
    assert (store.admissions.get(admission_id=claimed.admission_id).status, _clock(store)) == ("unknown", None)


def test_a_mid_turn_compression_carries_the_clock_to_the_child(backend, scope_a):
    store = _store(backend, scope_a)
    epoch = store.runtime.begin_epoch(instance_id="owner")
    claimed = _claim(store, epoch)
    child = SessionId("clock-tip")
    store.lineage.publish_compression_child(SID, NewSession(session_id=child, source="cli", parent_session_id=SID),
                                            [NewMessage(role="user", content="summary")], require_compression_lease=False)
    assert (_clock(store), _clock(store, child)) == (None, claimed.started_at)
    # CONTRACT: the claim names the root; the agent's stamps on the tip still read that claim's start.
    store.sessions.touch_activity(child, claimed.started_at + 60, turn_started_at=claimed.started_at + 5)
    assert _clock(store, child) == claimed.started_at
    settle_claim(store, claimed)
    assert _clock(store, child) is None
