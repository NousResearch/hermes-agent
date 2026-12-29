"""``SessionRecord.turn_started_at``: the start of the turn now running on the conversation, ``None`` while it is idle.

Runs against every registered backend. A claimed turn is timed by its admission; a turn without one by the start its
agent sends with each heartbeat.
"""

from __future__ import annotations

import time

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionQuery, SessionWindow
from persistence.workers.sessions import WorkerActivity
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


@pytest.mark.parametrize("recover", [True, False])
@pytest.mark.parametrize("kind", ["compute", "cron", "kanban"])
def test_a_surviving_execution_adopted_by_a_successor_runs_on_its_first_clock(backend, scope_a, kind, recover):
    store = _store(backend, scope_a)
    epoch = store.runtime.begin_epoch(instance_id="owner")
    claimed = _claim(store, epoch)
    worker = dict(execution_id="survivor", session_id=SID, generation=claimed.generation, adoption_secret="private")
    store.worker_executions.register(epoch=epoch, kind=kind, **worker)
    successor = store.runtime.begin_epoch(instance_id="successor")
    if recover:
        assert store.admissions.recover(epoch=successor) == 1
        [ref] = store.sessions.live_listing_facts([SID]).pending[SID]
        assert (ref.status, _clock(store)) == ("unknown", None)
    store.worker_executions.adopt(epoch=successor, **worker)
    [ref] = store.sessions.live_listing_facts([SID]).pending[SID]
    assert (ref.status, ref.started_at, _clock(store)) == ("started", claimed.started_at, claimed.started_at)
    settle_claim(store, store.admissions.get(admission_id=claimed.admission_id))
    assert _clock(store) is None


def test_resolving_an_unknown_turn_stops_the_clock_its_worker_kept_stamping(backend, scope_a):
    store = _store(backend, scope_a)
    epoch = store.runtime.begin_epoch(instance_id="owner")
    claimed = _claim(store, epoch)
    worker = dict(execution_id="survivor", session_id=SID, generation=claimed.generation)
    store.worker_executions.register(epoch=epoch, kind="compute", adoption_secret="private", **worker)
    turn = dict(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation)
    store.admissions.mark_unknown(**turn)
    store.worker_executions.touch_session_activity(epoch=epoch, sequence=1, activity=WorkerActivity(
        ts=claimed.started_at + 60, description="tool", provenance=None, turn_started_at=claimed.started_at), **worker)
    assert _clock(store) == claimed.started_at
    store.admissions.resolve_unknown(**turn)
    assert _clock(store) is None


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


def _rotate(store, parent, child, **config):
    store.lineage.publish_compression_child(
        parent, NewSession(session_id=child, source="cli", parent_session_id=parent, model_config=config or None),
        [NewMessage(role="user", content="summary")], require_compression_lease=False)


@pytest.mark.parametrize("compact", [False, True])
def test_a_rotated_conversation_lists_the_clock_of_its_live_tip(backend, scope_a, compact):
    store = _store(backend, scope_a)
    claimed = _claim(store, store.runtime.begin_epoch(instance_id="owner"))
    _rotate(store, SID, SessionId("mid"))
    _rotate(store, SessionId("mid"), SessionId("tip"))

    def listed():
        [entry] = store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=5), compact_rows=compact)
        assert (entry.session.session_id, entry.lineage_root_id) == ("tip", SID)
        return entry.session.turn_started_at

    assert listed() == claimed.started_at
    settle_claim(store, claimed)
    assert listed() is None


def test_a_parent_ended_under_a_running_turn_hands_the_clock_to_its_child(backend, scope_a):
    store = _store(backend, scope_a)
    claimed = _claim(store, store.runtime.begin_epoch(instance_id="owner"))
    store.sessions.end(SID, "ws_disconnect")
    assert _clock(store) is None
    child = SessionId("clock-tip")
    _rotate(store, SID, child)
    assert _clock(store, child) == claimed.started_at
    store.sessions.touch_activity(child, claimed.started_at + 60, turn_started_at=claimed.started_at + 5)
    assert _clock(store, child) == claimed.started_at
    settle_claim(store, claimed)
    assert _clock(store, child) is None


@pytest.mark.parametrize("marker", ["_reset_from", "_branched_from"])
@pytest.mark.parametrize("ended", [False, True])
def test_a_reset_or_branch_child_gets_no_clock_from_a_running_parent(backend, scope_a, marker, ended):
    store = _store(backend, scope_a)
    _claim(store, store.runtime.begin_epoch(instance_id="owner"))
    if ended:
        store.sessions.end(SID, "ws_disconnect")
    _rotate(store, SID, SessionId("copy"), **{marker: str(SID)})
    assert _clock(store, SessionId("copy")) is None


REOPENERS = {
    "ws_disconnect": lambda store: store.sessions.reopen(SID),
    "tui_close": lambda store: store.sessions.reopen_if_explicitly_closed(SID, provenance="test"),
    "compression": lambda store: store.lineage.reopen_orphaned_compression(SID),
    "ws_orphan_reap": lambda store: store.sessions.set_archived(SID, True) and store.sessions.unarchive_recoverable(SID),
}


@pytest.mark.parametrize("running", [True, False])
@pytest.mark.parametrize("reason", REOPENERS)
def test_a_reopened_session_reads_the_claim_still_running(backend, scope_a, reason, running):
    store = _store(backend, scope_a)
    claimed = _claim(store, store.runtime.begin_epoch(instance_id="owner"))
    if not running:
        settle_claim(store, claimed)
        store.sessions.touch_activity(SID, claimed.started_at + 60, turn_started_at=claimed.started_at)
    store.sessions.end(SID, reason)
    assert _clock(store) is None
    REOPENERS[reason](store)
    row = store.sessions.get(SID)
    assert (row.ended_at, row.turn_started_at) == (None, claimed.started_at if running else None)
    if running:
        settle_claim(store, claimed)
        assert _clock(store) is None


def test_reopening_an_open_session_keeps_the_clock_its_agent_stamped(backend, scope_a):
    store = _store(backend, scope_a)
    store.sessions.touch_activity(SID, T0 + 60, turn_started_at=T0)
    store.sessions.reopen(SID)
    assert _clock(store) == T0
