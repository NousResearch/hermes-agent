"""A live session's settled results are compacted once they pass the retry horizon, as retirement compacts a deleted
session's: an exact retry inside the horizon replays the stored result unchanged, one after it still gets the reply,
and an admission that is not settled is never touched (#158976)."""
import json
import threading
from types import SimpleNamespace

import pytest

import gateway.run as gateway_run
from gateway.session_results import admission_result, retain_result
from persistence.authority.vocabulary import RETRY_HORIZON_S
from persistence.conversation.sessions import NewSession
from persistence.sqlite.authority._admission_store import admit_session_input, claim_session_input
from persistence.sqlite.authority._mutation import mutate_runtime_session
from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
from persistence.sqlite.conversation._store.sessions import get_session
from persistence.sqlite.conversation._store.terminal import RESULT_PREFIX
from persistence.sqlite.housekeeping import _settled_results
from tests.persistence_sqlite.authority._support import counted_transactions

T0, DAY = 1_800_000_000.0, 86400.0
TRANSCRIPT_FIELDS = ("last_reasoning", "tools", "_turn_user_row")


class _OneTick(threading.Event):
    def wait(self, timeout=None):
        self.set()
        return True


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=T0)
    monkeypatch.setattr(_settled_results, "time", SimpleNamespace(time=lambda: clock.now))
    return clock


@pytest.fixture
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture
def owner(store):
    holder = store.holder()
    return holder, begin_runtime_epoch(holder, instance_id="owner")


def _args(sid, request):
    return dict(principal_id="api", session_id=sid, request_id=request, payload={"text": f"ask {request}"})


def _admit(store, holder, epoch, sid, request):
    if get_session(holder, sid) is None:
        store.sessions.create(NewSession(session_id=sid, source="api_server"))
    admit_session_input(holder, epoch=epoch, **_args(sid, request))
    return claim_session_input(holder, epoch=epoch, session_id=sid)


def _settle(store, holder, epoch, sid, request):
    reply, bulk = f"reply to {request}", "weighing " * 40
    retain_result(store, epoch=epoch, row=(row := _admit(store, holder, epoch, sid, request)), result={
        "result": {"final_response": reply, "completed": True, "last_reasoning": bulk,
                   "messages": [{"role": "user", "content": f"ask {request}"},
                                {"role": "assistant", "content": None, "reasoning": bulk},
                                {"role": "assistant", "content": reply}]},
        "usage": {"input_tokens": 7, "output_tokens": 3}, "session_usage": {"input_tokens": 70}})
    return row["admission_id"]


def _stored(store, admission_id):
    return store.state_meta.get(RESULT_PREFIX + admission_id)


def _is_compact(store, admission_id):
    value = json.loads(_stored(store, admission_id))["result"]
    return value["messages"] == [] and not any(field in value for field in TRANSCRIPT_FIELDS)


def _compact(store, clock, at=None, **bounds):
    if at is not None:
        clock.now = at
    if not bounds:
        return store.maintenance.compact_settled_results()
    return store.holder()._execute_write(lambda conn: _settled_results.compact_settled_results(conn, **bounds))


def _assert_drained(store, clock):
    clock.now += 60
    with counted_transactions(store.holder()) as counts:
        assert store.maintenance.compact_settled_results() == 0
    assert counts == {"write": 0, "read": 1}


def test_a_retry_replays_byte_identically_inside_the_horizon_and_keeps_its_reply_after(store, owner, clock):
    holder, epoch = owner
    admission_id = _settle(store, holder, epoch, "live", "r1")
    raw, before = _stored(store, admission_id), admission_result(store, admission_id)
    gateway_run._start_gateway_housekeeping(_OneTick(), interval=0)
    assert _compact(store, clock, T0 + RETRY_HORIZON_S - 60) == 0
    assert _stored(store, admission_id) == raw and admission_result(store, admission_id) == before
    clock.now = T0 + RETRY_HORIZON_S + 1
    gateway_run._start_gateway_housekeeping(_OneTick(), interval=0)
    kept = {key: value for key, value in before["result"].items() if key not in ("messages", *TRANSCRIPT_FIELDS)}
    assert admission_result(store, admission_id) == {**before, "result": {**kept, "messages": []}}
    assert kept["final_response"] == "reply to r1" and kept["completed"] is True and get_session(holder, "live")
    replay, _ = admit_session_input(holder, epoch=epoch, **_args("live", "r1"))
    assert (replay["admission_id"], replay["status"], replay["outcome"]) == (admission_id, "terminal", "completed")


@pytest.mark.parametrize("status, outcome", [("started", None), ("queued", None), ("unknown", None),
                                             ("terminal", "steering")])
def test_an_unsettled_admission_is_never_compacted_and_ages_from_settlement(store, owner, clock, status, outcome):
    holder, epoch = owner
    held = _settle(store, holder, epoch, "held", "r1")
    done = _settle(store, holder, epoch, "done", "r2")

    def set_row(*values):
        holder._execute_write(lambda conn: conn.execute(
            "UPDATE session_admissions SET status=?, outcome=? WHERE admission_id=?", (*values, held)))

    set_row(status, outcome)
    raw = _stored(store, held)
    assert _compact(store, clock) == 0
    assert _compact(store, clock, T0 + 2 * DAY) == 0
    set_row("terminal", "completed")
    assert _compact(store, clock, T0 + 3 * DAY) == 0
    assert _compact(store, clock, T0 + RETRY_HORIZON_S + 2 * DAY) == 1
    assert _is_compact(store, done) and _stored(store, held) == raw, "settled at the 3-day mark: inside the horizon"
    assert _compact(store, clock, T0 + RETRY_HORIZON_S + 3 * DAY) == 1 and _is_compact(store, held)
    _assert_drained(store, clock)


def test_more_than_256_long_lived_unknown_admissions_do_not_stall_compaction(store, owner, clock):
    holder, epoch = owner
    for n in range(257):
        _admit(store, holder, epoch, f"paused-{n}", f"u{n}")
    holder._execute_write(lambda conn: conn.execute("UPDATE session_admissions SET status='unknown'"))
    settled = [_settle(store, holder, epoch, "live", f"r{n}") for n in range(5)]
    assert _compact(store, clock) == 0
    assert _compact(store, clock, T0 + RETRY_HORIZON_S + 1) == 5 and all(_is_compact(store, aid) for aid in settled)
    _assert_drained(store, clock)


def test_a_pass_is_bounded_and_one_settled_after_a_mark_waits_for_the_next(store, owner, clock):
    holder, epoch = owner
    ids = [_settle(store, holder, epoch, f"s{n % 2}", f"r{n}") for n in range(5)]
    assert _compact(store, clock) == 0
    late = _settle(store, holder, epoch, "s0", "late")
    clock.now = T0 + RETRY_HORIZON_S + 1
    passes = [_compact(store, clock, max_rows=2), _compact(store, clock, max_chars=1), _compact(store, clock)]
    assert passes == [2, 1, 2]
    assert all(_is_compact(store, aid) for aid in ids) and not _is_compact(store, late)
    _assert_drained(store, clock)
    assert _compact(store, clock, T0 + 2 * RETRY_HORIZON_S + 2) == 1 and _is_compact(store, late)
    # Cancelled waiting rows without saved results also spend the max_rows pass budget.
    for n in range(5):
        _admit(store, holder, epoch, f"cancel-{n}", f"c{n}")
    assert _compact(store, clock, T0 + 3 * RETRY_HORIZON_S) == 0
    holder._execute_write(lambda conn: conn.execute(
        "UPDATE session_admissions SET status='terminal', outcome='cancelled' WHERE status!='terminal'"))
    assert _compact(store, clock, T0 + 3 * RETRY_HORIZON_S + 3600) == 0
    clock.now = T0 + 4 * RETRY_HORIZON_S + 3601
    assert _compact(store, clock, max_rows=2) == 0
    with holder._read_ctx() as conn:
        raw_state = conn.execute("SELECT value FROM state_meta WHERE key=?", (_settled_results.STATE_KEY,)).fetchone()[0]
    assert len(json.loads(raw_state)["waiting"]) == 3


def test_a_session_deleted_inside_the_horizon_is_left_to_retirement(store, owner, clock, tmp_path):
    holder, epoch = owner
    gone, kept = _settle(store, holder, epoch, "gone", "r1"), _settle(store, holder, epoch, "kept", "r2")
    assert _compact(store, clock) == 0
    snap = get_session(holder, "gone")
    mutate_runtime_session(holder, epoch=epoch, principal_id="human", session_id="gone", request_id="del",
                           operation="delete", payload={}, expected_revision=snap["runtime_revision"],
                           expected_generation=snap["runtime_generation"], media_root=str(tmp_path))
    retired = _stored(store, gone)
    assert _compact(store, clock, T0 + RETRY_HORIZON_S + 1) == 1
    assert _stored(store, gone) == retired and _is_compact(store, kept)


def _orphan(holder, admission_id):
    """Lose the admission row the way an interrupted or foreign delete would, leaving its stored result behind."""
    holder._execute_write(lambda conn: conn.execute(
        "DELETE FROM session_admissions WHERE admission_id=?", (admission_id,)))


def test_a_result_with_neither_admission_row_nor_tombstone_is_reaped(store, owner, clock, tmp_path):
    holder, epoch = owner
    lost = _settle(store, holder, epoch, "lost", "r1")
    live = _settle(store, holder, epoch, "live", "r2")
    retired = _settle(store, holder, epoch, "gone", "r3")
    snap = get_session(holder, "gone")
    mutate_runtime_session(holder, epoch=epoch, principal_id="human", session_id="gone", request_id="del",
                           operation="delete", payload={}, expected_revision=snap["runtime_revision"],
                           expected_generation=snap["runtime_generation"], media_root=str(tmp_path))
    _orphan(holder, lost)
    assert _stored(store, lost) is not None
    _compact(store, clock)
    assert _stored(store, lost) is None, "unreachable by any lookup: nothing else would ever delete it"
    assert _stored(store, live) is not None and _stored(store, retired) is not None, \
        "a live admission's result and a retired session's tombstoned result are left to the horizon"
    with holder._read_ctx() as conn:
        assert _settled_results._orphaned_results(conn, 10) == []


def test_orphan_reaping_is_bounded_and_does_not_count_as_compaction(store, owner, clock, monkeypatch):
    holder, epoch = owner
    monkeypatch.setattr(_settled_results, "MAX_ORPHANS", 2)
    lost = [_settle(store, holder, epoch, f"lost{n}", f"r{n}") for n in range(5)]
    for admission_id in lost:
        _orphan(holder, admission_id)
    remaining = []
    for _ in range(3):
        assert _compact(store, clock) == 0
        remaining.append(sum(_stored(store, admission_id) is not None for admission_id in lost))
        clock.now += 60
    assert remaining == [3, 1, 0]

