"""A live session's settled results are compacted once they pass the retry horizon, as retirement compacts a deleted
session's: an exact retry inside the horizon replays the stored result unchanged, one after it still gets the reply,
and an admission that is not settled is never touched."""
import json
import time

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
from tests.persistence_sqlite.authority._support import counted_transactions

T0 = 1_800_000_000.0
DAY = 86400.0
TRANSCRIPT_FIELDS = ("last_reasoning", "tools", "_turn_user_row")


class _Clock:
    def __init__(self):
        self.now = T0

    def __call__(self):
        return self.now


class _OneTick:
    def __init__(self):
        self.waited = False

    def is_set(self):
        return self.waited

    def wait(self, timeout=None):
        self.waited = True
        return True


@pytest.fixture
def clock(monkeypatch):
    fixed = _Clock()
    monkeypatch.setattr(time, "time", fixed)
    return fixed


@pytest.fixture
def store(backend, scope_a):
    return backend.open(scope_a)


@pytest.fixture
def owner(store):
    holder = store.holder()
    return holder, begin_runtime_epoch(holder, instance_id="owner")


def _args(sid, request):
    return dict(principal_id="api", session_id=sid, request_id=request, payload={"text": f"ask {request}"})


def _turn(request, bulk=40):
    reply = f"reply to {request}"
    return {"result": {"final_response": reply, "completed": True, "last_reasoning": "weighing " * bulk,
                       "messages": [{"role": "user", "content": f"ask {request}"},
                                    {"role": "assistant", "content": None, "reasoning": "weighing " * bulk,
                                     "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": "{}"}}]},
                                    {"role": "tool", "tool_call_id": "c1", "content": "tool output " * bulk},
                                    {"role": "assistant", "content": reply}]},
            "usage": {"input_tokens": 7, "output_tokens": 3}, "session_usage": {"input_tokens": 70}}


def _admit(store, holder, epoch, sid, request):
    if get_session(holder, sid) is None:
        store.sessions.create(NewSession(session_id=sid, source="api_server"))
    admit_session_input(holder, epoch=epoch, **_args(sid, request))
    return claim_session_input(holder, epoch=epoch, session_id=sid)


def _settle(store, holder, epoch, sid, request, **turn):
    row = _admit(store, holder, epoch, sid, request)
    retain_result(store, epoch=epoch, row=row, result=_turn(request, **turn))
    return row["admission_id"]


def _stored(store, admission_id):
    return store.state_meta.get(RESULT_PREFIX + admission_id)


def _is_compact(store, admission_id):
    value = json.loads(_stored(store, admission_id))["result"]
    return value["messages"] == [] and not any(field in value for field in TRANSCRIPT_FIELDS)


def _admission_rows(holder):
    with holder._read_ctx() as conn:
        return [tuple(row) for row in conn.execute("SELECT * FROM session_admissions ORDER BY seq")]


def test_gateway_housekeeping_compacts_a_live_sessions_result_past_the_retry_horizon(store, owner, clock):
    holder, epoch = owner
    admission_id = _settle(store, holder, epoch, "live", "r1")
    gateway_run._start_gateway_housekeeping(_OneTick(), interval=0)
    assert not _is_compact(store, admission_id)
    clock.now += RETRY_HORIZON_S + DAY
    gateway_run._start_gateway_housekeeping(_OneTick(), interval=0)
    assert get_session(holder, "live") is not None
    assert _is_compact(store, admission_id), "a live session's settled result still holds its transcript copy"
    assert admission_result(store, admission_id)["result"]["final_response"] == "reply to r1"


def test_an_exact_retry_within_the_horizon_replays_byte_identically(store, owner, clock):
    holder, epoch = owner
    admission_id = _settle(store, holder, epoch, "live", "r1")
    raw, result = _stored(store, admission_id), admission_result(store, admission_id)
    assert result["result"]["messages"][-1] == {"role": "assistant", "content": "reply to r1"}
    assert store.maintenance.compact_settled_results() == 0
    clock.now += RETRY_HORIZON_S - 60
    assert store.maintenance.compact_settled_results() == 0
    assert _stored(store, admission_id) == raw
    assert admission_result(store, admission_id) == result
    replay, _ = admit_session_input(holder, epoch=epoch, **_args("live", "r1"))
    assert (replay["admission_id"], replay["status"], replay["outcome"]) == (admission_id, "terminal", "completed")


def test_a_retry_after_the_horizon_still_gets_its_reply(store, owner, clock):
    holder, epoch = owner
    admission_id = _settle(store, holder, epoch, "live", "r1")
    before = admission_result(store, admission_id)
    store.maintenance.compact_settled_results()
    clock.now += RETRY_HORIZON_S + 1
    assert store.maintenance.compact_settled_results() == 1
    after = admission_result(store, admission_id)
    kept = {key: value for key, value in before["result"].items() if key not in ("messages", *TRANSCRIPT_FIELDS)}
    assert after == {"result": {**kept, "messages": []}, "usage": before["usage"],
                     "session_usage": before["session_usage"]}
    assert after["result"]["final_response"] == "reply to r1" and after["result"]["completed"] is True
    assert len(_stored(store, admission_id)) < 400
    replay, _ = admit_session_input(holder, epoch=epoch, **_args("live", "r1"))
    assert (replay["admission_id"], replay["status"], replay["outcome"]) == (admission_id, "terminal", "completed")


@pytest.mark.parametrize("in_flight", ["started", "steering"])
def test_a_turn_in_flight_at_a_mark_ages_from_the_next_one(store, owner, clock, in_flight):
    holder, epoch = owner
    settled = _settle(store, holder, epoch, "quiet", "r1")
    row = _admit(store, holder, epoch, "busy", "r2")
    if in_flight == "steering":
        holder._execute_write(lambda conn: conn.execute(
            "UPDATE session_admissions SET status='terminal',outcome='steering' WHERE admission_id=?",
            (row["admission_id"],)))
    store.maintenance.compact_settled_results()
    clock.now += 2 * DAY
    holder._execute_write(lambda conn: conn.execute(
        "UPDATE session_admissions SET status='started',outcome=NULL WHERE admission_id=?", (row["admission_id"],)))
    retain_result(store, epoch=epoch, row=row, result=_turn("r2"))
    raw = _stored(store, row["admission_id"])
    store.maintenance.compact_settled_results()
    clock.now = T0 + RETRY_HORIZON_S + DAY
    assert store.maintenance.compact_settled_results() == 1
    assert _is_compact(store, settled)
    assert _stored(store, row["admission_id"]) == raw, "settled six days ago: inside the horizon"
    clock.now = T0 + 2 * DAY + RETRY_HORIZON_S + 1
    assert store.maintenance.compact_settled_results() == 1
    assert _is_compact(store, row["admission_id"])


def test_an_admission_that_is_not_settled_is_never_touched(store, owner, clock):
    holder, epoch = owner
    _settle(store, holder, epoch, "settled", "done")
    _admit(store, holder, epoch, "started", "running")
    lost = _admit(store, holder, epoch, "unknown", "lost")
    store.sessions.create(NewSession(session_id="queued", source="api_server"))
    admit_session_input(holder, epoch=epoch, **_args("queued", "waiting"))
    holder._execute_write(lambda conn: conn.execute(
        "UPDATE session_admissions SET status='unknown' WHERE admission_id=?", (lost["admission_id"],)))
    rows = _admission_rows(holder)
    assert [row[9] for row in rows] == ["terminal", "started", "unknown", "queued"]
    compacted = 0
    for _ in range(3):
        compacted += store.maintenance.compact_settled_results()
        clock.now += RETRY_HORIZON_S + 1
    assert compacted == 1
    assert _admission_rows(holder) == rows
    assert len(store.state_meta.list_prefix(RESULT_PREFIX)) == 1


def test_a_pass_is_bounded_and_the_backlog_drains_over_several(store, owner, clock):
    from persistence.sqlite.housekeeping._settled_results import compact_settled_results
    holder, epoch = owner
    ids = [_settle(store, holder, epoch, f"s{n % 2}", f"r{n}") for n in range(7)]
    store.maintenance.compact_settled_results()
    clock.now += RETRY_HORIZON_S + 1
    passes = [holder._execute_write(lambda conn: compact_settled_results(conn, max_rows=2)) for _ in range(3)]
    assert passes == [2, 2, 2] and [_is_compact(store, i) for i in ids] == [True] * 6 + [False]
    late = [_settle(store, holder, epoch, "s0", f"late{n}") for n in range(3)]
    assert holder._execute_write(lambda conn: compact_settled_results(conn, max_rows=2)) == 1
    assert holder._execute_write(lambda conn: compact_settled_results(conn, max_rows=2)) == 0
    clock.now += 3600
    assert store.maintenance.compact_settled_results() == 0
    clock.now += RETRY_HORIZON_S
    sizes = [len(_stored(store, i)) for i in late]
    passes = [holder._execute_write(lambda conn: compact_settled_results(conn, max_chars=sizes[0] + 1))
              for _ in range(3)]
    assert passes == [2, 1, 0] and all(_is_compact(store, i) for i in ids + late)


def test_a_drained_store_is_read_and_not_written(store, owner, clock):
    holder, epoch = owner
    admission_id = _settle(store, holder, epoch, "live", "r1")
    store.maintenance.compact_settled_results()
    clock.now += RETRY_HORIZON_S + 1
    assert store.maintenance.compact_settled_results() == 1
    raw, meta = _stored(store, admission_id), store.state_meta.list_prefix("gateway.")
    for _ in range(3):
        clock.now += 60
        with counted_transactions(holder) as counts:
            assert store.maintenance.compact_settled_results() == 0
        assert counts == {"write": 0, "read": 1}
    clock.now += 3600
    assert store.maintenance.compact_settled_results() == 0
    assert _stored(store, admission_id) == raw
    assert [entry for entry in store.state_meta.list_prefix("gateway.") if entry.key.startswith(RESULT_PREFIX)] == \
        [entry for entry in meta if entry.key.startswith(RESULT_PREFIX)]


def test_a_session_deleted_inside_the_horizon_is_left_to_retirement(store, owner, clock, tmp_path):
    holder, epoch = owner
    gone = _settle(store, holder, epoch, "gone", "r1")
    kept = _settle(store, holder, epoch, "kept", "r2")
    store.maintenance.compact_settled_results()
    snap = get_session(holder, "gone")
    mutate_runtime_session(holder, epoch=epoch, principal_id="human", session_id="gone", request_id="del",
                           operation="delete", payload={}, expected_revision=snap["runtime_revision"],
                           expected_generation=snap["runtime_generation"], media_root=str(tmp_path))
    retired = _stored(store, gone)
    clock.now += RETRY_HORIZON_S + 1
    assert store.maintenance.compact_settled_results() == 1
    assert _stored(store, gone) == retired and _is_compact(store, kept)


def test_more_than_256_long_lived_unknown_admissions_do_not_stall_compaction(store, owner, clock):
    holder, epoch = owner
    for n in range(257):
        lost = _admit(store, holder, epoch, f"paused-{n}", f"u{n}")
        holder._execute_write(lambda conn, aid=lost["admission_id"]: conn.execute(
            "UPDATE session_admissions SET status='unknown' WHERE admission_id=?", (aid,)))
    settled = [_settle(store, holder, epoch, "live", f"r{n}") for n in range(5)]
    store.maintenance.compact_settled_results()
    clock.now += RETRY_HORIZON_S + 1
    assert store.maintenance.compact_settled_results() == 5
    assert all(_is_compact(store, aid) for aid in settled)
    with counted_transactions(holder) as counts:
        clock.now += 60
        assert store.maintenance.compact_settled_results() == 0
    assert counts == {"write": 0, "read": 1}
