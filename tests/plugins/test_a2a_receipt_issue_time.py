"""Result-receipt issue-time bounds on a fixed clock.

A new receipt job is accepted only if its integer issue time is at most ten minutes ahead of the receiver and at
most 65 minutes old. Every refused stamp is decided before the journal is written: no entry, owner slot, allowance
or run, and the reply does not repeat the stamp. Recorded work keeps its recorded result whatever a copy's stamp
says, and every fence outlives each copy that could still be accepted. Public disposable fixtures; journal-level
calls plus an in-process loopback receiver for ordinary clock skew. No model calls, credentials or network.
"""

import asyncio
import logging
import sqlite3
from contextlib import closing

import pytest

from plugins.platforms.a2a import protocol, receipts, tools
from tests.plugins.test_a2a_receipt_custody import _adapter_at, _ref

NOW = 1_700_000_000
AHEAD = 10 * 60  # forward allowance
AGE = 60 * 60 + 5 * 60  # age limit
HORIZON = AHEAD + AGE
ISSUED = receipts.EXT + ":issuedAt"
ROUTE = ["public", "", ""]
LATE, FAR, INVALID = "older than its acceptance window", "ahead of this receiver's clock", "no valid issue time"
ACCEPTED = [NOW - AGE, NOW, NOW + 9 * 60, NOW + AHEAD]
REFUSED = [
    (NOW - AGE - 1, LATE), (-(2 ** 63), LATE),
    (NOW + AHEAD + 1, FAR), (2 ** 63 - 1, FAR),
    (2 ** 63, INVALID), (2 ** 64, INVALID), (-(2 ** 63) - 1, INVALID),
    (None, INVALID), (True, INVALID), (float(NOW), INVALID), (str(NOW), INVALID),
]
REFUSED_IDS = ["late-by-1s", "int64-min", "ahead-by-601s", "int64-max", "int64-max-plus-1", "two-to-64",
               "int64-min-minus-1", "missing", "bool", "float", "string"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    clock = [NOW]
    monkeypatch.setattr(receipts, "_now", lambda: clock[0])
    return tmp_path, clock


def _journal(home):
    return home / "a2a_conversations" / "result-receipts.sqlite3"


def _stored(home):
    """Every journal entry as (side, request, state, issued_at, expires_at); None when there is no journal."""
    if not _journal(home).exists():
        return None
    with closing(sqlite3.connect(_journal(home).as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute("SELECT side, request, state, issued_at, expires_at FROM receipts ORDER BY request").fetchall()


def _locks(home):
    return sorted(p.name for p in home.glob("a2a_conversations/result-owner-*.lock"))


def _reserve(name, stamp, context=None):
    ref = receipts.reference(f"public-{name}", context or f"ctx-{name}", f"msg-{name}")
    return ref, receipts.reserve("in", ref, ROUTE, f"fp-{name}", issued_at=stamp, require_issued=True)


def _send(port, key, ref, issued):
    """One receipt SendMessage on the loopback wire."""
    msg = protocol.text_message(protocol.ROLE_USER, "public job " + ref["requestId"], context_id=ref["contextId"])
    msg["messageId"] = ref["messageId"]
    body = {"jsonrpc": "2.0", "method": "SendMessage", "id": ref["requestId"],
            "params": {"metadata": {receipts.EXT: ref, ISSUED: issued}, "message": msg}}
    result = tools._bound_post(f"http://127.0.0.1:{port}", body, {"Authorization": "Bearer " + key}, 8)
    return protocol.unwrap_send_message_response(result)


@pytest.mark.parametrize("stamp", ACCEPTED, ids=["oldest", "now", "ahead-9m", "ahead-10m"])
def test_stamps_inside_the_window_are_accepted_and_stored(home, stamp):
    path, _clock = home
    ref, (fresh, row) = _reserve("job", stamp)
    assert fresh and row["state"] == receipts.WORKING and row["issued_at"] == stamp
    assert _stored(path) == [("in", "public-job", receipts.WORKING, stamp, 0)]
    assert len(_locks(path)) == 1  # the healthy job owns a slot
    assert receipts.finish("in", ref, protocol.STATE_COMPLETED, "public answer")


@pytest.mark.parametrize("stamp,reason", REFUSED, ids=REFUSED_IDS)
def test_refused_stamps_are_decided_before_the_journal_is_written(home, stamp, reason):
    path, _clock = home
    with pytest.raises(receipts.NotAccepted, match=reason) as refused:
        _reserve("job", stamp)
    text = str(refused.value)
    assert "not executed" in text and str(stamp) not in text
    if reason in (FAR, LATE):  # both clock refusals point at clock synchronisation
        assert "clock" in text
    assert _stored(path) is None and _locks(path) == []  # nothing stored, owned or charged


def test_refused_stamps_charge_nothing_and_recorded_work_keeps_its_result(home, monkeypatch):
    path, _clock = home
    monkeypatch.setattr(receipts, "ROUTE_CAP", 2)
    done, (fresh, _row) = _reserve("done", NOW)
    assert fresh and receipts.finish("in", done, protocol.STATE_COMPLETED, "public answer")
    before, locks = _stored(path), _locks(path)
    for n, (stamp, reason) in enumerate(REFUSED):
        with pytest.raises(receipts.NotAccepted, match=reason):
            _reserve(f"refused-{n}", stamp)
    assert _stored(path) == before and _locks(path) == locks
    for stamp, _reason in REFUSED:  # a copy of recorded work keeps its result, whatever its stamp
        fresh, row = receipts.reserve("in", done, ROUTE, "fp-done", issued_at=stamp, require_issued=True)
        assert not fresh and (row["state"], row["text"]) == (protocol.STATE_COMPLETED, "public answer")
    assert _stored(path) == before
    _later, (fresh, row) = _reserve("later", NOW)  # the allowance is intact: a cap of two still fits it
    assert fresh and row["state"] == receipts.WORKING


@pytest.mark.parametrize("ahead", [AHEAD, 3 * 60 * 60], ids=["final-allowance", "widened-allowance"])
@pytest.mark.parametrize("offset", ["oldest", "now", "newest"])
def test_refusal_fence_outlives_every_copy_that_could_still_be_accepted(home, monkeypatch, ahead, offset):
    """Widening the forward allowance must lengthen the fence, never shorten it."""
    _path, clock = home
    monkeypatch.setattr(receipts, "MAX_AHEAD_SECONDS", ahead, raising=False)
    stamp = {"oldest": NOW - AGE, "now": NOW, "newest": NOW + ahead}[offset]
    _holder, (fresh, _row) = _reserve("holder", NOW, context="ctx-busy")
    assert fresh
    copy, (fresh, refused) = _reserve("copy", stamp, context="ctx-busy")
    assert not fresh and refused["state"] == protocol.STATE_REJECTED and refused["text"] == receipts.BUSY
    last_acceptable, deleted = stamp + AGE, None
    while deleted is None and clock[0] < NOW + 8 * (ahead + AGE):
        clock[0] += 60
        receipts.maintain()
        try:
            fresh, row = receipts.reserve("in", copy, ROUTE, "fp-copy", issued_at=stamp, require_issued=True)
        except receipts.NotAccepted as exc:
            assert LATE in str(exc)  # gone only once a copy is refused by its age
            deleted = clock[0]
        else:
            assert not fresh and row["state"] == protocol.STATE_REJECTED  # the fence still answers
    assert deleted is not None and deleted > last_acceptable
    assert receipts.lookup("in", "public-copy", "ctx-busy") is None  # and its slot is free again


def test_finished_fence_lives_seven_days_and_one_horizon(home):
    _path, clock = home
    stamp = NOW + AHEAD
    done, (fresh, _row) = _reserve("done", stamp)
    assert fresh and receipts.finish("in", done, protocol.STATE_COMPLETED, "public answer")

    def copy():
        return receipts.reserve("in", done, ROUTE, "fp-done", issued_at=stamp, require_issued=True)

    clock[0] = NOW + receipts.RETENTION_SECONDS
    receipts.maintain()
    fresh, row = copy()
    assert not fresh and row["expired"] and row["text"] == ""  # text cleared after seven days; the fence stays
    clock[0] += HORIZON - 60
    receipts.maintain()
    assert copy()[0] is False
    clock[0] += 60
    receipts.maintain()
    assert receipts.lookup("in", "public-done", "ctx-done") is None  # deleted after seven days and one horizon
    with pytest.raises(receipts.NotAccepted, match=LATE):
        copy()


@pytest.mark.asyncio
async def test_sender_clock_skew_gets_a_clock_hint_and_runs_nothing(tmp_path, monkeypatch, caplog):
    clock = [NOW]
    monkeypatch.setattr(receipts, "_now", lambda: clock[0])
    effects = []

    async def job(event):
        effects.append(event.message_id)
        return "public response " + event.message_id

    near, far, fresh_job = _ref(1, "ctx-skew-near"), _ref(2, "ctx-skew-far"), _ref(3, "ctx-skew-fresh")
    caplog.set_level(logging.DEBUG)
    async with _adapter_at(tmp_path, monkeypatch, handler=job) as (_adapter, port, key):

        def send(ref, stamp):
            return asyncio.to_thread(_send, port, key, ref, stamp)

        assert receipts.read_task(await send(near, NOW + 9 * 60), near)[0] == protocol.STATE_COMPLETED
        state, text = receipts.read_task(await send(far, NOW + 11 * 60), far)
        assert state == protocol.STATE_REJECTED and "clock" in text and str(NOW + 11 * 60) not in text
        assert receipts.lookup("in", far["requestId"], far["contextId"]) is None  # nothing recorded for it
        assert receipts.read_task(await send(fresh_job, NOW), fresh_job)[0] == protocol.STATE_COMPLETED
    assert effects == [near["taskId"], fresh_job["taskId"]]  # the skewed job never ran
    assert [r.getMessage() for r in caplog.records if r.exc_info] == []  # no traceback
