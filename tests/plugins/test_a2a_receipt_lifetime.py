"""Receipt journal lifetime: route capacity frees as entries age out, a failed final write is retried by the
maintenance tick, and receipt text stays out of long-lived logs. Disposable public fixtures; loopback jobs
in-process; no model calls, credentials or network."""

import asyncio
import os
import sqlite3

import pytest

from plugins.platforms.a2a import adapter as a2a_adapter
from plugins.platforms.a2a import protocol, receipts, tools
from tests.plugins.test_a2a_receipt_custody import _adapter_at, _ref

ISSUED = receipts.ISSUED
RETENTION = receipts.RETENTION_SECONDS
HORIZON = receipts._horizon()
MARKER = "synthetic-receipt-text-7f3c9a1e"


def _send(port, key, ref, issued, *, get=False):
    """One receipt SendMessage (or GetTask) on the loopback wire; ``issued=None`` omits the issue time."""
    params = {"metadata": {receipts.EXT: ref}}
    if get:
        params["taskId"] = ref["taskId"]
    else:
        if issued is not None:
            params["metadata"][ISSUED] = issued
        msg = protocol.text_message(protocol.ROLE_USER, "public job " + ref["requestId"], context_id=ref["contextId"])
        msg["messageId"] = ref["messageId"]
        params["message"] = msg
    body = {"jsonrpc": "2.0", "method": "GetTask" if get else "SendMessage", "params": params,
            "id": protocol.new_task_id() if get else ref["requestId"]}
    result = tools._bound_post(f"http://127.0.0.1:{port}", body, {"Authorization": "Bearer " + key}, 8)
    return result if get else protocol.unwrap_send_message_response(result)


def _journal(home):
    return home / "a2a_conversations" / "result-receipts.sqlite3"


def _rows(home):
    with sqlite3.connect(_journal(home).as_uri() + "?mode=ro", uri=True) as db:
        return db.execute("SELECT count(*) FROM receipts").fetchone()[0]


def _clock(monkeypatch):
    clock = [1700000000]
    monkeypatch.setattr(receipts, "_now", lambda: clock[0], raising=False)
    return clock


def _age(clock, seconds, *, recover=False):
    clock[0] += seconds
    receipts.maintain(recover=recover)


def test_inbound_allowance_frees_after_refusals_and_expired_fences_age_out(tmp_path, monkeypatch):
    """Busy refusals and expired fences free the route's allowance; work in progress is never deleted."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    clock = _clock(monkeypatch)
    monkeypatch.setattr(receipts, "ROUTE_CAP", 4)
    route = ["public", "", ""]
    done = [receipts.reference(f"public-done-{n}", f"ctx-done-{n}", f"msg-done-{n}") for n in range(2)]
    holder = receipts.reference("public-holder", "ctx-held", "msg-holder")
    retry = receipts.reference("public-retry", "ctx-held", "msg-retry")
    new = [receipts.reference(f"public-new-{n}", f"ctx-new-{n}", f"msg-new-{n}") for n in range(3)]
    for ref in done:
        assert receipts.reserve("in", ref, route, ref["requestId"])[0]
        assert receipts.finish("in", ref, protocol.STATE_COMPLETED, "public answer")
    assert receipts.reserve("in", holder, route, "holder")[0]
    fresh, refused = receipts.reserve("in", retry, route, "retry")
    assert not fresh and refused["state"] == protocol.STATE_REJECTED
    with pytest.raises(receipts.RouteFull):
        receipts.reserve("in", new[0], route, "new-0")
    # The busy refusal holds no result: within two acceptance horizons its slot is free again.
    _age(clock, HORIZON + 1)
    _age(clock, HORIZON + 1)
    assert receipts.lookup("in", "public-retry", "ctx-held") is None
    assert receipts.reserve("in", new[0], route, "new-0")[0]
    # Finished results stay recoverable for the whole retention period ...
    assert receipts.lookup("in", "public-done-0", "ctx-done-0")["text"] == "public answer"
    with pytest.raises(receipts.RouteFull):
        receipts.reserve("in", new[1], route, "new-1")
    # ... then free their slots; work still in progress is never deleted for age.
    _age(clock, RETENTION + 1)
    _age(clock, HORIZON + 1)
    assert [receipts.lookup("in", r["requestId"], r["contextId"]) for r in done] == [None, None]
    assert receipts.lookup("in", "public-holder", "ctx-held")["state"] == receipts.WORKING
    assert receipts.reserve("in", new[1], route, "new-1")[0]
    assert receipts.reserve("in", new[2], route, "new-2")[0]
    assert _rows(tmp_path) == 4  # holder and three new jobs; nothing finished is kept past its horizon


def test_outbound_allowance_frees_too_and_unresolved_sends_are_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    clock = _clock(monkeypatch)
    monkeypatch.setattr(receipts, "ROUTE_CAP", 3)
    route = ["public-peer", "http://127.0.0.1:9", "http://127.0.0.1:9", "", ""]
    sent = [receipts.reference(f"out-{n}", "out-ctx", f"out-msg-{n}") for n in range(4)]
    for ref in sent[:3]:
        assert receipts.reserve("out", ref, route, ref["requestId"])[0]
    receipts.finish("out", sent[0], protocol.STATE_COMPLETED, "public reply")
    receipts.finish("out", sent[1], protocol.STATE_REJECTED, "Conversation busy; this job was not executed.")
    with pytest.raises(receipts.RouteFull):
        receipts.reserve("out", sent[3], route, "out-3")
    _age(clock, HORIZON + 1)
    _age(clock, HORIZON + 1)
    assert receipts.lookup("out", "out-1", "out-ctx") is None  # a recorded refusal frees its slot
    assert receipts.reserve("out", sent[3], route, "out-3")[0]
    assert receipts.lookup("out", "out-0", "out-ctx")["text"] == "public reply"
    _age(clock, RETENTION + 1)
    _age(clock, HORIZON + 1)
    assert receipts.lookup("out", "out-0", "out-ctx") is None
    assert receipts.lookup("out", "out-2", "out-ctx")["state"] == receipts.WORKING  # unresolved send kept


def test_copies_of_old_requests_are_refused_by_age_after_their_fence_is_deleted(tmp_path, monkeypatch):
    """After a fence is deleted, copies of its request are refused by their age, never run."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    clock = _clock(monkeypatch)
    route = ["public", "", ""]
    t0 = clock[0]
    ref = receipts.reference("public-old", "ctx-old", "msg-old")
    assert receipts.reserve("in", ref, route, "old", issued_at=t0, require_issued=True)[0]
    assert receipts.finish("in", ref, protocol.STATE_COMPLETED, "public answer")
    fresh, row = receipts.reserve("in", ref, route, "old", issued_at=t0, require_issued=True)
    assert not fresh and row["text"] == "public answer"  # an identical copy returns the result, never runs
    _age(clock, RETENTION + 1)
    _age(clock, HORIZON + 1)
    assert receipts.lookup("in", "public-old", "ctx-old") is None
    for issued, reason in ((t0, "older than its acceptance window"), (None, "no valid issue time"),
                           (str(clock[0]), "no valid issue time"), (True, "no valid issue time")):
        with pytest.raises(receipts.NotAccepted, match=reason):
            receipts.reserve("in", ref, route, "old", issued_at=issued, require_issued=True)
    assert receipts.lookup("in", "public-old", "ctx-old") is None  # a refused copy leaves nothing behind
    ahead = receipts.reference("public-ahead", "ctx-ahead", "msg-ahead")
    stamp = clock[0] + HORIZON
    for _ in range(2):  # a stamp too far ahead is refused before the journal: no fenced entry, no charge
        with pytest.raises(receipts.NotAccepted, match="ahead of this receiver's clock"):
            receipts.reserve("in", ahead, route, "ahead", issued_at=stamp, require_issued=True)
        assert receipts.lookup("in", "public-ahead", "ctx-ahead") is None
    _age(clock, 2 * HORIZON + 1)
    _age(clock, HORIZON + 1)
    assert receipts.lookup("in", "public-ahead", "ctx-ahead") is None
    with pytest.raises(receipts.NotAccepted, match="older than"):
        receipts.reserve("in", ahead, route, "ahead", issued_at=stamp, require_issued=True)


@pytest.mark.asyncio
async def test_wire_refuses_unstamped_stale_and_reclaimed_copies_without_running_them(tmp_path, monkeypatch):
    clock = _clock(monkeypatch)
    effects = []

    async def job(event):
        effects.append(event.message_id)
        return "public response " + event.message_id

    one, two, three = (_ref(n, context=f"ctx-wire-{n}") for n in (1, 2, 3))
    again = _ref(4, context=one["contextId"])
    async with _adapter_at(tmp_path, monkeypatch, handler=job) as (adapter, port, key):

        def send(ref, issued, **args):
            return asyncio.to_thread(_send, port, key, ref, issued, **args)

        t0 = clock[0]
        assert receipts.read_task(await send(one, t0), one)[0] == protocol.STATE_COMPLETED
        for ref, issued, reason in ((two, None, "no valid issue time"), (three, t0 - HORIZON - 1, "older than")):
            state, text = receipts.read_task(await send(ref, issued), ref)
            assert state == protocol.STATE_REJECTED and reason in text
            assert receipts.lookup("in", ref["requestId"], ref["contextId"]) is None
        assert effects == [one["taskId"]]
        clock[0] += RETENTION + 1
        adapter._fail_orphans_once()  # the existing maintenance tick
        clock[0] += HORIZON + 1
        adapter._fail_orphans_once()
        assert receipts.lookup("in", one["requestId"], one["contextId"]) is None
        # An exact copy of the deleted request is refused by its age instead of running again ...
        state, text = receipts.read_task(await send(one, t0), one)
        assert state == protocol.STATE_REJECTED and "older than" in text
        # ... and normal new work in the same conversation runs.
        assert receipts.read_task(await send(again, clock[0]), again)[0] == protocol.STATE_COMPLETED
        assert effects == [one["taskId"], again["taskId"]]


@pytest.mark.asyncio
async def test_failed_final_write_is_retried_by_the_maintenance_tick_without_replay(tmp_path, monkeypatch):
    effects, fault = [], {"on": False}

    async def job(event):
        effects.append(event.message_id)
        if fault["on"]:
            os.chmod(_journal(tmp_path), 0o400)  # a real storage fault: the journal turns unwritable mid-job
        return "public response " + event.message_id

    ok, faulty, later = _ref(1, "ctx-ok"), _ref(2, "ctx-fault"), _ref(3, "ctx-fault")
    async with _adapter_at(tmp_path, monkeypatch, handler=job) as (adapter, port, key):

        def send(ref, **args):
            return asyncio.to_thread(_send, port, key, ref, receipts._now(), **args)

        state, text = receipts.read_task(await send(ok), ok)
        assert state == protocol.STATE_COMPLETED and text == "public response " + ok["taskId"]
        assert receipts.read_task(await send(ok, get=True), ok) == (state, text)
        fault["on"] = True
        assert receipts.read_task(await send(faulty), faulty) == (receipts.WORKING, "")  # no false success
        fault["on"] = False
        assert receipts.read_task(await send(faulty, get=True), faulty)[0] == receipts.WORKING
        with pytest.raises(ValueError):  # a copy cannot start another handler while the journal is unwritable
            await send(faulty)
        adapter._fail_orphans_once()  # storage still unwritable: nothing lands, nothing is lost
        assert receipts.read_task(await send(faulty, get=True), faulty)[0] == receipts.WORKING
        os.chmod(_journal(tmp_path), 0o600)  # storage restored; no restart
        adapter._fail_orphans_once()
        state, text = receipts.read_task(await send(faulty, get=True), faulty)
        assert state == protocol.STATE_COMPLETED and text == "public response " + faulty["taskId"]
        assert receipts.read_task(await send(faulty), faulty) == (state, text)  # the same result, not a rerun
        assert receipts.read_task(await send(later), later)[0] == protocol.STATE_COMPLETED  # conversation free
        assert effects == [ok["taskId"], faulty["taskId"], later["taskId"]]
        assert adapter._receipt_finals == {}


@pytest.mark.asyncio
async def test_retained_finals_are_bounded_and_the_rest_stay_unsettled(tmp_path, monkeypatch):
    monkeypatch.setattr(a2a_adapter, "_RECEIPT_FINALS_MAX", 1, raising=False)
    effects = []

    async def job(event):
        effects.append(event.message_id)
        os.chmod(_journal(tmp_path), 0o400)
        return "public response " + event.message_id

    first, second = _ref(1, "ctx-bound-a"), _ref(2, "ctx-bound-b")
    async with _adapter_at(tmp_path, monkeypatch, handler=job) as (adapter, port, key):

        def send(ref, **args):
            return asyncio.to_thread(_send, port, key, ref, receipts._now(), **args)

        for ref in (first, second):
            assert receipts.read_task(await send(ref), ref) == (receipts.WORKING, "")
            os.chmod(_journal(tmp_path), 0o600)
        for _ in range(3):
            adapter._fail_orphans_once()
        assert receipts.read_task(await send(first, get=True), first)[0] == protocol.STATE_COMPLETED
        # The one that did not fit in memory stays unsettled: never reported done, never run again.
        assert receipts.read_task(await send(second, get=True), second) == (receipts.WORKING, "")
        assert effects == [first["taskId"], second["taskId"]]
        assert adapter._receipt_finals == {}


@pytest.mark.asyncio
async def test_receipt_text_stays_out_of_long_lived_logs(tmp_path, monkeypatch):
    async def job(event):
        return f"{MARKER} {event.message_id}"

    ref = _ref(1, "ctx-logs")
    async with _adapter_at(tmp_path, monkeypatch, handler=job) as (_adapter, port, key):
        state, text = receipts.read_task(await asyncio.to_thread(_send, port, key, ref, receipts._now()), ref)
    assert state == protocol.STATE_COMPLETED and MARKER in text
    conversation = protocol._conv_path(ref["contextId"]).read_text()
    audit = (tmp_path / "a2a_audit.jsonl").read_text()
    for log in (conversation, audit):
        assert MARKER not in log
        assert ref["taskId"] in log and protocol.STATE_COMPLETED in log  # the facts stay


def test_cleared_text_is_overwritten_in_the_journal_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    clock = _clock(monkeypatch)
    route = ["public", "", ""]
    ref = receipts.reference("public-secret", "ctx-secret", "msg-secret")
    assert receipts.reserve("in", ref, route, "secret")[0]
    assert receipts.finish("in", ref, protocol.STATE_COMPLETED, f"{MARKER} recoverable for now")
    assert MARKER.encode() in _journal(tmp_path).read_bytes()  # still recoverable inside its lifetime
    _age(clock, RETENTION + 1)
    assert receipts.lookup("in", "public-secret", "ctx-secret")["text"] == ""
    leftovers = [p.name for p in tmp_path.rglob("*") if p.is_file() and MARKER.encode() in p.read_bytes()]
    assert leftovers == []
    with receipts.database(create=True) as db:
        assert db.execute("PRAGMA secure_delete").fetchone()[0] == 1
    _age(clock, HORIZON + 1)
    assert receipts.lookup("in", "public-secret", "ctx-secret") is None


def test_reclamation_keeps_active_work_owner_locks_and_unrelated_work(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    clock = _clock(monkeypatch)
    route = ["fixture", "", ""]
    holder = receipts.reference("public-holder", "ctx-busy", "msg-holder")
    assert receipts.reserve("in", holder, route, "holder")[0]
    active = receipts.lookup("in", "public-holder", "ctx-busy")
    mine = receipts.reference("public-mine", "ctx-mine", "msg-mine")
    assert receipts.reserve("in", mine, route, "mine")[0]
    locks = sorted(p.name for p in (tmp_path / "a2a_conversations").glob("result-owner-*.lock"))
    assert locks
    assert receipts.finish("in", mine, protocol.STATE_COMPLETED, "public answer")
    for _ in range(3):
        _age(clock, RETENTION + HORIZON + 1, recover=True)
    assert receipts.lookup("in", "public-mine", "ctx-mine") is None  # finished work freed its slot
    assert receipts.lookup("in", "public-holder", "ctx-busy") == active  # work in progress is untouched
    assert sorted(p.name for p in (tmp_path / "a2a_conversations").glob("result-owner-*.lock")) == locks
    fresh, refused = receipts.reserve("in", receipts.reference("public-new", "ctx-busy", "msg-new"), route, "new")
    assert not fresh and refused["text"] == receipts.BUSY
    assert receipts.reserve("in", receipts.reference("public-other", "ctx-other", "msg-other"), route, "other")[0]


def test_incompatible_existing_journal_is_refused_and_left_unchanged(tmp_path, monkeypatch):
    """No schema migration: a journal without this version's columns gets no conversion. New receipt
    jobs and maintenance are refused with a journal error, no owner slot is taken and the file is left
    byte for byte as it was."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    directory = tmp_path / "a2a_conversations"
    directory.mkdir()
    path = directory / "result-receipts.sqlite3"
    db = sqlite3.connect(path)
    with db:
        db.execute("CREATE TABLE receipts (side TEXT, request TEXT, context TEXT, message TEXT, route TEXT, "
                   "fingerprint TEXT, state TEXT, text TEXT, PRIMARY KEY (side, request))")
        db.execute("INSERT INTO receipts VALUES ('in', 'public-old', 'ctx-old', 'msg-old', '[]', 'fp-old', ?, '')",
                   (receipts.WORKING,))
    db.close()
    before = path.read_bytes()
    ref = receipts.reference("public-new", "ctx-new", "msg-new")
    with pytest.raises(receipts.ERRORS):
        receipts.reserve("in", ref, ["public", "", ""], "fp-new", issued_at=receipts._now(), require_issued=True)
    with pytest.raises(receipts.ERRORS):
        receipts.maintain(recover=True)
    assert path.read_bytes() == before
    assert sorted(p.name for p in directory.iterdir()) == ["result-receipts.sqlite3"]
