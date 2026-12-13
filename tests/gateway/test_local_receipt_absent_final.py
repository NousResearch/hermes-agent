"""A local wake for a session with ZERO durable trace is final, not "maybe later" (t_6fd3748f).

Incident: ``local-5b43e18a…`` (dead since 2026-11-29, no receipt, no fence, no sessions row in
any store) was refused ``storage_unavailable`` by ``local_receipt`` — a code every wake producer
treats as transient. The kanban notifier rewound its cursor every ~20 s: 2,897 identical
``receipt refused`` WARNINGs on 2026-12-12 alone, on every fresh gateway process.

The store now answers that hole ``not_found`` (``wake.PERMANENT_REFUSAL_REASONS``), the wake path
carries the proof to the producer (``WakeNotAccepted.permanent``; ``admit_route_wake`` must not
swallow it into the ``False`` that feeds the synthetic-event fallback), and the first
receipt-refused WARNING per session per process names the caller that asked — the incident's
hammerer was findable only by hand-grep because the line carried no stack.

Refusals that CAN clear (the half-delete: sessions row present, receipt row gone) must keep
rewinding and re-attempting exactly as today.
"""
import asyncio
import logging

import pytest

from gateway import session_local_recovery as slr
from gateway import wake as wake_mod
from gateway.session_controls import AuthorityConnection
from gateway.session_local import create_local_session
from tests.gateway.test_kanban_notifier_lineage_refused import (
    GONE_SID, DeadLocalAdapter, _build_authority, _completed_local_wake_task,
    _counting_restore, _local_runner, _run_one_notifier_tick, _subs_for, _wire)
from tests.fixtures.storage_holder import policy_key, raw_holder


@pytest.fixture(autouse=True)
def _clear_process_records():
    """Both receipt-refusal records are process-wide by design; a test file must not inherit them."""
    slr._permanent_receipt_refusals.clear()
    getattr(slr, "_attributed_receipt_refusals", set()).clear()
    yield
    slr._permanent_receipt_refusals.clear()
    getattr(slr, "_attributed_receipt_refusals", set()).clear()


def _zero_trace_world(tmp_path, monkeypatch):
    """Real authority and store; the sid has NO durable trace at all — the permanent hole of
    local-5b43. The restore is counted, not stubbed: the answer must come from the store."""
    from hermes_cli import kanban_db as kb
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "absent.db"))
    kb.init_db()
    authority, store = asyncio.run(_build_authority(tmp_path, monkeypatch))
    tid = _completed_local_wake_task(GONE_SID)
    _wire(monkeypatch, authority)
    return authority, store, tid, GONE_SID


def _half_deleted_world(tmp_path, monkeypatch):
    """A created session whose receipt row alone was deleted: the row and route survive. This
    half-state may be repaired, so it must stay transient on every layer."""
    from hermes_cli import kanban_db as kb
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "half.db"))
    kb.init_db()
    authority, store = asyncio.run(_build_authority(tmp_path, monkeypatch))
    connection = AuthorityConnection(authority, object(), {"user_id": "owner"})
    ref = create_local_session(authority, connection.actor, {"request_id": "half-gone", "source": "cli",
                                                             "cwd": str(tmp_path), "model": "m", "toolsets": []})
    raw_holder(store.persistence)._execute_write(
        lambda conn: conn.execute("DELETE FROM state_meta WHERE key=?", (policy_key(ref.session_id),)))
    authority.sessions.pop(ref.session_id, None)  # the incident's shape: not live in this process
    tid = _completed_local_wake_task(ref.session_id)
    _wire(monkeypatch, authority)
    return authority, store, tid, ref.session_id


def _ticks(runner, monkeypatch, n=3):
    for _ in range(n):
        runner._running = True
        asyncio.run(_run_one_notifier_tick(monkeypatch, runner))


# --- the permanent case (must FAIL on the base: today it rewinds forever) -------


def test_absent_receipt_refusal_is_proven_permanent(tmp_path, monkeypatch):
    """Zero trace through the real store: the refusal itself is ``not_found`` and wake's
    permanence contract says final; the record answers every later wake with it."""
    authority, _store, _tid, sid = _zero_trace_world(tmp_path, monkeypatch)

    with pytest.raises(slr._ReceiptRefused) as exc:
        slr.restore_local_session(authority, sid)

    assert exc.value.reason == "not_found", (
        "a receipt the whole store proves absent is never coming back; 'storage_unavailable' "
        "invites the producer to retry forever (2,897/day for one dead sid)")
    assert wake_mod.refusal_proven_permanent(exc.value) is True
    assert exc.value.refused_check is None, "permanence comes from the REASON, not a lineage-check mark"
    assert slr.permanent_receipt_refusal(sid) is exc.value, (
        "admit_route_wake answers LOCAL producers from the record; without it the refusal is "
        "swallowed into a False and the notification cursor rewinds forever")


def test_absent_receipt_wake_drops_the_subscription_after_one_restore(tmp_path, monkeypatch):
    """The notifier's 20 s hammering must end: one restore, permanent refusal, sub dropped."""
    _authority, store, tid, sid = _zero_trace_world(tmp_path, monkeypatch)
    calls = _counting_restore(monkeypatch)
    adapter = DeadLocalAdapter()
    runner = _local_runner(adapter, store)

    _ticks(runner, monkeypatch)

    assert calls == [sid], (
        f"a zero-trace receipt is provably gone: one restore per process, not {len(calls)}")
    assert _subs_for(tid) == [], "the producer got a final answer: drop the subscription, stop the storm"
    assert adapter.handled == [], "a proven-permanent refusal must not fall through to the synthetic path"


def test_receipt_refused_warning_names_the_caller_once_per_session(tmp_path, monkeypatch, caplog):
    """The WARNING that 2,897/day produced named nobody. The FIRST refusal per sid per process
    carries the caller chain (module:function:line, no locals); later ones stay one-liners."""
    authority, _store, _tid, sid = _half_deleted_world(tmp_path, monkeypatch)

    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            with pytest.raises(slr._ReceiptRefused):
                slr.restore_local_session(authority, sid)  # transient: re-attempted, as today

    refused = [r.getMessage() for r in caplog.records
               if "receipt refused" in r.getMessage() and sid in r.getMessage()]
    assert len(refused) == 2, "a transient refusal keeps warning every restore exactly as today"
    attributed = [m for m in refused if "[callers:" in m]
    assert len(attributed) == 1, "the caller attribution appears exactly once per sid per process"
    assert "test_local_receipt_absent_final" in attributed[0], (
        "the attribution must name the asking module, not this recovery machinery")


# --- the transient cases (pass on the base AND the head: must keep rewinding) ---


def test_half_deleted_receipt_wake_keeps_rewinding_and_retrying(tmp_path, monkeypatch):
    """Row present, receipt gone: repairable. Nothing here may drop the subscription or
    short-circuit the restore — that would turn a transient hole into data loss."""
    _authority, store, tid, sid = _half_deleted_world(tmp_path, monkeypatch)
    calls = _counting_restore(monkeypatch)
    adapter = DeadLocalAdapter()
    runner = _local_runner(adapter, store)

    _ticks(runner, monkeypatch)

    assert calls == [sid] * 3, "a refusal that can clear must be re-attempted every tick"
    assert _subs_for(tid), "a refusal that can clear may never drop the subscription"
    assert adapter.handled, "a transient refusal still takes today's synthetic-event path"
    assert slr.permanent_receipt_refusal(sid) is None, "a transient refusal is never recorded as final"
