"""Kanban notifications say only what the board can still back up.

Every case drives the REAL dispatcher (crash sweep, timeout sweep, budget recorder, complete/reopen/claim)
and then delivers through BOTH surfaces: the gateway notifier tick (recording adapter) and the TUI poller.
Nothing here calls a provider, sends a message, or reads a production board.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from types import SimpleNamespace

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_notify as kbn
from hermes_cli import kanban_event_state as kes
from tests.gateway.test_kanban_notifier import RecordingAdapter, _make_runner, _run_one_notifier_tick
from tests.hermes_cli.test_kanban_db import _content_policy_death
from tui_gateway.server import _format_kanban_event_text
from tui_gateway.session_notifications import _kb_poll_board

SESSION = "review-session"
PROMISES = ("will retry", "will be retried", "retried automatically", "dispatcher will retry")


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    kbd._recent_worker_exits.clear()
    kb.init_db()
    return tmp_path


def _task(conn, title, **kw):
    tid = kb.create_task(conn, title=title, assignee="worker", **kw)
    kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1", delivery_mode="notify+wake")
    kbn.add_notify_sub(conn, task_id=tid, platform="tui", chat_id=SESSION)
    return tid


def _crash(conn, tid, pid, code=1):
    host = kb._claimer_id().split(":", 1)[0]
    kb.claim_task(conn, tid, claimer=f"{host}:w{pid}")
    conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
    conn.commit()
    kbd._record_worker_exit(pid, code << 8)
    kbd.detect_crashed_workers(conn)


def _time_out(conn, tid):
    kb.claim_task(conn, tid)
    kbd._set_worker_pid(conn, tid, os.getpid())
    started = int(time.time()) - 120
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET started_at=? WHERE id=?", (started, tid))
        conn.execute("UPDATE task_runs SET started_at=? WHERE id=(SELECT current_run_id FROM tasks WHERE id=?)",
                     (started, tid))
    assert tid in kbd.enforce_max_runtime(conn, signal_fn=lambda pid, sig: None)


def _deliver(monkeypatch):
    """One gateway tick + one TUI poll; returns (passive texts, wake texts, tui texts)."""
    adapter = RecordingAdapter()
    asyncio.run(_run_one_notifier_tick(monkeypatch, _make_runner(adapter)))
    tui = [str(x) for x in _kb_poll_board(kb, "default", SESSION)]
    return [m["text"] for m in adapter.sent], [m.text for m in adapter.handled], tui, adapter


def _assert_quiet_afterwards(monkeypatch):
    sent, handled, tui, _ = _deliver(monkeypatch)
    assert (sent, handled, tui) == ([], [], []), "a second delivery must repeat nothing"


def _cursors(tid):
    with kbc.connect() as conn:
        return sorted((s["platform"], s["last_event_id"]) for s in kbn.list_notify_subs(conn, tid))


def test_mixed_timeout_then_crash_never_promises_a_retry(board, monkeypatch):
    with kbc.connect() as conn:
        tid = _task(conn, "mixed", max_retries=2, max_runtime_seconds=60)
        _time_out(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        _crash(conn, tid, 76001)
        assert kb.get_task(conn, tid).status == "blocked"
    sent, handled, tui, _ = _deliver(monkeypatch)
    texts = sent + handled + tui
    assert sent and handled and tui, "all three delivery paths must have produced text"
    assert not [x for x in texts if any(p in x.lower() for p in PROMISES)], texts
    assert any("blocked" in x.lower() for x in texts)
    assert not any("max_runtime=0s" in x for x in texts)
    before = _cursors(tid)
    _assert_quiet_afterwards(monkeypatch)
    assert _cursors(tid) == before


def test_a_retry_is_promised_only_while_one_is_really_queued(board, monkeypatch):
    with kbc.connect() as conn:
        tid = _task(conn, "queued", max_retries=3, max_runtime_seconds=60)
        _time_out(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
    sent, _, tui, _ = _deliver(monkeypatch)
    assert any("retried automatically" in x for x in sent), sent
    assert any("queued for another automatic attempt" in x for x in tui), tui
    # ...and once a replacement attempt has been claimed, the old run's timeout makes no promise.
    with kbc.connect() as conn:
        tid2 = _task(conn, "replaced", max_retries=3, max_runtime_seconds=60)
        _time_out(conn, tid2)
        kb.claim_task(conn, tid2)
        assert kb.get_task(conn, tid2).status == "running"
    sent, handled, tui, _ = _deliver(monkeypatch)
    texts = [x for x in sent + handled + tui if tid2 in x]
    assert texts and not [x for x in texts if any(p in x.lower() for p in PROMISES)], texts
    assert any("earlier attempt" in x for x in texts), "the old run's timeout is labelled as an earlier attempt"


def test_provider_policy_refusal_is_blocked_once_with_accurate_wording(board, monkeypatch):
    conn, tid = _content_policy_death(board, monkeypatch, "ready")
    kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1", delivery_mode="notify+wake")
    kbn.add_notify_sub(conn, task_id=tid, platform="tui", chat_id=SESSION)
    kbd.detect_crashed_workers(conn)
    conn.close()
    sent, handled, tui, _ = _deliver(monkeypatch)
    texts = sent + handled + tui
    assert texts and not [x for x in texts if any(p in x.lower() for p in PROMISES)], texts
    joined = "\n".join(texts).lower()
    assert "provider policy" in joined and "human review required" in joined
    for bad in ("kept failing", "retries exhausted", "repeated spawn failures", "rephrase"):
        assert bad not in joined


def test_iteration_exhaustion_says_iterations_not_a_zero_second_clock(board, monkeypatch):
    with kbc.connect() as conn:
        tid = _task(conn, "budget", max_retries=5)
        kb.claim_task(conn, tid)
        kbd._record_task_failure(
            conn, tid, error="Iteration budget exhausted (60/60) - task could not complete within the allowed iterations",
            outcome="timed_out", release_claim=True, end_run=True,
            event_payload_extra={"budget_used": 60, "budget_max": 60})
    sent, handled, tui, _ = _deliver(monkeypatch)
    texts = sent + handled + tui
    joined = "\n".join(texts)
    assert "60/60" in joined and "iteration budget" in joined.lower()
    for bad in ("max_runtime=0s", "0-minute", "ran past"):
        assert bad not in joined


def test_legacy_iteration_row_without_budget_fields_still_reads_correctly(board, monkeypatch):
    with kbc.connect() as conn:
        tid = _task(conn, "legacy", max_retries=5)
        kb.claim_task(conn, tid)
        err = "Iteration budget exhausted (12/60) - task could not complete"
        kbd._record_task_failure(conn, tid, error=err, outcome="timed_out", release_claim=True, end_run=True)
        with kb.write_txn(conn):  # an old row: payload carries only the error text
            conn.execute("UPDATE task_events SET payload=? WHERE task_id=? AND kind='timed_out'",
                         (json.dumps({"error": err}), tid))
    sent, handled, tui, _ = _deliver(monkeypatch)
    joined = "\n".join(sent + handled + tui)
    assert "12/60" in joined and "max_runtime=0s" not in joined
    unknown = SimpleNamespace(kind="timed_out", payload={}, id=1, run_id=None)
    text = _format_kanban_event_text({"task_id": "t_x"}, SimpleNamespace(title="x", assignee="", status="ready"), unknown, "")
    assert "0s" not in text and not any(p in text.lower() for p in PROMISES)


def test_a_reopened_task_is_never_announced_as_done(board, monkeypatch):
    with kbc.connect() as conn:
        tid = _task(conn, "reopened")
        kb.claim_task(conn, tid)
        assert kb.complete_task(conn, tid, summary="SUPERSEDED SUMMARY")
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
            kb._append_event(conn, tid, "status", {"status": "ready"})
        assert kb.claim_task(conn, tid).status == "running"
    sent, handled, tui, _ = _deliver(monkeypatch)
    texts = sent + handled + tui
    assert texts, "the history is still reported, labelled"
    assert not any("SUPERSEDED SUMMARY" in x for x in handled), "no handoff of a superseded result into a wake"
    assert not any(" done " in x for x in tui)
    assert not any("completed" in x.splitlines()[0] for x in sent + handled)
    assert any("no longer applies" in x for x in sent + tui)
    assert handled == [], "a superseded-only batch must not wake the origin"
    before = _cursors(tid)
    _assert_quiet_afterwards(monkeypatch)
    assert _cursors(tid) == before


def test_a_genuine_completion_after_reopen_is_still_announced(board, monkeypatch):
    with kbc.connect() as conn:
        tid = _task(conn, "again")
        kb.claim_task(conn, tid)
        assert kb.complete_task(conn, tid, summary="first")
    _deliver(monkeypatch)
    with kbc.connect() as conn:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='ready' WHERE id=?", (tid,))
            kb._append_event(conn, tid, "status", {"status": "ready"})
        assert kb.complete_task(conn, tid, summary="corrected")
    sent, handled, tui, _ = _deliver(monkeypatch)
    assert any("corrected" in x for x in sent) and any("corrected" in x for x in tui)
    assert len(handled) == 1 and "corrected" in handled[0]


def test_unknown_disposition_renders_neutral_without_a_promise():
    ev = SimpleNamespace(kind="crashed", payload={}, id=1, run_id=None)
    task = SimpleNamespace(title="x", assignee="w", status="ready", result=None)
    text = _format_kanban_event_text({"task_id": "t_x"}, task, ev, "")
    assert "crash" in text and not any(p in text.lower() for p in PROMISES)
    assert kes.assess(object(), task, [ev]) is kes.UNKNOWN  # an unreadable board never raises


def test_new_wording_resolves_in_every_locale_via_english(monkeypatch):
    from agent import i18n
    keys = ("gateway.kanban.ping.stopped_iterations", "gateway.kanban.ping.gave_up_content_policy",
            "gateway.kanban.wake.state.blocked_content_policy", "gateway.kanban.ping.superseded",
            "gateway.kanban.wake.crashed_final")
    for lang in i18n.supported_languages():
        for key in keys:
            text = i18n.t(key, lang=lang, head="H", used=1, max=2, state="", last="", task_id="t", what="w", status="s")
            assert text and text != key and "{" not in text, (lang, key, text)
