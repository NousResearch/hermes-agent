"""Tests for the kanban notifier's read-only early exits.

The notifier used to writable-open EVERY board DB on every tick even when a
board had zero subscriptions — paying schema init/migration on first open,
WAL/-shm sidecar creation, and checkpoint traffic for boards with nothing to
notify. Retained subscriptions need a writable open only for unseen events
or the hourly stale-sub sweep.

(The companion machine-global ``.notifier.lock`` singleton gate from PR
#63001 was deliberately NOT salvaged: a lock-winning default-profile gateway
cannot deliver a secondary profile's subscriptions in standalone-profile
deployments — profile routing fails closed in
``gateway/authz_mixin.py::_authorization_adapter`` — so the lock could
suppress delivery entirely. The read-only probe captures the per-tick cost
win without that risk.)
"""

import asyncio
import sqlite3
from contextlib import closing
from unittest.mock import patch

from gateway.config import Platform
from gateway.kanban_watchers_notifier import TERMINAL_KINDS, _KanbanNotification, _notifier_collect
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn


class RecordingAdapter:
    def __init__(self):
        self.sent = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append({"chat_id": chat_id, "text": text, "metadata": metadata or {}})


def _make_runner(adapter):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._kanban_sub_fail_counts = {}
    return runner


async def _tick(runner, *, gc_due=False):
    deliveries = _notifier_collect(
        runner, kb, notifier_profile="default", gc_due=gc_due, gc_retention_days=30,
    )
    for delivery in deliveries:
        await _KanbanNotification(
            runner, delivery, platform_cls=Platform, sub_fail_counts=runner._kanban_sub_fail_counts,
        ).deliver()


def _create_completed_task(tmp_path, monkeypatch, *, platform="telegram") -> str:
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    kb.init_db()
    with closing(kbc.connect()) as conn:
        tid = kb.create_task(conn, title="owner gate", assignee="worker")
        if platform:
            kbn.add_notify_sub(conn, task_id=tid, platform=platform, chat_id="chat-1", notifier_profile="default")
        kb.complete_task(conn, tid, summary="done")
        return tid


def test_zero_sub_board_is_never_opened_writable(tmp_path, monkeypatch):
    """A board with zero subscriptions must be skipped BEFORE `_kb.connect`."""
    _create_completed_task(tmp_path, monkeypatch, platform=None)

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)

    with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
        asyncio.run(_tick(runner, gc_due=True))
        asyncio.run(_tick(runner))

    spy_connect.assert_not_called()
    assert adapter.sent == []


def test_retained_sub_opens_only_for_gc_or_new_terminal_event(tmp_path, monkeypatch):
    tid = _create_completed_task(tmp_path, monkeypatch)
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_tick(runner))
    assert len(adapter.sent) == 1

    with closing(kbc.connect()) as conn:
        kb.add_comment(conn, tid, "reviewer", "Please revise")
    with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
        asyncio.run(_tick(runner))
        spy_connect.assert_not_called()
        asyncio.run(_tick(runner, gc_due=True))
        spy_connect.assert_called_once()
    assert len(adapter.sent) == 1

    with closing(kbc.connect()) as conn:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,))
        assert kb.complete_task(conn, tid, summary="corrected completion")
    with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
        asyncio.run(_tick(runner))
        spy_connect.assert_called()
    assert len(adapter.sent) == 2
    assert "corrected completion" in adapter.sent[-1]["text"]


def test_unconnected_platform_skips_writable_open(tmp_path, monkeypatch):
    _create_completed_task(tmp_path, monkeypatch, platform="discord")
    with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
        asyncio.run(_tick(_make_runner(RecordingAdapter())))
    spy_connect.assert_not_called()


def test_event_probe_error_falls_back_to_delivery(tmp_path, monkeypatch):
    _create_completed_task(tmp_path, monkeypatch)
    adapter = RecordingAdapter()
    with (
        patch.object(kbn, "has_unseen_notify_events", side_effect=sqlite3.OperationalError("busy")),
        patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect,
    ):
        asyncio.run(_tick(_make_runner(adapter)))
    spy_connect.assert_called()
    assert [message["chat_id"] for message in adapter.sent] == ["chat-1"]


def test_has_unseen_notify_events_uses_non_heartbeat_partial_index(tmp_path):
    db_path = tmp_path / "board.db"
    kb.init_db(db_path)
    with closing(kbc.connect(db_path)) as conn:
        tid = kb.create_task(conn, title="hb probe", assignee="worker")
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1")
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "heartbeat")

    captured = []
    orig_scalar = kbn._read_notify_scalar

    def _capture_scalar(path, query, params):
        captured.append((query, list(params)))
        return orig_scalar(path, query, params)

    with patch.object(kbn, "_read_notify_scalar", side_effect=_capture_scalar):
        assert kbn.has_unseen_notify_events(db_path=db_path, kinds=TERMINAL_KINDS) is False
        assert kbn.has_unseen_notify_events(db_path=db_path, kinds=("heartbeat",)) is True
        assert kbn.has_unseen_notify_events(db_path=db_path, kinds=None) is True
        assert kbn.has_unseen_notify_events(db_path=db_path, kinds=()) is True

    terminal_query, terminal_params = captured[0]
    with closing(sqlite3.connect(db_path)) as conn:
        plan_rows = conn.execute("EXPLAIN QUERY PLAN " + terminal_query, terminal_params).fetchall()
    assert any("idx_events_non_heartbeat" in str(row[-1]) for row in plan_rows), plan_rows
