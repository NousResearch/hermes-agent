"""Tests for the kanban notifier zero-subscription early exit.

The notifier used to writable-open EVERY board DB on every tick even when a
board had zero subscriptions — paying schema init/migration on first open,
WAL/-shm sidecar creation, and checkpoint traffic for boards with nothing to
notify. Per-board work is now gated by a read-only subscription probe
(``kanban_db.count_notify_subs``), so boards with zero subscriptions are
never opened writable.

(The companion machine-global ``.notifier.lock`` singleton gate from PR
#63001 was deliberately NOT salvaged: a lock-winning default-profile gateway
cannot deliver a secondary profile's subscriptions in standalone-profile
deployments — profile routing fails closed in
``gateway/authz_mixin.py::_authorization_adapter`` — so the lock could
suppress delivery entirely. The read-only probe captures the per-tick cost
win without that risk.)
"""

import asyncio
import os
from contextlib import ExitStack, closing
from unittest.mock import AsyncMock, patch

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn
from hermes_cli.sqlite_safe_read import has_live_connection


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


async def _run_one_notifier_tick(monkeypatch, runner):
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        if delay == 5:
            return
        runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await runner._kanban_notifier_watcher(interval=1)


def _create_completed_task(*, subscribe: bool) -> str:
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="owner gate", assignee="worker")
        if subscribe:
            kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1")
        kb.complete_task(conn, tid, summary="done")
        return tid
    finally:
        conn.close()


def test_zero_sub_board_is_never_opened_writable(tmp_path, monkeypatch):
    """A board with zero subscriptions must be skipped BEFORE `_kb.connect`."""
    db_path = tmp_path / "zero-subs.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db_path))
    kb.init_db()
    _create_completed_task(subscribe=False)

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)

    with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
        asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    spy_connect.assert_not_called()
    assert adapter.sent == []


@pytest.mark.platforms("posix")
def test_idle_boards_keep_their_wal_indexes_and_see_new_commits(tmp_path, monkeypatch):
    """Two boards must survive alternating scans without rebuilding either index."""
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    kb.init_db(board="default")
    kb.create_board("second")
    boards = [kb.kanban_db_path(board=s) for s in ("default", "second")]
    indexes = [p.with_name(p.name + "-shm") for p in boards]
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    runner._active_profile_name = lambda: "default"
    ticks = 0
    stamps = []

    async def after_tick(_interval):
        nonlocal ticks
        ticks += 1
        if ticks == 1:
            # A sentinel avoids depending on filesystem timestamp resolution or sleeps.
            for index in indexes:
                os.utime(index, (1, 1))
                stamps.append(index.stat().st_mtime_ns)
        elif ticks == 2:
            assert [p.stat().st_mtime_ns for p in indexes] == stamps
            assert all(has_live_connection(p) for p in boards)
            # Leave a committed subscription in the WAL, with its writer still open.
            conn = stack.enter_context(closing(kbc.connect(board="second")))
            conn.execute("PRAGMA wal_autocheckpoint=0")
            tid = kb.create_task(conn, title="new subscription", assignee="worker")
            kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1", notifier_profile="default")
            kb.complete_task(conn, tid, summary="finished")
        else:
            assert [item["chat_id"] for item in adapter.sent] == ["chat-1"]
            runner._running = False

    runner._sleep_between_ticks = after_tick
    with ExitStack() as stack, patch("asyncio.sleep", new=AsyncMock()):
        asyncio.run(runner._kanban_notifier_watcher())
    assert ticks == 3
    assert not any(has_live_connection(p) for p in boards)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("recreate", [False, True])
def test_archived_board_reader_is_released_during_watcher_lifetime(tmp_path, monkeypatch, recreate):
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    kb.create_board("retire")
    path = kb.kanban_db_path(board="retire")
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    runner._active_profile_name = lambda: "default"
    ticks = 0

    async def after_tick(_interval):
        nonlocal ticks
        ticks += 1
        if ticks == 1:
            assert has_live_connection(path)
            kb.remove_board("retire", archive=True)
            if recreate:
                kb.create_board("retire")
                with closing(kbc.connect(board="retire")) as conn:
                    tid = kb.create_task(conn, title="replacement", assignee="worker")
                    kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="new", notifier_profile="default")
                    kb.complete_task(conn, tid, summary="finished")
        else:
            if recreate:
                assert [item["chat_id"] for item in adapter.sent] == ["new"]
            else:
                assert not has_live_connection(path)
                assert not path.exists()
            runner._running = False

    runner._sleep_between_ticks = after_tick
    with patch("asyncio.sleep", new=AsyncMock()):
        asyncio.run(runner._kanban_notifier_watcher())
    assert ticks == 2
    assert not has_live_connection(path)
