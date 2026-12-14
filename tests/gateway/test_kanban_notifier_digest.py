"""Kanban notifier anti-burst digest (lane K-A7).

Pure-diagnostic failure batches (``diagnostic_event``: crashed / timed_out /
gave_up, blocks and status flips that need no owner input) hold for
``kanban.notify_digest_seconds`` on an injectable clock and deliver as ONE
summary with per-kind counts, the latest issue, the last event id and the card
id. Review verdicts and needs_input gates stay immediate, and the durable
claim cursor only advances after real delivery, so nothing is lost and nothing
replays after the digest sends.
"""
import asyncio

from gateway.config import Platform
from gateway.kanban_watchers_notifier import (
    DEFAULT_DIGEST_WINDOW_SECONDS,
    MAX_DIGEST_WINDOW_SECONDS,
    _KanbanNotification,
    _notifier_collect,
    _resolve_digest_window,
)
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn


class RecordingAdapter:
    def __init__(self):
        self.sent = []
        self.handled = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append({"chat_id": chat_id, "text": text, "metadata": metadata or {}})

    async def handle_message(self, event):
        self.handled.append(event)
        event._gateway_accepted = True


class FakeClock:
    """Injectable monotonic clock: digest windows advance deterministically."""

    def __init__(self, start=1000.0):
        self.now = float(start)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += float(seconds)


def _make_runner(adapter):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()
    runner._kanban_digest_pending = {}
    return runner


async def _tick(runner, clock, *, digest_window=900.0):
    """One notifier tick with the window and clock injected (collect + deliver)."""
    deliveries = await asyncio.to_thread(
        _notifier_collect, runner, kb,
        notifier_profile=None, gc_due=False, gc_retention_days=30,
        digest_window_seconds=digest_window,
        pending_digests=runner._kanban_digest_pending, clock=clock,
    )
    for delivery in deliveries:
        await _KanbanNotification(
            runner, delivery, platform_cls=Platform,
            sub_fail_counts=runner._kanban_sub_fail_counts,
            pending_digests=runner._kanban_digest_pending,
        ).deliver()
    return deliveries


def _cursor(task_id, chat_id="chat-1"):
    conn = kbc.connect()
    try:
        row = conn.execute(
            "SELECT last_event_id FROM kanban_notify_subs WHERE task_id=? AND chat_id=?",
            (task_id, chat_id),
        ).fetchone()
        return None if row is None else row["last_event_id"]
    finally:
        conn.close()


def _diagnostic_burst(kinds, *, chat_id="chat-1"):
    """Task + subscription + appended events; returns (task_id, baseline_cursor).

    The subscription is created caught-up (last_event_id = the task's current
    max event id — ``create_task`` already appended ``created``), so the burst
    events land strictly above that baseline.
    """
    conn = kbc.connect()
    try:
        task_id = kb.create_task(conn, title="burst", assignee="worker")
        kbn.add_notify_sub(conn, task_id=task_id, platform="telegram", chat_id=chat_id)
        baseline = _cursor(task_id, chat_id)
        for kind in kinds:
            kb._append_event(conn, task_id, kind=kind)
        return task_id, baseline
    finally:
        conn.close()


def _max_event_id(task_id):
    conn = kbc.connect()
    try:
        row = conn.execute(
            "SELECT MAX(id) FROM task_events WHERE task_id=?", (task_id,)).fetchone()
        return int(row[0])
    finally:
        conn.close()


def test_burst_of_diagnostic_events_groups_into_one_summary(tmp_path, monkeypatch):
    """A crash/timeout storm holds inside the window, then lands as ONE summary."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "digest-burst.db"))
    kb.init_db()
    task_id, baseline = _diagnostic_burst(["crashed", "timed_out", "crashed"])
    last_event_id = _max_event_id(task_id)
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    clock = FakeClock()

    asyncio.run(_tick(runner, clock))
    assert adapter.sent == [], "the burst must hold inside the digest window"
    assert _cursor(task_id) == baseline, "held events stay unseen: the durable cursor is untouched"

    clock.advance(600)
    asyncio.run(_tick(runner, clock))
    assert adapter.sent == [], "still inside the 15-minute window"

    clock.advance(301)  # 901s past the window opening
    asyncio.run(_tick(runner, clock))
    assert len(adapter.sent) == 1, "one summary for the whole burst"
    text = adapter.sent[0]["text"]
    assert task_id in text, "the card id rides the summary"
    assert "3 grouped" in text
    assert "crashed ×2" in text
    assert "timed_out" in text
    assert f"event #{last_event_id}" in text, "a reference to the last event id is included"
    assert _cursor(task_id) == last_event_id

    # The cursor advanced; later ticks stay silent (no duplicate after send).
    clock.advance(4000)
    asyncio.run(_tick(runner, clock))
    assert len(adapter.sent) == 1


def test_window_expiry_delivers_once_and_a_new_burst_re_arms(tmp_path, monkeypatch):
    """Delivery happens only at expiry, never duplicates, and a later burst opens
    a fresh window instead of riding the closed one."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "digest-expiry.db"))
    kb.init_db()
    task_id, _baseline = _diagnostic_burst(["crashed"])
    first_last_id = _max_event_id(task_id)
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    clock = FakeClock()

    asyncio.run(_tick(runner, clock))
    assert adapter.sent == []
    clock.advance(DEFAULT_DIGEST_WINDOW_SECONDS - 5)
    asyncio.run(_tick(runner, clock))
    assert adapter.sent == [], "five seconds before expiry the event still waits"

    clock.advance(5)
    asyncio.run(_tick(runner, clock))
    assert len(adapter.sent) == 1
    assert f"event #{first_last_id}" in adapter.sent[0]["text"]
    assert _cursor(task_id) == first_last_id

    # A fresh crash after the digest opens a NEW window (no ride-along).
    conn = kbc.connect()
    try:
        kb._append_event(conn, task_id, kind="crashed")
    finally:
        conn.close()
    second_last_id = _max_event_id(task_id)
    clock.advance(1)
    asyncio.run(_tick(runner, clock))
    assert len(adapter.sent) == 1, "the new event waits out its own window"

    clock.advance(DEFAULT_DIGEST_WINDOW_SECONDS)
    asyncio.run(_tick(runner, clock))
    assert len(adapter.sent) == 2
    assert f"event #{second_last_id}" in adapter.sent[1]["text"]
    assert _cursor(task_id) == second_last_id

    # No duplicate after send — across a simulated gateway restart too: a fresh
    # runner (empty pending map) replays nothing, the cursor is the record.
    fresh_runner = _make_runner(adapter)
    clock.advance(2 * DEFAULT_DIGEST_WINDOW_SECONDS)
    asyncio.run(_tick(fresh_runner, clock))
    assert len(adapter.sent) == 2


def test_immediate_events_bypass_the_digest_window(tmp_path, monkeypatch):
    """Review verdicts, needs_input gates and completions deliver on the first
    tick, inside any window."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "digest-immediate.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        review_tid = kb.create_task(conn, title="review verdict", assignee="worker")
        kbn.add_notify_sub(conn, task_id=review_tid, platform="telegram", chat_id="chat-review")
        kb._append_event(conn, review_tid, kind="changes_requested",
                         payload={"reason": "tests need updates", "reviewer": "qa",
                                  "implementer": "dev"})
        input_tid = kb.create_task(conn, title="needs input", assignee="worker")
        kbn.add_notify_sub(conn, task_id=input_tid, platform="telegram", chat_id="chat-input")
        kb.block_task(conn, input_tid, reason="Which API key?", kind="needs_input")
        done_tid = kb.create_task(conn, title="done", assignee="worker")
        kbn.add_notify_sub(conn, task_id=done_tid, platform="telegram", chat_id="chat-done")
        kb.complete_task(conn, done_tid, summary="shipped")
    finally:
        conn.close()
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    clock = FakeClock()

    asyncio.run(_tick(runner, clock))

    assert len(adapter.sent) == 3, "immediate events never wait out the window"
    texts = [row["text"] for row in adapter.sent]
    assert any("tests need updates" in text for text in texts)
    assert any("Which API key?" in text for text in texts)
    assert any("shipped" in text for text in texts)


def test_immediate_event_inside_an_open_window_delivers_everything_now(tmp_path, monkeypatch):
    """An immediate event cancels the open window: the whole batch delivers at once."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "digest-mixed.db"))
    kb.init_db()
    task_id, _baseline = _diagnostic_burst(["crashed"])
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    clock = FakeClock()

    asyncio.run(_tick(runner, clock))
    assert adapter.sent == []
    assert runner._kanban_digest_pending, "the window is armed"

    conn = kbc.connect()
    try:
        kb._append_event(conn, task_id, kind="changes_requested",
                         payload={"reason": "fix and resend", "reviewer": "qa"})
    finally:
        conn.close()
    clock.advance(60)
    asyncio.run(_tick(runner, clock))
    assert len(adapter.sent) == 2, "crash ping + review verdict deliver immediately"
    assert not runner._kanban_digest_pending, "the window is cancelled"

    clock.advance(2 * DEFAULT_DIGEST_WINDOW_SECONDS)
    asyncio.run(_tick(runner, clock))
    assert len(adapter.sent) == 2


def test_digest_disabled_delivers_each_event_immediately(tmp_path, monkeypatch):
    """Window 0 = legacy per-event pings (``notify_digest_seconds: 0``)."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "digest-off.db"))
    kb.init_db()
    task_id, _baseline = _diagnostic_burst(["crashed", "crashed"])
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    clock = FakeClock()

    asyncio.run(_tick(runner, clock, digest_window=0))

    assert len(adapter.sent) == 2, "digest off = one ping per event"
    assert _cursor(task_id) == _max_event_id(task_id)


def test_digest_wake_fires_once_after_expiry(tmp_path, monkeypatch):
    """A notify+wake subscription gets ONE passive digest and ONE wake turn."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "digest-wake.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        task_id = kb.create_task(conn, title="burst", assignee="worker",
                                 session_id="agent:main:telegram:dm:chat-1")
        kbn.add_notify_sub(conn, task_id=task_id, platform="telegram", chat_id="chat-1",
                           chat_type="dm", delivery_mode="notify+wake")
        kb._append_event(conn, task_id, kind="crashed")
        kb._append_event(conn, task_id, kind="crashed")
    finally:
        conn.close()
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    clock = FakeClock()

    asyncio.run(_tick(runner, clock))
    assert adapter.sent == [] and adapter.handled == [], "the wake waits for the window too"

    clock.advance(DEFAULT_DIGEST_WINDOW_SECONDS)
    asyncio.run(_tick(runner, clock))
    assert len(adapter.sent) == 1, "one passive digest ping"
    assert len(adapter.handled) == 1, "one wake for the whole window"
    assert task_id in adapter.handled[0].text


def test_digest_window_config_resolution():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["kanban"]["notify_digest_seconds"] == DEFAULT_DIGEST_WINDOW_SECONDS
    assert _resolve_digest_window({}) == 900.0
    assert _resolve_digest_window(None) == 900.0
    assert _resolve_digest_window({"notify_digest_seconds": 0}) == 0.0
    assert _resolve_digest_window({"notify_digest_seconds": -5}) == 0.0
    assert _resolve_digest_window({"notify_digest_seconds": 7200}) == float(MAX_DIGEST_WINDOW_SECONDS)
    assert _resolve_digest_window({"notify_digest_seconds": "600"}) == 600.0
    assert _resolve_digest_window({"notify_digest_seconds": "nonsense"}) == 900.0


def test_notify_digest_seconds_reaches_the_gateway_loader(tmp_path, monkeypatch):
    """The key the notifier reads is the key the config loader exposes."""
    (tmp_path / "config.yaml").write_text(
        "kanban:\n  notify_digest_seconds: 1200\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from hermes_cli.config import load_config

    assert load_config()["kanban"]["notify_digest_seconds"] == 1200


def _run_one_watcher_tick(monkeypatch, runner):
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        if delay == 5:
            return
        runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    asyncio.run(runner._kanban_notifier_watcher(interval=1))


def test_watcher_holds_diagnostic_events_by_default(tmp_path, monkeypatch):
    """The shipped default arms the digest: a crashed event waits out the window."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "digest-watcher.db"))
    kb.init_db()
    task_id, baseline = _diagnostic_burst(["crashed"])
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)

    _run_one_watcher_tick(monkeypatch, runner)

    assert adapter.sent == []
    assert _cursor(task_id) == baseline
    assert runner._kanban_digest_window == float(DEFAULT_DIGEST_WINDOW_SECONDS)
    assert runner._kanban_digest_pending, "the window is armed in-memory"


def test_watcher_honours_notify_digest_seconds_zero(tmp_path, monkeypatch):
    """`kanban.notify_digest_seconds: 0` restores the immediate legacy ping."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "digest-watcher-off.db"))
    kb.init_db()
    task_id, _baseline = _diagnostic_burst(["crashed"])
    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    import hermes_cli.config as config_module

    monkeypatch.setattr(
        config_module, "load_config",
        lambda: {"kanban": {"notify_in_gateway": True, "notify_digest_seconds": 0}},
    )

    _run_one_watcher_tick(monkeypatch, runner)

    assert len(adapter.sent) == 1, "digest disabled = immediate legacy ping"
    assert _cursor(task_id) == _max_event_id(task_id)
