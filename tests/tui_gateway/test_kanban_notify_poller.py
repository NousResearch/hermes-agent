"""Tests for the TUI-side kanban notification poller (issue #59890).

``kanban_create`` auto-subscribes TUI/desktop sessions with
``platform="tui"`` / ``chat_id=HERMES_SESSION_KEY``, but no component ever
read those rows back: the gateway notifier skips them (no "tui" messaging
adapter) and the TUI notification poller only watched process completions.
``last_event_id`` stayed 0 forever and no notification was ever delivered.

These tests cover the delivery half that now lives in tui_gateway/server.py:
``_collect_kanban_notifications`` (cursor claim + formatting + archive-only
unsubscribe) and ``_format_kanban_event_text``.
"""

import threading
from types import SimpleNamespace
from unittest.mock import patch

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn
from tui_gateway import server
from tui_gateway.server import (
    _collect_kanban_notifications,
    _format_kanban_event_text,
)

SESSION_KEY = "tui-session-key-1"


def _session(key: str = SESSION_KEY) -> dict:
    return {"session_key": key}


def _create_subscribed_task(*, chat_id: str = SESSION_KEY, platform: str = "tui"):
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="notify tui", assignee="worker")
        kbn.add_notify_sub(conn, task_id=tid, platform=platform, chat_id=chat_id)
        return tid
    finally:
        conn.close()


def _complete(tid: str, summary: str = "all done") -> None:
    conn = kbc.connect()
    try:
        kb.complete_task(conn, tid, summary=summary)
    finally:
        conn.close()


def _sub_rows(tid: str) -> list:
    conn = kbc.connect()
    try:
        return kbn.list_notify_subs(conn, task_id=tid)
    finally:
        conn.close()


class TestCollectKanbanNotifications:
    def test_zero_sub_board_is_never_opened_writable(self):
        conn = kbc.connect()
        conn.close()
        kb.create_board("second-board")

        with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
            texts = _collect_kanban_notifications(_session())

        assert texts == []
        spy_connect.assert_not_called()

    def test_done_reopen_notifies_once_per_event_until_archive(self):
        tid = _create_subscribed_task()
        _complete(tid, summary="shipped the fix")

        first = _collect_kanban_notifications(_session())

        assert len(first) == 1
        assert tid in first[0]
        assert "done" in first[0]
        assert "shipped the fix" in first[0]
        rows = _sub_rows(tid)
        assert len(rows) == 1, "done must retain the originating session"
        first_cursor = rows[0]["last_event_id"]

        # The retained subscription must not replay the completed event.
        assert _collect_kanban_notifications(_session()) == []

        conn = kbc.connect()
        try:
            with kb.write_txn(conn):
                conn.execute(
                    "UPDATE tasks SET status = 'ready' WHERE id = ?", (tid,)
                )
                kb._append_event(conn, tid, "status", {"status": "ready"})
            assert kb.complete_task(conn, tid, summary="review corrections")
        finally:
            conn.close()

        reopened = _collect_kanban_notifications(_session())

        assert len(reopened) == 2
        assert "ready" in reopened[0]
        assert "review corrections" in reopened[1]
        rows = _sub_rows(tid)
        assert len(rows) == 1
        assert rows[0]["chat_id"] == SESSION_KEY
        assert rows[0]["last_event_id"] > first_cursor
        assert _collect_kanban_notifications(_session()) == []

        conn = kbc.connect()
        try:
            assert kb.archive_task(conn, tid)
        finally:
            conn.close()

        # Archive is notification-terminal and removes the retained route.
        assert _collect_kanban_notifications(_session()) == []
        assert _sub_rows(tid) == []

    def test_matching_tui_sub_delivers_and_advances_cursor(self):
        tid = _create_subscribed_task()
        pre_cursor = _sub_rows(tid)[0]["last_event_id"]
        conn = kbc.connect()
        try:
            kb.block_task(conn, tid, reason="waiting on review")
        finally:
            conn.close()

        with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
            first = _collect_kanban_notifications(_session())
            second = _collect_kanban_notifications(_session())

        assert len(first) == 1
        assert "blocked" in first[0]
        assert "waiting on review" in first[0]
        assert second == []
        assert spy_connect.called
        # Blocked is not a final status -> subscription stays alive so a
        # respawned task's next terminal event still reaches the user.
        rows = _sub_rows(tid)
        assert len(rows) == 1
        assert rows[0]["last_event_id"] > pre_cursor

    def test_block_loop_detected_escalation_reaches_tui_subscriber(self):
        """#82597: a re-blocked card's ``block_loop_detected`` escalation must reach the
        Desktop/TUI subscriber too — the gateway notifier claims it (TERMINAL_KINDS),
        but this poller's kind set and formatters never learned the escalation kinds."""
        tid = _create_subscribed_task()
        pre_cursor = _sub_rows(tid)[0]["last_event_id"]
        conn = kbc.connect()
        try:
            with kb.write_txn(conn):
                kb._append_event(
                    conn,
                    tid,
                    "block_loop_detected",
                    {"kind": "needs_input", "recurrences": 4, "reason": "waiting on creds"},
                )
        finally:
            conn.close()

        first = _collect_kanban_notifications(_session())
        second = _collect_kanban_notifications(_session())

        assert len(first) == 1
        assert "TRIAGE" in first[0]
        assert "human decision" in first[0]
        assert "4x" in first[0]
        assert "waiting on creds" in first[0]
        assert second == []
        # Triaged is not archived -> the subscription survives for the next event.
        rows = _sub_rows(tid)
        assert len(rows) == 1
        assert rows[0]["last_event_id"] > pre_cursor

    def test_non_tui_subscription_does_not_open_board_writable(self):
        tid = _create_subscribed_task(platform="telegram", chat_id="chat-1")
        # New subs start caught up at creation time (issue #29905); record the
        # pre-completion cursors so we can assert they were never claimed.
        pre_cursor = _sub_rows(tid)[0]["last_event_id"]
        _complete(tid)

        with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
            texts = _collect_kanban_notifications(_session())

        assert texts == []
        spy_connect.assert_not_called()
        rows = _sub_rows(tid)
        assert len(rows) == 1
        assert rows[0]["last_event_id"] == pre_cursor

    def test_other_tui_session_does_not_open_board_writable(self):
        tid = _create_subscribed_task(chat_id="some-other-session")
        pre_cursor = _sub_rows(tid)[0]["last_event_id"]
        _complete(tid)

        with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
            texts = _collect_kanban_notifications(_session())

        assert texts == []
        spy_connect.assert_not_called()
        rows = _sub_rows(tid)
        assert len(rows) == 1
        assert rows[0]["last_event_id"] == pre_cursor

    def test_probe_error_falls_back_to_writable_delivery(self, monkeypatch):
        tid = _create_subscribed_task()
        _complete(tid, summary="fallback delivery")

        def fail_probe(*args, **kwargs):
            raise OSError("probe unavailable")

        monkeypatch.setattr(kbn, "count_notify_subs", fail_probe)
        with patch.object(kbc, "connect", wraps=kbc.connect) as spy_connect:
            texts = _collect_kanban_notifications(_session())

        assert len(texts) == 1
        assert tid in texts[0]
        spy_connect.assert_called_once()

    def test_no_session_key_is_a_noop(self):
        tid = _create_subscribed_task()
        _complete(tid)

        assert _collect_kanban_notifications({"session_key": ""}) == []
        assert _collect_kanban_notifications({"session_key": None}) == []
        assert len(_sub_rows(tid)) == 1

    def test_profile_scoped_session_reads_the_shared_board(self, tmp_path):
        """The kanban board is shared across profiles BY DESIGN (see the
        hermes_cli/kanban_db.py module docstring): ``kanban_home()`` anchors on
        ``get_default_hermes_root()``, which resolves the process env and
        ignores context-local profile overrides. A Desktop session bound to a
        non-launch profile (``session["profile_home"]``) must therefore still
        have its subscription claimed from the one shared board — the poller
        needs no per-profile home binding.
        """
        from hermes_constants import (
            reset_hermes_home_override,
            set_hermes_home_override,
        )

        tid = _create_subscribed_task()
        _complete(tid, summary="cross-profile delivery")

        other_profile_home = tmp_path / "profiles" / "reviewer"
        other_profile_home.mkdir(parents=True)
        session = {
            "session_key": SESSION_KEY,
            "profile_home": str(other_profile_home),
        }
        # Simulate the strictest case: a context-local profile override is
        # active while the poller collects (as a profile-bound RPC would set).
        token = set_hermes_home_override(str(other_profile_home))
        try:
            texts = _collect_kanban_notifications(session)
        finally:
            reset_hermes_home_override(token)

        assert len(texts) == 1
        assert tid in texts[0]
        assert "cross-profile delivery" in texts[0]
        # Completion is reversible, so the shared-board subscription remains
        # owned by this exact Desktop session until the task is archived.
        rows = _sub_rows(tid)
        assert len(rows) == 1
        assert rows[0]["chat_id"] == SESSION_KEY


class TestFormatKanbanEventText:
    SUB = {"task_id": "t_abc123"}
    TASK = SimpleNamespace(title="build the thing", assignee="worker", result=None)

    def test_silent_kinds_return_none(self):
        for kind in ("archived", "unblocked"):
            ev = SimpleNamespace(kind=kind, payload={})
            assert _format_kanban_event_text(self.SUB, self.TASK, ev, "main") is None


    def test_timed_out_with_bad_payload_does_not_raise(self):
        ev = SimpleNamespace(kind="timed_out", payload={"limit_seconds": "not-a-number"})
        text = _format_kanban_event_text(self.SUB, self.TASK, ev, "")
        assert "timed out" in text

    def test_block_loop_detected_needs_input_wording(self):
        ev = SimpleNamespace(kind="block_loop_detected",
                             payload={"kind": "needs_input", "recurrences": 4, "reason": "needs creds"})
        text = _format_kanban_event_text(self.SUB, self.TASK, ev, "main")
        assert "t_abc123" in text
        assert "routed to TRIAGE" in text
        assert "needs a human decision" in text
        assert "blocked 4x for the same cause" in text
        assert "needs creds" in text

    def test_block_loop_detected_orchestration_attention_wording(self):
        ev = SimpleNamespace(kind="block_loop_detected", payload={"recurrences": 2})
        text = _format_kanban_event_text(self.SUB, self.TASK, ev, "")
        assert "routed to TRIAGE" in text
        assert "for orchestration attention" in text
        assert "human decision" not in text
        assert "blocked 2x" in text

    def test_review_requested_shows_title_and_summary(self):
        ev = SimpleNamespace(kind="review_requested", payload={"summary": "first line\nsecond"})
        text = _format_kanban_event_text(self.SUB, self.TASK, ev, "")
        assert "ready for review" in text
        assert "build the thing" in text
        assert "first line" in text
        assert "second" not in text

    def test_changes_requested_includes_reviewer_chain(self):
        ev = SimpleNamespace(kind="changes_requested",
                             payload={"reason": "tests missing", "reviewer": "alice", "implementer": "bob"})
        text = _format_kanban_event_text(self.SUB, self.TASK, ev, "main")
        assert "t_abc123" in text
        assert "changes/BLOCK" in text
        assert "tests missing" in text
        assert "reviewer @alice" in text
        assert "implementer @bob" in text


class TestNotificationPollerLoopKanbanWiring:
    """Drive a real TUI subscription through ``_notification_poller_loop``.

    Covers the wiring above ``_collect_kanban_notifications``: status.update
    emission, agent-turn dispatch when the session is idle, and the
    busy-session pending buffer that flushes once the session goes idle.
    """

    def _start_poller(self, session: dict, monkeypatch):
        import threading
        from tui_gateway import server

        emits: list = []
        submits: list = []
        monkeypatch.setattr(server, "_KANBAN_POLL_SECONDS", 0.01)
        monkeypatch.setattr(
            server, "_emit", lambda event, sid, payload=None: emits.append((event, payload))
        )
        def accept(rid, sid, sess, text, **_kwargs):
            # Model execution is replaced, including its concrete admission receipt.
            server._emit("message.start", sid)
            submits.append(text)
            return True
        monkeypatch.setattr(server, "_run_prompt_submit", accept)
        stop = threading.Event()
        thread = threading.Thread(
            target=server._notification_poller_loop,
            args=(stop, "sid-poller-test", session),
            daemon=True,
        )
        thread.start()
        return stop, thread, emits, submits

    @staticmethod
    def _wait_for(predicate, timeout: float = 5.0) -> bool:
        import time as _time

        deadline = _time.monotonic() + timeout
        while _time.monotonic() < deadline:
            if predicate():
                return True
            _time.sleep(0.02)
        return False

    def _poller_session(self, *, running: bool = False) -> dict:
        import threading

        return {
            "session_key": SESSION_KEY,
            "history_lock": threading.Lock(),
            "running": running,
        }

    def test_idle_session_gets_status_update_and_agent_turn(self, monkeypatch):
        tid = _create_subscribed_task()
        _complete(tid, summary="poller e2e done")
        session = self._poller_session(running=False)

        stop, thread, emits, submits = self._start_poller(session, monkeypatch)
        try:
            assert self._wait_for(lambda: submits), "agent turn was never dispatched"
        finally:
            stop.set()
            thread.join(timeout=5)

        status_texts = [p["text"] for e, p in emits if e == "status.update" and p]
        assert any(tid in t for t in status_texts), status_texts
        assert any(e == "message.start" for e, _ in emits)
        assert any(tid in text for text in submits), submits
        assert session["running"] is True  # poller claimed the turn
        assert not session.get("_kanban_pending")

    def test_busy_session_keeps_the_cursor_then_delivers_when_idle(self, monkeypatch):
        notice = "dispatched while another turn ran"
        tid = _create_subscribed_task()
        _complete(tid, summary=notice)
        before = _sub_rows(tid)[0]["last_event_id"]
        session = self._poller_session(running=True)

        stop, thread, emits, submits = self._start_poller(session, monkeypatch)
        try:
            # Busy: the status line appears, and neither the board cursor nor an agent turn moves.
            assert self._wait_for(lambda: any(e == "status.update" for e, _ in emits))
            assert not submits
            assert _sub_rows(tid)[0]["last_event_id"] == before
            assert not session.get("_kanban_pending")

            with session["history_lock"]:
                session["running"] = False

            assert self._wait_for(lambda: submits), "the notice was never delivered once idle"
        finally:
            stop.set()
            thread.join(timeout=5)

        assert len(submits) == 1, submits
        assert tid in submits[0] and notice in submits[0], submits
        assert _sub_rows(tid)[0]["last_event_id"] > before
        assert len([event for event, _ in emits if event == "status.update"]) == 1
        assert session["_kanban_pending"] == []
        assert session["running"] is True


class TestKanbanCursorFollowsSubmission:
    """The board's notify cursor is a delivery receipt: it moves only for a batch a turn took (#175035)."""

    @staticmethod
    def _session(running):
        return {"session_key": SESSION_KEY, "history_lock": threading.RLock(), "running": running}

    @staticmethod
    def _seen(tid: str) -> int:
        return _sub_rows(tid)[0]["last_event_id"]

    def test_busy_session_leaves_the_notice_for_a_later_idle_session(self, monkeypatch):
        tid = _create_subscribed_task()
        _complete(tid, summary="ready while the chat was busy")
        before = self._seen(tid)
        emits, submits = [], []
        monkeypatch.setattr(server, "_emit", lambda event, sid, payload=None: emits.append((event, payload)))
        monkeypatch.setattr(
            server, "_notif_submit",
            lambda rid, sid, sess, text, _what, **_kw: submits.append(text) or True)
        busy = self._session(running=True)

        server._notif_poll_kanban("sid-busy", busy)
        server._notif_poll_kanban("sid-busy", busy)

        # The busy process may die here: it showed the status line, and nothing it kept in memory matters.
        assert not submits
        assert self._seen(tid) == before
        assert not busy.get("_kanban_pending")
        pings = [payload for event, payload in emits if event == "status.update"]
        assert len(pings) == 1 and tid in pings[0]["text"], pings  # the second busy poll did not re-ping

        server._notif_poll_kanban("sid-idle", self._session(running=False))

        assert len(submits) == 1, submits
        assert tid in submits[0] and "ready while the chat was busy" in submits[0]
        assert self._seen(tid) > before

    def test_refused_submit_leaves_the_notice_for_the_next_poll(self, monkeypatch):
        tid = _create_subscribed_task()
        _complete(tid, summary="refused once")
        before = self._seen(tid)
        attempts = []

        def submit(rid, sid, session, text, **_kw):
            attempts.append(text)
            return len(attempts) > 1

        monkeypatch.setattr(server, "_run_prompt_submit", submit)
        session = self._session(running=False)

        server._notif_poll_kanban("sid", session)

        # The gate refused the turn: the notice stays on the board and nothing is buffered in memory.
        assert len(attempts) == 1
        assert not session.get("_kanban_pending")
        assert not session.get("running")
        assert self._seen(tid) == before

        server._notif_poll_kanban("sid", session)

        assert attempts == [attempts[0], attempts[0]], attempts
        assert tid in attempts[1]
        assert self._seen(tid) > before

    def test_ownership_refusal_retries_quietly_without_emitting_error(self, monkeypatch):
        tid = _create_subscribed_task()
        _complete(tid, summary="held by gateway")
        seen_flags = []

        def submit(rid, sid, session, text, **kw):
            seen_flags.append(kw.get("report_ownership_refusal"))
            return False

        monkeypatch.setattr(server, "_run_prompt_submit", submit)
        session = self._session(running=False)

        for _ in range(3):
            server._notif_poll_kanban("sid", session)

        assert seen_flags == [False, False, False]

    def test_failed_cursor_write_retries_receipt_without_resubmitting_turn(self, monkeypatch):
        from hermes_cli import kanban_db_notify as _kbn

        tid = _create_subscribed_task()
        _complete(tid, summary="write fails five times")
        before = self._seen(tid)
        submits = []
        real_advance = _kbn.advance_notify_cursor
        failures = [5]

        def flaky_advance(*args, **kwargs):
            if failures[0] > 0:
                failures[0] -= 1
                raise OSError("database is locked")
            return real_advance(*args, **kwargs)

        monkeypatch.setattr(_kbn, "advance_notify_cursor", flaky_advance)
        monkeypatch.setattr(
            server, "_run_prompt_submit",
            lambda rid, sid, sess, text, **_kw: submits.append(text) or True,
        )
        session = self._session(running=False)

        for _ in range(6):
            session["running"] = False
            server._notif_poll_kanban("sid", session)

        assert len(submits) == 1
        assert self._seen(tid) > before
        assert not session.get("_kanban_uncommitted_cursors")

    def test_split_diagnostic_batch_leaves_later_completion_unseen_on_board(self, monkeypatch):
        from gateway import warning_notifications as _wn

        tid = _create_subscribed_task()
        conn = kbc.connect()
        try:
            kb._append_event(conn, tid, "crashed", {"error": "boom"})
            conn.commit()
        finally:
            conn.close()
        _complete(tid, summary="recovered completion")

        monkeypatch.setattr(_wn, "warning_notifications_enabled", lambda *_a, **_kw: False)
        submits = []
        monkeypatch.setattr(
            server, "_run_prompt_submit",
            lambda rid, sid, sess, text, **_kw: submits.append((sid, text)) or True,
        )

        # Session 1 takes ONLY the diagnostic event; the completion must remain unseen on the board.
        first = self._session(running=False)
        server._notif_poll_kanban("sid-1", first)
        assert len(submits) == 1
        assert "boom" in submits[0][1] or "crashed" in submits[0][1].lower()
        assert "recovered completion" not in submits[0][1]

        # A brand-new session with the same session key still receives the completion from the board.
        second = self._session(running=False)
        server._notif_poll_kanban("sid-2", second)
        assert len(submits) == 2
        assert "recovered completion" in submits[1][1]

    def test_rotation_between_split_turns_reclaims_deferred_completion(self, monkeypatch):
        """A session key rotation after a diagnostic turn still delivers the deferred completion once."""
        from gateway import warning_notifications as _wn
        from hermes_cli import kanban_db as _kb
        from tui_gateway import session_lifecycle as _sl

        tid = _create_subscribed_task()
        with kbc.connect() as conn:
            _kb._append_event(conn, tid, "crashed", {"error": "boom"})
        _complete(tid, summary="post-rotation completion")
        monkeypatch.setattr(_wn, "warning_notifications_enabled", lambda *_a, **_kw: False)
        submits = []
        monkeypatch.setattr(server, "_run_prompt_submit", lambda *args, **kw: submits.append(args[3]) or True)
        session = self._session(running=False)
        server._notif_poll_kanban("sid", session)
        assert len(submits) == 1
        assert "post-rotation completion" not in submits[0]

        # Rotate session_key to a continuation id before the next idle poll.
        new_key = "tui-continuation-key"
        _sl._adopt_continuation_key(session, new_key)
        assert session["session_key"] == new_key
        assert SESSION_KEY in session.get("_rotated_from", ())
        # Also test colliding subscription on the new key (created at MAX(id) with no unseen events):
        # reclaim must preserve the old key's earlier cursor so the completion is still delivered.
        with kbc.connect() as conn:
            kbn.add_notify_sub(conn, task_id=tid, platform="tui", chat_id=new_key)

        session["running"] = False
        server._notif_poll_kanban("sid", session)
        assert len(submits) == 2
        assert "post-rotation completion" in submits[1]

        # Subsequent idle poll does not replay.
        session["running"] = False
        server._notif_poll_kanban("sid", session)
        assert len(submits) == 2

    def test_archived_board_after_busy_poll_still_delivers_deferred_notice(self, monkeypatch):
        """A notice seen while busy stays deliverable even if its non-default board is archived before idle."""
        from hermes_cli import kanban_db as _kb

        slug = "ephemeral-board"
        _kb.create_board(slug, name="Ephemeral")
        with kbc.connect(board=slug) as conn:
            tid = _kb.create_task(conn, title="board task", assignee="worker")
            kbn.add_notify_sub(conn, task_id=tid, platform="tui", chat_id=SESSION_KEY)
            _kb.complete_task(conn, tid, summary="from archived board")

        submits = []
        monkeypatch.setattr(server, "_run_prompt_submit", lambda *args, **kw: submits.append(args[3]) or True)
        session = self._session(running=True)
        server._notif_poll_kanban("sid", session)
        assert submits == []
        assert slug in session.get("_kanban_deferred_boards", set())

        # Archive the board while the chat is still busy so list_boards(include_archived=False) skips it.
        _kb.write_board_metadata(slug, archived=True)
        assert slug not in {b["slug"] for b in _kb.list_boards(include_archived=False)}
        session["running"] = False
        # A transient DB error while polling the archived board must keep it deferred for retry.
        real_connect = kbc.connect
        def _flaky_connect(*args, **kwargs):
            if kwargs.get("board") == slug:
                raise OSError("temporary board lock")
            return real_connect(*args, **kwargs)
        with patch.object(kbc, "connect", side_effect=_flaky_connect):
            server._notif_poll_kanban("sid", session)
        assert submits == []
        assert slug in session.get("_kanban_deferred_boards", set())

        server._notif_poll_kanban("sid", session)
        assert len(submits) == 1
        assert "from archived board" in submits[0]
        assert slug not in session.get("_kanban_deferred_boards", set())
