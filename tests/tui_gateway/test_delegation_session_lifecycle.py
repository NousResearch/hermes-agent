"""Fail-closed ownership + session-scoped delegation lifecycle (#55578).

Covers the two hardening rules layered on top of the origin-routing salvage:

1. ``_session_owns_notification_event`` — positive-proof ownership. An
   async-delegation completion may only be injected into a session that
   PROVABLY commissioned it (origin UI id, or session-key/lineage match).
   Orphans are never adopted by a foreign chat.

2. ``interrupt_for_session`` — a session's in-flight async delegations end
   with the session. ``_finalize_session`` interrupts delegations owned by
   the closing session (by origin UI id always; by durable key only when the
   TUI owns the lifecycle).
"""

import contextlib
import dataclasses
import threading
from unittest.mock import MagicMock, patch

import pytest

import agent.subagents.background as ad
from persistence.conversation.sessions import SessionRecord
from tui_gateway.server import (
    _finalize_session,
    _session_owns_notification_event,
)


def _persistence_for_yielding(persistence):
    """A stand-in for ``server._persistence_for`` that yields ``persistence`` for any store."""
    return lambda _db: contextlib.nullcontext(persistence)


def _record(**values):
    """A ``SessionRecord`` carrying ``values``; every other field None."""
    return SessionRecord(**{f.name: None for f in dataclasses.fields(SessionRecord)} | values)


@pytest.fixture(autouse=True)
def _reset_async_delegation():
    ad._reset_for_tests()
    yield
    ad._reset_for_tests()


class TestSessionOwnsNotificationEvent:
    def _session(self, key="sess_key_1"):
        return {"session_key": key, "_finalized": False}

    def test_origin_ui_match_owns(self):
        evt = {"type": "async_delegation", "origin_ui_session_id": "tab1", "session_key": "other"}
        assert _session_owns_notification_event("tab1", self._session(), evt) is True

    def test_session_key_match_owns(self):
        evt = {"type": "async_delegation", "origin_ui_session_id": "", "session_key": "sess_key_1"}
        assert _session_owns_notification_event("tabX", self._session("sess_key_1"), evt) is True

    def test_orphan_is_not_owned(self):
        """No origin match, no key match, owner gone → NOT ours (fail closed)."""
        evt = {"type": "async_delegation", "origin_ui_session_id": "dead_tab", "session_key": "gone_key"}
        assert _session_owns_notification_event("tab1", self._session(), evt) is False

    def test_empty_key_and_origin_not_owned(self):
        """A delegation event with no return address at all is never adopted."""
        evt = {"type": "async_delegation", "origin_ui_session_id": "", "session_key": ""}
        assert _session_owns_notification_event("tab1", self._session(), evt) is False

    def test_finalized_session_owns_nothing(self):
        evt = {"type": "async_delegation", "origin_ui_session_id": "tab1", "session_key": "sess_key_1"}
        sess = self._session()
        sess["_finalized"] = True
        assert _session_owns_notification_event("tab1", sess, evt) is False

    def test_compression_chain_resolution_owns(self):
        evt = {"type": "async_delegation", "origin_ui_session_id": "", "session_key": "parent_key"}
        persistence = MagicMock()
        persistence.lineage.resolve_resume_target.return_value = "child_key"
        with patch("tui_gateway.server._get_db", return_value=MagicMock()), \
                patch("tui_gateway.server._persistence_for", _persistence_for_yielding(persistence)):
            assert _session_owns_notification_event("tabX", self._session("child_key"), evt) is True


class TestInterruptForSession:
    def _seed_record(self, delegation_id, session_key="", origin_ui_session_id="", status="running"):
        fn = MagicMock()
        with ad._records_lock:
            ad._records[delegation_id] = {
                "delegation_id": delegation_id,
                "status": status,
                "session_key": session_key,
                "origin_ui_session_id": origin_ui_session_id,
                "interrupt_fn": fn,
            }
        return fn

    def test_interrupts_only_matching_session(self):
        mine = self._seed_record("d1", session_key="sess_A")
        other = self._seed_record("d2", session_key="sess_B")
        n = ad.interrupt_for_session(session_key="sess_A")
        assert n == 1
        mine.assert_called_once()
        other.assert_not_called()

    def test_matches_by_origin_ui_session_id(self):
        mine = self._seed_record("d1", origin_ui_session_id="tab1")
        other = self._seed_record("d2", origin_ui_session_id="tab2")
        n = ad.interrupt_for_session(origin_ui_session_id="tab1")
        assert n == 1
        mine.assert_called_once()
        other.assert_not_called()

    def test_no_selector_is_noop(self):
        fn = self._seed_record("d1", session_key="sess_A")
        assert ad.interrupt_for_session() == 0
        fn.assert_not_called()

    def test_completed_records_untouched(self):
        fn = self._seed_record("d1", session_key="sess_A", status="completed")
        assert ad.interrupt_for_session(session_key="sess_A") == 0
        fn.assert_not_called()


class TestFinalizeInterruptsOwnDelegations:
    def _make_session(self, session_key="sess_A", sid="tab1"):
        agent = MagicMock()
        agent.session_id = session_key
        agent._session_messages = None
        agent.model = "m"
        agent.platform = "tui"
        return {
            "agent": agent,
            "history": [{"role": "user", "content": "x"}],
            "history_lock": threading.Lock(),
            "session_key": session_key,
            "_finalized": False,
            "_sid": sid,
        }

    @patch("tui_gateway.server._get_db")
    def test_finalize_interrupts_sessions_delegations(self, mock_get_db):
        mock_get_db.return_value = MagicMock()
        persistence = MagicMock()
        persistence.sessions.get.return_value = _record(source="tui")

        with patch("agent.subagents.background.interrupt_for_session") as mock_int, \
                patch("tui_gateway.server._persistence_for", _persistence_for_yielding(persistence)):
            _finalize_session(self._make_session(), end_reason="tui_close")

        mock_int.assert_called_once()
        kwargs = mock_int.call_args.kwargs
        assert kwargs["session_key"] == "sess_A"
        assert kwargs["origin_ui_session_id"] == "tab1"

    @patch("tui_gateway.server._get_db")
    def test_viewer_of_gateway_session_only_interrupts_by_origin(self, mock_get_db):
        """Closing a TUI viewer tab on a live gateway session must not kill
        the gateway's own background work — key-based interrupt is skipped,
        origin-id interrupt (this tab's own dispatches) still applies."""
        mock_get_db.return_value = MagicMock()
        persistence = MagicMock()
        persistence.sessions.get.return_value = _record(source="telegram")

        with patch("agent.subagents.background.interrupt_for_session") as mock_int, \
                patch("tui_gateway.server._persistence_for", _persistence_for_yielding(persistence)):
            _finalize_session(
                self._make_session(session_key="agent:main:telegram:dm:123", sid="tab9"),
                end_reason="ws_orphan_reap",
            )

        kwargs = mock_int.call_args.kwargs
        assert kwargs["session_key"] == ""
        assert kwargs["origin_ui_session_id"] == "tab9"


class TestWsOrphanAndDisconnectSpareBackgroundDelegations:
    """Regression for #150664: disconnecting or switching clients must not reap a session
    while its background delegate_task children are still live after the parent turn ends."""

    def _seed_live(self, delegation_id, *, session_key="", origin_ui_session_id="", parent_session_id=""):
        fn = MagicMock()
        with ad._records_lock:
            ad._records[delegation_id] = {
                "delegation_id": delegation_id,
                "status": "running",
                "session_key": session_key,
                "origin_ui_session_id": origin_ui_session_id,
                "parent_session_id": parent_session_id,
                "interrupt_fn": fn,
            }
        return fn

    def test_close_on_disconnect_spares_session_with_live_background_delegations(self, monkeypatch):
        from tui_gateway import server

        callbacks = []

        class _Timer:
            def __init__(self, _delay, callback):
                self.callback = callback
                callbacks.append(callback)

            def start(self):
                return None

            def cancel(self):
                return None

        transport = object()
        agent = MagicMock()
        agent.session_id = "sess_dash"
        session = {
            "_sid": "dash-tab-1",
            "agent": agent,
            "session_key": "sess_dash",
            "history": [],
            "history_lock": threading.Lock(),
            "running": False,
            "transport": transport,
            "close_on_disconnect": True,
            "_finalized": False,
        }
        interrupt_fn = self._seed_live("deleg_1", session_key="sess_dash", origin_ui_session_id="dash-tab-1")
        persistence = MagicMock()
        persistence.sessions.get.return_value = _record(source="desktop")

        monkeypatch.setattr(server, "_sessions", {"dash-tab-1": session})
        monkeypatch.setattr(server, "_pending_ws_reaps", {})
        monkeypatch.setattr(server.threading, "Timer", _Timer)
        monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 20.0)
        monkeypatch.setattr(server, "_get_db", lambda: MagicMock())
        monkeypatch.setattr(server, "_persistence_for", _persistence_for_yielding(persistence))
        torn_down = []
        monkeypatch.setattr(
            server, "_teardown_popped_session",
            lambda popped, *, end_reason: torn_down.append((popped, end_reason)) or (1 if popped else 0),
        )

        reaped, detached = server._close_sessions_for_transport(transport)
        assert (reaped, detached) == (0, 1)
        assert "dash-tab-1" in server._sessions
        assert session["transport"] is server._detached_ws_transport
        assert torn_down == []
        interrupt_fn.assert_not_called()
        assert len(callbacks) == 1

        # Orphan reap timer fires while the child is still running: must defer again.
        callbacks.pop(0)()
        assert "dash-tab-1" in server._sessions
        assert torn_down == []
        interrupt_fn.assert_not_called()
        assert len(callbacks) == 1

        # Once the child finishes, the next orphan reap collects the detached session.
        with ad._records_lock:
            ad._records["deleg_1"]["status"] = "completed"
        callbacks.pop(0)()
        assert "dash-tab-1" not in server._sessions
        assert torn_down == [(session, "ws_orphan_reap")]

    @pytest.mark.parametrize("match_kind", ["parent_session_id", "rotated_from"])
    def test_ws_orphan_reap_detects_live_delegations_by_parent_id_and_rotated_key(self, monkeypatch, match_kind):
        from tui_gateway import server

        callbacks = []

        class _Timer:
            def __init__(self, _delay, callback):
                callbacks.append(callback)

            def start(self):
                return None

            def cancel(self):
                return None

        agent = MagicMock()
        agent.session_id = "agent-parent-1" if match_kind == "parent_session_id" else "new-key"
        session = {
            "_sid": "new-tab",
            "agent": agent,
            "session_key": "sess-key-1" if match_kind == "parent_session_id" else "new-key",
            "_rotated_from": set() if match_kind == "parent_session_id" else {"old-key"},
            "history": [],
            "history_lock": threading.Lock(),
            "running": False,
            "transport": server._detached_ws_transport,
            "_finalized": False,
        }
        if match_kind == "parent_session_id":
            interrupt_fn = self._seed_live("deleg_p", parent_session_id="agent-parent-1", origin_ui_session_id="old-tab")
        else:
            interrupt_fn = self._seed_live("deleg_r", session_key="old-key", parent_session_id="old-key",
                                           origin_ui_session_id="old-tab")
        persistence = MagicMock()
        persistence.sessions.get.return_value = _record(source="desktop")

        monkeypatch.setattr(server, "_sessions", {"new-tab": session})
        monkeypatch.setattr(server, "_pending_ws_reaps", {})
        monkeypatch.setattr(server.threading, "Timer", _Timer)
        monkeypatch.setattr(server, "_WS_ORPHAN_REAP_GRACE_S", 20.0)
        monkeypatch.setattr(server, "_get_db", lambda: MagicMock())
        monkeypatch.setattr(server, "_persistence_for", _persistence_for_yielding(persistence))
        torn_down = []
        monkeypatch.setattr(
            server, "_teardown_popped_session",
            lambda popped, *, end_reason: torn_down.append((popped, end_reason)) or (1 if popped else 0),
        )

        server._schedule_ws_orphan_reap("new-tab")
        callbacks.pop(0)()
        assert "new-tab" in server._sessions
        assert torn_down == []
        interrupt_fn.assert_not_called()
        assert len(callbacks) == 1

    def test_gateway_owned_viewer_tab_is_not_pinned_by_parent_id_or_rotated_key(self, monkeypatch):
        """A TUI viewer tab over a gateway-owned messaging chat still checks only its own origin_ui_session_id."""
        from tui_gateway import server

        agent = MagicMock()
        agent.session_id = "gw-parent-1"
        session = {
            "_sid": "viewer-tab",
            "agent": agent,
            "session_key": "agent:main:telegram:dm:99",
            "_rotated_from": {"gw-old-key"},
            "history": [],
            "history_lock": threading.Lock(),
            "running": False,
        }
        self._seed_live("deleg_gw", session_key="gw-old-key", parent_session_id="gw-parent-1",
                        origin_ui_session_id="other-tab")
        persistence = MagicMock()
        persistence.sessions.get.return_value = _record(source="telegram")
        monkeypatch.setattr(server, "_get_db", lambda: MagicMock())
        monkeypatch.setattr(server, "_persistence_for", _persistence_for_yielding(persistence))

        assert server._session_has_active_delegations("viewer-tab", session) is False
