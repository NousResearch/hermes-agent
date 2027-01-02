"""The project tree's row: a chat that is not active runs no turn, whatever clock its killed process left."""

from __future__ import annotations

import time

from persistence.conversation.sessions import SessionQuery, SessionWindow
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tui_gateway.server import _project_tree_row  # the bound surface, not the module body


def test_a_stale_turn_clock_is_not_reported(tmp_path):
    home = tmp_path
    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, "stale", "desktop")
        seed_session(store, "live", "desktop")
        # A killed process left its clock behind long after the last heartbeat.
        store.sessions.touch_activity("stale", at=time.time() - 3600, turn_started_at=time.time() - 3600)
        [stale] = [e for e in store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=10))
                   if str(e.session.session_id) == "stale"]
        assert _project_tree_row(stale)["turn_started_at"] is None

        store.sessions.touch_activity("live", at=time.time(), turn_started_at=time.time())
        [live] = [e for e in store.sessions.list_sessions(SessionQuery(), SessionWindow(limit=10))
                  if str(e.session.session_id) == "live"]
        assert _project_tree_row(live)["turn_started_at"] is not None
