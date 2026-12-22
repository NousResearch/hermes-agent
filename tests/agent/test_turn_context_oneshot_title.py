"""One-shot sessions (``hermes chat -q`` / ``-z`` / ``--oneshot``) get the deterministic
instant title, but never the paid model upgrade.

The desktop Sessions list shows one-shot rows, so they need a readable name; the model
title call is a second paid request (a second CLI spawn on a process provider).
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


class _Agent:
    def __init__(self):
        self.platform = "cli"
        self.session_id = "sess-1"
        self.model, self.provider, self.base_url = "m", "openrouter", "https://openrouter.ai/api/v1"
        self.api_key, self.api_mode = "k", "chat_completions"
        self._session_db = MagicMock()
        self._session_db_created = True


@pytest.mark.parametrize("oneshot", [True, False])
def test_first_turn_starts_the_title_call(oneshot, monkeypatch):
    from agent import turn_context

    if oneshot:
        monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    else:
        monkeypatch.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
    with patch("agent.title_generator.maybe_auto_title") as titler:
        turn_context._maybe_title_session_at_turn_start(_Agent(), [{"role": "user", "content": "Fix the login"}])
    assert titler.called
    assert titler.call_args.kwargs["instant_only"] is oneshot


def test_instant_only_persists_derived_title_and_skips_upgrade_thread(tmp_path):
    from agent.title_generator import maybe_auto_title

    db = storage_handle(tmp_path)
    seed_session(db, "sess-1", "cli")
    with patch("agent.memory_provider.spawn_context_thread") as thread:
        result = maybe_auto_title(
            db, "sess-1", "Fix the login", [], persistence=db, instant_only=True,
        )
    assert result is None
    assert db.sessions.get_title("sess-1") == "Fix the login"
    thread.assert_not_called()
