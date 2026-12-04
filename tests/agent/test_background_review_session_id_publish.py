"""A background-review fork must never publish its id to the process-wide HERMES_SESSION_ID.

Building the fork (an AIAgent inside the live gateway) minted a fresh id and wrote it to
``os.environ`` via ``set_current_session_id``. That mirror is what a terminal subprocess (or an
SSH-backend client) spawned for any other session inherited, so anything mapping a command back
to its session saw an id that is never stored in the session DB.
"""

from __future__ import annotations

import contextvars
import os
from unittest.mock import patch

from tests.agent.test_background_review_cache_parity import (
    _SyncThread, _make_agent_stub, _make_recorder_class)


def test_review_fork_construction_and_run_keep_the_mirror(monkeypatch):
    import run_agent
    from agent.agent_init_session import _publish_session_id
    from gateway import session_context as sc

    monkeypatch.setenv("HERMES_SESSION_ID", "parent_sess_123")
    agent = _make_agent_stub(run_agent.AIAgent)
    seen: dict = {}
    base = _make_recorder_class()

    class _PublishingRecorder(base):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            _publish_session_id("20260101_120000_f0f0f0")  # what AIAgent.__init__ does
            seen["ctx_after_init"] = sc._SESSION_ID.get()
            seen["env_after_init"] = os.environ.get("HERMES_SESSION_ID")

        def run_conversation(self, *a, **kw):
            sc.set_current_session_id(self.session_id or "x")  # e.g. a compression rebind in the fork
            seen["env_during_run"] = os.environ.get("HERMES_SESSION_ID")
            raise RuntimeError("stop before any API call")

    def _go():
        with patch.object(run_agent, "AIAgent", _PublishingRecorder), patch("threading.Thread", _SyncThread):
            agent._spawn_background_review(messages_snapshot=[], review_memory=True, review_skills=False)
    contextvars.copy_context().run(_go)

    assert seen["ctx_after_init"] == "20260101_120000_f0f0f0"  # task-local id is still set for the fork
    assert seen["env_after_init"] == "parent_sess_123"
    assert seen.get("env_during_run", "parent_sess_123") == "parent_sess_123"
    assert os.environ["HERMES_SESSION_ID"] == "parent_sess_123"


def test_root_agent_construction_still_publishes(monkeypatch):
    from agent.agent_init_session import _publish_session_id

    monkeypatch.setenv("HERMES_SESSION_ID", "old")
    contextvars.copy_context().run(_publish_session_id, "root_sess")
    assert os.environ["HERMES_SESSION_ID"] == "root_sess"
