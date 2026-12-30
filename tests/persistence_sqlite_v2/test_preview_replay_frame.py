"""An untitled chat previews its request, not the replay frame a compaction re-stated it behind (main 8b0870f13a5).

Ported from legacy's ``tests/agent/test_compaction_inflight_restatement_display.py::
test_an_untitled_chat_is_listed_by_the_restated_request_as_typed`` to v2's store fixture, its plain case: the
compaction summary carrier case reads a preview v2 does not shape at the port's base either.
"""

from __future__ import annotations

from agent.context_compressor import _INFLIGHT_TASK_REPLAY_HEADER
from tests.persistence_sqlite_v2.test_carried_original_display import v2  # noqa: F401


def test_an_untitled_chat_is_listed_by_the_restated_request_as_typed(v2):
    from tests.fixtures.storage_seed import seed_messages, seed_session

    typed = "Chart " + "every shard " * 8
    seed_session(v2, "sid", "cli")
    seed_messages(v2, "sid", {"role": "user", "content": f"{_INFLIGHT_TASK_REPLAY_HEADER}\n{typed}",
                              "_compressed_summary": False})

    assert v2.sessions.previews_for(["sid"]) == {"sid": typed[:60] + "..."}
