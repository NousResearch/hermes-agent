"""Replies the alternation repair joined for the model stay separate on display across compactions.

Legacy's own cases of ``tests/persistence_sqlite/conversation/test_compaction_carried_tail.py`` (main b87aa628978,
30352cf0934, d441df00542, 177bf1feb56), run on a sqlite-v2 backend: they drive the store through the protocols. The rows
only the model reads (main 92b6ae4eef) come from ``conversation_store/test_compaction_text_carry.py``. Legacy indexes a
row as it is written; here the feeder does, off the write path, so each search of these cases runs the feeder's pass first.
"""

from __future__ import annotations

from typing import Any

import pytest

from persistence import ProfileScope
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from persistence.sqlite_v2 import _registry
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2.conversation.search import SQLiteV2SessionSearch
from tests.persistence_sqlite.conversation.test_compaction_carried_tail import (
    store, test_a_reply_merged_into_the_same_live_history_between_compactions_stays_separate,
    test_a_timeline_jump_shows_the_replies_of_a_live_join_as_live,
    test_edit_after_repair_replaces_only_that_join_and_survives_another_carry,
    test_repair_keeps_a_model_only_reply_out_of_display,
    test_repaired_replies_keep_separate_display_rows_across_compactions,
    test_rewritten_join_is_not_hidden_by_its_source_ids,
)


@pytest.fixture(autouse=True)
def _search_what_is_committed(monkeypatch: pytest.MonkeyPatch):
    search_messages = SQLiteV2SessionSearch.search_messages

    def fed(self: SQLiteV2SessionSearch, *args: Any, **kwargs: Any) -> Any:
        self.feed_now()
        return search_messages(self, *args, **kwargs)
    monkeypatch.setattr(SQLiteV2SessionSearch, "search_messages", fed)


@pytest.fixture
def scope_a(tmp_path):
    home = tmp_path / "profile"
    home.mkdir()
    return ProfileScope(profile_dir=home, name="default")


@pytest.fixture
def backend(scope_a):
    backend = SQLiteV2Backend({scope_a.hermes_home_key: scope_a.profile_dir / "state.db"})
    try:
        yield backend
    finally:
        backend.close()
        _registry.close_all()


@pytest.mark.parametrize("carried", [False, True], ids=["separate", "carried"])
def test_a_rotated_lineage_shows_a_model_only_merge_to_the_model_alone(backend: Any, scope_a: Any, carried: bool):
    handle = backend.open(scope_a)
    handle.sessions.create(NewSession("parent", "cli"))
    early = NewMessage("user", "early", timestamp=1.0, message_uid="e" * 32)
    handle.messages.append("parent", early)
    handle.lineage.publish_compression_child(
        "parent", CompressionChild(session_id="child", source="cli"),
        [NewMessage("assistant", "summary", timestamp=2.0), *([early] if carried else [])], require_compression_lease=False)
    handle.messages.append("child", NewMessage("user", "Q1\n\nQ2", timestamp=3.0, display_metadata={"model_only": True}))
    handle.messages.append("child", NewMessage("assistant", "merged reply", timestamp=4.0))

    def texts(view: TranscriptView) -> list[Any]:
        return [r.content for r in handle.messages.read_transcript_page("child", TranscriptRead(
            view=view, include_lineage=True, latest=True, limit=10)).rows]
    assert texts(TranscriptView.ACTIVE) == ["early", "summary", "Q1\n\nQ2", "merged reply"]
    assert texts(TranscriptView.DISPLAY) == ["early", "summary", "merged reply"]
    own = handle.messages.read_transcript("child", TranscriptRead(view=TranscriptView.DISPLAY))
    assert "Q1\n\nQ2" not in [r.content for r in own] and handle.messages.display_count("child") == len(own)
