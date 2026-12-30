"""A restored prompt carried through compaction still precedes the progress it prompted."""

import pytest

from persistence.conversation.messages import TranscriptView
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import (
    append_message,
    append_messages_batch,
    archive_and_compact,
    display_message_count,
    get_messages,
    get_messages_as_conversation,
    get_resume_conversations,
)
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.timeline import get_session_timeline
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page


@pytest.mark.parametrize("mode", ["watermark", "covered", "rotation"])
def test_restored_text_keeps_its_durable_bytes_without_changing_model_input(tmp_path, mode):
    db = StoreHolder(tmp_path / "state.db")
    create_session(db, "s", source="cli")
    prompt = "\tcheck the build\r\n"
    ids = [append_message(db, "s", role, text, timestamp=ts) for ts, (role, text) in enumerate([
        ("user", prompt), ("assistant", "working"), ("assistant", "done\n"),
    ], start=1)]
    original, _, answer = get_messages_as_conversation(db, "s", include_row_ids=True)
    carried = [original, answer]
    if mode == "rotation":
        tip = "child"
        publish_compression_child(db, parent_session_id="s", child_session_id=tip, source="cli",
                                  messages=carried, require_compression_lease=False, watermark=ids[-1])
    else:
        tip = "s"
        archive_and_compact(db, tip, carried, watermark=ids[-1], tail_count=1,
                            covered_ids=ids if mode == "covered" else None)
    assert [m["content"] for m in get_messages(db, tip)] == [prompt, "done\n"]
    model, display = get_resume_conversations(db, tip)
    assert [m["content"] for m in carried] == [m["content"] for m in model] == [prompt.strip(), "done"]
    assert [m["content"] for m in display] == [prompt.strip(), "working", "done"]


def test_existing_split_is_folded_before_paging_but_repeats_and_edits_survive(tmp_path):
    db = StoreHolder(tmp_path / "state.db")
    create_session(db, "s", source="cli")
    append_message(db, "s", "user", "check\n", timestamp=1, message_uid="a" * 32)
    append_message(db, "s", "assistant", "working", timestamp=2)
    archive_and_compact(db, "s", [])
    append_message(db, "s", "user", "check", timestamp=1, message_uid="a" * 32)
    append_message(db, "s", "assistant", "done", timestamp=3)
    append_message(db, "s", "user", "check", timestamp=4)
    expected = ["check", "working", "done", "check"]
    pages = [get_messages(db, "s", include_compacted=True, latest=True, limit=2, offset=offset)
             for offset in (2, 0)]
    assert [m["content"].strip() for page in pages for m in page] == expected
    assert display_message_count(db, "s") == len(expected)
    assert [e["timestamp"] for e in get_session_timeline(db, "s")["entries"]] == [1, 4]
    model, display = get_resume_conversations(db, "s")
    assert [m["content"] for m in display] == expected
    assert [m["content"] for m in model] == ["check", "done", "check"]
    archive_and_compact(db, "s", [{"role": "user", "content": "edited", "timestamp": 1, "message_uid": "a" * 32}])
    # The original and edit remain on disk. With the SAME uid, the edit is the actionable
    # version of the first prompt, not a second prompt at the end of the page (#155151).
    assert [m["content"] for m in get_messages(db, "s", include_inactive=True)] == [
        "check\n", "working", "check", "done", "check", "edited"]
    assert [m["content"].strip() for m in get_messages(db, "s", include_compacted=True)] == ["edited", *expected[1:]]

def test_read_only_history_with_unindexed_slots_pages_the_original_once(tmp_path):
    path = tmp_path / "state.db"
    db = StoreHolder(path)
    create_session(db, "s", source="cli")
    append_message(db, "s", "user", "ask\n", timestamp=1, message_uid="a" * 32)
    append_message(db, "s", "assistant", "working", timestamp=2)
    archive_and_compact(db, "s", [])
    append_message(db, "s", "user", "ask", timestamp=1, message_uid="a" * 32)
    append_message(db, "s", "assistant", "done", timestamp=3)
    db._execute_write(lambda conn: conn.execute("UPDATE messages SET display_order = NULL, display_identity = NULL"))
    reader = StoreHolder(path, read_only=True)
    last, more, cursor = get_messages_page(reader, "s", view=TranscriptView.DISPLAY, latest=True, limit=2)
    assert more and cursor
    first, more, _ = get_messages_page(reader, "s", view=TranscriptView.DISPLAY, latest=True, limit=2,
                                      before_cursor=cursor)
    assert not more
    assert [m["content"] for m in first + last] == ["ask\n", "working", "done"]
    assert [e["timestamp"] for e in get_session_timeline(reader, "s")["entries"]] == [1]


def test_rotation_only_folds_old_stripped_copies_for_display(tmp_path):
    db = StoreHolder(tmp_path / "state.db")
    create_session(db, "s", source="cli")
    append_message(db, "s", "user", "ask\n", timestamp=1, message_uid="a" * 32)
    publish_compression_child(db, parent_session_id="s", child_session_id="child", source="cli",
                              messages=[{"role": "assistant", "content": "working", "timestamp": 2}],
                              require_compression_lease=False)
    append_message(db, "child", "user", "ask", timestamp=1, message_uid="a" * 32)
    for view in (TranscriptView.ACTIVE, TranscriptView.ALL, TranscriptView.DISPLAY):
        rows, _, _ = get_messages_page(db, "child", view=view, include_ancestors=True)
        expected = ["ask\n", "working"]
        if view != TranscriptView.DISPLAY:
            expected.append("ask")
        assert [m["content"] for m in rows] == expected


def test_rotated_lineage_active_view_preserves_live_model_only_merge(tmp_path):
    from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY

    db = StoreHolder(tmp_path / "state.db")
    create_session(db, "parent", source="cli")
    append_message(db, "parent", "user", "early", timestamp=1)
    publish_compression_child(db, parent_session_id="parent", child_session_id="child", source="cli",
                              messages=[{"role": "assistant", "content": "summary", "timestamp": 2}],
                              require_compression_lease=False)
    append_message(
        db, "child", "user", "Q1\n\nQ2", timestamp=3,
        display_metadata={MODEL_ONLY_DISPLAY_METADATA_KEY: True},
    )
    append_message(db, "child", "assistant", "merged reply", timestamp=4)

    active_rows, _, _ = get_messages_page(db, "child", view=TranscriptView.ACTIVE, include_ancestors=True, latest=True, limit=10)
    display_rows, _, _ = get_messages_page(db, "child", view=TranscriptView.DISPLAY, include_ancestors=True, latest=True, limit=10)
    assert [m["content"] for m in active_rows] == ["early", "summary", "Q1\n\nQ2", "merged reply"]
    assert [m["content"] for m in display_rows] == ["early", "summary", "merged reply"]


def test_rotated_lineage_latest_page_tail_keeps_live_model_only_merge(tmp_path, monkeypatch):
    """The newest-segments read (a page with more rows before it) keeps the merge on the active view too."""
    from persistence.sqlite.conversation._store import transcript_paging
    from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY

    db = StoreHolder(tmp_path / "state.db")
    create_session(db, "parent", source="cli")
    append_message(db, "parent", "user", "early", timestamp=1)
    publish_compression_child(db, parent_session_id="parent", child_session_id="child", source="cli",
                              messages=[{"role": "assistant", "content": "summary", "timestamp": 2}],
                              require_compression_lease=False)
    append_messages_batch(db, "child", [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"ordinary {i}", "timestamp": 10 + i}
        for i in range(96)
    ])
    append_message(db, "child", "user", "Q1\n\nQ2", timestamp=200,
                   display_metadata={MODEL_ONLY_DISPLAY_METADATA_KEY: True})
    append_message(db, "child", "assistant", "merged reply", timestamp=201)

    real_tail, answers = transcript_paging.read_lineage_tail_page, []

    def observe_tail(*args, **kwargs):
        answers.append(real_tail(*args, **kwargs))
        return answers[-1]

    monkeypatch.setattr(transcript_paging, "read_lineage_tail_page", observe_tail)
    active, has_more, _ = get_messages_page(db, "child", view=TranscriptView.ACTIVE, include_ancestors=True,
                                            latest=True, limit=10)
    display, _, _ = get_messages_page(db, "child", view=TranscriptView.DISPLAY, include_ancestors=True,
                                      latest=True, limit=10)
    assert [a is not None for a in answers] == [True, True]  # the tail path answered, not the whole-lineage read
    assert has_more
    assert [m["content"] for m in active][-2:] == ["Q1\n\nQ2", "merged reply"]
    assert "Q1\n\nQ2" not in [m["content"] for m in display]
