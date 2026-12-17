"""A restored prompt carried through compaction still precedes the progress it prompted."""

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import publish_compression_child
from persistence.sqlite.conversation._store.messages import (
    append_message,
    archive_and_compact,
    display_message_count,
    get_messages,
    get_messages_as_conversation,
    get_resume_conversations,
)
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.timeline import get_session_timeline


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
    assert [m["content"].strip() for m in get_messages(db, "s", include_compacted=True)] == [*expected, "edited"]
