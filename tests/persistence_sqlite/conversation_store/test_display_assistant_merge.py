"""Display history after ordinary assistant turn repair (#171054)."""

import pytest

from persistence.sqlite.conversation._store.messages import (
    append_messages_batch,
    archive_and_compact,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page
from session_rules.turns import _merge_consecutive_assistants


@pytest.mark.parametrize("view", ["history", "latest", "lineage"])
def test_merged_notices_keep_their_place(backend, scope_a, view):
    db = backend.open(scope_a).holder()
    sid = "ordinary-merge"
    create_session(db, sid, source="test")
    seed = [
        ("user", "first"),
        ("assistant", "interrupted"),
        ("assistant", "notice A"),
        ("assistant", "notice B"),
        ("user", "separate"),
        ("assistant", "notice A"),
        ("user", "next"),
        ("assistant", "final"),
    ]
    append_messages_batch(db, sid, [
        dict(role=role, content=text, timestamp=100.0 + i)
        for i, (role, text) in enumerate(seed)
    ])
    history = get_messages_as_conversation(db, sid, include_row_ids=True)
    uids = [row["message_uid"] for row in history]
    assert uids[2] != uids[5]
    merged, repairs = _merge_consecutive_assistants(history)
    assert repairs == 2
    assert merged[1]["message_uid"] == uids[1]
    assert merged[1]["_absorbed_message_uids"] == uids[2:4]
    archive_and_compact(db, sid, merged)
    active = get_messages_as_conversation(db, sid)
    assert active[1]["content"] == "interrupted\nnotice A\nnotice B"

    if view == "latest":
        page, more, cursor = get_messages_page(db, sid, include_compacted=True, latest=True, limit=3)
        assert [row["content"] for row in page] == ["notice A", "next", "final"]
        assert more and cursor is not None
        return

    visible = get_messages_as_conversation(
        db, sid, include_row_ids=True, include_compacted=True, include_ancestors=view == "lineage"
    )
    assert visible[-1]["content"] == "final"
    assert visible[-3]["message_uid"] == uids[5]
    assert "\n".join(row["content"] for row in visible) == "\n".join(text for _, text in seed)


@pytest.mark.parametrize("change", ["edited", "unknown-head", "unknown-notice"])
def test_unproven_assistant_join_stays_visible(backend, scope_a, change):
    db = backend.open(scope_a).holder()
    sid = "unproven-merge"
    create_session(db, sid, source="test")
    append_messages_batch(db, sid, [
        {"role": "assistant", "content": "start"},
        {"role": "assistant", "content": "notice"},
    ])
    history = get_messages_as_conversation(db, sid, include_row_ids=True)
    merged, _ = _merge_consecutive_assistants(history)
    if change == "edited":
        merged[0]["content"] += " updated"
    elif change == "unknown-head":
        merged[0]["message_uid"] = "another-head"
    else:
        merged[0]["_absorbed_message_uids"] = ["another-notice"]
    archive_and_compact(db, sid, merged)
    visible = get_messages_as_conversation(db, sid, include_compacted=True)
    assert merged[0]["content"] in [row["content"] for row in visible]
