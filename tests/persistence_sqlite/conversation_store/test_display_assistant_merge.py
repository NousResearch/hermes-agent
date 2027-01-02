"""Display history after ordinary assistant turn repair (#171054)."""

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import (
    append_messages_batch,
    archive_and_compact,
    display_message_count,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.timeline import get_session_messages_around, get_session_timeline
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page
from session_rules.turns import _merge_consecutive_assistants


@pytest.mark.parametrize("parts", [("interrupted", "", "notice B"), (" interrupted ", " notice A ", " notice B ")])
def test_normalized_notices(backend, scope_a, parts):
    from session_rules.turns import repair_message_sequence

    db = backend.open(scope_a).holder()
    create_session(db, "normalized", source="test")
    seed = ["first", *parts, "next", "final"]
    append_messages_batch(db, "normalized", [
        dict(role="user" if i in (0, 4) else "assistant", content=text, timestamp=i + 1)
        for i, text in enumerate(seed)
    ])
    messages = get_messages_as_conversation(db, "normalized", include_row_ids=True)
    uids = [row["message_uid"] for row in messages]
    assert repair_message_sequence(None, messages) == 2
    assert messages[1]["message_uid"] == uids[1]
    assert messages[1]["content"] == "\n".join(part.strip() for part in parts if part.strip())
    archive_and_compact(db, "normalized", messages)
    visible = get_messages_as_conversation(db, "normalized", include_compacted=True)
    assert [row["content"] for row in visible] == [text.strip() for text in seed]
    page, _, _ = get_messages_page(db, "normalized", include_compacted=True, latest=True, limit=1)
    assert [row["content"] for row in page] == ["final"]


@pytest.mark.parametrize("change", [None, "arguments", "order", "edited", "missing", "result", "copy", "uid"])
def test_answered_join(backend, scope_a, change):
    from copy import deepcopy
    from session_rules.turns import repair_message_sequence

    db = backend.open(scope_a).holder()
    sid = "answered"
    create_session(db, sid, source="test")
    calls = [dict(id=k, type="function", function=dict(name="t", arguments='{"key":"' + k + '"}'))
             for k in ("a", "b")]
    seed = [
        dict(role="user", content="question"),
        dict(role="assistant", content="one", tool_calls=calls[:1]),
        dict(role="assistant", content="two", tool_calls=calls[1:]),
        dict(role="tool", content="first result", tool_call_id="a", name="t"),
        dict(role="tool", content="second result", tool_call_id="b", name="t"),
        dict(role="user", content="next"),
        dict(role="assistant", content="final"),
    ]
    append_messages_batch(db, sid, seed)
    messages = get_messages_as_conversation(db, sid, include_row_ids=True)
    source = deepcopy(messages)
    assert repair_message_sequence(None, messages) == 1
    joined = messages[1]
    assert joined["content"] == "one\ntwo"
    assert joined["tool_calls"] == calls
    assert joined["message_uid"] == source[1]["message_uid"]
    assert joined["_absorbed_message_uids"] == [source[2]["message_uid"]]
    assert joined["_tool_call_uids"] == {**source[1]["_tool_call_uids"], **source[2]["_tool_call_uids"]}
    for result, key in zip(messages[2:4], ("a", "b")):
        assert result["tool_call_id"] == key
        assert result["_tool_call_uid"] == joined["_tool_call_uids"][key]
    if change == "arguments":
        joined["tool_calls"][1]["function"]["arguments"] = "{}"
    elif change == "order":
        joined["tool_calls"].reverse()
    elif change == "edited":
        joined["content"] += "!"
    archive_and_compact(db, sid, messages)
    damage = {
        "missing": "UPDATE messages SET tool_call_uids=NULL WHERE role='assistant' AND compacted=1",
        "result": "UPDATE messages SET tool_call_uid='wrong' WHERE tool_call_id='b'",
        "copy": "UPDATE messages SET content='edit' WHERE active=1 AND tool_call_id='a'",
        "uid": "UPDATE messages SET tool_call_uids='{}' WHERE active=1 AND role='assistant'",
    }
    if change in damage:
        db._execute_write(lambda c: c.execute(damage[change]))
    if change is None:
        assert display_message_count(db, sid) == len(seed)
        archive_and_compact(db, sid, get_messages_as_conversation(db, sid, include_row_ids=True))
    visible = get_messages_as_conversation(db, sid, include_compacted=True)
    page, _, _ = get_messages_page(db, sid, include_compacted=True, latest=True, limit=1)
    if change:
        assert joined["content"] in [row["content"] for row in visible]
        # A real edit owns the original UID slot, never an extra slot at the tail.
        assert len(visible) == display_message_count(db, sid) == len(seed)
        assert visible[1]["content"] == joined["content"]
        assert page[0]["content"] == "final"
        slot, _, _ = get_messages_page(db, sid, include_compacted=True, offset=1, limit=1)
        assert slot[0]["content"] == joined["content"]
        assert slot[0]["tool_calls"] == joined["tool_calls"]
    else:
        assert [row["content"] for row in visible] == [row["content"] for row in seed]
        assert [row["content"] for row in page] == ["final"]
        assert display_message_count(db, sid) == len(seed)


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


_SEED = ["first", "interrupted", "notice A", "notice B", "next", "final"]


def _compact_notices(db):
    create_session(db, "s", source="test")
    append_messages_batch(db, "s", [
        dict(role="user" if i in (0, 4) else "assistant", content=text, timestamp=100 + i)
        for i, text in enumerate(_SEED)
    ])
    merged, repairs = _merge_consecutive_assistants(get_messages_as_conversation(db, "s", include_row_ids=True))
    assert repairs == 2
    archive_and_compact(db, "s", merged)


@pytest.mark.parametrize("read_only, indexed", [(True, True), (False, True), (True, False)])
def test_reopened_unmarked_join_is_filtered_before_paging(tmp_path, read_only, indexed):
    path = tmp_path / "state.db"
    writer = StoreHolder(path)
    try:
        _compact_notices(writer)
        # Older writers stored a separate slot for the join, with no visibility metadata.
        writer._execute_write(lambda conn: conn.execute("UPDATE messages SET display_metadata = NULL"))
        if indexed:
            assert not writer._read_one("SELECT 1 FROM messages WHERE display_order IS NULL OR display_identity IS NULL")
        else:
            writer._execute_write(lambda conn: conn.execute("UPDATE messages SET display_order = NULL"))
    finally:
        writer.close()

    db = StoreHolder(path, read_only=read_only)
    try:
        def page(size, cursor=None):
            return get_messages_page(db, "s", include_compacted=True, latest=True, limit=size, before_cursor=cursor)

        rows, more, cursor = page(1)
        assert [row["content"] for row in rows] == ["final"]
        assert [row["content"] for row in page(2)[0]] == _SEED[-2:]
        for _ in _SEED[:-1]:
            assert more and cursor is not None
            previous, more, cursor = page(1, cursor)
            rows = previous + rows
        assert not more
        if indexed:
            assert display_message_count(db, "s") == len(_SEED)
        assert [row["content"] for row in rows] == _SEED
        assert [row["content"] for row in get_messages_as_conversation(db, "s", include_compacted=True)] == _SEED
    finally:
        db.close()


@pytest.mark.parametrize("explicit", [False, True])
def test_second_compaction_only_hides_explicit_model_only(backend, scope_a, explicit):
    db = backend.open(scope_a).holder()
    _compact_notices(db)
    active = get_messages_as_conversation(db, "s", include_row_ids=True)
    active[1]["content"] += " UNIQUE"
    if explicit:
        active[1]["display_metadata"] = {"model_only": True}
    archive_and_compact(db, "s", active)
    expected = _SEED if explicit else [_SEED[0], active[1]["content"], *_SEED[2:]]
    assert display_message_count(db, "s") == len(expected)
    slot, _, _ = get_messages_page(db, "s", include_compacted=True, offset=1, limit=1)
    assert [row["content"] for row in slot] == expected[1:2]
    assert [row["content"] for row in get_messages_as_conversation(db, "s", include_compacted=True)] == expected
    page, _, _ = get_messages_page(db, "s", include_compacted=True, latest=True, limit=2)
    assert [row["content"] for row in page] == expected[-2:]


def test_timeline_jumps_match_display_offsets(backend, scope_a):
    db = backend.open(scope_a).holder()
    _compact_notices(db)
    entries = get_session_timeline(db, "s")["entries"]
    assert [entry["preview"] for entry in entries] == ["first", "next"]
    for entry, offset in zip(entries, (0, 4), strict=True):
        jump = get_session_messages_around(db, "s", entry["row_id"])
        page, _, _ = get_messages_page(db, "s", include_compacted=True, offset=offset, limit=120)
        assert jump["pagination"]["total"] == display_message_count(db, "s") == 6
        assert jump["pagination"]["offset"] == offset
        assert [r["content"] for r in jump["messages"]] == [r["content"] for r in page] == _SEED[offset:]


def test_many_joins_share_page_queries(backend, scope_a):
    db = backend.open(scope_a).holder()
    db._wal_active = False
    create_session(db, "many", source="desktop")
    seed = [dict(role=role, content=f"t{i}", timestamp=100 + i)
            for i, role in enumerate(["user", "assistant", "assistant"] * 40)]
    append_messages_batch(db, "many", seed)
    history = get_messages_as_conversation(db, "many", include_row_ids=True)
    merged, repairs = _merge_consecutive_assistants(history)
    assert repairs == 40
    archive_and_compact(db, "many", merged)
    queries = []
    db._conn.set_trace_callback(queries.append)
    try:
        page, _, _ = get_messages_page(db, "many", include_compacted=True, latest=True, limit=120)
    finally:
        db._conn.set_trace_callback(None)
    assert [r["content"] for r in page] == [r["content"] for r in seed]
    assert len(queries) < 40, len(queries)


def test_latest_window_cost_with_offset_and_join(backend, scope_a):
    db = backend.open(scope_a).holder()
    db._wal_active = False

    def measure(sid, offset):
        ticks = []
        db._conn.set_progress_handler(lambda: ticks.append(1), 100)
        try:
            rows, _, _ = get_messages_page(db, sid, include_compacted=True, latest=True, limit=120,
                                           offset=offset, with_pagination=False)
        finally:
            db._conn.set_progress_handler(None, 0)
        assert len(rows) == 120
        assert rows[-1]["content"] == (f"t{int(sid) - 1}" if offset else "notice")
        return len(ticks)

    before, after = [], []
    for size in (2000, 20000):
        sid = str(size)
        create_session(db, sid, source="desktop")
        rows = [dict(role="assistant" if i % 2 else "user", content=f"t{i}", timestamp=100 + i) for i in range(size)]
        rows.append(dict(role="assistant", content="notice", timestamp=100 + size))
        append_messages_batch(db, sid, rows, chunk_rows=500)
        before.append(measure(sid, 1))
        merged, repairs = _merge_consecutive_assistants(get_messages_as_conversation(db, sid, include_row_ids=True))
        assert repairs == 1
        archive_and_compact(db, sid, merged[-120:])
        after.append(measure(sid, 0))
    assert before[1] < 3 * before[0], before
    assert after[1] < 3 * after[0], after
