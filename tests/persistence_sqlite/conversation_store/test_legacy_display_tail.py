"""Latest-page work on read-only sessions awaiting display backfill (#146561)."""

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import messages
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page
from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY


def _page(db, size, **kwargs):
    return get_messages_page(db, "chat", include_compacted=True, include_ancestors=True,
                             latest=True, limit=size, tool_preview_chars=2048, **kwargs)


def _clear_index(db):
    db._execute_write(lambda c: c.execute("UPDATE messages SET display_order = NULL, display_identity = NULL"))


def test_read_only_latest_page_visits_only_the_visible_tail(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    with StoreHolder(path) as db:
        create_session(db, "chat", source="desktop")
        messages.append_messages_batch(db, "chat", [
            {"role": "assistant", "content": f"message-{i}", "timestamp": 1000 + i} for i in range(400)
        ])
        messages.append_message(db, "chat", "assistant", "hidden",
                                display_metadata={MODEL_ONLY_DISPLAY_METADATA_KEY: True})
        expected = _page(db, 10)
        assert [row["content"] for row in expected[0]] == [f"message-{i}" for i in range(390, 400)]
        older = _page(db, 10, before_cursor=expected[2])
        _clear_index(db)

    visited = []
    visible_check = messages._is_model_only_row

    def count(holder, row):
        visited.append(row["id"])
        return visible_check(holder, row)

    with StoreHolder(path, read_only=True) as db:
        with monkeypatch.context() as patch:
            patch.setattr(messages, "_is_model_only_row", count)
            assert _page(db, 10) == expected
        assert len(visited) <= 12  # ten rows, one hidden row, one lookahead
        assert _page(db, 10, before_cursor=expected[2]) == older
        assert db._read_one("SELECT COUNT(*) FROM messages WHERE display_order IS NULL")[0] == 401


def test_summary_matching_an_older_slot_still_uses_the_first_position(tmp_path):
    path = tmp_path / "state.db"
    with StoreHolder(path) as db:
        create_session(db, "chat", source="desktop")
        for i, text in enumerate(["summary", "first", "second", "summary", "last"]):
            messages.append_message(db, "chat", "assistant", text, timestamp=100 if text == "summary" else 101 + i)
        db._execute_write(lambda c: c.execute(
            "UPDATE messages SET _compressed_summary = 1 WHERE content = 'summary'"))
        _clear_index(db)
    with StoreHolder(path, read_only=True) as db:
        full = messages.get_messages(db, "chat", include_compacted=True)
        assert [row["content"] for row in full] == ["summary", "first", "second", "last"]
        rows, more, cursor = _page(db, 2)
        assert more and cursor and rows == full[-2:]
        assert _page(db, 2, before_cursor=cursor) == (full[:2], False, None)


def test_plain_tool_outputs_do_not_consume_slots_on_either_page(tmp_path):
    path = tmp_path / "state.db"
    with StoreHolder(path) as db:
        create_session(db, "chat", source="desktop")
        messages.append_message(db, "chat", "user", "first")
        messages.append_message(db, "chat", "tool", "older output", tool_name="terminal")
        messages.append_message(db, "chat", "assistant", "second")
        messages.append_message(db, "chat", "tool", "card", tool_name="todo")
        messages.append_message(db, "chat", "tool", "newer output", tool_name="terminal")
        messages.append_message(db, "chat", "assistant", "last")
        _clear_index(db)

    with StoreHolder(path, read_only=True) as db:
        latest, more, cursor = _page(db, 2, omit_tool_outputs=True)
        assert more and cursor
        assert [row["content"] for row in latest] == ["card", "last"]
        older, more, cursor = _page(db, 2, omit_tool_outputs=True, before_cursor=cursor)
        assert [row["content"] for row in older] == ["first", "second"]
        assert not more and cursor is None
        assert [row["content"] for row in _page(db, 2)[0]] == ["newer output", "last"]
