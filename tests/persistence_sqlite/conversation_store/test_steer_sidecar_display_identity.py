"""A steer row whose content holds the turn's prompt is its own message in the display fold.

Rows written while the current-turn anchor sat on a steer (#132165) carry the opening prompt and its timestamp in
``content`` and the steer marker only in the ``api_content`` sidecar. Role, content and timestamp then match the
prompt row (and every other such steer of that turn), so the display identity took them for compaction copies of
one message. Such a row is keyed on its steer text; every other row keeps the identity it always had.
"""

from pathlib import Path

import pytest

from agent.prompt_builder import format_steer_marker
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import (
    append_message,
    archive_and_compact,
    display_message_count,
    get_messages,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session

_CALLS = [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a\"}"}}]
_MARKER = format_steer_marker("keep going").lstrip()

# Stored display identities, recorded before steer rows were keyed on their sidecar. A stored identity outlives
# the build that wrote it: a row that hashed differently now would split from its earlier compaction copies.
_UNCHANGED = [
    (dict(role="user", content="hello", timestamp=100.0),
     "60c037aad0a72ec08a13bfa7807945f6260ab7442c68763a1f734c188e65aac4"),
    (dict(role="user", content=_MARKER, display_kind="steer", timestamp=101.0),
     "0573e8818e23b8eabce031e15c43cd143fd426ea24ca4bc4a222f4dfd9faa02c"),
    (dict(role="user", content=_MARKER, api_content=_MARKER, display_kind="steer", timestamp=102.0),
     "f5326aa00da0da4f364cbcda0384a60ddd643688bc001db23d1c35a19f71df66"),
    (dict(role="user", content="prompt", api_content=_MARKER, timestamp=103.0),  # not a steer row
     "4aaa0e8e2b0d7a187b39fab68c16c720d3373fe98a155520ab5758146bbfbc84"),
    (dict(role="user", content="prompt", api_content="prompt\n[ctx]", display_kind="steer", timestamp=104.0),
     "d07170fdf1395ef57ffc1492bfb98a59ff9adeae0bc370d4ca3492aec5061b88"),
    (dict(role="assistant", content="ok", timestamp=105.0),
     "2caeda72fddd84453b34064b79c82c0f2f734d1214801615e3bb23306c744848"),
    (dict(role="assistant", content="", tool_calls=_CALLS, timestamp=106.0),
     "ddc3052bc2ccf1c323b5133cb24829b0a3db2c2cdf0c221d8b72f6cf86414742"),
    (dict(role="tool", content="file body", tool_call_id="call_1", tool_name="read_file", timestamp=107.0),
     "a344b79fbe0d56f345cfbaca62c85a2bd50531309cb14205c7ebd6f4a1a5dc5d"),
    (dict(role="user", content=[{"type": "text", "text": "parts"}], timestamp=108.0),
     "83ec1d3794399f207f30b7034d7f8e5b8a7eb5b3c41bde59960aa9410db1a9bb"),
]


@pytest.fixture
def db(tmp_path):
    holder = StoreHolder(Path(tmp_path) / "state.db")
    yield holder
    holder.close()


def _stored(db, row_id):
    return db._conn.execute(
        "SELECT display_identity, display_order FROM messages WHERE id = ?", (row_id,)).fetchone()


def test_every_row_but_an_overwritten_steer_keeps_its_display_identity(db):
    create_session(db, "s", source="cli")
    ids = [append_message(db, "s", **fields) for fields, _ in _UNCHANGED]
    assert [_stored(db, row_id)[0].hex() for row_id in ids] == [digest for _, digest in _UNCHANGED]


def test_an_overwritten_steer_is_keyed_on_its_steer_text(db):
    create_session(db, "s", source="cli")
    prompt = append_message(db, "s", "user", "prompt", timestamp=109.0)
    steers = [append_message(db, "s", "user", "prompt", api_content=format_steer_marker(text).lstrip(),
                             display_kind="steer", timestamp=109.0) for text in ("keep going", "still there?")]
    typed = append_message(db, "s", "user", "keep going", timestamp=109.0)

    identities = [_stored(db, row_id)[0] for row_id in (prompt, *steers)]
    assert len(set(identities)) == 3
    assert _stored(db, steers[0])[0] == _stored(db, typed)[0]  # the words it shows, at its time
    assert [_stored(db, row_id)[1] for row_id in (prompt, *steers)] == [prompt, *steers]


def _steers_after_a_mid_turn_compaction(db, sid):
    """The prompt archived by a mid-turn compaction, then two steers written with its text and time."""
    create_session(db, sid, source="desktop")
    append_message(db, sid, "user", "run it", timestamp=500.0)
    archive_and_compact(db, sid, [{"role": "user", "content": "[summary]"},
                                  {"role": "assistant", "content": "working", "timestamp": 501.0}], tail_count=0)
    for text in ("are we still working?", "hello, anyone there?"):
        append_message(db, sid, "assistant", f"tool step before {text}", timestamp=502.0)
        append_message(db, sid, "user", "run it", api_content=format_steer_marker(text).lstrip(),
                       display_kind="steer", timestamp=500.0)


def _shown_users(rows):
    return [row["content"] if row.get("display_kind") != "steer" else row["api_content"].split("\n")[1]
            for row in rows if row["role"] == "user" and not str(row["content"]).startswith("[summary")]


def _as_the_old_build_stored_it(db, sid):
    """Rows written before the steer sidecar was keyed: every steer row holding the prompt (a removed copy too)
    carries the prompt row's display identity and slot."""
    def rewrite(conn):
        (identity, order), = conn.execute(
            "SELECT display_identity, display_order FROM messages WHERE session_id = ? AND role = 'user' "
            "AND content = 'run it' ORDER BY id LIMIT 1", (sid,)).fetchall()
        conn.execute("UPDATE messages SET display_identity = ?, display_order = ? WHERE session_id = ? "
                     "AND display_kind = 'steer'", (identity, order, sid))
    db._execute_write(rewrite)


def _compact_keeping_the_last_steer(db, sid, summary):
    """A compaction whose protected tail carries the newest steer: its original is removed, a copy written."""
    live = get_messages_as_conversation(db, sid)
    archive_and_compact(db, sid, [{"role": "user", "content": summary}, *live[-1:]], tail_count=1)


_TYPED = ["run it", "are we still working?", "hello, anyone there?"]


def test_a_removed_copy_stored_under_the_old_identity_hides_no_other_message(db):
    """A removed row is read by its stored identity. One the old build stored holds the prompt's identity, so
    trusting it would hide the prompt, which the old build showed: a removed steer row is keyed again."""
    _steers_after_a_mid_turn_compaction(db, "old")
    _compact_keeping_the_last_steer(db, "old", "[summary 2]")
    _as_the_old_build_stored_it(db, "old")
    assert db._conn.execute("SELECT COUNT(*) FROM messages WHERE session_id = 'old' AND display_kind = 'steer' "
                            "AND active = 0 AND compacted = 0").fetchone()[0] == 1

    assert _shown_users(get_messages_as_conversation(db, "old", include_compacted=True)) == _TYPED


def test_a_compaction_rekeys_every_row_stored_under_the_old_identity(db):
    """The next compaction re-folds the session, its removed steer rows too: every display read agrees again."""
    _steers_after_a_mid_turn_compaction(db, "old")
    _compact_keeping_the_last_steer(db, "old", "[summary 2]")
    _as_the_old_build_stored_it(db, "old")

    _compact_keeping_the_last_steer(db, "old", "[summary 3]")

    by_sidecar = {}
    for api_content, identity in db._conn.execute(
            "SELECT api_content, display_identity FROM messages WHERE session_id = 'old' AND display_kind = 'steer'"):
        by_sidecar.setdefault(api_content, set()).add(identity)
    prompt_identity = db._conn.execute("SELECT display_identity FROM messages WHERE session_id = 'old' "
                                       "AND display_kind IS NULL AND content = 'run it'").fetchone()[0]
    assert sorted(len(identities) for identities in by_sidecar.values()) == [1, 1]
    assert prompt_identity not in set().union(*by_sidecar.values())
    display = get_messages_as_conversation(db, "old", include_compacted=True)
    assert _shown_users(display) == _shown_users(get_messages(db, "old", include_compacted=True)) == _TYPED
    assert display_message_count(db, "old") == len(display)


@pytest.mark.parametrize("overwritten", [False, True], ids=["marker-in-content", "marker-in-sidecar"])
def test_a_rewound_steer_hides_its_archived_copy_and_nothing_else(db, overwritten):
    """A removed row hides the older copies of its message. A steer row is keyed again from its body, which the
    removed-row read carries for it: no message uid ties this copy to its archived original, only the key."""
    from session_rules.turns import steer_display_text
    from persistence.sqlite.conversation._store.messages import rewind_to_message

    steer = (dict(role="user", content="run it", api_content=_MARKER, display_kind="steer", timestamp=500.0)
             if overwritten else dict(role="user", content=_MARKER, display_kind="steer", timestamp=502.0))
    create_session(db, "rw", source="desktop")
    append_message(db, "rw", "user", "run it", timestamp=500.0)
    append_message(db, "rw", **steer)
    archive_and_compact(db, "rw", [{"role": "user", "content": "[summary]"}, dict(steer)], tail_count=0)
    rewind_to_message(db, "rw", get_messages(db, "rw")[-1]["id"])

    shown = get_messages_as_conversation(db, "rw", include_compacted=True)
    assert [steer_display_text(row) if row.get("display_kind") == "steer" else row["content"]
            for row in shown if row["role"] == "user"] == ["run it", "[summary]"]


@pytest.mark.parametrize("stored", ["display-index", "no-display-index", "old-display-index"])
def test_the_timeline_lists_the_request_once_and_no_steer_row_holding_it(db, stored):
    """The timeline never loads the sidecar payload, so a steer row holding the prompt shows no words there: it is
    no entry and never stands for the prompt, which the timeline groups by the stored slot, or by the key in SQL
    while a row has none (a legacy store). A row stored before its sidecar was keyed shares the prompt's slot."""
    from persistence.sqlite.conversation._store.timeline import get_session_timeline

    _steers_after_a_mid_turn_compaction(db, "tl")
    if stored == "no-display-index":
        db._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET display_identity = NULL, display_order = NULL WHERE session_id = 'tl'"))
    elif stored == "old-display-index":
        _as_the_old_build_stored_it(db, "tl")

    previews = [entry["preview"] for entry in get_session_timeline(db, "tl")["entries"]]
    assert [text for text in previews if not text.startswith("[summary")] == ["run it"]


def test_a_slot_shared_under_the_old_identity_shows_the_request_not_a_steer(db):
    """Until its next compaction, a session the old build stored keeps its steer rows in the request's display
    slot. The page shows one row per slot: the request, as it did before a steer row showed its own words, and
    the row the timeline lists for it, so a jump from the timeline lands on the page."""
    from persistence.sqlite.conversation._store.timeline import get_session_messages_around, get_session_timeline

    _steers_after_a_mid_turn_compaction(db, "old")
    _as_the_old_build_stored_it(db, "old")

    page = get_messages(db, "old", include_compacted=True)
    assert _shown_users(page) == ["run it"]
    (listed,) = [entry["row_id"] for entry in get_session_timeline(db, "old")["entries"] if entry["preview"] == "run it"]
    assert listed in [row["id"] for row in page]
    jump = get_session_messages_around(db, "old", listed)
    assert jump is not None and jump["messages"][0]["id"] == listed


def test_a_read_only_legacy_store_shows_each_steer_once(tmp_path):
    """A store that cannot write display identities folds its page from the key alone (the legacy page)."""
    path = Path(tmp_path) / "legacy.db"
    with StoreHolder(path) as db:
        _steers_after_a_mid_turn_compaction(db, "lg")
        db._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET display_identity = NULL, display_order = NULL WHERE session_id = 'lg'"))
    with StoreHolder(path, read_only=True) as db:
        assert _shown_users(get_messages(db, "lg", include_compacted=True)) == _TYPED
