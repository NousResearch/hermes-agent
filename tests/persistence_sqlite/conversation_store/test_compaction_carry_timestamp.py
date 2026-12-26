"""One message, one uid: compaction never writes a message twice, and every read shows it once (#155151).

A message's identity is its ``message_uid`` within the session; nothing is matched by content.
"""

import json
from collections import Counter
from pathlib import Path

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.errors import HeldRowRewrittenError
from persistence.sqlite.conversation._store.messages import (
    _display_rows_from_conn,
    append_message,
    archive_and_compact,
    display_message_count,
    get_messages,
    get_messages_as_conversation,
    get_resume_conversations,
    replace_messages,
)
from persistence.sqlite.conversation._store.search import search_messages
from persistence.sqlite.conversation._store.sessions import create_session
from persistence.sqlite.conversation._store.timeline import get_session_timeline
from persistence.sqlite.conversation._store.transcript_paging import get_messages_page

TS = 1727000000.0


def _active(db, sid):
    return db._read_all("SELECT * FROM messages WHERE session_id = ? AND active = 1 ORDER BY id", (sid,))


def test_compaction_writes_each_message_once_by_uid(tmp_path):
    """Writer invariant: a carried copy takes its timestamp only from its own uid's row, and a commit that
    raced a rewrite never leaves two live copies nor republishes the older version over a newer write."""
    db = StoreHolder(Path(tmp_path) / "state.db")
    # Eight identical replies with distinct uids, two in-place compactions carrying timestamp-less dicts.
    create_session(db, "repeat", source="desktop")
    for n in range(8):
        append_message(db, "repeat", "user", f"ask {n}", timestamp=TS + 10 * n)
        append_message(db, "repeat", "assistant", "AlwaysSame", timestamp=TS + 10 * n + 1)
        if n in (3, 7):
            live = [{k: v for k, v in m.items() if k != "timestamp"} for m in get_messages_as_conversation(db, "repeat")]
            archive_and_compact(db, "repeat", [{"role": "user", "content": f"[summary {n}]"}] + live[-6:], tail_count=6)
    stamps, originals = {}, {}
    for row in db._read_all("SELECT message_uid, timestamp FROM messages WHERE session_id = 'repeat' "
                            "AND message_uid IS NOT NULL ORDER BY id"):
        originals.setdefault(row[0], row[1])
        stamps.setdefault(row[0], set()).add(row[1])
    assert all(values == {originals[uid]} for uid, values in stamps.items()), stamps
    replies = [m for m in get_messages(db, "repeat", include_compacted=True) if m["content"] == "AlwaysSame"]
    assert sorted(m["timestamp"] for m in replies) == [TS + 10 * n + 1 for n in range(8)], replies

    # A concurrent active-only rewrite between the snapshot and the commit re-issues the row ids.
    for case, change in [("same", {}), ("same-named", {}), ("api", {"api_content": "newer api"}), ("reasoning", {"reasoning_content": "newer"}),
                         ("kind", {"display_kind": "hidden"}), ("text", {"content": "edited"}),
                         ("named", {"display_metadata": {"model_only": True}}),
                         ("watermark", {"display_metadata": {"model_only": True}})]:
        create_session(db, case, source="desktop")
        for n in range(3):
            append_message(db, case, "user", f"ask {n}", timestamp=TS + 10 * n)
            append_message(db, case, "assistant", f"reply {n}", timestamp=TS + 10 * n + 1)
        held = get_messages_as_conversation(db, case, include_row_ids=True)
        rewrite = [{k: v for k, v in m.items() if k != "_row_id"} for m in held]
        rewrite[-1].update(change)
        replace_messages(db, case, rewrite, active_only=True)
        carry = [{k: v for k, v in m.items() if k != "timestamp"} for m in held[-2:]]
        compact = [{"role": "user", "content": "[summary]"}, *carry]
        if change:  # the newer write wins: the commit refuses (the caller retries), nothing stale lands
            with pytest.raises(HeldRowRewrittenError):
                archive_and_compact(db, case, compact, watermark=max(m["_row_id"] for m in held), tail_count=2,
                                    carried_messages=carry, held_for_cas=held,
                                    covered_ids=[m["_row_id"] for m in held] if case == "named" else None)
            newest = dict(_active(db, case)[-1])
            if "display_metadata" in change:
                newest["display_metadata"] = json.loads(newest["display_metadata"])
                assert "reply 2" not in [m["content"] for m in get_messages(db, case, include_compacted=True)]
            assert all(newest[key] == value for key, value in change.items()), (case, newest)
        else:
            archive_and_compact(db, case, compact, watermark=max(m["_row_id"] for m in held), tail_count=2,
                                carried_messages=carry, held_for_cas=held,
                                covered_ids=[m["_row_id"] for m in held] if case == "same-named" else None)
            expected = {r["message_uid"]: r["timestamp"] for r in held[-2:]}
            assert {r["message_uid"]: r["timestamp"] for r in _active(db, case)
                    if r["message_uid"] in expected} == expected, case
        live = Counter(row["message_uid"] for row in _active(db, case) if row["message_uid"])
        assert {uid: count for uid, count in live.items() if count > 1} == {}, (case, live)

    for reverse in (False, True):
        _assert_rotation(db, reverse)
    _assert_durable_identity(db, tmp_path)
    _assert_reasoning_carry(db, tmp_path)
    _assert_duplicate_replacements(db)
    for sid in ("compact", "replace"):
        create_session(db, sid, source="desktop")
        for n in range(3):
            append_message(db, sid, "user", str(n), timestamp=TS)
            append_message(db, sid, "assistant", "Hello", timestamp=TS)
        messages = get_messages_as_conversation(db, sid)
        if sid == "compact":
            archive_and_compact(db, sid, messages, tail_count=6)
        else:
            replace_messages(db, sid, messages, active_only=True)
        assert len({row["display_order"] for row in _active(db, sid)}) == 6
        assert [m["content"] for m in get_messages(db, sid, include_compacted=True)] == [
            "0", "Hello", "1", "Hello", "2", "Hello"]


def _assert_rotation(db, reverse):
    from persistence.sqlite.conversation._store.compression import publish_compression_child

    parent, child = f"original-{reverse}", f"rotated-{reverse}"
    create_session(db, parent, source="desktop")
    for stamp in (100, 200):
        append_message(db, parent, "assistant", "dup", timestamp=stamp)
    uid = _active(db, parent)[0]["message_uid"]
    handoff = [dict(role="assistant", content="dup", message_uid=uid), dict(role="assistant", content="dup")]
    publish_compression_child(db, parent_session_id=parent, child_session_id=child, source="desktop",
                              messages=handoff[::-1] if reverse else handoff, require_compression_lease=False)
    assert [(r["message_uid"] == uid, r["timestamp"]) for r in _active(db, child)] == (
        [(False, 200), (True, 100)] if reverse else [(True, 100), (False, 200)])
    assert len(get_messages(db, child, include_compacted=True, include_ancestors=True)) == 2


def _assert_undo(db):
    from agent.prompt_builder import format_steer_marker
    from persistence.sqlite.conversation._store.messages import rewind_to_message

    # A steer with the same displayed words and time is not a legacy copy
    # unless compaction actually linked the two rows.
    sid = "undo-steer"
    create_session(db, sid, source="desktop")
    steer = dict(role="user", content="prompt", timestamp=TS, display_kind="steer",
                 api_content=format_steer_marker("dup").lstrip())
    typed = append_message(db, sid, "user", "dup", timestamp=TS)
    append_message(db, sid, **steer)
    archive_and_compact(db, sid, [dict(role="user", content="summary"), dict(steer)], tail_count=0)
    summary, replay = [r["id"] for r in _active(db, sid)]
    independent = append_message(db, sid, **steer)
    rewind_to_message(db, sid, independent)
    assert [r["_row_id"] for r in get_resume_conversations(db, sid)[1]] == [typed, replay, summary]
    rewind_to_message(db, sid, replay)
    assert [r["id"] for r in get_messages(db, sid, include_compacted=True)] == [typed, summary]
    assert [r["_row_id"] for r in get_resume_conversations(db, sid)[1]] == [typed, summary]

    sid = "undo-duplicate"
    create_session(db, sid, source="desktop")
    first, second = [append_message(db, sid, "user", "dup", timestamp=TS) for _ in range(2)]
    rewind_to_message(db, sid, second)
    assert display_message_count(db, sid) == 1
    assert [r["id"] for r in get_messages(db, sid, include_compacted=True)] == [first]
    assert [r["_row_id"] for r in get_resume_conversations(db, sid)[1]] == [first]
    assert [r["_row_id"] for r in get_messages_as_conversation(
        db, sid, include_compacted=True, include_row_ids=True)] == [first]


def _assert_tool_order(folder, indexed):
    db = StoreHolder(folder / f"tools-{indexed}.db")
    sid = "pruned"
    create_session(db, sid, source="desktop")
    tool = dict(message_uid="a" * 32, tool_call_id="call", tool_name="read_file")
    first = append_message(db, sid, "tool", "original", timestamp=100, **tool)
    middle = append_message(db, sid, "user", "middle", timestamp=150)
    db._execute_write(lambda c: c.execute("UPDATE messages SET active=0, compacted=1 WHERE id=?", (first,)))
    append_message(db, sid, "tool", "stub", timestamp=100, **tool)
    last = append_message(db, sid, "tool", "current", timestamp=200, **tool)
    if not indexed:
        db._execute_write(lambda c: c.execute("DROP INDEX IF EXISTS idx_messages_session_any_uid"))
    expected = [(last, 100), (middle, 150)]
    assert [(r["id"], r["timestamp"]) for r in get_messages(db, sid, include_compacted=True)] == expected
    assert [(r["_row_id"], r["timestamp"]) for r in get_resume_conversations(db, sid)[1]] == expected
    db.close()


def _assert_pre_uid(folder):
    from persistence.sqlite.conversation._store.timeline import get_session_messages_around

    path = folder / "pre-uid.db"
    db = StoreHolder(path)
    create_session(db, "old", source="desktop")
    first = append_message(db, "old", "user", "question", timestamp=TS)

    def downgrade(conn):
        for kind, name in conn.execute("SELECT type, name FROM sqlite_master WHERE type IN ('trigger','index') "
                                       "AND tbl_name='messages' AND sql LIKE '%message_uid%'").fetchall():
            conn.execute(f'DROP {kind} "{name}"')
        conn.execute("ALTER TABLE messages DROP COLUMN message_uid")

    db._execute_write(downgrade)
    db.close()
    db = StoreHolder(path, read_only=True)
    try:
        assert [r["row_id"] for r in get_session_timeline(db, "old")["entries"]] == [first]
        assert [r["id"] for r in get_session_messages_around(db, "old", first)["messages"]] == [first]
    finally:
        db.close()


def _assert_durable_identity(db, folder):
    from agent.compaction.conversation_compression_archive import commit_compaction
    from persistence_assembly import open_persistence, profile_scope

    store = open_persistence(profile_scope(home=folder))
    try:
        for role in ("tool", "assistant"):
            sid = "legacy-" + role
            create_session(db, sid, source="desktop")
            old = dict(role=role, content="original", timestamp=TS)
            new = dict(role=role, content="replacement", timestamp=TS)
            if role == "tool":
                old.update(tool_call_id="call-a", tool_name="read_file")
                new.update(tool_call_id="call-b", tool_name="read_file")
            first = append_message(db, sid, **old)
            commit_compaction(None, store, sid, [new], watermark=first, tail_count=0)
            shown = get_messages(db, sid, include_compacted=True)
            assert [r["content"] for r in shown] == ["original", "replacement"]
            assert len({r["message_uid"] for r in shown}) == 2
    finally:
        store.close()

    for named in (True, False):
        sid = f"donors-{named}"
        create_session(db, sid, source="desktop")
        for i in range(2):
            append_message(db, sid, "assistant", f"v{i}", message_uid="a" * 32, timestamp=TS + 10 * i)
        held = get_messages_as_conversation(db, sid, include_row_ids=named)
        for row in held:
            row.pop("timestamp")
        if named:
            held.reverse()
        archive_and_compact(db, sid, held, tail_count=2)
        assert {r["content"]: r["timestamp"] for r in _active(db, sid)} == {"v0": TS, "v1": TS + 10}


def _assert_legacy_anchor(db, folder, steps, backfill):
    from agent.conversation_compression import _ensure_compressed_has_user_turn
    from agent.compaction.conversation_compression_archive import commit_compaction, coverage_for_commit
    from persistence.sqlite._schema import _advance_message_uid_backfill, _delete_meta
    from persistence.sqlite.conversation._store.search import _search_messages_like_fallback
    from persistence_assembly import open_persistence, profile_scope

    def fill(conn):
        _delete_meta(conn, "message_uid_backfill", "message_uid_backfill_id")
        _advance_message_uid_backfill(db, conn.cursor())

    sid = f"legacy-{steps}-{backfill}"
    create_session(db, sid, source="desktop")
    first = append_message(db, sid, "user", "Needle question", timestamp=TS)
    answer = append_message(db, sid, "assistant", "answer", timestamp=TS + 10)
    db._execute_write(lambda c: c.execute("UPDATE messages SET message_uid = NULL WHERE session_id = ?", (sid,)))
    store = open_persistence(profile_scope(home=folder))
    summaries = []
    try:
        for generation, action in enumerate("A" + steps):
            if generation == backfill:
                db._execute_write(fill)
            held = get_messages_as_conversation(db, sid, repair_alternation=True)
            compact = [dict(role="assistant", content=f"summary {generation}", _compressed_summary=True)]
            if action == "A":
                assert _ensure_compressed_has_user_turn(held, compact) == "inserted"
            elif action == "L":  # pre-UID exact display copy
                compact = [dict(role="user", content="Needle question", timestamp=TS)]
            elif action in "CU":  # reloaded UID: C rewinds the old row, U leaves it archived
                compact.insert(0, dict(held[0]))
            if action == "R":
                replace_messages(db, sid, held, active_only=True)
            else:
                covered, unresolved = coverage_for_commit(None, sid, held, persistence=store)
                commit_compaction(None, store, sid, compact, watermark=_active(db, sid)[-1]["id"],
                                  covered_ids=covered, unresolved_held=unresolved, held_for_cas=held, tail_count=0,
                                  carried_messages=compact[:1] if action == "C" else None)
            active = _active(db, sid)
            current = active[0]["id"]
            if action in "ACU":
                summaries.append(active[1]["id"])
            if action == "R" and len(active) > 1:
                summaries[-1] = active[1]["id"]
            expected = [current, answer, *summaries]
            page = get_messages(db, sid, include_compacted=True)
            assert [r["id"] for r in page] == expected, (sid, generation)
            assert [r["_row_id"] for r in get_resume_conversations(db, sid)[1]] == expected, (sid, generation)
            assert display_message_count(db, sid) == len(expected)
            assert [e["row_id"] for e in get_session_timeline(db, sid)["entries"]] == [current]
            for search in (search_messages, _search_messages_like_fallback):
                hits = search(db, "question", session_ids=[sid], limit=10, offset=0, sort="oldest", include_inactive=False,
                              source_filter=None, exclude_sources=None, role_filter=None)
                assert [r["id"] for r in hits] == [current]
            for surface, shown in _surfaces(db, store, sid).items():
                assert shown == [(current, TS, "Needle question")], (surface, sid, generation, shown)
            uid = db._read_one("SELECT message_uid FROM messages WHERE id = ?", (first,))[0]
            assert bool(uid) == (generation >= backfill)
            assert uid != active[0]["message_uid"]
            _assert_pages(db, sid, [(r["id"], r["timestamp"]) for r in page])
    finally:
        store.close()


def _assert_lineage_and_search(db):
    from persistence.sqlite.conversation._store.sessions import end_session
    from persistence.sqlite.conversation._store.search import _search_messages_like_fallback

    create_session(db, "parent", source="desktop")
    parent = append_message(db, "parent", "user", "unrelated", timestamp=TS)
    end_session(db, "parent", "compression")
    create_session(db, "child", source="desktop", parent_session_id="parent")
    ids = [parent] + [append_message(db, "child", "assistant", "equal", timestamp=TS) for _ in range(2)]
    assert [r["_row_id"] for r in get_resume_conversations(db, "child")[1]] == ids
    page = get_messages_page(db, "child", include_compacted=True, include_ancestors=True)[0]
    assert [r["id"] for r in page] == ids

    sid = "sort"
    create_session(db, sid, source="desktop")
    append_message(db, sid, "user", "sortword old", timestamp=TS, message_uid="a" * 32)
    archive_and_compact(db, sid, [dict(role="assistant", content="sortword B", timestamp=TS + 50),
                                  dict(role="user", content="sortword A", timestamp=TS + 100,
                                       message_uid="a" * 32)], tail_count=0)
    b, a = _active(db, sid)
    from gateway.session_local_recovery import _merge_live_in_stored_order
    live, display = get_resume_conversations(db, sid)
    assert [r["_row_id"] for r in display] == [a["id"], b["id"]]
    merged = _merge_live_in_stored_order(display, live)
    assert [(r["_row_id"], r["timestamp"]) for r in merged] == [(b["id"], TS + 50), (a["id"], TS)]
    for search in (search_messages, _search_messages_like_fallback):
        for sort, expected in (("oldest", (a["id"], TS)), ("newest", (b["id"], TS + 50))):
            hits = search(db, "sortword", limit=1, offset=0, sort=sort, session_ids=[sid], include_inactive=False,
                          source_filter=None, exclude_sources=None, role_filter=None)
            assert [(hit["id"], hit["timestamp"]) for hit in hits] == [expected]


def _assert_reasoning_carry(db, folder):
    from agent.compaction.conversation_compression_archive import commit_compaction
    from persistence_assembly import open_persistence, profile_scope

    for sid in ("named-reason", "watermark-reason"):
        create_session(db, sid, source="desktop")
        append_message(db, sid, "user", "first", timestamp=TS)
        rid = append_message(db, sid, "assistant", "ReasonNeedle", reasoning_content="reason", timestamp=TS + 1)
        rows = get_messages_as_conversation(db, sid, include_row_ids=True)
        carry = dict(rows[-1])
        store = open_persistence(profile_scope(home=folder))
        try:
            commit_compaction(None, store, sid, [{"role": "user", "content": "summary"}, carry],
                              watermark=rid, carried_messages=[carry], held_for_cas=rows, tail_count=0,
                              covered_ids=[r["_row_id"] for r in rows] if sid.startswith("named") else None)
        finally:
            store.close()
        assert tuple(db._read_one("SELECT active, compacted FROM messages WHERE id = ?", (rid,))) == (0, 0)
        assert _active(db, sid)[-1]["reasoning_content"] == "reason"
        assert not search_messages(db, "ReasonNeedle", compacted_in_session=sid)


def _assert_duplicate_replacements(db):
    from persistence.sqlite.conversation._store.coverage import refuse_stale_replacements
    for case in ("unchanged", "stale", "sibling"):
        create_session(db, case, source="desktop")
        for text in ("v1", "v2"):
            append_message(db, case, "assistant", text, timestamp=TS, message_uid="d" * 32)
        held = get_messages_as_conversation(db, case, include_row_ids=True)
        if case == "sibling":
            db._execute_write(lambda c: c.execute("UPDATE messages SET active = 0 WHERE id = ?", (held[0]["_row_id"],)))
            append_message(db, case, "assistant", "v1", timestamp=TS, message_uid="d" * 32)
        else:
            new = [{k: v for k, v in row.items() if k != "_row_id"} for row in held]
            if case == "stale":
                new[0]["content"] = "v2"
            replace_messages(db, case, new, active_only=True)
        if case == "sibling":
            with db._read_ctx() as conn:
                refuse_stale_replacements(db, conn, case, held)
            continue
        ids = [row["_row_id"] for row in held]
        opts = dict(watermark=max(ids), held_for_cas=held, covered_ids=ids, tail_count=2)
        if case == "stale":
            with pytest.raises(HeldRowRewrittenError):
                archive_and_compact(db, case, list(map(dict, held)), **opts)
        else:
            archive_and_compact(db, case, list(map(dict, held)), **opts)
        assert [row["content"] for row in _active(db, case)] == [row["content"] for row in new]


def _surfaces(db, store, sid):
    """``{surface: [(row id, timestamp, content)]}`` of the needle rows every display read shows."""
    def needle(rows):
        return [(r.get("id", r.get("_row_id")), r["timestamp"], r["content"]) for r in rows
                if "Needle" in str(r.get("content"))]

    from gateway.session_local_recovery import _live_rows, _merge_live_in_stored_order, display_rows
    from persistence.sqlite.housekeeping._portability import SessionPortability
    page = db._read_retrying_ioerr(lambda conn: [dict(r) for r in _display_rows_from_conn(conn, sid)])
    return {
        "page": needle(get_messages(db, sid, include_compacted=True)),
        "indexed page": needle(page),
        "resume": needle(get_resume_conversations(db, sid)[1]),
        "export": needle([m.as_wire_row() for m in SessionPortability._export_session(db, sid, True).messages]),
        "local merge": needle(_merge_live_in_stored_order(display_rows(store, sid)[1], _live_rows(store, sid))),
    }


def test_every_read_shows_each_uid_once_at_its_first_slot(tmp_path):
    """Read projection: per session, a uid shows once, in its earliest slot, at its earliest timestamp, as its
    live row (else its earliest archived row). Several live rows of one uid all show (a writer bug stays
    visible), a different uid with the same content shows, and nothing stored changes."""
    from persistence_assembly import open_persistence, profile_scope
    folder = Path(tmp_path)
    db = StoreHolder(folder / "state.db")
    _assert_undo(db)
    _assert_pre_uid(folder)
    for indexed in (True, False):
        _assert_tool_order(folder, indexed)
    _assert_lineage_and_search(db)
    for steps in ("LL", "CC", "LCCR", "RCLC", "UCC", "UL", "ULL", "UUL", "ULC", "CUCL"):
        for backfill in (99, 1, 2):
            _assert_legacy_anchor(db, folder, steps, backfill)
    uid, other = "a" * 32, "b" * 32
    # (archived?, timestamp offset, extra) per stored row; expected [(row index shown, timestamp offset)].
    cases = {
        "restamped": ([(True, 0, {}), (False, 10, {})], [(1, 0)]),
        "inverted": ([(True, 0, {}), (False, -50, {})], [(1, -50)]),
        "split_slot": ([(True, 0, {}), (False, 0, {})], [(1, 0)]),
        "archived_only": ([(True, 0, {}), (True, 10, {"content": "Needle retiredword"})], [(0, 0)]),
        "edited": ([(True, 0, {}), (False, 10, {"content": "Needle, edited"})], [(1, 0)]),
        "two_live": ([(False, 0, {}), (False, 10, {})], [(0, 0), (1, 10)]),
        "archived_two_live": ([(True, 0, {}), (False, 10, {}), (False, 20, {})], [(1, 10), (2, 20)]),
        "other_uid": ([(True, 0, {}), (False, 10, {"message_uid": other})], [(0, 0), (1, 10)]),
        "no_uid": ([(True, 0, {}), (False, 0, {})], [(0, 0), (1, 0)]),
        "equal_live": ([(False, 0, {}), (False, 0, {})], [(0, 0), (1, 0)]),
        "equal_other": ([(True, 0, {}), (False, 0, {"message_uid": other})], [(0, 0), (1, 0)]),
        "cursor": ([(False, 0, {"message_uid": "c" * 32}), (True, 0, {"content": "Needle obsolete"}),
                    (False, 0, {"message_uid": other}), (False, 0, {"message_uid": "d" * 32}),
                    (False, 0, {"message_uid": "e" * 32}), (False, 0, {"content": "Needle current"})],
                   [(0, 0), (5, 0), (2, 0), (3, 0), (4, 0)]),
        "shared": ([(False, 0, {"message_uid": x * 32, "role": "user"}) for x in "abc"], [(0, 0), (1, 0), (2, 0)]),
        "prompt": ([(True, 0, {"role": "user"}), (False, 10, {"role": "user"})], [(1, 0)]),
    }
    ids = {}
    for sid, (rows, _expected) in cases.items():
        create_session(db, sid, source="desktop")
        if sid == "archived_two_live":
            original = append_message(db, sid, "assistant", "Needle", message_uid=uid, timestamp=TS)
            archive_and_compact(db, sid, [dict(role="assistant", content="Needle", message_uid=uid,
                                               timestamp=TS + offset) for offset in (10, 20)], tail_count=0)
            ids[sid] = [original, *(row["id"] for row in _active(db, sid))]
            assert [row["display_order"] for row in _active(db, sid)] == ids[sid][1:]
            continue
        ids[sid] = []
        for archived, offset, extra in rows:
            row_id = append_message(db, sid, **({"role": "assistant", "content": "Needle", "timestamp": TS + offset,
                                                 "message_uid": uid} | extra))
            ids[sid].append(row_id)
            if archived:
                db._execute_write(lambda c, row_id=row_id: c.execute(
                    "UPDATE messages SET active = 0, compacted = 1 WHERE id = ?", (row_id,)))
        if sid == "no_uid":
            db._execute_write(lambda c, sid=sid: c.execute(
                "UPDATE messages SET message_uid = NULL, display_order = ? WHERE session_id = ?", (ids[sid][0], sid)))
        if sid == "shared":  # old trigger borrowed another uid's slot
            db._execute_write(lambda c, sid=sid: c.execute(
                "UPDATE messages SET display_order = ? WHERE session_id = ?", (ids[sid][0], sid)))
        if sid == "split_slot":
            db._execute_write(lambda c, sid=sid: c.execute(
                "UPDATE messages SET display_order = id WHERE session_id = ?", (sid,)))
    stored = db._read_all("SELECT id, content, timestamp, active, compacted, message_uid FROM messages ORDER BY id")
    db.close()

    from persistence.sqlite.conversation._store.uid_rows import UID_ROWS_TABLE, backfill_uid_rows, uid_source
    for indexed in ("index", "side table", ""):  # how a uid is looked up; "" is an old read-only db without either
        if indexed != "index":
            import sqlite3
            with sqlite3.connect(folder / "state.db") as conn:
                conn.execute("DROP INDEX IF EXISTS idx_messages_session_any_uid")
                conn.execute(f"DROP TABLE IF EXISTS {UID_ROWS_TABLE}")
        db, store = StoreHolder(folder / "state.db", read_only=not indexed), open_persistence(profile_scope(home=folder))
        if indexed == "side table":  # what the housekeeping tick fills on a store with history
            backfill_uid_rows(db)
            assert UID_ROWS_TABLE in db._read_retrying_ioerr(uid_source)
        if indexed == "index":  # what a fresh store has
            db._execute_write(lambda conn: conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session_any_uid ON messages(session_id, message_uid) "
                "WHERE message_uid IS NOT NULL"))
        try:
            assert not search_messages(db, "retiredword")
            assert [r["id"] for r in search_messages(db, "retiredword", include_inactive=True)] == [ids["archived_only"][1]]
            for sid, (_rows, expected) in cases.items():
                want = [(ids[sid][index], TS + offset) for index, offset in expected]
                for surface, shown in _surfaces(db, store, sid).items():
                    # Undo follows physical live-row order, not the replacement’s archived slot.
                    order = sorted(want) if surface == "local merge" and sid == "cursor" else want
                    assert [(row_id, ts) for row_id, ts, _text in shown] == order, (indexed, sid, surface, shown)
                assert display_message_count(db, sid) == len(want), (indexed, sid)
                timeline = [(e["row_id"], e["timestamp"]) for e in get_session_timeline(db, sid)["entries"]]
                assert timeline == (want if sid in ("prompt", "shared") else []), (indexed, sid, timeline)
                if sid in ("shared", "cursor", "no_uid", "archived_two_live", "equal_live"):
                    _assert_pages(db, sid, want)
                hits = search_messages(db, "Needle", session_ids=[sid])  # one hit per message, before LIMIT
                from persistence.sqlite.conversation._store.search import _search_messages_like_fallback
                fallback = _search_messages_like_fallback(
                    db, "Needle", limit=len(want), offset=0, sort="newest", session_ids=[sid],
                    include_inactive=False, source_filter=None, exclude_sources=None, role_filter=None)
                for found in (hits, fallback):
                    assert sorted(hit["id"] for hit in found) == sorted(i for i, _ in want), (sid, found)
        finally:
            db.close()
            store.close()
    db = StoreHolder(folder / "state.db", read_only=True)
    assert db._read_all("SELECT id, content, timestamp, active, compacted, message_uid FROM messages ORDER BY id") == stored
    assert not search_messages(db, "obsolete", session_ids=["cursor"])
    assert [r["id"] for r in search_messages(db, "obsolete", include_inactive=True)] == [ids["cursor"][1]]
    db.close()
    with sqlite3.connect(folder / "state.db") as conn:
        conn.execute("UPDATE messages SET display_order = NULL, display_identity = NULL")
    db = StoreHolder(folder / "state.db", read_only=True)
    for sid in ("shared", "cursor"):
        _assert_pages(db, sid, [(ids[sid][index], TS + offset) for index, offset in cases[sid][1]])
    db.close()


def _assert_pages(db, sid, want):
    for size in (1, 2):
        seen, cursor = [], None
        for _ in range(len(want)):
            rows, more, cursor = get_messages_page(db, sid, include_compacted=True, latest=True, limit=size,
                                                   before_cursor=cursor)
            seen = [(row["id"], row["timestamp"]) for row in rows] + seen
            if not more:
                break
        assert not more and seen == want, (sid, size, seen)
