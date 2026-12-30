"""The migration proof's M7 shape (036 port-proof, 7 of 563 sampled sessions of the real snapshot): a compacted session
whose carried tail an older legacy build stored as live copies under the originals' uids, the user copy slotted into its
original (``display_order``), the tool results in their own slots at a later time, one of them carried twice. Main's
uid projection shows each such uid once, as its live row, in its first occurrence's slot (``uid_projection.choose``;
main c428737fbc8, 98451e19046, 89fb4849ebd), so the user row and the tool results stand before the summary on legacy;
the forward showed them hundreds of places later, after it. Legacy's own pin of the rule is
``tests/persistence_sqlite/conversation_store/test_compaction_carry_timestamp.py::test_every_read_shows_each_uid_once_at_its_first_slot``;
this stands in for M7 on the real snapshot. Planted with plain SQL in main's legacy table, migrated by the real stages,
read through both providers."""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import ExitStack, closing

import pytest

from persistence import SessionId
from persistence.conversation.messages import TranscriptRead, TranscriptView
from persistence.sqlite_v2.migrate import _checks, _fwd_plan, _reverse
from persistence.sqlite_v2.migrate._check_sides import Api

from . import conftest

SID = "uid-carry"
AT = 1_760_000_500.0
FILLER = 40
TOOLS = 3


def _plant(conn: sqlite3.Connection) -> None:
    """A turn (question, a call of ``TOOLS`` tools, their results) and ``FILLER`` rows, archived by a compaction; its
    summary; the carried tail as live copies (the question slotted into its original with other display metadata, the
    call equal, each result in its own slot at a later time, two with other content, the last carried twice); four live
    rows after."""
    conn.execute("INSERT INTO sessions (id, source, started_at) VALUES (?, 'cli', ?)", (SID, AT))
    calls = json.dumps([{"id": f"call-{i}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
                        for i in range(TOOLS)])
    # (key, uid, role, content, ts, active, compacted, summary, slot key, tool_call_id, tool_calls, display_metadata)
    rows = [("q", "u-q", "user", "the question", AT, 0, 1, 0, "q", None, None, None),
            ("c", "u-c", "assistant", "", AT + 1, 0, 1, 0, "c", None, calls, None)]
    rows += [(f"t{i}", f"u-t{i}", "tool", f"result {i}", AT + 2 + i, 0, 1, 0, f"t{i}", f"call-{i}", None, None)
             for i in range(TOOLS)]
    rows += [(f"f{i}", f"u-f{i}", ("user", "assistant")[i % 2], f"filler {i}", AT + 10 + i, 0, 1, 0, f"f{i}", None,
              None, None) for i in range(FILLER)]
    last = TOOLS - 1
    rows += [(f"t{last}b", f"u-t{last}", "tool", f"result {last} again", AT + 90, 0, 1, 0, f"t{last}b",
              f"call-{last}", None, None),
             ("s", "u-s", "user", "summary of earlier turns", AT + 100, 1, 0, 1, "s", None, None, None),
             ("q'", "u-q", "user", "the question", AT, 1, 0, 0, "q", None, None, json.dumps({"edited": True})),
             ("c'", "u-c", "assistant", "", AT + 101, 1, 0, 0, "c'", None, calls, None)]
    rows += [(f"t{i}'", f"u-t{i}", "tool", f"result {i}" + (" (kept)" if i else ""), AT + 102 + i, 1, 0, 0, f"t{i}'",
              f"call-{i}", None, None) for i in range(TOOLS)]
    rows += [(f"g{i}", f"u-g{i}", ("user", "assistant")[i % 2], f"later {i}", AT + 110 + i, 1, 0, 0, f"g{i}", None,
              None, None) for i in range(4)]
    ids: dict[str, int] = {}
    for key, uid, role, content, ts, active, compacted, summary, _slot, call_id, tool_calls, meta in rows:
        ids[key] = conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, _compressed_summary,"
            " message_uid, display_identity, display_order, tool_call_id, tool_calls, display_metadata)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)",
            (SID, role, content, ts, active, compacted, summary, uid, f"I-{key}".encode(), call_id, tool_calls,
             meta)).lastrowid
    for key, *rest in rows:
        conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (ids[rest[7]], ids[key]))
    _plant_twice(conn)


TWICE = "uid-twice"
TWICE_CARRIED = 3  # the second tail's question, call and result


def _plant_twice(conn: sqlite3.Connection) -> None:
    """The reverse's M7 shape on the real snapshot (036 port-proof attempt 2: 34 of 128 sessions holding a uid on more
    than one row): a session compacted twice by the same older build, so the first carried tail's copies are archived
    by the second compaction. Each of those copies holds other content than its original, so it is a later occurrence
    main never admits, hidden on sqlite-v2. The second compaction's tail is carried the same way: its originals (a
    question, a call, its result) archived in their own slots, their live copies after the second summary (the
    question slotted into its original, the call with other content); then two live rows."""
    at = AT + 1000
    conn.execute("INSERT INTO sessions (id, source, started_at) VALUES (?, 'cli', ?)", (TWICE, at))
    calls = {n: json.dumps([{"id": f"call-{n}", "type": "function", "function": {"name": "terminal",
                                                                                   "arguments": "{}"}}]) for n in (1, 2)}

    def turn(n: int, ts: float) -> list[tuple]:
        return [(f"q{n}", f"v-q{n}", "user", f"question {n}", ts, None, None, f"q{n}"),
                (f"c{n}", f"v-c{n}", "assistant", "", ts + 1, None, calls[n], f"c{n}"),
                (f"r{n}", f"v-r{n}", "tool", f"result {n}", ts + 2, f"call-{n}", None, f"r{n}")]

    def copies(n: int, ts: float, call: str) -> list[tuple]:
        kept = " (kept)" if n == 1 else ""
        return [(f"q{n}'", f"v-q{n}", "user", f"question {n}{kept}", ts, None, None, f"q{n}"),
                (f"c{n}'", f"v-c{n}", "assistant", call, ts + 1, None, calls[n], f"c{n}'"),
                (f"r{n}'", f"v-r{n}", "tool", f"result {n}" + (" (kept)" if n == 1 else ""), ts + 2, f"call-{n}",
                 None, f"r{n}'")]

    # (key, uid, role, content, ts, tool_call_id, tool_calls, slot key) and the flags each generation ends with
    archived = [*turn(1, at), ("s1", "v-s1", "user", "summary one", at + 10, None, None, "s1"),
                *copies(1, at + 11, "first call (kept)"), *turn(2, at + 20)]
    live = [("s2", "v-s2", "user", "summary two", at + 30, None, None, "s2"), *copies(2, at + 31, "second call (kept)"),
            ("g0", "v-g0", "user", "after", at + 40, None, None, "g0"),
            ("g1", "v-g1", "assistant", "done", at + 41, None, None, "g1")]
    ids: dict[str, int] = {}
    for active, rows in ((0, archived), (1, live)):
        for key, uid, role, content, ts, call_id, tool_calls, _slot in rows:
            ids[key] = conn.execute(
                "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, _compressed_summary,"
                " message_uid, display_identity, display_order, tool_call_id, tool_calls)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
                (TWICE, role, content, ts, active, 1 - active, int(key[0] == "s"), uid, f"I-{key}".encode(), call_id,
                 tool_calls)).lastrowid
    for key, *rest in (*archived, *live):
        conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (ids[rest[6]], ids[key]))
    _plant_carriers(conn)


CARRIERS = "uid-carriers"
CARRIERS_CARRIED = 1  # the question


def _plant_carriers(conn: sqlite3.Connection) -> None:
    """The reverse's M7 shape in 2 of the 3 non-N2 sessions on the real snapshot (036 port-proof attempt 3: sqlite-v2
    shows one live assistant row more, a summary carrier the rebuilt store slotted into another row's slot): a carried
    pair (the question's live copy slotted into its archived original, with other display metadata), then a later live
    summary carrier in its own slot. The live copy is hidden on sqlite-v2 and equals no shown row, so the reverse gave
    its slot to the next live carrier; but the copy is a later occurrence main never admits (``uid_admit_sql``), so
    that slot is no position and the carrier was missing from the rebuilt display. Then two live rows."""
    at = AT + 2000
    conn.execute("INSERT INTO sessions (id, source, started_at) VALUES (?, 'cli', ?)", (CARRIERS, at))
    # (key, uid, role, content, ts, active, summary, slot key, display_metadata)
    rows = [("q", "w-q", "user", "question", at, 0, 0, "q", None),
            ("a", "w-a", "assistant", "answer", at + 1, 0, 0, "a", None),
            ("s1", "w-s1", "user", "summary one", at + 2, 1, 1, "s1", None),
            ("q'", "w-q", "user", "question", at, 1, 0, "q", json.dumps({"edited": True})),
            ("r", "w-r", "assistant", "reply", at + 3, 1, 0, "r", None),
            ("s2", "w-s2", "assistant", "summary two", at + 4, 1, 1, "s2", None),
            ("g0", "w-g0", "assistant", "after", at + 7, 1, 0, "g0", None),
            ("g1", "w-g1", "user", "done", at + 8, 1, 0, "g1", None)]
    ids: dict[str, int] = {}
    for key, uid, role, content, ts, active, summary, _slot, meta in rows:
        ids[key] = conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, _compressed_summary,"
            " message_uid, display_identity, display_order, display_metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)",
            (CARRIERS, role, content, ts, active, 1 - active, summary, uid, f"I-{key}".encode(), meta)).lastrowid
    for key, *rest in rows:
        conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (ids[rest[6]], ids[key]))
    _plant_n2(conn)


N2 = "uid-n2"
N2_CARRIED = 6  # the question, the call, both results, the merged reply, the linked row


def _plant_n2(conn: sqlite3.Connection) -> None:
    """The three kinds of pair the forward left uncarried on the real snapshot (036 port-proof attempt 3, N2: 23
    sessions, 35 messages), counts and kinds only: a pair whose identity differs (the archived question holds a
    ``platform_message_id``, its live copy none), pairs whose other cells differ (two tool results holding a
    ``tool_call_uid`` and a reply holding ``absorbed_message_uids``, their copies none; the direction the measured
    identity pairs have), and a third generation (an archived copy and the live one both linked into the first
    occurrence's slot). Each copy follows its original after the summary, the question's slotted into it, and holds
    other display cells (other content, the question other display metadata), as a copy main shows displaced from
    sqlite-v2's place does; the call's copy is exact. Main shows every one of them as its live copy in its original's slot (``uid_projection.choose``,
    main c428737fbc8; ``slot_sql``, 89fb4849ebd, ab5ae6d899c)."""
    at = AT + 3000
    conn.execute("INSERT INTO sessions (id, source, started_at) VALUES (?, 'cli', ?)", (N2, at))
    calls = json.dumps([{"id": f"call-{k}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
                        for k in "ab"])
    # (key, uid, role, content, ts, active, summary, slot key, tool_call_id, tool_calls, extra cells)
    rows = [("q", "x-q", "user", "question", at, 0, 0, "q", None, None, {"platform_message_id": "101"}),
            ("c", "x-c", "assistant", "", at + 1, 0, 0, "c", None, calls, {}),
            ("ra", "x-ra", "tool", "result a", at + 2, 0, 0, "ra", "call-a", None, {"tool_call_uid": "tcu-a"}),
            ("rb", "x-rb", "tool", "result b", at + 3, 0, 0, "rb", "call-b", None, {"tool_call_uid": "tcu-b"}),
            ("m", "x-m", "assistant", "merged", at + 4, 0, 0, "m", None, None, {"absorbed_message_uids": '["x-o"]'}),
            ("d", "x-d", "user", "linked", at + 5, 0, 0, "d", None, None, {}),
            ("d'", "x-d", "user", "linked", at + 6, 0, 0, "d", None, None, {}),
            *((f"f{i}", f"x-f{i}", ("user", "assistant")[i % 2], f"filler {i}", at + 10 + i, 0, 0, f"f{i}", None,
               None, {}) for i in range(4)),
            ("s", "x-s", "user", "summary", at + 20, 1, 1, "s", None, None, {}),
            ("q'", "x-q", "user", "question", at, 1, 0, "q", None, None, {"display_metadata": '{"edited": true}'}),
            ("c'", "x-c", "assistant", "", at + 22, 1, 0, "c'", None, calls, {}),
            ("ra'", "x-ra", "tool", "result a (kept)", at + 23, 1, 0, "ra'", "call-a", None, {}),
            ("rb'", "x-rb", "tool", "result b (kept)", at + 24, 1, 0, "rb'", "call-b", None, {}),
            ("m'", "x-m", "assistant", "merged (kept)", at + 25, 1, 0, "m'", None, None, {}),
            ("d''", "x-d", "user", "linked (kept)", at + 26, 1, 0, "d", None, None, {}),
            ("g0", "x-g0", "user", "after", at + 30, 1, 0, "g0", None, None, {}),
            ("g1", "x-g1", "assistant", "done", at + 31, 1, 0, "g1", None, None, {})]
    ids: dict[str, int] = {}
    for key, uid, role, content, ts, active, summary, _slot, call_id, tool_calls, extra in rows:
        ids[key] = conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, _compressed_summary,"
            " message_uid, display_identity, display_order, tool_call_id, tool_calls, platform_message_id,"
            " tool_call_uid, absorbed_message_uids, display_metadata)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?)",
            (N2, role, content, ts, active, 1 - active, summary, uid, f"I-{key}".encode(), call_id, tool_calls,
             extra.get("platform_message_id"), extra.get("tool_call_uid"), extra.get("absorbed_message_uids"),
             extra.get("display_metadata"))).lastrowid
    for key, *rest in rows:
        conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (ids[rest[6]], ids[key]))
    _plant_steer(conn)


STEER = "uid-steer"


def _plant_steer(conn: sqlite3.Connection) -> None:
    """port-rev2's shape B on the real snapshot (036 port-proof attempt 4, ``DIAG-REV-B.json``, one session), counts
    and kinds only: an archived row of its own uid in its own slot, and a live ``steer`` row of another uid holding
    the same content at the same time, slotted into it, which main's pick ranks after every other row of the slot (a
    steer row holding the turn's prompt never stands for it: ``display_copy_order_sql``, main 00016e89fa0; ``slot_sql``
    keeps a steer's slot, 89fb4849ebd), so main shows the archived row; then a summary and two live rows."""
    at = AT + 4000
    conn.execute("INSERT INTO sessions (id, source, started_at) VALUES (?, 'cli', ?)", (STEER, at))
    # (key, uid, role, content, ts, active, summary, slot key, display_kind)
    rows = [("q", "y-q", "user", "ask", at, 0, 0, "q", None),
            ("p", "y-p", "user", "process done", at + 1, 0, 0, "p", "process_complete"),
            ("s", "y-s", "user", "summary", at + 2, 1, 1, "s", None),
            ("t", "y-t", "user", "process done", at + 1, 1, 0, "p", "steer"),
            ("g0", "y-g0", "user", "after", at + 3, 1, 0, "g0", None),
            ("g1", "y-g1", "assistant", "done", at + 4, 1, 0, "g1", None)]
    ids: dict[str, int] = {}
    for key, uid, role, content, ts, active, summary, _slot, kind in rows:
        ids[key] = conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, _compressed_summary,"
            " message_uid, display_identity, display_order, display_kind) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)",
            (STEER, role, content, ts, active, 1 - active, summary, uid, f"I-{key}".encode(), kind)).lastrowid
    for key, *rest in rows:
        conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (ids[rest[6]], ids[key]))
    _plant_tools_twice(conn)


TOOLS_TWICE = "uid-tools-twice"
TOOLS_TWICE_CARRIED = 2  # the two results


def _plant_tools_twice(conn: sqlite3.Connection) -> None:
    """The reverse's M7 shape in one session on the real snapshot (036 port-proof attempt 5, ``DIAG-REV-KEYS.json``:
    2 archived tool rows of uids on more than one row show other content), counts and kinds only: two tool results
    carried by two compactions of the older build, each copy linked into its original's slot with other content, the
    archived copy and the live one at the same time. Main shows each live copy in its original's slot
    (``uid_projection.choose``, main c428737fbc8); a tool row of the uid's time archived in an earlier slot would make
    the live one a later copy (``not_a_later_copy_sql``, main c187e96d5ca) and show the original instead."""
    at = AT + 5000
    conn.execute("INSERT INTO sessions (id, source, started_at) VALUES (?, 'cli', ?)", (TOOLS_TWICE, at))
    calls = json.dumps([{"id": f"call-{k}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
                        for k in "ab"])
    # (key, uid, role, content, ts, active, summary, slot key, tool_call_id, tool_calls)
    rows = [("q", "z-q", "user", "question", at, 0, 0, "q", None, None),
            ("c", "z-c", "assistant", "", at + 1, 0, 0, "c", None, calls),
            ("ra", "z-ra", "tool", "result a", at + 2, 0, 0, "ra", "call-a", None),
            ("rb", "z-rb", "tool", "result b", at + 3, 0, 0, "rb", "call-b", None),
            ("s1", "z-s1", "user", "summary one", at + 10, 0, 1, "s1", None, None),
            ("ra'", "z-ra", "tool", "result a (kept)", at + 11, 0, 0, "ra", "call-a", None),
            ("rb'", "z-rb", "tool", "result b (kept)", at + 11, 0, 0, "rb", "call-b", None),
            ("s2", "z-s2", "user", "summary two", at + 20, 1, 1, "s2", None, None),
            ("ra''", "z-ra", "tool", "result a (kept twice)", at + 11, 1, 0, "ra", "call-a", None),
            ("rb''", "z-rb", "tool", "result b (kept twice)", at + 11, 1, 0, "rb", "call-b", None),
            ("g0", "z-g0", "user", "after", at + 30, 1, 0, "g0", None, None),
            ("g1", "z-g1", "assistant", "done", at + 31, 1, 0, "g1", None, None)]
    ids: dict[str, int] = {}
    for key, uid, role, content, ts, active, summary, _slot, call_id, tool_calls in rows:
        ids[key] = conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, _compressed_summary,"
            " message_uid, display_identity, display_order, tool_call_id, tool_calls)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
            (TOOLS_TWICE, role, content, ts, active, 1 - active, summary, uid, f"I-{key}".encode(), call_id,
             tool_calls)).lastrowid
    for key, *rest in rows:
        conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (ids[rest[6]], ids[key]))
    _plant_two_live(conn)


TWO_LIVE = "uid-two-live"


def _plant_two_live(conn: sqlite3.Connection) -> None:
    """The reverse's other M7 shape on the real snapshot (036 port-proof attempt 5, ``DIAG-REV-KEYS.json``: a block of
    archived rows of uids on more than one row placed differently, in a session where a few uids show on more than
    one row), counts and kinds only: a tool result carried by two compactions of the older build into two live rows
    (a writer bug main keeps visible: ``uid_projection.choose`` shows every live row of such a uid at its own place,
    main c428737fbc8), the first linked into its original's slot at the archived copy's time, then filler rows. A
    live tool row in a slot of its own above that archived copy would be a later copy (``not_a_later_copy_sql``, main
    c187e96d5ca), its uid left with one live row, which main paints in the original's slot, before the filler."""
    at = AT + 6000
    conn.execute("INSERT INTO sessions (id, source, started_at) VALUES (?, 'cli', ?)", (TWO_LIVE, at))
    calls = json.dumps([{"id": "call-a", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}])
    # (key, uid, role, content, ts, active, summary, slot key, tool_call_id, tool_calls)
    rows = [("c", "t-c", "assistant", "", at, 0, 0, "c", None, calls),
            ("r", "t-r", "tool", "result", at + 1, 0, 0, "r", "call-a", None),
            ("s1", "t-s1", "user", "summary one", at + 10, 0, 1, "s1", None, None),
            ("r'", "t-r", "tool", "result (kept)", at + 11, 0, 0, "r", "call-a", None),
            *((f"f{i}", f"t-f{i}", ("user", "assistant")[i % 2], f"filler {i}", at + 12 + i, 0, 0, f"f{i}", None,
               None) for i in range(4)),
            ("s2", "t-s2", "user", "summary two", at + 20, 1, 1, "s2", None, None),
            ("r''", "t-r", "tool", "result (kept twice)", at + 11, 1, 0, "r", "call-a", None),
            ("r2", "t-r", "tool", "result (kept, again)", at + 21, 1, 0, "r2", "call-a", None),
            ("g0", "t-g0", "user", "after", at + 30, 1, 0, "g0", None, None),
            ("g1", "t-g1", "assistant", "done", at + 31, 1, 0, "g1", None, None)]
    ids: dict[str, int] = {}
    for key, uid, role, content, ts, active, summary, _slot, call_id, tool_calls in rows:
        ids[key] = conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, _compressed_summary,"
            " message_uid, display_identity, display_order, tool_call_id, tool_calls)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
            (TWO_LIVE, role, content, ts, active, 1 - active, summary, uid, f"I-{key}".encode(), call_id,
             tool_calls)).lastrowid
    for key, *rest in rows:
        conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (ids[rest[6]], ids[key]))
    _plant_replay(conn)


REPLAY = "uid-replay"
#: Display edits over a slot's first row painted with a row of another uid: the base fixture's back-slotted summary
#: carrier (``legacy_rows.DISP``, N2C) and the replay below (N2E).
PLACED = 2


def _plant_replay(conn: sqlite3.Connection) -> None:
    """N2E on the real snapshot (036 port-proof attempt 5: 3 rows in 3 sessions forward), counts and kinds only: an
    archived question forward-linked (its ``display_order`` the later row's id) to a live replay of it under another
    uid, equal in every display cell, written after the summary. Main paints the link's group at its first archived row
    (``slot_sql``, main 89fb4849ebd) and shows the live replay there (``display_copy_order_sql``), its uid; sqlite-v2
    showed the archived row and its uid. Then a live row."""
    at = AT + 7000
    conn.execute("INSERT INTO sessions (id, source, started_at) VALUES (?, 'cli', ?)", (REPLAY, at))
    # (key, uid, role, content, ts, active, summary, slot key)
    rows = [("q", "p-q", "user", "same words", at, 0, 0, "b"),
            ("a", "p-a", "assistant", "reply", at + 1, 0, 0, "a"),
            ("s", "p-s", "user", "summary", at + 2, 1, 1, "s"),
            ("b", "p-b", "user", "same words", at + 3, 1, 0, "b"),
            ("g", "p-g", "assistant", "done", at + 4, 1, 0, "g")]
    ids: dict[str, int] = {}
    for key, uid, role, content, ts, active, summary, _slot in rows:
        ids[key] = conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, _compressed_summary,"
            " message_uid, display_identity, display_order) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
            (REPLAY, role, content, ts, active, 1 - active, summary, uid, f"I-{key}".encode())).lastrowid
    for key, *rest in rows:
        conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (ids[rest[-1]], ids[key]))
    _plant_recarried(conn)


def _plant_rows(conn: sqlite3.Connection, sid: str, at: float, rows: list[tuple]) -> None:
    """``rows`` as ``(key, uid, role, content, ts, active, summary, slot key, tool_call_id, tool_calls)``, archived
    when not live, each ``display_order`` its slot key's row id."""
    conn.execute("INSERT INTO sessions (id, source, started_at) VALUES (?, 'cli', ?)", (sid, at))
    ids: dict[str, int] = {}
    for key, uid, role, content, ts, active, summary, _slot, call_id, tool_calls in rows:
        ids[key] = conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp, active, compacted, _compressed_summary,"
            " message_uid, display_identity, display_order, tool_call_id, tool_calls)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)",
            (sid, role, content, ts, active, 1 - active, summary, uid, f"I-{sid}-{key}".encode(), call_id,
             tool_calls)).lastrowid
    for key, *rest in rows:
        conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (ids[rest[6]], ids[key]))


RECARRIED = "uid-recarried"
#: The display edit over the archived carrier painted with its uid's re-carried row.
RECARRIED_PLACED = 1


def _plant_recarried(conn: sqlite3.Connection) -> None:
    """c7476cde8317 on the real snapshot (036 port-proof attempt 6, ``DIAG-ALLOWED-fwd.json``: the same keys as main's
    display, uid order differing at archived rows of uids on more than one row, tool, assistant and user; M7 passed it
    only by ``_resolved_display``'s reorder), counts and kinds only: an archived summary carrier, an archived turn
    (question, call, result) each with an archived copy linked into its slot, and the carrier carried again by the next
    compaction as a plain row under its uid, linked into the carrier's slot. A carrier is no occurrence of its uid
    (``uid_projection.is_occurrence``), so the re-carried row is the uid's first one; ``slot_sql`` keeps an archived
    occurrence in the slot of a row of its own uid (main 89fb4849ebd) and the newest row wins the slot
    (``display_copy_order_sql``, 00016e89fa0): main shows the re-carried row at the carrier's place, before the turn.
    sqlite-v2 showed it after the turn, at its own place. Then the live summary and a live row."""
    at = AT + 8000
    calls = json.dumps([{"id": "call-k", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}])
    _plant_rows(conn, RECARRIED, at, [
        ("k", "k-s", "user", "summary one", at, 0, 1, "k", None, None),
        ("q", "k-q", "user", "a question", at + 1, 0, 0, "q", None, None),
        ("c", "k-c", "assistant", "", at + 2, 0, 0, "c", None, calls),
        ("r", "k-r", "tool", "a result", at + 3, 0, 0, "r", "call-k", None),
        ("k'", "k-s", "user", "summary one (kept)", at + 4, 0, 0, "k", None, None),
        ("q'", "k-q", "user", "a question", at + 1, 0, 0, "q", None, None),
        ("c'", "k-c", "assistant", "", at + 2, 0, 0, "c", None, calls),
        ("r'", "k-r", "tool", "a result (kept)", at + 3, 0, 0, "r", "call-k", None),
        ("s", "k-s2", "user", "summary two", at + 10, 1, 1, "s", None, None),
        ("g", "k-g", "assistant", "done", at + 11, 1, 0, "g", None, None)])
    _plant_older_carrier(conn)


OLDER_CARRIER = "uid-older-carrier"
#: The same, the next shown row's slot holding an archived carrier back-slotted into it (review port-n4 R1 F1).
OLDER_CARRIER_NEXT = "uid-older-carrier-next"
#: The display edits over the slots main paints with a carrier (N2C): one, and two in ``OLDER_CARRIER_NEXT``.
OLDER_CARRIER_PLACED = 3
TURN_TOOLS = 3


def _plant_older_carrier(conn: sqlite3.Connection) -> None:
    """1165476c4c0a on the real snapshot (036 port-proof attempt 6, ``DIAG-ALLOWED-rev.json``: the rebuilt store's
    display holds sqlite-v2's keys, but a block of archived rows of uids on one row is placed differently, tool,
    assistant and one user row; an N2C session before port-n3), counts and kinds only: a question whose slot two
    summary carriers were back-slotted into, an older archived one and the live one (``slot_sql`` keeps a carrier's
    slot, main 89fb4849ebd; the live row wins it, ``display_copy_order_sql``, 00016e89fa0), then an archived turn (a
    call of ``TURN_TOOLS`` tools, their results, the answer) and the next question. Main hides the older carrier in
    that slot; the reverse linked it to the next shown row of its role, the next question, and main paints a forward
    link's group at its first archived link (89fb4849ebd), so that question stood before the turn. In
    ``OLDER_CARRIER_NEXT`` the answer is an archived carrier back-slotted into the call's slot, which it wins: a link
    to the call would move that slot to the older carrier's place and leave the answer's link behind (review port-n4
    R1 F1)."""
    for sid, at, next_carrier in ((OLDER_CARRIER, AT + 9000, False), (OLDER_CARRIER_NEXT, AT + 9500, True)):
        calls = json.dumps([{"id": f"call-o{i}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
                            for i in range(TURN_TOOLS)])
        _plant_rows(conn, sid, at, [
            ("p", "o-p", "user", "first question", at, 0, 0, "p", None, None),
            ("a", "o-a", "assistant", "first answer", at + 1, 0, 0, "a", None, None),
            ("c1", "o-c1", "user", "summary one", at + 2, 0, 1, "p", None, None),
            ("c", "o-c", "assistant", "", at + 3, 0, 0, "c", None, calls),
            *((f"t{i}", f"o-t{i}", "tool", f"result {i}", at + 4 + i, 0, 0, f"t{i}", f"call-o{i}", None)
              for i in range(TURN_TOOLS)),
            (("b", "o-b", "user", "summary 1b", at + 10, 0, 1, "c", None, None) if next_carrier else
             ("b", "o-b", "assistant", "the answer", at + 10, 0, 0, "b", None, None)),
            ("w", "o-w", "user", "next question", at + 11, 0, 0, "w", None, None),
            ("c2", "o-c2", "user", "summary two", at + 20, 1, 1, "p", None, None),
            ("g", "o-g", "assistant", "done", at + 21, 1, 0, "g", None, None)])
    _plant_restated(conn)


RESTATED = "uid-restated"
#: The second restatement's display metadata (``_plant_restated``).
_SECOND_RESTATEMENT = '{"compaction_inflight_task_restatement": true}'
#: The display edit over the first restatement, painted with the second.
RESTATED_PLACED = 1


def _plant_restated(conn: sqlite3.Connection) -> None:
    """c7476cde8317 on the real snapshot (036 port-loop round 1, ``DIAG-SHAPE-fwd.json``, ``DIAG-SLOT-fwd.json``,
    ``DIAG-ROWS``: one row of a 620-row run, the same keys as main's display, every other row only shifted by it), counts
    and kinds only: a question, archived; the first compaction's in-flight restatement of it under its uid, archived in
    its own slot, then an archived turn; the second compaction's restatement of it, archived, linked into the first's
    slot, its stored identity the first's, its display metadata and platform id other; the turn's answer copied,
    archived. A restatement is no occurrence
    of its uid (``uid_projection.is_occurrence``), so main admits all three rows of the uid; ``slot_sql`` keeps an
    archived row linked into an archived row of its own uid (main 89fb4849ebd) and the newest row wins the slot
    (``display_copy_order_sql``, 00016e89fa0): main shows the second restatement at the first's place, before the turn.
    sqlite-v2 showed it after the turn, at its own place. Then the live summary and a live row."""
    from session_rules.turns import _INFLIGHT_TASK_REPLAY_HEADER, INFLIGHT_TASK_RESTATEMENT

    at = AT + 10000
    task = f"{_INFLIGHT_TASK_REPLAY_HEADER}\n\nthe task"
    calls = json.dumps([{"id": "call-e", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}])
    _plant_rows(conn, RESTATED, at, [
        ("q", "e-q", "user", "the task", at, 0, 0, "q", None, None),
        ("a", "e-a", "assistant", "on it", at + 1, 0, 0, "a", None, None),
        ("k", "e-k", "user", "summary one", at + 2, 0, 1, "k", None, None),
        ("r1", "e-q", "user", task, at + 3, 0, 0, "r1", None, None),
        ("c", "e-c", "assistant", "", at + 4, 0, 0, "c", None, calls),
        ("t", "e-t", "tool", "a result", at + 5, 0, 0, "t", "call-e", None),
        ("b", "e-b", "assistant", "the answer", at + 6, 0, 0, "b", None, None),
        ("r2", "e-q", "user", task, at + 3, 0, 0, "r1", None, None),
        ("b'", "e-b", "assistant", "the answer", at + 6, 0, 0, "b'", None, None),
        ("s", "e-s", "user", "summary two", at + 10, 1, 1, "s", None, None),
        ("g", "e-g", "assistant", "done", at + 11, 1, 0, "g", None, None)])
    first, second = (r[0] for r in conn.execute(
        "SELECT id FROM messages WHERE session_id = ? AND message_uid = 'e-q' AND content != 'the task' ORDER BY id",
        (RESTATED,)))
    conn.execute("UPDATE messages SET display_metadata = ?, platform_message_id = '7' WHERE session_id = ?"
                 " AND message_uid = 'e-q' AND content = 'the task'", (json.dumps({"submission_id": "e1"}), RESTATED))
    conn.execute("UPDATE messages SET display_metadata = ?, platform_message_id = '7' WHERE id = ?",
                 (json.dumps({INFLIGHT_TASK_RESTATEMENT: True, "submission_id": "e1"}), first))
    # The same stored identity as the first: no prune twin (``_fwd_plan._TWINS_SQL``), as on the real snapshot.
    conn.execute("UPDATE messages SET display_metadata = ?, display_identity = (SELECT display_identity FROM messages"
                 " WHERE id = ?) WHERE id = ?", (json.dumps({INFLIGHT_TASK_RESTATEMENT: True}), first, second))
    _plant_absorbed(conn)


ABSORBED_PAIR = "uid-absorbed-pair"
ABSORBED_CARRIER = "uid-absorbed-carrier"
#: The pair's carried copy and the carrier's display edit.
ABSORBED_CARRIED = 2


def _plant_absorbed(conn: sqlite3.Connection) -> None:
    """The 4 absorbed-uids rows on the real snapshot (036 port-proof attempt 7, ``DIAG-ABSORBED-rev.json``: main shows
    1 uid, sqlite-v2 none, both ways), counts and kinds only. ``ABSORBED_PAIR`` (782ee16a642e): an archived answer and
    its live copy after the summary, in its own slot with other content, the copy alone holding an absorbed uid; main
    shows the copy in its original's slot with the copy's cells (``uid_projection.choose``, main c428737fbc8).
    ``ABSORBED_CARRIER`` (the 3 N2C rows): an archived question and answer, then a live summary carrier holding an
    absorbed uid back-slotted into the question's slot, which it wins (``slot_sql``, main 89fb4849ebd;
    ``display_copy_order_sql``, 00016e89fa0), the session's first shown row. Then a live row each."""
    at = AT + 11000
    _plant_rows(conn, ABSORBED_PAIR, at, [
        ("q", "ab-q", "user", "a question", at, 0, 0, "q", None, None),
        ("a", "ab-a", "assistant", "the answer", at + 1, 0, 0, "a", None, None),
        ("s", "ab-s", "user", "summary", at + 2, 1, 1, "s", None, None),
        ("a'", "ab-a", "assistant", "the answer (kept)", at + 3, 1, 0, "a'", None, None),
        ("g", "ab-g", "user", "after", at + 4, 1, 0, "g", None, None)])
    conn.execute("UPDATE messages SET absorbed_message_uids = '[\"ab-x\"]' WHERE session_id = ?"
                 " AND message_uid = 'ab-a' AND active = 1", (ABSORBED_PAIR,))
    at += 500
    _plant_rows(conn, ABSORBED_CARRIER, at, [
        ("q", "ac-q", "user", "a question", at, 0, 0, "q", None, None),
        ("a", "ac-a", "assistant", "the answer", at + 1, 0, 0, "a", None, None),
        ("s", "ac-s", "user", "summary", at + 2, 1, 1, "q", None, None),
        ("g", "ac-g", "assistant", "done", at + 3, 1, 0, "g", None, None)])
    conn.execute("UPDATE messages SET absorbed_message_uids = '[\"ac-q\"]' WHERE session_id = ?"
                 " AND message_uid = 'ac-s'", (ABSORBED_CARRIER,))


#: The shape as planted, then the forms of it review R1 reproduced, each one legacy column changed: an unrelated row
#: without a display identity (the session reads unindexed), the twice-carried result's three rows linked into one
#: slot, a copy whose ``api_content`` or whose owner's ``platform_message_id`` differs, a copy earlier than its owner,
#: (review port-rev2 R1 F1) the carriers session's reply turned a model-only live row, as micro-compaction writes a
#: merged user row, (review port-n2 R1 F1) the uncarried kinds' call copied with other arguments, and (review
#: port-loop R1 F2, F1) the second restatement live, as the latest compaction leaves it, or restated a third time with
#: its cells and another platform id. Every pair is
#: carried and shows as legacy shows it (036 N2 ruling, 2026-12-23); a copy earlier than its owner shows the owner's
#: time on sqlite-v2 where main shows the copy's (a row's time is its entry's, which no display edit carries).
VARIANTS = {
    "planted": None,
    "unindexed": "UPDATE messages SET display_identity = NULL WHERE message_uid = 'u-g1'",
    "linked": "UPDATE messages SET display_order = (SELECT MIN(id) FROM messages WHERE message_uid = 'u-t2')"
              " WHERE message_uid = 'u-t2'",
    "api": "UPDATE messages SET api_content = 'other' WHERE message_uid = 'u-t1' AND active = 1",
    "identity": "UPDATE messages SET platform_message_id = '123' WHERE message_uid = 'u-q' AND active = 0",
    "earlier": "UPDATE messages SET timestamp = timestamp - 200 WHERE message_uid = 'u-t1' AND active = 1",
    "model_only": "UPDATE messages SET role = 'user', display_metadata = '{\"model_only\": true}'"
                  " WHERE message_uid = 'w-r'",
    "calls": "UPDATE messages SET tool_calls = replace(tool_calls, '{}', '{\"x\": 1}')"
             " WHERE message_uid = 'x-c' AND active = 1",
    "restated_live": f"UPDATE messages SET active = 1, compacted = 0 WHERE session_id = '{RESTATED}'"
                     f" AND display_metadata = '{_SECOND_RESTATEMENT}'",
    "restated_third": "INSERT INTO messages (session_id, role, content, timestamp, active, compacted,"
                      " _compressed_summary, message_uid, display_identity, display_order, platform_message_id,"
                      " display_metadata) SELECT session_id, role, content, timestamp, 0, 1, 0, message_uid,"
                      " display_identity, display_order, '9', display_metadata FROM messages"
                      f" WHERE session_id = '{RESTATED}' AND display_metadata = '{_SECOND_RESTATEMENT}'",
}


@pytest.fixture(scope="module", params=sorted(VARIANTS))
def carried(request, tmp_path_factory):
    home = conftest.legacy_home(tmp_path_factory.mktemp(f"uid-carry-{request.param}"))
    with closing(sqlite3.connect(home / "state.db")) as conn:
        _plant(conn)
        if VARIANTS[request.param]:
            conn.execute(VARIANTS[request.param])
        conn.commit()
    return request.param, *conftest.stage(home)


def _display(side, view=TranscriptView.DISPLAY, sid=SID) -> list[tuple]:
    return [(r.message_uid, r.role, r.content, r.timestamp) for r in side.messages.read_transcript(
        SessionId(sid), TranscriptRead(view=view))]


def test_the_carried_tail_shows_where_legacy_shows_it(carried):
    """Red at port-compile b39c6efd: the user row and the tool results stood after the summary on sqlite-v2 (planted);
    the unindexed session showed the archived results (review R1 F1). Red at e5fbaeb2280 on the pairs the forward left
    uncarried (api, earlier, identity, linked)."""
    variant, backup, layout = carried
    with ExitStack() as stack:
        api = Api(backup, layout.staged("state.db"), stack)
        legacy, v2 = _display(api.legacy), _display(api.v2)
        assert [r[0] for r in legacy[:2 + TOOLS]] == ["u-q", "u-c", *(f"u-t{i}" for i in range(TOOLS))]
        if variant == "earlier":                        # main shows the earlier copy's time, sqlite-v2 its owner's
            legacy, v2 = [r[:3] for r in legacy], [r[:3] for r in v2]
        assert v2 == legacy
        assert _display(api.v2, TranscriptView.ACTIVE) == _display(api.legacy, TranscriptView.ACTIVE)


def test_m7_holds(carried):
    """Red at port-compile b39c6efd on every variant (review R1 F1 to F3 at 5ec8c3c21c8)."""
    _variant, backup, layout = carried
    report = _checks.run_checks(backup, layout.staged_dir)
    assert report["all_pass"], json.dumps([c for c in report["checks"] if not c["pass"]], indent=1, default=str)
    with closing(sqlite3.connect(layout.work / "work.db")) as work:
        counts = dict(work.execute("SELECT name, n FROM counts"))
    assert counts["display_carried"] == (2 + TOOLS + TWICE_CARRIED + CARRIERS_CARRIED + N2_CARRIED
                                         + TOOLS_TWICE_CARRIED + PLACED + RECARRIED_PLACED + OLDER_CARRIER_PLACED
                                         + RESTATED_PLACED + ABSORBED_CARRIED)


def test_the_reverse_shows_the_carried_tail_as_the_source(carried, tmp_path):
    """Red at 8a502f71614 on the uncarried pairs (api, earlier, identity): the rebuilt store gave the uid's hidden
    first occurrence another row's slot, so main's read, which admits that occurrence alone (``uid_admit_sql``, main
    c428737fbc8), lost the uid from the display. Red at 43a8fd6a843 on every variant for the twice-compacted session
    (``_plant_twice``): each archived copy of the first tail took the slot of the next shown row of its role, a later
    one, and main's ``slot_sql`` paints a slot at its earliest such link, a row main does not admit, so the second
    tail's question, call and result were missing from the rebuilt display (port-proof attempt 2)."""
    _variant, backup, layout = carried
    v2_dir, target = tmp_path / "v2", tmp_path / "rollback" / "state.db"
    shutil.copytree(layout.staged_dir, v2_dir)
    target.parent.mkdir()
    _reverse.reverse_build(v2_dir, target, now=conftest.NOW, chunk=3)
    report = _checks.run_reverse_checks(v2_dir, target)
    assert report["all_pass"], json.dumps([c for c in report["checks"] if not c["pass"]], indent=1, default=str)
    with ExitStack() as stack:
        source = [r[:3] for r in _display(Api(backup, layout.staged("state.db"), stack).legacy)]
        rebuilt = [r[:3] for r in _display(_checks._Sides(target, v2_dir, stack).api.legacy)]
        shown = [r[:3] for r in _display(Api(backup, layout.staged("state.db"), stack).v2, sid=TWICE)]
        twice = [r[:3] for r in _display(_checks._Sides(target, v2_dir, stack).api.legacy, sid=TWICE)]
        carriers = [r[:3] for r in _display(Api(backup, layout.staged("state.db"), stack).v2, sid=CARRIERS)]
        rebuilt_carriers = [r[:3] for r in _display(_checks._Sides(target, v2_dir, stack).api.legacy, sid=CARRIERS)]
    assert rebuilt == source
    assert twice == shown
    assert rebuilt_carriers == carriers


SESSIONS = (SID, TWICE, CARRIERS, N2, STEER, TOOLS_TWICE, TWO_LIVE, REPLAY, RECARRIED, OLDER_CARRIER, OLDER_CARRIER_NEXT,
            RESTATED, ABSORBED_PAIR, ABSORBED_CARRIER)


def _shown(side, sid: str, variant: str) -> list[dict]:
    """A display read row by row, every wire cell but the row's id and session (and, for the ``earlier`` variant's
    planted session, its time: ``VARIANTS``)."""
    drop = {"id", "session_id"} | ({"timestamp"} if variant == "earlier" and sid == SID else set())
    return [{k: v for k, v in r.as_wire_row().items() if k not in drop}
            for r in side.messages.read_transcript(SessionId(sid), TranscriptRead(view=TranscriptView.DISPLAY))]


def test_every_planted_session_shows_as_main_shows_it(carried):
    """The supervisor's N2 ruling (2026-12-23 20:42, Jonny's parity rule): sqlite-v2's display equals main's legacy
    display cell for cell, each carried pair as its live copy in its original's slot with the copy's own identity and
    cells. Red at e5fbaeb2280: the three kinds of ``_plant_n2`` stood after the summary, a carried pair's
    ``absorbed_message_uids`` read the live-carry marker, and a carried tool result with other content lost its
    ``tool_call_id``."""
    variant, backup, layout = carried
    with ExitStack() as stack:
        api = Api(backup, layout.staged("state.db"), stack)
        for sid in SESSIONS:
            assert _shown(api.v2, sid, variant) == _shown(api.legacy, sid, variant), sid


def test_the_reverse_rebuilds_every_planted_session(carried, tmp_path):
    """The same back: main's legacy display of the rebuilt store equals sqlite-v2's display of the store it was
    rebuilt from and main's display of the source, cell for cell. Red at e5fbaeb2280 on the three kinds: the rebuilt
    store shows main's layout, sqlite-v2 showed the copies after the summary. Red at c3557848308 on shape B
    (``_plant_steer``): the hidden steer row was linked to the next shown row, where main paints it at its own place."""
    variant, backup, layout = carried
    v2_dir, target = tmp_path / "v2", tmp_path / "rollback" / "state.db"
    shutil.copytree(layout.staged_dir, v2_dir)
    target.parent.mkdir()
    _reverse.reverse_build(v2_dir, target, now=conftest.NOW, chunk=3)
    with ExitStack() as stack:
        source = Api(backup, layout.staged("state.db"), stack)
        rebuilt = _checks._Sides(target, v2_dir, stack).api.legacy
        for sid in SESSIONS:
            assert _shown(rebuilt, sid, variant) == _shown(source.v2, sid, variant), sid
            assert _shown(rebuilt, sid, variant) == _shown(source.legacy, sid, variant), sid


def test_m7_refuses_a_pair_shown_at_its_copys_place(tmp_path, monkeypatch):
    """M7 holds no N2 allowance in either direction: with the forward carrying no pair (the layout before the ruling),
    the display check refuses the planted sessions instead of accepting each copy at its own place."""
    monkeypatch.setattr(_fwd_plan, "carry_owner", lambda *_a, **_k: None)
    home = conftest.legacy_home(tmp_path)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        _plant(conn)
        conn.commit()
    backup, layout = conftest.stage(home)
    v2_dir, target = tmp_path / "v2", tmp_path / "rollback" / "state.db"
    shutil.copytree(layout.staged_dir, v2_dir)
    target.parent.mkdir()
    _reverse.reverse_build(v2_dir, target, now=conftest.NOW, chunk=3)
    for report in (_checks.run_checks(backup, layout.staged_dir), _checks.run_reverse_checks(v2_dir, target)):
        m7 = next(c for c in report["checks"] if c["name"] == "M7")
        assert not m7["pass"] and f"{N2}:display" in m7["examples"], json.dumps(m7, default=str)


def test_m7_refuses_a_display_in_another_order(tmp_path, monkeypatch):
    """M7 resolves no order: with the forward painting no slot with another row (the layout before 036 port-n4 for
    the re-carried carrier), the display check refuses that session forward instead of reordering legacy's list to
    sqlite-v2's (c7476cde8317 passed attempt 6 that way)."""
    monkeypatch.setattr(_fwd_plan, "_placed", lambda *_a, **_k: [])
    home = conftest.legacy_home(tmp_path)
    with closing(sqlite3.connect(home / "state.db")) as conn:
        _plant(conn)
        conn.commit()
    backup, layout = conftest.stage(home)
    m7 = next(c for c in _checks.run_checks(backup, layout.staged_dir)["checks"] if c["name"] == "M7")
    assert not m7["pass"] and f"{RECARRIED}:display" in m7["examples"], json.dumps(m7, default=str)


def test_m7_reads_every_session_holding_a_uid_on_two_rows(carried, tmp_path, monkeypatch):
    """Root's Q2 ruling (port-rev): above the full-read size M7 reads, beside its sample, every session holding a uid on
    more than one row, forward and reverse, so the migration refuses this shape by itself; the proof's 34 reverse
    mismatches lay in that set, 26 of them outside the sample. With the random, compacted and rewound picks empty both
    planted sessions are still read."""
    for name in ("_TRANSCRIPT_SAMPLE", "_SAMPLE_RANDOM", "_SAMPLE_COMPACTED", "_SAMPLE_REWOUND"):
        monkeypatch.setattr(_checks, name, 0)
    _variant, backup, layout = carried
    v2_dir, target = tmp_path / "v2", tmp_path / "rollback" / "state.db"
    shutil.copytree(layout.staged_dir, v2_dir)
    target.parent.mkdir()
    _reverse.reverse_build(v2_dir, target, now=conftest.NOW, chunk=3)
    with ExitStack() as stack:
        for sides in (_checks._Sides(backup, layout.staged_dir, stack), _checks._Sides(target, v2_dir, stack)):
            assert {SID, TWICE} <= {seg for _sid, segments in _checks._sample(sides) for seg in segments}
    for report in (_checks.run_checks(backup, layout.staged_dir), _checks.run_reverse_checks(v2_dir, target)):
        assert report["all_pass"], json.dumps([c for c in report["checks"] if not c["pass"]], indent=1, default=str)
