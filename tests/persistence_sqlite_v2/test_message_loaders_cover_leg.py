"""The cover leg of the row loaders.

- O14 ``message_storage_state``, O16 ``read_around``: the entry and page loaders (``_messages_rows``) sent every cover
  entry of the session with every read; they now send the covers that can hide one of the rows read (and the
  session's prune rewrites only for the ALL pages that place twins). The equivalence tests run the statement as it
  was (the leg unfiltered) beside the statement as it is, on stores built entry by entry with every cover shape the
  table's CHECKs allow (nested, touching, overlapping, covering non-message entries, covers below their target),
  for the id, seq and page reads with every parameter the callers pass.
- O18 ``assert_resume_safe``: the resume count (``messages.count.view``) of a session in which nothing hides for the
  view (the ALL view; the resume and active views with no hiding entry) counts the session's rows directly
  instead of building its cover list and visible ranges; compared with the ranges count on the same stores for every
  view, bound and cap, and pinned by its VM steps.
"""

from __future__ import annotations

import json
import random
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote

import pytest

import persistence_assembly
from persistence.sqlite_v2._backend import SQLiteV2Backend
from persistence.sqlite_v2.conversation import _messages_reads as reads_mod
from persistence.sqlite_v2.conversation import _messages_rows as rows_mod
from persistence.sqlite_v2.conversation._messages_rows import (
    SEQ_MAX, assemble, load_ids, load_page, load_seqs, twin_positions,
)

PRINCIPAL = "uid:501"
_MSG_KINDS = ("message", "observation", "compaction")


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Any]:
    home = tmp_path / "home"
    home.mkdir()
    scope = persistence_assembly.profile_scope(home=home)
    backend = SQLiteV2Backend({scope.hermes_home_key: home / "state.db"})
    handle = backend.open(scope)
    handle.ready()
    try:
        yield handle
    finally:
        backend.close()


def reader(store: Any) -> sqlite3.Connection:
    """A plain read connection on the store's files, attached as the holder's readers attach them."""
    paths = store.holder().paths
    conn = sqlite3.connect(f"file:{quote(str(paths['state']))}?mode=ro", uri=True, isolation_level=None)
    for key, schema in (("projections", "pj"), ("payloads", "pl")):
        conn.execute(f"ATTACH DATABASE ? AS {schema}", (f"file:{quote(str(paths[key]))}?mode=ro",))
    return conn


def _part(conn: Any, mid: int, ordinal: int, body: str, audience: str = "all") -> None:
    conn.execute("INSERT INTO parts(message_id, ordinal, kind, format, audience, body) VALUES (?, ?, 'text', 'plain', ?, ?)",
                 (mid, ordinal, audience, body))


def build_random(store: Any, sid: str, rng: random.Random, n: int) -> None:
    """One session of ``n`` entries drawn at random, each appended at the next seq: transcript rows (messages,
    observations, compaction rows that also cover), prune, rewind and redaction entries, and edits of every op over
    earlier transcript rows. Cover ranges are drawn over any earlier seqs, so nested, touching, overlapping and
    repeated covers, and covers over non-message entries, all occur."""
    now = time.time()

    def write(conn: Any) -> None:
        conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES (?, 'person', 0)", (PRINCIPAL,))
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?, ?, 'cli', ?)",
                     (sid, PRINCIPAL, now))
        rows: list[int] = []                                   # seqs of transcript rows
        for seq in range(1, n + 1):
            roll = rng.random()
            span = None
            if seq > 2 and roll < 0.32:
                lo = rng.randint(1, seq - 1)
                hi = min(seq - 1, lo + rng.choice((0, 0, 1, 2, 4, 9, 30)))
                span = (lo, hi)
            if span and roll < 0.06:
                kind, role, op = "compaction", "user", None
            elif span and roll < 0.10:
                kind, role, op = "prune", None, None
            elif span and roll < 0.15:
                kind, role, op = "rewind", None, None
            elif rows and roll < 0.32:
                kind, role = "edit", None
                op = rng.choice(("content", "api_content", "display", "deactivate", "deactivate", "prune_rewrite",
                                 "prune_rewrite", "recount"))
                target = rng.choice(rows)
                span = None if op == "recount" else (target, target)
            elif roll < 0.34:
                kind, role, op, span = "redaction", None, None, None
            elif roll < 0.40:
                kind, role, op, span = "observation", "system", None, None
            else:
                kind, role, op, span = "message", rng.choice(("user", "assistant", "tool")), None, None
            mid = conn.execute(
                "INSERT INTO messages(session_id, seq, kind, role, created_at, from_seq, to_seq, edit_op) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) RETURNING id",
                (sid, seq, kind, role, now + seq, span[0] if span else None, span[1] if span else None, op),
            ).fetchone()[0]
            if kind in _MSG_KINDS:
                rows.append(seq)
                _part(conn, mid, 4, f"{sid} body {seq}", "model" if rng.random() < 0.1 else "all")
            elif kind == "edit" and op in ("content", "api_content", "display", "prune_rewrite"):
                _part(conn, mid, 4, f"{sid} {op} {seq}")
    store.holder().write(write)


# The cover leg and the edit gate as 4786d64565b had them, verbatim: every cover of the session, off ``cov``.
_BASE_LEG = """SELECT 'c', c.seq, c.id, c.kind, NULL, NULL, NULL, NULL, NULL, c.edit_op, c.from_seq, c.to_seq,
       NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL
FROM cov c"""
_BASE_GATE = "FROM (SELECT 1 WHERE EXISTS (SELECT 1 FROM cov eg WHERE eg.kind = 'edit')) eg1"
# ``hid``'s view gate is checked by the _messages_reads statements' own tests (the head is shared); here it is undone
# with the leg, so the page statements compare against 4786d64565b's text whole.


def _old(sql: str) -> str:
    """The statement as it was before pp-b2 (at 4786d64565b): the cover leg sends every cover of the session."""
    gate = f"FROM (SELECT 1 WHERE {rows_mod._EDIT_GATE}) eg1"
    assert sql.count(rows_mod._COVER_LEG) == 1 and sql.count(gate) == 1
    return _old_head(sql.replace(rows_mod._COVER_LEG, _BASE_LEG).replace(gate, _BASE_GATE))


def _old_head(sql: str) -> str:
    """``sql`` with the shared head's ``hid`` as 4786d64565b had it (no ALL-view term)."""
    hid = "FROM cov WHERE :view != 'all' AND from_seq IS NOT NULL"
    assert sql.count(hid) == 1
    return sql.replace(hid, "FROM cov WHERE from_seq IS NOT NULL")


def _key(row: Any) -> tuple:
    return (row.id, row.seq, row.kind, row.visibility, row.revision, sorted(row.cells.items(), key=repr),
            [_key(t) for t in row.twins], row.reactions, row.content_bytes, row.content_chars)


def _covers(raw: list[tuple]) -> list[tuple]:
    return sorted(tuple(r) for r in raw if r[0] == "c")


def _rest(raw: list[tuple]) -> list[tuple]:
    return sorted((tuple(r) for r in raw if r[0] != "c"), key=repr)


def _compare(conn: Any, sid: str, sql: str, params: dict, view: str, twins: bool) -> None:
    new_raw = conn.execute(sql, params).fetchall()
    old_raw = conn.execute(_old(sql), params).fetchall()
    assert _rest(new_raw) == _rest(old_raw)                   # the row, edit and reaction legs are untouched
    assert set(_covers(new_raw)) <= set(_covers(old_raw))     # the cover leg only drops covers
    new_rows, new_cov = assemble(sid, new_raw, view=view)
    old_rows, old_cov = assemble(sid, old_raw, view=view)
    assert [_key(r) for r in new_rows] == [_key(r) for r in old_rows]
    if twins:
        assert twin_positions(new_cov) == twin_positions(old_cov)


def _page_params(sid: str, rng: random.Random, ids: list[int], n: int) -> dict:
    cursor = rng.choice([0, 0, 0, *ids[:5], max(ids) + 1000]) if ids else 0
    return {"sid": sid, "view": rng.choice(("all", "active", "display", "resume")),
            "after": rng.choice((0, 0, rng.randint(0, n))), "before": rng.choice((SEQ_MAX, rng.randint(1, n + 1))),
            "limit": rng.choice((-1, -1, 0, 1, 3, 7, 64)), "offset": rng.choice((0, 0, 1, 3)),
            "full": rng.choice((0, 1)), "cursor_id": cursor, "cursor_pos": rng.choice((SEQ_MAX, rng.randint(1, 10**6))),
            "id_max": SEQ_MAX, "role": rng.choice((None, None, "user", "tool")), "twins": rng.choice((0, 1))}


@pytest.mark.parametrize("seed", range(12))
def test_the_narrowed_cover_leg_assembles_the_same_rows_as_the_whole_leg(store: Any, seed: int):
    rng = random.Random(seed)
    n = rng.choice((12, 40, 90, 160))
    sid = f"o14-{seed}"
    build_random(store, sid, rng, n)
    build_random(store, f"{sid}-other", random.Random(seed + 100), 30)   # another session's entries never leak in
    conn = reader(store)
    try:
        ids = [int(r[0]) for r in conn.execute("SELECT id FROM messages WHERE session_id = ? ORDER BY seq", (sid,))]
        other = [int(r[0]) for r in conn.execute("SELECT id FROM messages WHERE session_id = ?", (f"{sid}-other",))]
        for _ in range(40):
            pick = rng.sample(ids, rng.randint(0, min(len(ids), rng.choice((1, 1, 2, 5, 20)))))
            pick += rng.sample(other, rng.choice((0, 0, 1)))
            for payloads in (True, False):
                params = {"sid": sid, "view": "all", "ids": json.dumps(sorted(set(pick))), "full": rng.choice((0, 1)),
                          "twins": 0}
                _compare(conn, sid, rows_mod._BY_IDS[payloads], params, "all", False)
            seqs = rng.sample(range(1, n + 2), rng.randint(0, min(n, rng.choice((1, 3, 12)))))
            params = {"sid": sid, "view": "all", "seqs": json.dumps(sorted(seqs)), "full": 1, "twins": 0}
            _compare(conn, sid, rows_mod._BY_SEQS, params, "all", False)
        for _ in range(120):
            params = _page_params(sid, rng, ids, n)
            for (latest, payloads), sql in rows_mod._PAGE.items():
                _compare(conn, sid, sql, params, params["view"], bool(params["twins"]))
    finally:
        conn.close()


def test_the_loaders_answer_as_the_whole_leg_did_through_their_python_entry_points(store: Any):
    """The same comparison through ``load_ids``, ``load_seqs`` and ``load_page`` themselves (their parameters as
    the callers build them), against the original statement assembled the same way."""
    rng = random.Random(7)
    build_random(store, "o14-py", rng, 120)
    conn = reader(store)
    try:
        ids = [int(r[0]) for r in conn.execute("SELECT id FROM messages WHERE session_id = 'o14-py' ORDER BY seq")]
        for mid in ids:
            got = load_ids(conn, "o14-py", [mid])[0]
            params = {"sid": "o14-py", "view": "all", "ids": json.dumps([mid]), "full": 1}
            want = assemble("o14-py", conn.execute(_old(rows_mod._BY_IDS[True]), params).fetchall())[0]
            assert [_key(r) for r in got] == [_key(r) for r in want]
        for seq in range(1, 122, 7):
            got = load_seqs(conn, "o14-py", [seq, seq + 3])
            params = {"sid": "o14-py", "view": "all", "seqs": json.dumps([seq, seq + 3]), "full": 1}
            want = assemble("o14-py", conn.execute(_old(rows_mod._BY_SEQS), params).fetchall())[0]
            assert [_key(r) for r in got] == [_key(r) for r in want]
        for seq in range(1, 122, 5):                           # read_around's two pages
            for latest, kwargs in ((True, {"before": seq, "limit": 5}), (False, {"after": seq - 1, "limit": 6})):
                got, _cov = load_page(conn, "o14-py", view="all", latest=latest, **kwargs)
                params = {"sid": "o14-py", "view": "all", "after": kwargs.get("after", 0),
                          "before": kwargs.get("before", SEQ_MAX), "limit": kwargs["limit"], "offset": 0, "full": 1,
                          "cursor_id": 0, "cursor_pos": SEQ_MAX, "id_max": SEQ_MAX, "role": None}
                want = assemble("o14-py", conn.execute(_old(rows_mod._PAGE[(latest, True)]), params).fetchall())[0]
                assert [_key(r) for r in got] == [_key(r) for r in want]
    finally:
        conn.close()


def _many_covers(store: Any, sid: str, deactivated: int) -> list[int]:
    """Ten transcript rows, then ``deactivated`` more rows each deactivated by an edit right after it: the shape of
    a session whose cover list runs into the hundreds (pp-k: up to 1,148)."""
    out: list[int] = []

    def write(conn: Any) -> None:
        conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES (?, 'person', 0)", (PRINCIPAL,))
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?, ?, 'cli', 0)",
                     (sid, PRINCIPAL))
        seq = 0
        for i in range(10 + deactivated):
            seq += 1
            mid = conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at) "
                               "VALUES (?, ?, 'message', 'user', ?) RETURNING id", (sid, seq, seq)).fetchone()[0]
            _part(conn, mid, 4, f"row {i}")
            out.append(mid)
            if i >= 10:
                seq += 1
                conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
                             "VALUES (?, ?, 'edit', ?, ?, ?, 'deactivate')", (sid, seq, seq, seq - 1, seq - 1))
    store.holder().write(write)
    return out


def test_an_entry_read_sends_only_the_covers_over_its_row(store: Any):
    """At 4786d64565b every read of one row sent all 300 deactivate covers of the session; now none (row 0 is under
    no cover) or the one over it."""
    ids = _many_covers(store, "o14-many", 300)
    conn = reader(store)
    try:
        rows, covers = load_ids(conn, "o14-many", [ids[0]])
        assert [r.id for r in rows] == [ids[0]] and covers == []
        rows, covers = load_ids(conn, "o14-many", [ids[50]])
        assert len(covers) == 1 and covers[0][3] == rows[0].seq
        assert len(load_seqs(conn, "o14-many", [1])) == 1
    finally:
        conn.close()


def test_a_window_page_sends_only_the_covers_over_its_span(store: Any):
    """``read_around``'s pages (ALL view, a few rows each) send the covers reaching into their span, not the
    session's 300."""
    ids = _many_covers(store, "o16-many", 300)
    conn = reader(store)
    try:
        _rows, covers = load_page(conn, "o16-many", view="all", latest=True, before=5, limit=5)
        assert covers == []
        rows, covers = load_page(conn, "o16-many", view="all", after=100, limit=6)
        assert len(rows) == 6 and len(covers) == 6           # each of the six rows is deactivated by its own edit
        assert all(rows[0].seq <= c[4] and c[3] <= rows[-1].seq for c in covers)
        window = store.messages.read_around("o16-many", ids[60], window=5)
        assert len(window.window) == 11
    finally:
        conn.close()


def test_an_all_page_asking_for_twins_still_gets_every_prune_rewrite(store: Any):
    """The paging callers that place twins (``_paging.load_items``, the lineage offset count) ask for every prune
    rewrite of the session, wherever it sits; no other read is sent them."""

    def write(conn: Any) -> None:
        conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES (?, 'person', 0)", (PRINCIPAL,))
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES ('tw', ?, 'cli', 0)",
                     (PRINCIPAL,))
        for seq in range(1, 21):
            mid = conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at) "
                               "VALUES ('tw', ?, 'message', 'tool', ?) RETURNING id", (seq, seq)).fetchone()[0]
            _part(conn, mid, 4, f"tool {seq}")
        for seq, target in ((21, 3), (22, 15)):
            mid = conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
                               "VALUES ('tw', ?, 'edit', ?, ?, ?, 'prune_rewrite') RETURNING id",
                               (seq, seq, target, target)).fetchone()[0]
            _part(conn, mid, 4, "[pruned]")
    store.holder().write(write)
    conn = reader(store)
    try:
        assert twin_positions(load_page(conn, "tw", view="all", limit=0, twins=True)[1]) == [(21, 3), (22, 15)]
        assert twin_positions(load_page(conn, "tw", view="all", after=10, limit=3, twins=True)[1]) == [(21, 3), (22, 15)]
        assert load_page(conn, "tw", view="all", after=10, limit=3)[1] == []
    finally:
        conn.close()


# ------------------------------------------------------------------ O18: the resume count when nothing hides

def _edited(store: Any, sid: str, *, deactivate: bool = False, rewind: bool = False) -> None:
    """400 rows, then 200 content and prune_rewrite edits and three prune covers (nothing hides for resume), and,
    when asked, one deactivate edit or one rewind at the end."""
    rng = random.Random(3)

    def write(conn: Any) -> None:
        conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES (?, 'person', 0)", (PRINCIPAL,))
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?, ?, 'cli', 0)",
                     (sid, PRINCIPAL))
        for seq in range(1, 401):
            mid = conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at) "
                               "VALUES (?, ?, 'message', 'user', ?) RETURNING id", (sid, seq, seq)).fetchone()[0]
            _part(conn, mid, 4, f"row {seq}")
        seq = 400
        for _ in range(200):
            seq += 1
            target = rng.randint(1, 400)
            mid = conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
                               "VALUES (?, ?, 'edit', ?, ?, ?, ?) RETURNING id",
                               (sid, seq, seq, target, target, rng.choice(("content", "prune_rewrite")))).fetchone()[0]
            _part(conn, mid, 4, "edited")
        for lo, hi in ((1, 50), (51, 120), (121, 200)):
            seq += 1
            conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) "
                         "VALUES (?, ?, 'prune', ?, ?, ?)", (sid, seq, seq, lo, hi))
        if deactivate:
            seq += 1
            conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
                         "VALUES (?, ?, 'edit', ?, 300, 300, 'deactivate')", (sid, seq, seq))
        if rewind:
            seq += 1
            conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) "
                         "VALUES (?, ?, 'rewind', ?, 350, 360)", (sid, seq, seq))
    store.holder().write(write)


def test_the_count_answers_as_the_ranges_count_for_every_view_bound_and_cap(store: Any):
    for seed in range(8):
        build_random(store, f"o18-{seed}", random.Random(seed + 40), random.Random(seed).choice((10, 60, 150)))
    _edited(store, "o18-e")
    _edited(store, "o18-d", deactivate=True)
    _edited(store, "o18-r", rewind=True)
    base = _old_head(reads_mod._COUNT_RANGES)
    conn = reader(store)
    try:
        n = 0
        for sid in ["o18-e", "o18-d", "o18-r", "absent", *(f"o18-{i}" for i in range(8))]:
            for view in ("all", "active", "display", "resume"):
                for before in (-1, 0, 1, 2, 16, 75, 380, SEQ_MAX):
                    for cap in (-1, 0, 1, 7, 20, 1001):
                        p = {"sid": sid, "view": view, "before": before, "cap": cap}
                        assert conn.execute(reads_mod._COUNT, p).fetchone() == conn.execute(base, p).fetchone(), p
                        n += 1
        assert n == 12 * 4 * 8 * 6
    finally:
        conn.close()


def _steps(conn: sqlite3.Connection, sql: str, params: dict) -> int:
    count = [0]

    def tick() -> int:
        count[0] += 1
        return 0
    conn.set_progress_handler(tick, 1)
    try:
        conn.execute(sql, params).fetchone()
    finally:
        conn.set_progress_handler(None, 1)
    return count[0]


def test_an_active_count_on_a_session_with_no_cover_builds_no_ranges(store: Any):
    """``assert_resume_safe(tip_only=True)`` counts the active view: with no cover entry at all it counts directly."""
    _many_covers(store, "o18-plain", 0)
    conn = reader(store)
    try:
        p = {"sid": "o18-plain", "view": "active", "before": SEQ_MAX, "cap": 1001}
        # Measured warm (the statements prepared once first): since main c187e96d5ca both carry the display view's
        # stripped-copy term, whose parse cost alone moved a cold count's ratio to 0.91; warm it is 0.80.
        _steps(conn, reads_mod._COUNT, p), _steps(conn, _old_head(reads_mod._COUNT_RANGES), p)
        assert _steps(conn, reads_mod._COUNT, p) < 0.9 * _steps(conn, _old_head(reads_mod._COUNT_RANGES), p)
        assert store.messages.assert_resume_safe("o18-plain", max_messages=100, tip_only=True) == 10
    finally:
        conn.close()


def test_a_resume_count_nothing_hides_builds_no_ranges(store: Any):
    """At 4786d64565b the resume count of a session holding 203 cover entries of which none hides for resume read
    them all and built the ranges (14,628 VM steps at pp-b2's head on this shape, the ranges form); it now counts
    after two probes (9,227). A session with a deactivate edit or a rewind still takes the ranges count, its extra
    cost the probes alone."""
    _edited(store, "o18-steps")
    _edited(store, "o18-steps-d", deactivate=True)
    _edited(store, "o18-steps-r", rewind=True)
    ranges = _old_head(reads_mod._COUNT_RANGES)
    conn = reader(store)
    try:
        p = {"sid": "o18-steps", "view": "resume", "before": SEQ_MAX, "cap": 1001}
        assert _steps(conn, reads_mod._COUNT, p) < 0.75 * _steps(conn, ranges, p)
        for sid in ("o18-steps-d", "o18-steps-r"):
            p = dict(p, sid=sid)
            assert _steps(conn, reads_mod._COUNT, p) < _steps(conn, ranges, p) + 1200
        assert store.messages.assert_resume_safe("o18-steps", max_messages=1000, tip_only=False) == 400
        p = dict(p, sid="o18-steps", view="active")             # a prune hides for active: the ranges count runs
        assert _steps(conn, reads_mod._COUNT, p) < _steps(conn, ranges, p) + 200
    finally:
        conn.close()
