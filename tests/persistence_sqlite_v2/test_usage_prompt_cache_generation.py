"""``usage.prompt_cache_clock`` and ``usage.prompt_cache_generation``.

Both calls read the context generation through ``usage.cache_generation``. Its kept-span step used to test each
elementary span with EXISTS over the archived covers and NOT EXISTS over the reverting covers (spans x covers); it is
now one sweep over the range ends with a running depth of each. These tests prove the sweep counts what the span form
and the per-entry definition count on every cover shape the call can meet, and pin the sweep so the per-span probes
cannot come back.
"""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from typing import Any, Iterator

import pytest

import persistence_assembly
from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.sqlite_v2 import SQLiteV2Backend, sql_registry

_MSG = "('message', 'observation', 'compaction')"

# The definition: an entry counts when a later compaction or prune covers it and no later rewind or deactivate does.
_PER_ENTRY = f"""SELECT COUNT(*) FROM messages m WHERE m.session_id = ?1 AND m.kind IN {_MSG}
  AND EXISTS (SELECT 1 FROM messages c WHERE c.session_id = ?1 AND c.kind IN ('compaction', 'prune')
              AND c.seq > m.seq AND m.seq BETWEEN c.from_seq AND c.to_seq)
  AND NOT EXISTS (SELECT 1 FROM messages c WHERE c.session_id = ?1 AND c.seq > m.seq
                  AND m.seq BETWEEN c.from_seq AND c.to_seq AND (c.kind = 'rewind' OR c.edit_op = 'deactivate'))"""

# The statement at pp-c's head (c8fee536d9ca), the span form the sweep replaces: kept here as the second reference.
_SPAN_FORM = f"""WITH a(lo, hi) AS MATERIALIZED (
    SELECT from_seq, MIN(to_seq, seq - 1) FROM messages INDEXED BY messages_edits_seq
    WHERE session_id = ?1 AND kind != 'message' AND kind IN ('compaction', 'prune')
      AND from_seq IS NOT NULL AND to_seq IS NOT NULL AND MIN(to_seq, seq - 1) >= from_seq),
  r(lo, hi) AS MATERIALIZED (
    SELECT from_seq, MIN(to_seq, seq - 1) FROM messages INDEXED BY messages_edits_seq
    WHERE session_id = ?1 AND kind != 'message' AND (kind = 'rewind' OR edit_op = 'deactivate')
      AND from_seq IS NOT NULL AND to_seq IS NOT NULL AND MIN(to_seq, seq - 1) >= from_seq
      AND from_seq <= (SELECT MAX(hi) FROM a) AND MIN(to_seq, seq - 1) >= (SELECT MIN(lo) FROM a)),
  pts(p) AS (SELECT lo FROM a UNION SELECT hi + 1 FROM a UNION SELECT lo FROM r UNION SELECT hi + 1 FROM r),
  spans(lo, hi) AS (SELECT p, LEAD(p) OVER (ORDER BY p) - 1 FROM pts),
  kept(lo, hi) AS MATERIALIZED (
    SELECT lo, hi FROM spans WHERE hi IS NOT NULL AND hi >= lo
      AND EXISTS (SELECT 1 FROM a WHERE a.lo <= spans.lo AND a.hi >= spans.hi)
      AND NOT EXISTS (SELECT 1 FROM r WHERE r.lo <= spans.lo AND r.hi >= spans.hi))
SELECT COUNT(*) FROM kept CROSS JOIN messages m ON m.session_id = ?1 AND m.seq BETWEEN kept.lo AND kept.hi
WHERE m.kind IN {_MSG}"""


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


_KINDS = ("message", "observation", "prefix", "redaction")
_PREFIX = "p" * 64


def _log(store: Any, sid: str, plan: list[tuple]) -> None:
    """One session whose entries follow ``plan`` in seq order: ``("e", kind)`` an entry (message, observation, prefix
    or redaction; a compaction entry always carries a range, so it enters as a cover), ``(cover, lo, hi)`` a cover entry (compaction or prune or rewind
    over ``lo..hi``, ``deactivate`` an edit over ``lo``, ``content`` an edit that is no cover); ``("gap", n)`` leaves
    n holes in the seq line. A cover's range is clipped to the entries before it, as the schema requires."""
    def write(conn: Any) -> None:
        conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
        conn.execute("INSERT OR IGNORE INTO prefixes(sha256, created_at) VALUES (?, 0)", (_PREFIX,))
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?, 'uid:1', 'cli', 1)",
                     (sid,))
        seq = 0
        for step in plan:
            seq += 1
            if step[0] == "gap":
                seq += step[1] - 1
                continue
            if step[0] == "e":
                kind = step[1]
                if kind in ("message", "observation"):
                    conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at) VALUES (?, ?, ?, 'user', 0)",
                                 (sid, seq, kind))
                elif kind == "prefix":
                    conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, prefix_sha256, prefix_cause) "
                                 "VALUES (?, ?, 'prefix', 0, ?, 'prompt')", (sid, seq, _PREFIX))
                else:
                    conn.execute("INSERT INTO messages(session_id, seq, kind, created_at) VALUES (?, ?, 'redaction', 0)",
                                 (sid, seq))
                continue
            kind, lo, hi = step
            lo, hi = max(1, min(lo, seq - 1)), max(1, min(hi, seq - 1))
            lo, hi = min(lo, hi), max(lo, hi)
            if kind in ("deactivate", "content"):
                conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
                             "VALUES (?, ?, 'edit', 0, ?, ?, ?)", (sid, seq, lo, lo, kind))
            elif kind == "compaction":
                conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at, from_seq, to_seq) "
                             "VALUES (?, ?, 'compaction', 'user', 0, ?, ?)", (sid, seq, lo, hi))
            else:
                conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) "
                             "VALUES (?, ?, ?, 0, ?, ?)", (sid, seq, kind, lo, hi))
    store.holder().write(write)


def _three(store: Any, sid: str) -> tuple[int, int, int]:
    with store.holder().read() as conn:
        ref = conn.execute(_PER_ENTRY, (sid,)).fetchone()[0]
        span = conn.execute(_SPAN_FORM, (sid,)).fetchone()[0]
    return ref, span, store.usage.prompt_cache_generation(SessionId(sid))


def _entries(n: int, kind: str = "message") -> list[tuple]:
    return [("e", kind)] * n


# Named shapes: each one a cover layout the sweep's depth bookkeeping could get wrong.
_SHAPES: dict[str, list[tuple]] = {
    "no covers": _entries(5),
    "no entries in range kinds": _entries(2, "prefix") + _entries(2, "redaction") + [("prune", 1, 4)],
    "one archived": _entries(6) + [("compaction", 2, 4)],
    "only reverting": _entries(6) + [("rewind", 1, 6), ("deactivate", 3, 3)],
    "nested archived": _entries(10) + [("compaction", 1, 10), ("prune", 3, 5), ("prune", 4, 4)],
    "identical archived": _entries(8) + [("prune", 2, 6), ("prune", 2, 6), ("compaction", 2, 6)],
    "touching archived": _entries(9) + [("prune", 1, 3), ("prune", 4, 6), ("compaction", 7, 9)],
    "overlapping archived": _entries(9) + [("prune", 1, 5), ("compaction", 4, 8)],
    "same lo, different hi": _entries(9) + [("prune", 3, 4), ("prune", 3, 8), ("rewind", 3, 3)],
    "same hi, different lo": _entries(9) + [("prune", 2, 7), ("prune", 6, 7), ("rewind", 7, 7)],
    "archived hi meets reverting lo": _entries(9) + [("prune", 1, 5), ("rewind", 5, 9)],
    "reverting hi meets archived lo": _entries(9) + [("rewind", 1, 4), ("prune", 4, 9)],
    "reverting just outside both ends": _entries(12) + [("prune", 4, 8), ("rewind", 1, 3), ("rewind", 9, 12)],
    "reverting inside archived": _entries(12) + [("compaction", 1, 12), ("rewind", 4, 6), ("deactivate", 9, 9)],
    "reverting equals archived": _entries(6) + [("prune", 2, 5), ("rewind", 2, 5)],
    "reverting wraps archived": _entries(8) + [("prune", 3, 5), ("rewind", 1, 8)],
    "reverting straddles low end": _entries(10) + [("prune", 4, 8), ("rewind", 2, 5)],
    "reverting straddles high end": _entries(10) + [("prune", 4, 8), ("rewind", 7, 10)],
    "nested reverting": _entries(10) + [("prune", 1, 10), ("rewind", 2, 8), ("rewind", 3, 4), ("deactivate", 3, 3)],
    "overlapping reverting": _entries(10) + [("prune", 1, 10), ("rewind", 2, 5), ("rewind", 4, 7)],
    "touching reverting": _entries(10) + [("prune", 1, 10), ("rewind", 2, 4), ("rewind", 5, 6)],
    "deactivate on archived ends": _entries(8) + [("prune", 2, 6), ("deactivate", 2, 2), ("deactivate", 6, 6)],
    "content edit is no cover": _entries(6) + [("prune", 1, 6), ("content", 3, 3)],
    # A cover counts only for entries before it: an earlier cover never acts on a later entry.
    "cover before its range's later entries": _entries(4) + [("prune", 1, 4)] + _entries(4) + [("rewind", 2, 3)],
    "rewind before the archive": _entries(6) + [("rewind", 2, 4)] + _entries(2) + [("compaction", 1, 8)],
    "archive of a rewind": _entries(6) + [("rewind", 2, 4), ("prune", 1, 7)],
    "archive of an archive": _entries(5) + [("compaction", 1, 5), ("prune", 6, 6)],
    "archive covering covers": _entries(5) + [("prune", 1, 2), ("rewind", 3, 3), ("compaction", 1, 7)],
    "compaction entries counted": _entries(3) + [("compaction", 1, 2), ("compaction", 3, 3), ("prune", 1, 5)],
    "observations counted": _entries(2) + _entries(3, "observation") + [("prune", 1, 5)],
    "holes in the seq line": _entries(3) + [("gap", 5)] + _entries(3) + [("prune", 2, 12), ("rewind", 5, 8)],
    "single-entry spans": _entries(6) + [("prune", n, n) for n in range(1, 7)] + [("deactivate", 3, 3)],
    "every end a tie": _entries(6) + [("prune", 2, 4), ("compaction", 2, 4), ("rewind", 2, 4), ("deactivate", 4, 4),
                                      ("prune", 4, 4)],
}


@pytest.mark.parametrize("name", list(_SHAPES))
def test_sweep_counts_as_the_definition_on_every_named_shape(store: Any, name: str):
    """The sweep, the span form it replaces and the per-entry definition agree on each named cover shape."""
    _log(store, "s", _SHAPES[name])
    ref, span, sweep = _three(store, "s")
    assert ref == span == sweep, (name, ref, span, sweep)


def test_named_shapes_reach_nonzero_and_zero_counts(store: Any):
    """The named shapes are not vacuous: they hold sessions where the generation is zero and where it is not."""
    seen = set()
    for k, plan in enumerate(_SHAPES.values()):
        _log(store, f"n{k}", plan)
        seen.add(_three(store, f"n{k}")[0] > 0)
    assert seen == {True, False}


def _random_plan(rnd: random.Random) -> list[tuple]:
    plan: list[tuple] = []
    seq = 0
    for _ in range(rnd.randint(1, 40)):
        roll = rnd.random()
        if seq == 0 or roll < 0.45:
            plan.append(("e", rnd.choice(_KINDS)))
        elif roll < 0.5:
            plan.append(("gap", rnd.randint(1, 3)))
            seq += plan[-1][1] - 1
        else:
            kind = rnd.choice(("compaction", "prune", "rewind", "deactivate", "rewind", "prune", "content"))
            lo = rnd.randint(1, seq)
            # bias ends onto existing ends so ties, touches and nesting are common
            hi = rnd.choice((lo, seq, rnd.randint(lo, seq), min(seq, lo + 1)))
            plan.append((kind, lo, hi))
        seq += 1
    return plan


def test_sweep_counts_as_the_definition_on_random_logs(store: Any):
    """600 random logs mixing every entry kind, holes, nested, touching, overlapping and tied covers, covers
    of covers, and reverting covers inside, outside and across the archived extent."""
    rnd = random.Random(3602)
    for case in range(600):
        sid = f"r{case}"
        plan = _random_plan(rnd)
        _log(store, sid, plan)
        ref, span, sweep = _three(store, sid)
        assert ref == span == sweep, (case, plan, ref, span, sweep)


def test_sweep_counts_as_the_definition_on_every_small_layout(store: Any):
    """Every layout of four entries followed by two covers from a small alphabet (each a kind and a range of
    the four), exhaustively: 5 kinds x 10 ranges, squared (2,500 stores)."""
    ranges = [(lo, hi) for lo in range(1, 5) for hi in range(lo, 5)]
    covers = [(k, lo, hi) for k in ("compaction", "prune", "rewind", "deactivate", "content") for lo, hi in ranges]
    for n, (c1, c2) in enumerate(itertools.product(covers, repeat=2)):
        sid = f"x{n}"
        _log(store, sid, _entries(3) + [("e", "observation")] + [c1, c2])
        ref, span, sweep = _three(store, sid)
        assert ref == span == sweep, (c1, c2, ref, span, sweep)


def test_prompt_cache_clock_reports_the_sweep_generation(store: Any):
    """The clock record carries the same generation the generation read returns, through the provider's verbs."""
    sid = SessionId("clock")
    store.sessions.create(__import__("persistence.conversation.sessions", fromlist=["NewSession"]).NewSession(
        session_id=sid, source="cli", model="m"))
    store.messages.append_batch(sid, [NewMessage("user" if i % 2 == 0 else "assistant", f"m{i}") for i in range(6)])

    def covers(conn: Any) -> None:
        seqs = [r[0] for r in conn.execute("SELECT seq FROM messages WHERE session_id = 'clock' AND kind = 'message' "
                                           "ORDER BY seq").fetchall()]
        (top,) = conn.execute("SELECT MAX(seq) FROM messages WHERE session_id = 'clock'").fetchone()
        conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) "
                     "VALUES ('clock', ?, 'prune', 0, ?, ?)", (top + 1, seqs[0], seqs[4]))
        conn.execute("INSERT INTO messages(session_id, seq, kind, created_at, from_seq, to_seq) "
                     "VALUES ('clock', ?, 'rewind', 0, ?, ?)", (top + 2, seqs[1], seqs[2]))
    store.holder().write(covers)
    record = store.usage.prompt_cache_clock(sid)
    ref, span, sweep = _three(store, "clock")
    assert record is not None and record.generation == sweep == span == ref == 3


# ------------------------------------------------------------------ the pin: no per-span probe of the covers


def _steps(store: Any, sql: str, sid: str) -> int:
    """SQLite VM instructions one run of ``sql`` takes (a progress handler counts each one)."""
    count = [0]
    with store.holder().read() as conn:
        raw = conn._conn if hasattr(conn, "_conn") else conn
        raw.set_progress_handler(lambda: count.__setitem__(0, count[0] + 1) or 0, 1)
        try:
            conn.execute(sql, (sid,)).fetchone()
        finally:
            raw.set_progress_handler(None, 0)
    return count[0]


def _many_rewinds(n: int) -> list[tuple]:
    """One archived cover over 4n entries, then n disjoint rewinds inside it: 2n + 1 elementary spans, n + 1 covers."""
    return _entries(4 * n) + [("compaction", 1, 4 * n)] + [("rewind", 4 * k + 2, 4 * k + 3) for k in range(n)]


def test_generation_statement_is_the_sweep():
    """The registered statement keeps a running depth over the range ends and probes no cover per span."""
    sql = sql_registry.get("usage.cache_generation").sql
    assert "SUM(da) OVER (ORDER BY p)" in sql and "SUM(dr) OVER (ORDER BY p)" in sql
    assert "ca > 0 AND cr = 0" in sql
    assert "EXISTS (SELECT 1 FROM a" not in sql and "EXISTS (SELECT 1 FROM r" not in sql


def test_generation_work_grows_with_covers_not_spans_times_covers(store: Any):
    """Quadrupling the rewinds inside one archived cover multiplies the statement's work about fourfold (the
    span form's per-span probes grow it about sixteenfold), and the sweep does less work than the span form."""
    _log(store, "c50", _many_rewinds(50))
    _log(store, "c200", _many_rewinds(200))
    sql = sql_registry.get("usage.cache_generation").sql
    small, large = _steps(store, sql, "c50"), _steps(store, sql, "c200")
    span_small, span_large = _steps(store, _SPAN_FORM, "c50"), _steps(store, _SPAN_FORM, "c200")
    assert _three(store, "c200") == (400, 400, 400)
    assert large < 6 * small, (small, large)
    assert span_large > 10 * span_small, (span_small, span_large)    # the shape the sweep removed, still measurable
    assert large * 5 < span_large, (large, span_large)
