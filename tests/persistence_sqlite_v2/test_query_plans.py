"""The plan gate of the sqlite-v2 provider.

Every module of ``persistence.sqlite_v2`` is discovered and imported with ``pkgutil.walk_packages``, so each declares
its statements; every statement a provider module declared is then planned (``EXPLAIN QUERY PLAN``) in four states of
one seeded store:

- ``prepared``: the three files as a fresh open creates them, empty, never analyzed;
- ``nostat1``: the seeded store with no statistics (``sqlite_stat1``/``sqlite_stat4`` absent);
- ``analyzed``: the seeded store after ``ANALYZE`` of every file;
- ``after_bulk_delete``: the analyzed store after ~40% of its sessions were deleted (log, ledgers, rollup rows and
  postings with them) and ``ANALYZE`` ran again.

Rules, in every state: a statement's own plan holds no ``SCAN`` (bar a constant row) and no ``TEMP B-TREE`` unless it
declared both the ``reason`` that bounds it and the ``expect``-ed access path that reason relies on. No scan is excused
by what it scans: a statement's own CTE or subquery and a virtual table (an FTS5 index, ``json_each``) need a reason
like any table, the latter declaring e.g. ``expect="VIRTUAL TABLE INDEX"``. A plan line prints a table under its alias,
so the one exemption does not trust the text alone: a constant row is the exact line ``SCAN CONSTANT ROW`` at plan cost
0 (the cost SQLite gives that line; a table loop aliased to the same name costs more). A declared ``expect`` appears in
the plan; and the foreign-key and trigger programs a statement fires hold no ``SCAN`` and no ``TEMP B-TREE`` at all,
whatever the reason.
Those programs are the plan lines that appear with ``foreign_keys=ON`` and trigger planning on but not with both off:
in process (``SQLITE_DBCONFIG_TRIGGER_EQP``) for every statement, and through the ``sqlite3`` CLI's ``.eqp trigger``
(inside ``BEGIN``/``ROLLBACK`` on a copy of each state) for every statement that writes. A ``CREATE ... AS SELECT`` is
planned by its query; other DDL has no plan.

A statement plans on the read layout (``state.db`` as main, ``pj``, ``pl``), else on the projections writer's
(``projections.db`` as main, ``st``, ``pl``), else on the payloads writer's (``payloads.db`` as main, ``st``, ``pj``).
Registered ``CREATE TEMP`` statements (the TEMP tables and snippet tables a verb creates on its connection) run on each
planning connection first. Statements of ``persistence.sqlite_v2.migrate`` read the legacy schema and are not planned.

The gate's runtime half (no repository statement runs unregistered) lives in ``conftest.py``; its tests are here.
"""

from __future__ import annotations

import importlib
import os
import pkgutil
import random
import re
import shutil
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator, Optional
from urllib.parse import quote

import pytest

import persistence.sqlite_v2 as v2
from persistence import ProfileScope, RowVisibility
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2._holder import StoreFileReplacedError, StoreHolder
from tests.contracts import _sqlite_v2_backend, _sqlite_v2_seams as seams
from tests.contracts._scopes import profile_scope
from tests.persistence_sqlite_v2.conftest import (
    LAYOUTS, drain_unregistered, is_provider_module, null_params, provider_module, require_implemented, without_comments,
)

STATES = ("prepared", "nostat1", "analyzed", "after_bulk_delete")
FILES = ("state.db", "projections.db", "payloads.db")

_TEMP_DDL = re.compile(r"^\s*CREATE\s+(?:TEMP|TEMPORARY)\s+|^\s*CREATE\s+VIRTUAL\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?temp\.",
                       re.IGNORECASE)
_DDL = re.compile(r"^\s*(?:CREATE|DROP|ALTER)\s", re.IGNORECASE)
_DDL_QUERY = re.compile(r"\bAS\s+((?:SELECT|WITH)\b.*)$", re.IGNORECASE | re.DOTALL)
_WRITES = re.compile(r"^\s*(?:INSERT|REPLACE|UPDATE|DELETE)\b|^\s*WITH\b.*\)\s*(?:INSERT|REPLACE|UPDATE|DELETE)\b",
                     re.IGNORECASE | re.DOTALL)
CLI = shutil.which("sqlite3")


# ------------------------------------------------------------------ discovery

def discover() -> tuple[str, ...]:
    """Every module under ``persistence.sqlite_v2``, imported."""
    names = []
    for info in pkgutil.walk_packages(v2.__path__, "persistence.sqlite_v2."):
        importlib.import_module(info.name)
        names.append(info.name)
    return tuple(names)


MODULES = discover()


def provider_statements() -> tuple[sql_registry.Statement, ...]:
    """Every registered statement a provider module declared (tests' own declarations and ``migrate`` excluded)."""
    return tuple(s for s in sql_registry.all_statements() if is_provider_module(s.module))


def test_discovery_imports_every_provider_module():
    assert set(v2.provider_modules()) <= set(MODULES)
    for name in ("persistence.sqlite_v2._lineage", "persistence.sqlite_v2._usage_buffer",
                 "persistence.sqlite_v2.projections.rollup", "persistence.sqlite_v2.conversation.sessions"):
        assert name in MODULES
    declaring = {s.module for s in provider_statements()}
    assert declaring and declaring <= set(MODULES)


def test_every_provider_statement_is_well_formed():
    statements = provider_statements()
    assert {"lineage.resolve", "lineage.chain", "usage.buffer.flush", "health.probe"} <= {s.name for s in statements}
    for statement in statements:
        assert statement.cls in sql_registry.CLASSES, statement.name
        assert sql_registry.get(statement.name) is statement
        assert sql_registry.is_registered(statement.sql)
        if statement.expect is not None:
            assert statement.reason, f"{statement.name} names an expected access path without the reason it serves"


# ------------------------------------------------------------------ the four states

def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), isolation_level=None)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _checkpoint(directory: Path) -> None:
    for name in FILES:
        with closing(sqlite3.connect(str(directory / name), isolation_level=None)) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def _copy_store(src: Path, dst: Path) -> Path:
    dst.mkdir(parents=True)
    _checkpoint(src)
    for name in FILES:
        shutil.copyfile(src / name, dst / name)
    return dst


def _fresh_store(directory: Path) -> Path:
    directory.mkdir(parents=True)
    StoreHolder(directory / "state.db").close()
    _checkpoint(directory)
    return directory


def _analyze(directory: Path) -> None:
    for name in FILES:
        with closing(sqlite3.connect(str(directory / name), isolation_level=None)) as conn:
            conn.execute("ANALYZE")
    _checkpoint(directory)


def _statistics(directory: Path) -> int:
    total = 0
    for name in FILES:
        with closing(sqlite3.connect(str(directory / name))) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'").fetchone():
                total += conn.execute("SELECT COUNT(*) FROM sqlite_stat1").fetchone()[0]
    return total


SOURCES = ("cli", "telegram", "cron", "subagent", "desktop", "discord")
TOOLS = ("terminal", "read_file", "web_search", "patch")


def _seed_projections(directory: Path, rows: list[tuple], rollup: list[tuple]) -> None:
    """The projections.db half of ``seed_store``: search postings and metadata for the message ``rows``, and the
    ``rollup`` rows of all but every tenth session."""
    with closing(_connect(directory / "projections.db")) as pj:
        pj.execute("BEGIN")
        for docid, sid, seq, ts, role, body, tool in rows:
            pj.execute("INSERT INTO search_doc(docid, message_id, session_id, seq, ts, flags) VALUES (?, ?, ?, ?, ?, ?)",
                       (docid, docid, sid, seq, ts, 1 if role == "tool" else 0))
            pj.execute("INSERT INTO search_msg(rowid, content, tool_name, tool_calls) VALUES (?, ?, ?, '')",
                       (docid, body or "", tool or ""))
            if int(sid[1:]) % 6 not in (2, 3):
                pj.execute("INSERT INTO search_trigram(rowid, content, tool_name) VALUES (?, ?, ?)",
                           (docid, body or "", tool or ""))
        for sid, head, count, last in rollup:
            if int(sid[1:]) % 10 != 9:
                pj.execute("INSERT INTO session_rollup(session_id, head_seq, live_count, tool_call_count, "
                           "last_msg_at, last_activity_at, entry_count, usage_through) "
                           "VALUES (?, ?, ?, 0, ?, ?, ?, 0)", (sid, head, count, last, last, count))
        top = max(docid for docid, *_ in rows)
        pj.execute("UPDATE search_state SET indexed_through_msg = ?", (top,))
        pj.execute("UPDATE rollup_state SET msg_through = ?, session_count = ?", (top, len(rollup)))
        pj.execute("INSERT INTO search_purge(docid) VALUES (?), (?)", (top + 1, top + 2))
        pj.execute("COMMIT")


def seed_store(directory: Path, *, sessions: int = 160, seed: int = 36) -> dict[str, Any]:
    """A store at ``directory`` with every hot table populated in realistic proportions through the canonical schema:
    sessions with origins, view rows, continuation/delegation/branch links; per session a prefix
    entry, turns, ~24 log entries (user, assistant with tool calls, tool results, edits, compactions, prunes, rewinds)
    with their parts, usage rows (calls, a few absolute baselines), leases, receipts and routes; their rollup rows,
    search postings and metadata on projections.db; some payload bodies."""
    rng = random.Random(seed)
    now = 1_790_000_000.0
    ids = [f"s{i:04d}" for i in range(sessions)]
    with closing(_connect(directory / "state.db")) as st:
        st.execute("BEGIN")
        st.execute("INSERT INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0), ('svc:cron', 'service', 0)")
        st.execute("INSERT INTO epochs(epoch, instance_id, started_at) VALUES (1, 'seed', ?)", (now,))
        for n in range(8):
            st.execute("INSERT INTO prefix_prompts(sha256, system_prompt) VALUES (?, ?)",
                       (f"{n + 1:064x}", f"prompt {n}"))
            st.execute("INSERT INTO prefixes(sha256, system_prompt_sha256, model, model_config_json, cwd, created_at) "
                       "VALUES (?, ?, ?, ?, ?, ?)",
                       (f"{n:064x}", f"{n + 1:064x}", f"model-{n % 3}", "{}", f"/work/{n}", now))
        message_id = 0
        for i, sid in enumerate(ids):
            source = SOURCES[i % len(SOURCES)]
            created = now + i * 60.0
            ended = created + 3600.0 if i % 3 == 0 else None
            title = f"title {i}" if i % 4 == 0 else None
            st.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at, ended_at, end_reason, title, "
                       "title_source) VALUES (?, 'uid:1', ?, ?, ?, ?, ?, ?)",
                       (sid, source, created, ended, "done" if ended else None, title, "user" if title else None))
            key = f"agent:main:{source}:dm:{i}" if source in ("telegram", "discord") else None
            st.execute("INSERT INTO session_origins(session_id, source, created_source, session_key, user_id, chat_id, "
                       "chat_type, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (sid, source, source, key, f"u{i % 7}" if key else None, f"c{i % 11}" if key else None,
                        "dm" if key else None, created))
            if i % 3 == 1:
                st.execute("INSERT INTO session_views(principal_id, session_id, pinned, archived, hidden, last_read_at, "
                           "project_id, updated_at) VALUES ('uid:1', ?, ?, ?, 0, ?, ?, ?)",
                           (sid, int(i % 9 == 1), "user" if i % 6 == 1 else None, created, f"p{i % 5}" if i % 2 else None,
                            created))
            if i and i % 5 == 0:
                st.execute("INSERT INTO links(session_id, kind, from_session_id, from_seq, created_at) "
                           "VALUES (?, 'continuation', ?, NULL, ?)", (sid, ids[i - 1], created))
            elif i and i % 7 == 0:
                st.execute("INSERT INTO links(session_id, kind, from_session_id, from_seq, created_at) "
                           "VALUES (?, 'delegation', ?, NULL, ?)", (sid, ids[i - 2], created))
            elif i and i % 11 == 0:
                st.execute("INSERT INTO links(session_id, kind, from_session_id, from_seq, created_at) "
                           "VALUES (?, 'branch', ?, 3, ?)", (sid, ids[i - 3], created))
            turns = [f"t-{sid}-{k}" for k in range(1 + i % 3)]
            for k, tid in enumerate(turns):
                live = i % 13 == 0 and k == len(turns) - 1
                st.execute("INSERT INTO turns(id, session_id, ordinal, principal_id, request_id, intent, status, outcome, "
                           "payload_json, payload_digest, admitted_at, settled_at, result_text) "
                           "VALUES (?, ?, ?, 'uid:1', ?, 'queue', ?, ?, '{}', '', ?, ?, ?)",
                           (tid, sid, k + 1, f"rq-{tid}", "queued" if live else "terminal",
                            None if live else "completed", created + k, None if live else created + k + 1,
                            None if live else "ok"))
            seq = 1
            message_id += 1
            st.execute("INSERT INTO messages(id, session_id, seq, kind, created_at, prefix_sha256, prefix_cause) "
                       "VALUES (?, ?, 1, 'prefix', ?, ?, 'prompt')", (message_id, sid, created, f"{i % 8:064x}"))
            entries = 20 + rng.randrange(10)
            for _ in range(entries):
                seq += 1
                message_id += 1
                at = created + seq
                turn = turns[rng.randrange(len(turns))] if rng.random() < 0.8 else None
                roll = rng.random()
                if seq > 6 and roll < 0.04:
                    st.execute("INSERT INTO messages(id, session_id, seq, kind, role, created_at, from_seq, to_seq) "
                               "VALUES (?, ?, ?, 'compaction', 'assistant', ?, 2, ?)", (message_id, sid, seq, at, seq - 3))
                    st.execute("INSERT INTO parts(message_id, ordinal, kind, format, body) VALUES (?, 0, 'text', 'plain', ?)",
                               (message_id, "summary of earlier work"))
                    continue
                if seq > 6 and roll < 0.07:
                    kind = rng.choice(("prune", "rewind"))
                    st.execute("INSERT INTO messages(id, session_id, seq, kind, created_at, from_seq, to_seq) "
                               "VALUES (?, ?, ?, ?, ?, ?, ?)", (message_id, sid, seq, kind, at, seq - 2, seq - 1))
                    continue
                if seq > 6 and roll < 0.10:
                    op = rng.choice(("content", "deactivate", "prune_rewrite", "display"))
                    st.execute("INSERT INTO messages(id, session_id, seq, kind, created_at, from_seq, to_seq, edit_op) "
                               "VALUES (?, ?, ?, 'edit', ?, ?, ?, ?)", (message_id, sid, seq, at, seq - 1, seq - 1, op))
                    st.execute("INSERT INTO parts(message_id, ordinal, kind, format, body) VALUES (?, 0, 'text', 'plain', ?)",
                               (message_id, "edited"))
                    continue
                role = ("user", "assistant", "tool")[seq % 3]
                st.execute("INSERT INTO messages(id, session_id, seq, kind, turn_id, role, created_at, legacy_uid) "
                           "VALUES (?, ?, ?, 'message', ?, ?, ?, ?)",
                           (message_id, sid, seq, turn, role, at, f"uid-{message_id}" if i % 4 == 2 else None))
                body = " ".join(rng.choice(("socket", "build", "cache", "token", "session", "lease", "page"))
                                for _ in range(8 + rng.randrange(30)))
                if role == "tool":
                    st.execute("INSERT INTO parts(message_id, ordinal, kind, format, call_id, call_seq, tool_name, effect, "
                               "body) VALUES (?, 0, 'tool_result', 'plain', ?, 0, ?, 'none', ?)",
                               (message_id, f"call-{message_id - 1}", rng.choice(TOOLS), body))
                else:
                    st.execute("INSERT INTO parts(message_id, ordinal, kind, format, body) VALUES (?, 0, 'text', 'plain', ?)",
                               (message_id, body))
                if role == "assistant":
                    st.execute("INSERT INTO parts(message_id, ordinal, kind, format, call_id, call_seq, tool_name, body) "
                               "VALUES (?, 1, 'tool_call', 'json', ?, 0, ?, '{}')",
                               (message_id, f"call-{message_id}", rng.choice(TOOLS)))
                    st.execute("INSERT INTO usage(session_id, turn_id, entry, at, model, billing_provider, input_tokens, "
                               "output_tokens, estimated_cost_usd) VALUES (?, ?, 'call', ?, ?, 'prov', ?, ?, ?)",
                               (sid, turn, at, f"model-{i % 3}", 100 + seq, 10 + seq, 0.001 * seq))
            if i % 10 == 3:
                st.execute("INSERT INTO usage(session_id, entry, at, input_tokens, output_tokens) "
                           "VALUES (?, 'absolute', ?, 5000, 500)", (sid, created + seq + 1))
            if i % 8 == 5:
                st.execute("INSERT INTO leases(session_id, resource, holder, generation, acquired_at, expires_at) "
                           "VALUES (?, 'turn', 'holder-1', 1, ?, ?)", (sid, created, created + 300.0))
            st.execute("INSERT INTO session_runtime(session_id, activity_at, activity_description, updated_at) "
                       "VALUES (?, ?, 'working', ?)", (sid, created + seq, created + seq))
            st.execute("INSERT INTO receipts(key, kind, principal_id, session_id, request_id, digest, result_json, "
                       "created_at) VALUES (?, 'create', 'uid:1', ?, ?, '', '{}', ?)", (f"create:{sid}", sid, sid, created))
            if key:
                st.execute("INSERT INTO routes(route_scope, session_key, entry_text, session_ref, updated_at) "
                           "VALUES ('', ?, ?, ?, ?)", (key, '{"k": 1}', sid, created))
        st.execute("INSERT INTO state_meta(key, value) VALUES ('gateway.history_control.v1.a', '{}'), ('seed', '1')")
        st.execute("COMMIT")
        rows = st.execute("SELECT m.id, m.session_id, m.seq, m.created_at, m.role, p.body, p.tool_name "
                          "FROM messages m LEFT JOIN parts p ON p.message_id = m.id AND p.ordinal = 0 "
                          "WHERE m.kind = 'message' ORDER BY m.id").fetchall()
        rollup = st.execute("SELECT session_id, MAX(seq), COUNT(*), MAX(created_at) FROM messages GROUP BY session_id"
                            ).fetchall()
    _seed_projections(directory, rows, rollup)
    with closing(_connect(directory / "payloads.db")) as pl:
        for n in range(20):
            pl.execute("INSERT INTO payloads(sha256, size, media_type, data, created_at) VALUES (?, 4, 'text/plain', ?, ?)",
                       (f"{n + 1000:064x}", b"body", now))
    _checkpoint(directory)
    return {"sessions": ids, "messages": len(rows)}


def bulk_delete(directory: Path, fraction: float = 0.4, seed: int = 37) -> int:
    """Delete ``fraction`` of the store's sessions with everything they hold, as the delete engine's closure leaves
    it: log entries (their parts by cascade), usage, turns, then the sessions (the rest by cascade), and on
    projections.db their rollup rows, postings and search metadata. Returns how many sessions went."""
    rng = random.Random(seed)
    with closing(_connect(directory / "state.db")) as st:
        ids = [row[0] for row in st.execute("SELECT id FROM sessions ORDER BY id")]
        victims = sorted(rng.sample(ids, int(len(ids) * fraction)))
        st.execute("BEGIN")
        st.execute("CREATE TEMP TABLE victims(id TEXT PRIMARY KEY)")
        st.executemany("INSERT INTO victims(id) VALUES (?)", [(v,) for v in victims])
        docids = [row[0] for row in st.execute("SELECT id FROM messages WHERE session_id IN (SELECT id FROM victims)")]
        st.execute("UPDATE links SET from_session_id = NULL "
                   "WHERE from_session_id IN (SELECT id FROM victims)")
        for table in ("messages", "usage", "turns"):
            st.execute(f"DELETE FROM {table} WHERE session_id IN (SELECT id FROM victims)")
        st.execute("DELETE FROM sessions WHERE id IN (SELECT id FROM victims)")
        st.execute("COMMIT")
    with closing(_connect(directory / "projections.db")) as pj:
        pj.execute("BEGIN")
        pj.executemany("DELETE FROM session_rollup WHERE session_id = ?", [(v,) for v in victims])
        pj.executemany("DELETE FROM search_doc WHERE docid = ?", [(d,) for d in docids])
        pj.executemany("DELETE FROM search_msg WHERE rowid = ?", [(d,) for d in docids])
        pj.executemany("DELETE FROM search_trigram WHERE rowid = ?", [(d,) for d in docids])
        pj.execute("COMMIT")
    _checkpoint(directory)
    return len(victims)


@pytest.fixture(scope="module")
def stores(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("g2-states")
    prepared = _fresh_store(root / "prepared")
    seeded = _fresh_store(root / "seeded")
    seed_store(seeded)
    nostat1 = _copy_store(seeded, root / "nostat1")
    analyzed = _copy_store(seeded, root / "analyzed")
    _analyze(analyzed)
    after = _copy_store(analyzed, root / "after_bulk_delete")
    bulk_delete(after)
    _analyze(after)
    return {"prepared": prepared, "nostat1": nostat1, "analyzed": analyzed, "after_bulk_delete": after}


def test_the_states_are_what_they_claim(stores: dict[str, Path]):
    def count(directory: Path, sql: str) -> int:
        with closing(sqlite3.connect(str(directory / "state.db"))) as conn:
            return conn.execute(sql).fetchone()[0]

    assert count(stores["prepared"], "SELECT COUNT(*) FROM messages") == 0
    assert _statistics(stores["prepared"]) == 0 and _statistics(stores["nostat1"]) == 0
    assert count(stores["nostat1"], "SELECT COUNT(*) FROM messages") > 3000
    assert count(stores["nostat1"], "SELECT COUNT(*) FROM sessions") == 160
    assert _statistics(stores["analyzed"]) > 0 and _statistics(stores["after_bulk_delete"]) > 0
    assert count(stores["after_bulk_delete"], "SELECT COUNT(*) FROM sessions") == 160 - 64
    for state in STATES:
        with closing(sqlite3.connect(str(stores[state] / "state.db"))) as conn:
            assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
            assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


# ------------------------------------------------------------------ planning

def _uri(path: Path) -> str:
    return f"file:{quote(str(path))}?mode=ro"


class PlanLine(str):
    """One plan line (its text) with the cost SQLite reported beside it (``EXPLAIN QUERY PLAN``'s third column)."""

    cost: Optional[int]

    def __new__(cls, text: str, cost: Optional[int] = None) -> PlanLine:
        line = super().__new__(cls, text)
        line.cost = cost
        return line


class Planner:
    """Read-only planning connections over one state's files, one per layout, opened on first use."""

    def __init__(self, directory: Path, temp_ddl: tuple[str, ...]) -> None:
        self.directory = directory
        self.temp_ddl = temp_ddl
        self._conns: dict[int, sqlite3.Connection] = {}
        self.layouts: dict[str, int] = {}

    def conn(self, layout: int) -> sqlite3.Connection:
        conn = self._conns.get(layout)
        if conn is None:
            main, attached = LAYOUTS[layout]
            conn = sqlite3.connect(_uri(self.directory / main), uri=True, isolation_level=None)
            for schema, name in attached:
                conn.execute(f"ATTACH DATABASE ? AS {schema}", (_uri(self.directory / name),))
            for sql in self.temp_ddl:
                conn.execute(sql, null_params(sql))
            self._conns[layout] = conn
        return conn

    def _rows(self, conn: sqlite3.Connection, sql: str, *, programs: bool) -> list[PlanLine]:
        conn.execute(f"PRAGMA foreign_keys = {'ON' if programs else 'OFF'}")
        conn.setconfig(sqlite3.SQLITE_DBCONFIG_TRIGGER_EQP, programs)
        return [PlanLine(row[3] or "", row[2]) for row in conn.execute("EXPLAIN QUERY PLAN " + sql, null_params(sql))]

    def plan(self, sql: str) -> tuple[list[PlanLine], list[PlanLine]]:
        """The statement's own plan lines and the lines of the foreign-key and trigger programs it fires."""
        error: Optional[sqlite3.Error] = None
        for layout in range(len(LAYOUTS)):
            conn = self.conn(layout)
            try:
                own = self._rows(conn, sql, programs=False)
                full = self._rows(conn, sql, programs=True)
            except sqlite3.OperationalError as exc:
                if "no such" not in str(exc):
                    raise
                error = error or exc
                continue
            self.layouts[sql] = layout
            return own, programs_of(own, full)
        assert error is not None
        raise error

    def close(self) -> None:
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()


def programs_of(own: list[str], full: list[str]) -> list[str]:
    """The lines of ``full`` (programs planned) that ``own`` (programs off) lacks: the foreign-key and trigger
    programs. Lines match on text and cost, so a table loop printing the same text as one of ``own``'s lines (an
    alias) is not taken for it."""
    def key(line: str) -> tuple[str, Optional[int]]:
        return str(line), getattr(line, "cost", None)
    extra = Counter(map(key, full))
    extra.subtract(Counter(map(key, own)))
    out = []
    for line in full:
        if extra[key(line)] > 0 and line.strip():
            extra[key(line)] -= 1
            out.append(line)
    return out


def is_constant_row(line: str) -> bool:
    """Whether ``line`` is SQLite's constant-row line: the exact text at cost 0."""
    return line == "SCAN CONSTANT ROW" and getattr(line, "cost", None) == 0


def flags(lines: list[str]) -> list[str]:
    """Every SCAN (bar a constant row) and TEMP B-TREE among a statement's own plan ``lines``: a virtual table, CTE
    or subquery included."""
    return [line for line in lines if (line.startswith("SCAN ") and not is_constant_row(line)) or "TEMP B-TREE" in line]


def program_flags(lines: list[str]) -> list[str]:
    """Every SCAN and TEMP B-TREE among foreign-key and trigger program lines: no exemption, a constant row included."""
    return [line for line in lines if line.startswith("SCAN ") or "TEMP B-TREE" in line]


# turns and receipts are rowid tables keyed by a declared TEXT PRIMARY KEY: a seek of that key prints as the key's
# autoindex, the access an expect written for the WITHOUT ROWID form names as PRIMARY KEY (the same seek).
_ROWID_KEY = re.compile(r"USING (?:COVERING )?INDEX sqlite_autoindex_(?:turns|receipts)_1 ")


def expect_seen(expect: str, lines: list[str]) -> bool:
    """Whether ``expect`` appears in one of ``lines``, a ``turns``/``receipts`` key autoindex read as PRIMARY KEY."""
    return any(expect in line or expect in _ROWID_KEY.sub("USING PRIMARY KEY ", line) for line in lines)


def judge(statement: sql_registry.Statement, own: list[str], programs: list[str]) -> list[str]:
    """The gate's findings for one planned statement in one state (empty when it passes)."""
    problems = []
    unreasoned = flags(own)
    if unreasoned and not (statement.reason and statement.expect):
        problems.append(f"unreasoned {unreasoned}: a scan or sort needs a reason and the expected access path")
    if statement.expect is not None and not expect_seen(statement.expect, own + programs):
        problems.append(f"expected access path {statement.expect!r} missing")
    fk = program_flags(programs)
    if fk:
        problems.append(f"foreign-key/trigger program scans {fk}")
    return problems


def is_temp_ddl(sql: str) -> bool:
    """Whether ``sql`` (comments aside) defines a TEMP table, index, view or virtual table."""
    return bool(_TEMP_DDL.match(without_comments(sql)))


def _temp_ddl() -> tuple[str, ...]:
    return tuple(s.sql for s in provider_statements() if is_temp_ddl(s.sql))


@pytest.fixture(scope="module")
def planners(stores: dict[str, Path]) -> Iterator[dict[str, Planner]]:
    built = {state: Planner(stores[state], _temp_ddl()) for state in STATES}
    yield built
    for planner in built.values():
        planner.close()


def query_of(sql: str) -> Optional[str]:
    """What the gate plans for ``sql``: the statement itself, the query of a ``CREATE ... AS SELECT``, or None for
    other DDL (no plan)."""
    text = without_comments(sql)
    if not _DDL.match(text):
        return sql
    m = _DDL_QUERY.search(text)
    return m.group(1) if m else None


def _plannable() -> list[sql_registry.Statement]:
    return [s for s in provider_statements() if query_of(s.sql) is not None]


@pytest.mark.parametrize("name", [s.name for s in _plannable()])
def test_every_registered_statement_passes_the_plan_gate_in_all_four_states(name: str, planners: dict[str, Planner]):
    statement = sql_registry.get(name)
    sql = query_of(statement.sql)
    assert sql is not None
    findings = {}
    for state in STATES:
        own, programs = planners[state].plan(sql)                      # raises when it does not prepare
        problems = judge(statement, own, programs)
        if problems:
            findings[state] = problems + [f"plan: {own + programs}"]
    assert not findings, f"{name} ({statement.module}): {findings}"


# The backfill's probe and UPDATE walk the partial index of unowned origin rows (P2 row E1), never the table: their
# declared expect (``SCAN session_origins``) matches either path, so the index is pinned here, in every state. A pin
# naming ``USING INDEX`` also takes ``USING COVERING INDEX`` of the same index (SQLite 3.44.6 reads the UPDATE's walk
# covering, 3.53.1 does not): the same access, never worse; the table scan, another index or an automatic one fails.
@pytest.mark.parametrize("name, access", [
    ("sessions.backfill_owners.probe", "SCAN session_origins USING COVERING INDEX sc4_origins_unowned"),
    ("sessions.backfill_owners", "SCAN session_origins USING INDEX sc4_origins_unowned"),
])
def test_the_owner_backfill_walks_the_unowned_origins_index_in_all_four_states(name: str, access: str,
                                                                              planners: dict[str, Planner]):
    accepted = {access, access.replace(" USING INDEX ", " USING COVERING INDEX ")}
    for state in STATES:
        own, _ = planners[state].plan(sql_registry.get(name).sql)
        assert accepted & set(own), f"{name} in {state}: {own}"


_TREE = re.compile(r"^(?:[|`]--|\|  |   )+")


def cli_plans(directory: Path, layout: int, temp_ddl: tuple[str, ...], sql: str) -> tuple[list[str], list[str], list[str]]:
    """``sql`` planned by the ``sqlite3`` CLI on the files at ``directory`` in ``layout``: its plan with foreign keys
    and ``.eqp`` triggers off, its plan with both on (``.eqp trigger``), each run inside ``BEGIN``/``ROLLBACK``, and
    the CLI's parse errors (a statement that does not prepare)."""
    assert CLI is not None
    main, attached = LAYOUTS[layout]
    script = [".bail off", ".headers off", ".dbconfig defensive off"]
    script += [f"ATTACH '{directory / name}' AS {schema};" for schema, name in attached]
    script += [ddl.rstrip().rstrip(";") + ";" for ddl in temp_ddl]
    for marker, keys, eqp in (("@@own", "OFF", "on"), ("@@full", "ON", "trigger")):
        script += [f".print {marker}", f"PRAGMA foreign_keys = {keys};", f".eqp {eqp}", "BEGIN;",
                   sql.rstrip().rstrip(";") + ";", "ROLLBACK;", ".eqp off"]
    run = subprocess.run([CLI, str(directory / main)], input="\n".join(script) + "\n", capture_output=True, text=True,
                         timeout=120, check=False)
    sections: dict[str, list[str]] = {"@@own": [], "@@full": []}
    current: Optional[list[str]] = None
    for raw in run.stdout.splitlines():
        if raw in sections:
            current = sections[raw]
        elif current is not None and (m := _TREE.match(raw)) and raw[m.end():].strip():
            current.append(raw[m.end():].strip())
    errors = [line for line in run.stderr.splitlines() if "Parse error" in line]
    return sections["@@own"], sections["@@full"], errors


@pytest.fixture(scope="module")
def cli_stores(stores: dict[str, Path], tmp_path_factory) -> dict[str, Path]:
    if CLI is None:
        pytest.skip("the sqlite3 CLI is not on PATH: its .eqp trigger plans cannot be taken")
    root = tmp_path_factory.mktemp("g2-cli")
    return {state: _copy_store(stores[state], root / state) for state in STATES}


def is_write(sql: str) -> bool:
    """Whether ``sql`` (comments aside) is an INSERT, REPLACE, UPDATE or DELETE, behind a WITH clause or not."""
    return bool(_WRITES.match(without_comments(sql)))


def _writes() -> list[str]:
    return [s.name for s in _plannable() if is_write(query_of(s.sql) or "")]


@pytest.mark.parametrize("name", _writes())
def test_every_registered_write_fires_no_scanning_program_under_the_cli(name: str, planners: dict[str, Planner],
                                                                        cli_stores: dict[str, Path]):
    statement = sql_registry.get(name)
    sql = query_of(statement.sql)
    assert sql is not None
    findings = {}
    for state in STATES:
        planners[state].plan(sql)
        own, full, errors = cli_plans(cli_stores[state], planners[state].layouts[sql], _temp_ddl(), sql)
        scans = program_flags(programs_of(own, full))
        if errors or scans:
            findings[state] = {"cli errors": errors, "program scans": scans, "plan": full}
    assert not findings, f"{name} ({statement.module}): {findings}"


def test_every_registered_temp_definition_runs(planners: dict[str, Planner]):
    for state in STATES:
        for layout in range(len(LAYOUTS)):
            planners[state].conn(layout)               # each runs every registered CREATE TEMP statement


# ------------------------------------------------------------------ the gate's own rules, on known plans

_GATE_SCHEMA = """
CREATE TABLE parent(id TEXT PRIMARY KEY, created REAL) STRICT;
CREATE TABLE child(id INTEGER PRIMARY KEY, parent_id TEXT NOT NULL REFERENCES parent(id) ON DELETE CASCADE, v TEXT)
    STRICT;
CREATE TABLE indexed_child(id INTEGER PRIMARY KEY, parent_id TEXT NOT NULL REFERENCES parent(id) ON DELETE CASCADE)
    STRICT;
CREATE INDEX indexed_child_parent ON indexed_child(parent_id);
CREATE TABLE audit(id INTEGER PRIMARY KEY, what TEXT) STRICT;
CREATE TRIGGER parent_audit AFTER DELETE ON parent BEGIN DELETE FROM audit WHERE what = old.id; END;
CREATE VIRTUAL TABLE words USING fts5(content, content='', contentless_delete=1);
CREATE TABLE copied(x TEXT) STRICT;
CREATE TRIGGER copied_audit AFTER INSERT ON copied BEGIN
    INSERT INTO audit(what) SELECT v FROM child AS "CONSTANT ROW";
END;
CREATE TABLE noted(x TEXT) STRICT;
CREATE TRIGGER noted_audit AFTER INSERT ON noted BEGIN INSERT INTO audit(what) SELECT new.x; END;
"""


def _statement(sql: str, *, reason: Optional[str] = None, expect: Optional[str] = None) -> sql_registry.Statement:
    return sql_registry.Statement(name="probe", cls="admin", sql=sql, reason=reason, expect=expect, module="probe")


def test_a_primary_key_expect_reads_the_rowid_key_autoindex_of_turns_and_receipts_only():
    for line in ("SEARCH r USING INDEX sqlite_autoindex_receipts_1 (key>? AND key<?)",
                 "SEARCH r USING COVERING INDEX sqlite_autoindex_receipts_1 (key>? AND key<?)"):
        assert expect_seen("SEARCH r USING PRIMARY KEY (key>? AND key<?)", [line])
    assert expect_seen("SEARCH t USING PRIMARY KEY (id=?)", ["SEARCH t USING INDEX sqlite_autoindex_turns_1 (id=?)"])
    for line in ("SEARCH r USING INDEX sqlite_autoindex_state_meta_1 (key=?)",
                 "SEARCH r USING INDEX p1_receipts_key (key=?)",
                 "SEARCH t USING INDEX sqlite_autoindex_turns_2 (principal_id=?)"):
        assert not expect_seen("SEARCH r USING PRIMARY KEY (key=?)", [line])


def test_the_gate_rejects_unreasoned_scans_missing_paths_and_program_scans(tmp_path: Path):
    for name in FILES:
        with closing(sqlite3.connect(str(tmp_path / name))) as conn:
            conn.executescript(_GATE_SCHEMA)
    planner = Planner(tmp_path, ("CREATE TEMP TABLE IF NOT EXISTS _probe_ids(id TEXT PRIMARY KEY) WITHOUT ROWID",))
    try:
        seek = "SELECT v FROM child WHERE id = ?"
        assert judge(_statement(seek), *planner.plan(seek)) == []
        scan = "SELECT v FROM child WHERE v = ?"
        assert "unreasoned" in judge(_statement(scan), *planner.plan(scan))[0]
        assert judge(_statement(scan, reason="bounded", expect="SCAN child"), *planner.plan(scan)) == []
        assert "unreasoned" in judge(_statement(scan, reason="bounded"), *planner.plan(scan))[0]     # no access path
        aliased = "SELECT v FROM child AS store WHERE v = ?"                        # an alias excuses nothing
        assert "unreasoned" in judge(_statement(aliased), *planner.plan(aliased))[0]
        # A statement's own CTE or subquery is scanned like any table: the reason says what bounds it.
        for own_sub, path in (("WITH work AS MATERIALIZED (SELECT id FROM child WHERE id = ?) SELECT id FROM work",
                               "SEARCH child"),
                              ("WITH work AS MATERIALIZED (SELECT id FROM child WHERE id < ?) SELECT id FROM work",
                               "SEARCH child USING INTEGER PRIMARY KEY (rowid<?)"),
                              ("SELECT n FROM (SELECT id AS n FROM child WHERE id = ? UNION SELECT id FROM parent "
                               "WHERE id = ?)", "SEARCH parent")):
            plan = planner.plan(own_sub)
            assert "unreasoned" in judge(_statement(own_sub), *plan)[0], (own_sub, plan)
            assert judge(_statement(own_sub, reason="one key", expect=path), *plan) == [], (own_sub, plan)
        # A stored table's scan is never excused by the name it prints under.
        for disguised in ("WITH work AS MATERIALIZED (SELECT 1 AS n) SELECT (SELECT sum(v) FROM child AS work) FROM work",
                          "WITH child AS MATERIALIZED (SELECT 1 AS n) SELECT (SELECT count(*) FROM main.child) FROM child",
                          'SELECT sum(v) FROM child AS "CONSTANT ROW"',
                          'SELECT v FROM child AS "CONSTANT ROW" WHERE v = ?',
                          'SELECT 1 FROM (SELECT 1) CROSS JOIN child AS "CONSTANT ROW"',
                          'SELECT sum(v) FROM child AS "m VIRTUAL TABLE INDEX 0:"',
                          'SELECT words.rowid FROM words CROSS JOIN child AS "words VIRTUAL TABLE INDEX 0:M1" '
                          'WHERE words MATCH ?',
                          'SELECT sum(v) FROM child AS "m VIRTUAL TABLE INDEX 0:" WHERE 1 OR EXISTS(SELECT rowid FROM words)',
                          'SELECT sum(v) FROM (SELECT v, (SELECT rowid FROM words LIMIT 1) AS unused '
                          'FROM child AS "m VIRTUAL TABLE INDEX 0:")',
                          'SELECT rowid FROM words AS "w VIRTUAL TABLE INDEX 0:M1" WHERE rowid = ?'):
            plan = planner.plan(disguised)
            found = judge(_statement(disguised), *plan)
            assert found and "unreasoned" in found[0], (disguised, plan)
        # A virtual table's scan (FTS5 index, table-valued function) needs a reason like any scan, and passes with one.
        for virtual in ("SELECT rowid FROM words WHERE words MATCH ?",
                        'SELECT rowid FROM words AS "my words" WHERE "my words" MATCH ?', "SELECT count(*) FROM words",
                        "SELECT rowid FROM words(?)", "SELECT * FROM words WHERE words MATCH ? UNION ALL SELECT ?",
                        "SELECT value FROM json_each(?)",
                        "SELECT v FROM child WHERE id IN (SELECT value FROM json_each(?))",
                        "SELECT a.rowid FROM words AS a CROSS JOIN words AS b ON b.rowid = a.rowid",
                        "WITH hits AS (SELECT rowid FROM words WHERE words MATCH ?) SELECT rowid FROM hits",
                        "SELECT rowid, bm25(words) FROM words WHERE words MATCH ? ORDER BY rank LIMIT 5"):
            plan = planner.plan(virtual)
            assert any("VIRTUAL TABLE INDEX" in line for line in plan[0]), (virtual, plan)
            assert "unreasoned" in judge(_statement(virtual), *plan)[0], (virtual, plan)
            assert judge(_statement(virtual, reason="bounded match", expect="VIRTUAL TABLE INDEX"), *plan) == [], (
                virtual, plan)
        for constant in ("SELECT 1", "SELECT ? + 1", "INSERT INTO audit(what) SELECT 'x'"):
            plan = planner.plan(constant)
            assert "SCAN CONSTANT ROW" in plan[0] and judge(_statement(constant), *plan) == [], (constant, plan)
        assert "missing" in judge(_statement(scan, reason="bounded", expect="SEARCH child"), *planner.plan(scan))[0]
        sort = "SELECT id FROM child ORDER BY v"
        assert any("TEMP B-TREE" in p for p in judge(_statement(sort), *planner.plan(sort)))
        # A delete whose cascade and trigger scan their tables: excused by no reason, and invisible without programs.
        delete = "DELETE FROM parent WHERE id = ?"
        own, programs = planner.plan(delete)
        assert len(own) == 1 and own[0].startswith("SEARCH parent USING")
        assert any(line.startswith("SCAN child") for line in programs)
        assert any(line.startswith("SCAN audit") for line in programs)
        assert not any("indexed_child" in line and line.startswith("SCAN") for line in programs)
        found = judge(_statement(delete, reason="anything", expect="SEARCH parent"), own, programs)
        assert len(found) == 1 and "program scans" in found[0] and "SCAN child" in found[0]
        # A registered TEMP table plans like any table on every layout.
        temp = "SELECT child.v FROM temp._probe_ids CROSS JOIN child ON child.parent_id = _probe_ids.id"
        own = planner.plan(temp)[0]
        assert any(line.startswith("SCAN temp._probe_ids") for line in own)
        assert flags(own) == [line for line in own if line.startswith("SCAN temp._probe_ids")]
        # A table built from a query is planned by its query.
        built = query_of("CREATE TEMP TABLE pending AS SELECT * FROM child WHERE v = ?")
        assert built == "SELECT * FROM child WHERE v = ?"
        assert "unreasoned" in judge(_statement(built), *planner.plan(built))[0]
        assert query_of("CREATE TEMP TABLE pending AS /* rows */ SELECT * FROM child WHERE v = ?").strip() == built
        assert query_of("-- rows\nCREATE TEMP TABLE pending AS\nSELECT * FROM child WHERE v = ?").strip() == built
        assert query_of("CREATE TEMP TABLE IF NOT EXISTS t(id TEXT PRIMARY KEY)") is None
        assert query_of("/* x */ SELECT 1") == "/* x */ SELECT 1"
        assert is_temp_ddl("-- set up\nCREATE TEMP TABLE pending(id INTEGER PRIMARY KEY)")
        assert is_temp_ddl("/* x */ CREATE TEMPORARY TABLE pending(id INTEGER PRIMARY KEY)")
        assert not is_temp_ddl("CREATE TABLE pending(id INTEGER PRIMARY KEY) -- CREATE TEMP TABLE")
        # Writes are picked for the CLI by what SQLite reads, comments aside.
        assert all(map(is_write, ("-- expired\nDELETE FROM child", "/* a */ UPDATE child SET v = 1",
                                  "WITH r AS (SELECT 1) INSERT INTO audit(id) SELECT 1 FROM r")))
        assert not any(map(is_write, ("SELECT 1 -- DELETE FROM child", "/* UPDATE child */ SELECT 1")))
        if CLI is not None:                     # the CLI's .eqp trigger sees the same programs
            cli_own, cli_full, errors = cli_plans(tmp_path, 0, (), delete)
            assert errors == [] and len(cli_own) == 1
            assert {line.split(" USING")[0] for line in program_flags(programs_of(cli_own, cli_full))} >= {
                "SCAN child", "SCAN audit"}
            assert cli_plans(tmp_path, 0, (), "DELETE FROM no_such_table")[2]
        # A trigger's table scan aliased "CONSTANT ROW" is not the statement's own constant row, in process or under
        # the CLI; a constant-row write firing a trigger that scans nothing passes both.
        for write, scans in (("INSERT INTO copied(x) SELECT 'a'", True), ("INSERT INTO noted(x) SELECT 'a'", False)):
            own, programs = planner.plan(write)
            assert "SCAN CONSTANT ROW" in own and ("SCAN CONSTANT ROW" in programs) == scans, (write, own, programs)
            found = judge(_statement(write), own, programs)
            assert (found != [] and "program scans" in found[0]) if scans else found == [], (write, found)
            if CLI is not None:
                cli_own, cli_full, errors = cli_plans(tmp_path, 0, (), write)
                assert errors == [] and bool(program_flags(programs_of(cli_own, cli_full))) == scans, (
                    write, cli_own, cli_full)
        # A program line is never a constant row: the exemption holds in the statement's own plan only.
        program_constant = [PlanLine("SCAN CONSTANT ROW", 0)]
        assert "program scans" in judge(_statement("SELECT 1"), [], program_constant)[0]
    finally:
        planner.close()


def test_null_params_bind_every_parameter_form():
    assert null_params("SELECT ?1, ?2, ?1") == (None, None)
    assert null_params("SELECT ?, ?, ?") == (None, None, None)
    assert null_params("SELECT :a, :b WHERE x = ':no' -- :c") == {"a": None, "b": None}
    assert null_params("SELECT '?', 1") == ()
    assert null_params("SELECT ?1, ?") == (None, None)
    assert null_params("SELECT ?3, ?, ?1") == (None,) * 4
    assert null_params("SELECT @a, $b, :c") == {"a": None, "b": None, "c": None}


# ------------------------------------------------------------------ the runtime registration audit

_PROBE_MODULE = "persistence.sqlite_v2._audit_probe"
_PROBE_SOURCE = """
def run(holder, sql, params=()):
    with holder.read() as conn:
        return conn.execute(sql, params).fetchall()
"""


def test_the_runtime_audit_records_unregistered_repository_sql_only(tmp_path: Path):
    registered = sql_registry.declare("test.audit.probe", "admin", "SELECT COUNT(*) FROM migrations WHERE name = ?1")
    run = provider_module(_PROBE_MODULE, _PROBE_SOURCE).run
    holder = StoreHolder(tmp_path / "state.db")
    try:
        drain_unregistered()
        run(holder, "SELECT name FROM migrations")
        found = drain_unregistered()
        assert [(f.module, f.sql) for f in found] == [(_PROBE_MODULE, "SELECT name FROM migrations")]
        holder.write(lambda conn: conn.execute("INSERT INTO migrations(name, applied_at) VALUES ('x', 1)"))
        with holder.read() as conn:                                  # a test's own statements are not repository SQL
            conn.execute("SELECT name FROM migrations").fetchall()
        with holder.read() as conn:
            conn.execute(registered, ("x",)).fetchall()
        run(holder, "PRAGMA user_version")                           # not counted: never audited
        assert drain_unregistered() == []
        assert run(holder, registered, ("x",)) == [(1,)]           # registered text from repository code passes
        assert drain_unregistered() == []
    finally:
        holder.close()


def test_the_audit_holds_the_whole_package_but_migrate():
    assert is_provider_module("persistence.sqlite_v2.conversation.messages")
    assert is_provider_module("persistence.sqlite_v2")
    assert not is_provider_module("persistence.sqlite_v2.migrate._fwd_plan")
    assert not is_provider_module("persistence.sqlite.conversation")
    assert not is_provider_module("tests.persistence_sqlite_v2.test_query_plans")


def test_registered_reads_of_the_implemented_core_run_audited(tmp_path: Path):
    # The shared helpers every repository reads through execute only registered statements.
    from persistence.sqlite_v2 import _lineage
    from persistence.sqlite_v2.projections import rollup

    seeded = _fresh_store(tmp_path / "store")
    seed_store(seeded, sessions=12)
    holder = StoreHolder(seeded / "state.db")
    try:
        drain_unregistered()
        with holder.read(snapshot=True) as conn:
            assert _lineage.resolve_session_id(conn, "s0005") == "s0005"
            assert _lineage.lineage_session_ids(conn, "s0005") == ("s0004", "s0005")
            assert rollup.read_session_totals(conn, "s0003").message_count >= 0
            assert set(rollup.read_batch_previews(conn, ["s0001", "s0002"])) == {"s0001", "s0002"}
        holder.usage_buffer.enqueue({"session_id": "s0001", "at": 1.0, "input_tokens": 3})
        holder.drain_usage()
        assert drain_unregistered() == []
    finally:
        holder.close()


def test_a_stub_gate_names_the_modules_still_stubbed():
    pending = [name.removeprefix("persistence.sqlite_v2.") for name in v2.stub_modules()]
    if not pending:
        require_implemented("conversation.sessions")             # nothing stubbed: the gate never skips
        return
    with pytest.raises(pytest.skip.Exception, match=re.escape(pending[0])):
        require_implemented(pending[0])


# ------------------------------------------------------------------ the contract harness over the canonical schema
# ``tests/contracts/_sqlite_v2_backend.py`` registers ``sqlite-v2`` only once no provider module is a stub; until then
# its seams are proved here: every statement they run plans against the canonical schema in all four states, and every
# seam that writes rows directly (no repository verb) leaves the canonical rows it promises.

@pytest.mark.parametrize("index", range(len(seams.SEAM_STATEMENTS)))
def test_every_seam_statement_plans_against_the_canonical_schema(index: int, planners: dict[str, Planner]):
    sql = seams.SEAM_STATEMENTS[index]
    for state in STATES:
        planners[state].plan(sql)                                         # raises when it does not prepare


def test_registration_waits_for_every_stub_to_clear(monkeypatch: pytest.MonkeyPatch):
    registered: dict[str, Any] = {}
    scopes = (profile_scope("profile-a"),)
    _sqlite_v2_backend.register(lambda name, factory: registered.setdefault(name, factory), scopes)
    assert ("sqlite-v2" in registered) is (not v2.stub_modules())
    monkeypatch.setattr(v2, "stub_modules", lambda: ("persistence.sqlite_v2.health",))
    assert not _sqlite_v2_backend._sqlite_v2_backend_ready()
    monkeypatch.setattr(v2, "stub_modules", lambda: ())
    registered.clear()
    _sqlite_v2_backend.register(lambda name, factory: registered.setdefault(name, factory), scopes)
    assert list(registered) == ["sqlite-v2"]


@pytest.fixture
def contract_backend() -> Iterator[seams.ContractSQLiteV2Backend]:
    with _sqlite_v2_backend._open_sqlite_v2_backend((profile_scope("profile-a"), profile_scope("profile-b"))) as backend:
        yield backend


def _raw_session(store: Any, sid: str, *, source: str = "cli") -> None:
    def write(conn: Any) -> None:
        conn.execute("INSERT OR IGNORE INTO principals(id, kind, created_at) VALUES ('uid:1', 'person', 0)")
        conn.execute("INSERT INTO sessions(id, owner_principal_id, created_via, created_at) VALUES (?, 'uid:1', ?, 1)",
                     (sid, source))
        conn.execute("INSERT INTO session_origins(session_id, source, updated_at) VALUES (?, ?, 1)", (sid, source))
    store.holder().write(write)


def _one(store: Any, sql: str, params: tuple = ()) -> Any:
    with store.holder().read() as conn:
        return conn.execute(sql, params).fetchone()


def test_the_backend_serves_named_and_extra_profiles_with_seams(contract_backend: seams.ContractSQLiteV2Backend):
    a = contract_backend.open(profile_scope("profile-a"))
    extra = contract_backend.open(ProfileScope(profile_dir=Path("/contract-homes/profiles/profile-c"), name="profile-c"))
    assert isinstance(a, seams._ContractStore) and isinstance(extra, seams._ContractStore)
    assert extra.store_path.parent == contract_backend.root / "profiles" / "profile-c"
    for attribute, name, _seam in seams._SEAMS:
        assert callable(getattr(getattr(a, attribute), name))
    a.ready()
    assert (contract_backend.root / "profiles" / "profile-a" / "state.db").exists()


def test_ledger_epoch_receipt_and_retirement_seams_write_the_canonical_rows(
        contract_backend: seams.ContractSQLiteV2Backend):
    scope = profile_scope("profile-a")
    store: Any = contract_backend.open(scope)
    _raw_session(store, "s1")
    assert [contract_backend.begin_epoch(scope, "i-1"), contract_backend.begin_epoch(scope, "i-2")] == [1, 2]
    store.sessions.seed_ledger_admission("s1")
    store.sessions.seed_ledger_admission("s1", status="started")
    with store.holder().read() as conn:
        assert conn.execute("SELECT ordinal, status, owner_epoch, generation FROM turns WHERE session_id = 's1' "
                            "ORDER BY ordinal").fetchall() == [(1, "queued", None, None), (2, "started", 0, 0)]
    store.runtime.seed_local_receipt("s1", {"b": 2, "a": 1})
    store.runtime.seed_retirement("s1", expires=True)
    with store.holder().read() as conn:
        assert conn.execute("SELECT kind, session_id, result_json FROM receipts WHERE key = 'create:s1'"
                            ).fetchone() == ("create", "s1", '{"a":1,"b":2}')
        assert conn.execute("SELECT kind, session_id, expiring FROM receipts WHERE key = 'retired_session:s1'"
                            ).fetchone() == ("retired_session", "s1", 1)
    with pytest.raises(KeyError):
        store.sessions.seed_ledger_admission("missing")


def test_archive_and_deferred_rebuild_seams(contract_backend: seams.ContractSQLiteV2Backend):
    store: Any = contract_backend.open(profile_scope("profile-a"))
    _raw_session(store, "s1")
    store.usage.set_session_archived("s1", True)
    assert _one(store, "SELECT principal_id, archived FROM session_views WHERE session_id = 's1'") == ("uid:1", "user")
    store.usage.set_session_archived("s1", False)
    assert _one(store, "SELECT archived FROM session_views WHERE session_id = 's1'") == (None,)
    with pytest.raises(KeyError):
        store.usage.set_session_archived("missing", True)
    progress = ("SELECT p.deferred_total, p.deferred_indexed, s.indexed_through_msg "
                "FROM pj.projection_state p, pj.search_state s")
    assert _one(store, progress) == (None, None, 0)
    store.search.seed_deferred_rebuild(10, 4)
    assert _one(store, progress) == (10, 4, 0)              # the feeder cursor is never written
    store.search.seed_deferred_rebuild(10, -5)                 # progress as stored, never clamped
    assert _one(store, progress) == (10, -5, 0)
    store.search.seed_deferred_rebuild(0, 0)
    assert _one(store, progress) == (0, 0, 0)


def test_cover_entries_give_rows_their_visibility(contract_backend: seams.ContractSQLiteV2Backend):
    store: Any = contract_backend.open(profile_scope("profile-a"))
    _raw_session(store, "s1")

    def entries(conn: Any) -> list[int]:
        return [conn.execute("INSERT INTO messages(session_id, seq, kind, role, created_at) "
                             "VALUES ('s1', ?, 'message', 'user', 1)", (seq,)).lastrowid for seq in (1, 2)]
    first, second = store.holder().write(entries)
    store.holder().write(lambda conn: seams._cover(conn, first, RowVisibility.REWOUND))
    store.holder().write(lambda conn: seams._cover(conn, second, RowVisibility.COMPACTION_ARCHIVED))
    with store.holder().read() as conn:
        assert conn.execute("SELECT seq, kind, from_seq, to_seq, edit_op FROM messages WHERE seq > 2 ORDER BY seq"
                            ).fetchall() == [(3, "edit", 1, 1, "deactivate"), (4, "prune", 2, 2, None)]


def test_raw_cells_land_in_their_canonical_homes(contract_backend: seams.ContractSQLiteV2Backend):
    store: Any = contract_backend.open(profile_scope("profile-a"))
    _raw_session(store, "s1", source="telegram")
    cells = contract_backend.scope_store(profile_scope("profile-a"))["sessions"]
    cells["s1"].update(started_at=datetime(2026, 1, 2, tzinfo=UTC), ended_at=5.0, end_reason="done",
                       last_activity_at=7.0, chat_id="c9", tool_call_count=3)
    cells["s1"]["model"] = "m1"
    cells["s1"]["model_config"] = '{"a": 1}'
    cells["s1"]["model_config"] = "  "
    assert _one(store, "SELECT created_at, ended_at, end_reason FROM sessions WHERE id = 's1'") == (
        datetime(2026, 1, 2, tzinfo=UTC).timestamp(), 5.0, "done")
    assert _one(store, "SELECT activity_at FROM session_runtime WHERE session_id = 's1'") == (7.0,)
    assert _one(store, "SELECT chat_id FROM session_origins WHERE session_id = 's1'") == ("c9",)
    with store.holder().read() as conn:
        prefixes = conn.execute("SELECT m.seq, p.model, p.model_config_json, p.cwd FROM messages m "
                                "JOIN prefixes p ON p.sha256 = m.prefix_sha256 WHERE m.kind = 'prefix' ORDER BY m.seq"
                                ).fetchall()
    assert prefixes == [(1, "m1", None, None), (2, "m1", '{"a": 1}', None), (3, "m1", None, None)]
    cells["s1"]["model_config"] = "{not json"                       # what only damage leaves: the CHECK is off for it alone
    assert _one(store, "SELECT p.model_config_json FROM messages m JOIN prefixes p ON p.sha256 = m.prefix_sha256 "
                       "WHERE m.kind = 'prefix' ORDER BY m.seq DESC LIMIT 1") == ("{not json",)
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        store.holder().write(lambda conn: conn.execute(
            "INSERT INTO prefixes(sha256, model_config_json, created_at) VALUES (?, '{not json', 1)", ("0" * 64,)))
    with pytest.raises(KeyError):
        cells["s1"]["no_such_column"] = 1
    with pytest.raises(KeyError):
        cells["missing"]


def test_session_db_reads_the_usage_ledger_as_the_legacy_table(contract_backend: seams.ContractSQLiteV2Backend):
    scope = profile_scope("profile-a")
    store: Any = contract_backend.open(scope)
    _raw_session(store, "s1")

    def ledger(conn: Any) -> None:
        conn.executemany("INSERT INTO usage(session_id, entry, at, model, input_tokens) VALUES ('s1', 'call', ?, 'm', 10)",
                         [(1.0,), (2.0,)])
        conn.execute("INSERT INTO usage(session_id, entry, at, model, api_calls) VALUES ('s1', 'route', 3.0, 'm', 0)")
    store.holder().write(ledger)
    store.holder().usage_buffer.enqueue({"session_id": "s1", "at": 4.0, "model": "m", "input_tokens": 5})
    row = contract_backend.session_db(scope)._read_one(
        "SELECT session_id, model, api_call_count, input_tokens, first_seen, last_seen FROM session_model_usage")
    assert tuple(row) == ("s1", "m", 3, 25, 1.0, 4.0)                      # the buffered row was drained first
    with pytest.raises(sqlite3.OperationalError):
        contract_backend.session_db(scope)._read_all("DELETE FROM sessions")      # read-only


def test_replace_and_close_under_reach_the_open_handles(contract_backend: seams.ContractSQLiteV2Backend):
    scope = profile_scope("profile-a")
    store: Any = contract_backend.open(scope)
    _raw_session(store, "s1")
    holder = store.holder()
    if os.name != "nt":                                             # Windows refuses to replace a file that is open
        contract_backend.replace_store(scope)
        with pytest.raises(StoreFileReplacedError):
            holder.write(lambda conn: conn.execute("UPDATE sessions SET title = 't' WHERE id = 's1'"))
    fresh: Any = contract_backend.open(profile_scope("profile-b"))
    fresh.ready()
    fresh_holder = fresh.holder()
    contract_backend.close_store_under(profile_scope("profile-b"))
    assert fresh_holder.closed
