"""The prefix split (P2 row C1, variant split3): ``prefixes`` names its prompt and tools texts by the sha256 of each,
and the texts live once each in ``prefix_prompts`` and ``prefix_tools``.

Every reader returns the record it returned when the texts sat in ``prefixes`` (both texts set, one unset, both
unset, ``''`` against unset); a text shared by two prefixes is stored once; a write that keeps both texts runs no body
statement, and one that changes a text runs exactly one; admin salvage and the profile move carry the bodies.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

from persistence import SessionId
from persistence.conversation.sessions import NewSession, SessionQuery, SessionWindow
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
from persistence.sqlite_v2 import sql_registry
from persistence.sqlite_v2._holder import StoreHolder
from persistence.sqlite_v2.admin import V2ProfileRepairAdmin, V2StoreAdmin, _holders
# The store fixture (a fresh sqlite-v2 store handle) comes with the budget helpers.
from tests.persistence_sqlite_v2.test_stmt_budgets import store
from tests.persistence_sqlite_v2.test_workers_session import Worker
from tests.persistence_sqlite_v2 import statement_counting

PROMPT = "be brief"
TOOLS = json.dumps([{"name": "terminal"}])


def digest(text: Optional[str]) -> Optional[str]:
    return None if text is None else hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def raw(store: Any, sql: str, params: tuple = ()) -> list[tuple]:
    return store.holder().write(lambda conn: conn.execute(sql, params).fetchall())


@contextmanager
def counted() -> Iterator[list[str]]:
    """The counted statements every holder runs inside the block."""
    seen: list[str] = []

    def observe(_holder_obj: Any, sql: str, _many: bool) -> None:
        seen.append(sql)
    statement_counting.add_statement_observer(observe)
    try:
        yield seen
    finally:
        statement_counting.remove_statement_observer(observe)


def body_writes(seen: list[str]) -> list[str]:
    return [sql for sql in seen if "INTO prefix_prompts" in sql or "INTO prefix_tools" in sql]


def make(store: Any, sid: str, prompt: Optional[str], tools: Optional[str]) -> None:
    store.sessions.create(NewSession(SessionId(sid), "cli", system_prompt=prompt, model="m1"))
    if tools is not None:
        store.sessions.update_tool_pin(SessionId(sid), json.loads(tools))


# ------------------------------------------------------------------ readers: the same record as before the split

@pytest.mark.parametrize("prompt, tools", [(PROMPT, TOOLS), (PROMPT, None), (None, TOOLS), (None, None), ("", "[]")],
                         ids=["both", "tools-unset", "prompt-unset", "both-unset", "both-empty"])
def test_every_reader_returns_the_record_it_returned_before_the_split(store: Any, prompt: Optional[str],
                                                                      tools: Optional[str]):
    make(store, "s", prompt, tools)
    s, sid = store.sessions, SessionId("s")
    record = s.get(sid)
    assert (record.system_prompt, record.system_prompt_hash) == (prompt, digest(prompt))
    assert record.tool_names == tools and record.tool_pin == (None if tools is None else json.loads(tools))
    [listed] = s.list_sessions(SessionQuery(), SessionWindow(limit=5))
    assert (listed.session.system_prompt_hash, listed.session.tool_names) == (digest(prompt), digest(tools))
    assert s.count_with_stored_prompt() == (prompt is not None)


@pytest.mark.parametrize("prompt, tools", [(PROMPT, TOOLS), (PROMPT, None), (None, TOOLS), (None, None), ("", "[]")],
                         ids=["both", "tools-unset", "prompt-unset", "both-unset", "both-empty"])
def test_the_prefix_names_each_set_text_by_its_hash_in_its_body_table(store: Any, prompt: Optional[str],
                                                                      tools: Optional[str]):
    make(store, "s", prompt, tools)
    assert raw(store, "SELECT x.system_prompt_sha256, x.tools_sha256 FROM messages m CROSS JOIN prefixes x "
                      "ON x.sha256 = m.prefix_sha256 WHERE m.session_id = 's' AND m.kind = 'prefix' "
                      "ORDER BY m.seq DESC LIMIT 1") == [(digest(prompt), digest(tools))]
    assert raw(store, "SELECT sha256, system_prompt FROM prefix_prompts") == ([] if prompt is None
                                                                             else [(digest(prompt), prompt)])
    assert raw(store, "SELECT sha256, tools_json FROM prefix_tools") == ([] if tools is None
                                                                        else [(digest(tools), tools)])


def test_a_model_change_from_usage_keeps_both_texts_and_writes_no_body(store: Any):
    make(store, "s", PROMPT, TOOLS)
    sid = SessionId("s")
    with counted() as seen:
        route = BillingRoute(model="m2", billing_provider="prov", billing_base_url="", billing_mode="api")
        store.usage.queue_usage(sid, UsageDelta(tokens=TokenCounts(input_tokens=5), api_call_count=1, route=route))
        assert store.usage.flush_usage()
    record = store.sessions.get(sid)
    assert record.model == "m2" and (record.system_prompt, record.tool_names) == (PROMPT, TOOLS)
    assert body_writes(seen) == []


# ------------------------------------------------------------------ storage: one body per text

def test_two_prefixes_sharing_a_prompt_store_it_once(store: Any):
    make(store, "a", PROMPT, TOOLS)
    make(store, "b", PROMPT, TOOLS)
    store.sessions.patch_model_config(SessionId("b"), {"k": 1})
    assert raw(store, "SELECT COUNT(*) FROM prefixes")[0][0] >= 3
    assert raw(store, "SELECT sha256 FROM prefix_prompts") == [(digest(PROMPT),)]
    assert raw(store, "SELECT sha256 FROM prefix_tools") == [(digest(TOOLS),)]


# ------------------------------------------------------------------ writes: the body insert is skipped

def test_a_steady_config_patch_runs_five_statements_and_no_body_statement(store: Any):
    """A config change that keeps both texts writes no body and runs five statements: the narrow row read
    (``p1.get.facts``), one primary-key read of the kept prompt and tools texts by hash (``p1.get.texts``), the
    ``prefixes`` insert, the prefix entry and the revision bump.

    This pin was four. The fifth statement is the ``p1.get.texts`` read that 036 pp-a's L03 (V2C-N2) adds to a write
    that changes a facet: the narrow row saves the body columns on every config write and spends this one read when
    the write must re-address the prefix. The supervisor accepted that build on 2026-12-18 ("A's original build
    stands, and the concurrency check at the end is its proof"), and ``test_session_verbs_work.py`` pins the read at exactly one;
    the guide's rule that a statement budget may go down, never up, yields here to that acceptance.
    """
    make(store, "s", PROMPT, TOOLS)
    store.sessions.patch_model_config(SessionId("s"), {"k": 1})          # warm the holder
    with counted() as seen:
        store.sessions.patch_model_config(SessionId("s"), {"k": 2})
    names = {st.sql: st.name for st in sql_registry.all_statements()}
    assert body_writes(seen) == [] and len(seen) == 5, seen
    assert [names.get(sql) for sql in seen].count("p1.get.texts") == 1, seen


def test_a_write_keeping_both_texts_runs_no_body_statement(store: Any):
    make(store, "s", PROMPT, TOOLS)
    with counted() as seen:
        store.sessions.update_system_prompt(SessionId("s"), PROMPT)
        store.sessions.update_tool_pin(SessionId("s"), json.loads(TOOLS))
    assert body_writes(seen) == []


def test_a_changed_text_runs_exactly_one_body_statement(store: Any):
    make(store, "s", PROMPT, TOOLS)
    with counted() as prompt:
        store.sessions.update_system_prompt(SessionId("s"), "be thorough")
    with counted() as tools:
        store.sessions.update_tool_pin(SessionId("s"), [{"name": "web"}])
    assert [("INTO prefix_prompts" in sql) for sql in body_writes(prompt)] == [True]
    assert [("INTO prefix_tools" in sql) for sql in body_writes(tools)] == [True]
    record = store.sessions.get(SessionId("s"))
    assert (record.system_prompt, record.tool_pin) == ("be thorough", [{"name": "web"}])


def test_the_worker_prompt_write_runs_a_body_statement_only_for_a_changed_text(store: Any):
    worker = Worker(store)
    worker.set_session_system_prompt(system_prompt="warm")
    with counted() as same:
        worker.set_session_system_prompt(system_prompt="warm")
    with counted() as changed:
        worker.set_session_system_prompt(system_prompt="be brief")
    assert body_writes(same) == [] and len(body_writes(changed)) == 1
    assert len(changed) == len(same) + 4, (len(same), len(changed))   # p1.get.core is common; +prompt +put +entry +bump


def test_a_compression_child_writes_a_body_only_for_a_text_its_parent_does_not_name(store: Any):
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    make(store, "p", PROMPT, TOOLS)

    def publish(parent: str, child: str, prompt: str) -> None:
        store.lineage.publish_compression_child(
            SessionId(parent), CompressionChild(session_id=SessionId(child), source="cli", system_prompt=prompt),
            [NewMessage(role="user", content="handoff")], require_compression_lease=False)
    with counted() as kept:
        publish("p", "c1", PROMPT)
    with counted() as changed:
        publish("c1", "c2", "be thorough")
    assert body_writes(kept) == []
    assert [("INTO prefix_prompts" in sql) for sql in body_writes(changed)] == [True]
    assert len(changed) == len(kept) + 1, (len(kept), len(changed))
    for sid, prompt in (("c1", PROMPT), ("c2", "be thorough")):
        record = store.sessions.get(SessionId(sid))
        assert (record.system_prompt, record.tool_pin) == (prompt, json.loads(TOOLS))


# ------------------------------------------------------------------ admin: salvage and the profile move

@pytest.fixture(autouse=True)
def _patient_holder_scans(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_holders, "_DARWIN_SCAN_TIMEOUT_S", 60.0)


def _raw(db: Path, sql: str, params: Any = ()) -> list[tuple]:
    with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        return conn.execute(sql, params).fetchall()


def _seeded(directory: Path, sid: str) -> Path:
    """A store holding ``sid`` with one prefix entry whose prefix names both bodies."""
    directory.mkdir(parents=True, exist_ok=True)
    db = directory / "state.db"
    StoreHolder(db).close()
    now = time.time()
    with closing(sqlite3.connect(str(db), isolation_level=None)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN")
        conn.execute("INSERT OR IGNORE INTO principals (id, kind, created_at) VALUES ('uid:1', 'person', 0)")
        conn.execute("INSERT INTO sessions (id, owner_principal_id, created_via, created_at) VALUES (?, 'uid:1', "
                     "'cli', ?)", (sid, now))
        conn.execute("INSERT INTO session_origins (session_id, source, origin_text, updated_at) VALUES (?, 'cli', "
                     "'{}', ?)", (sid, now))
        conn.execute("INSERT INTO prefix_prompts (sha256, system_prompt) VALUES (?, ?)", (digest(PROMPT), PROMPT))
        conn.execute("INSERT INTO prefix_tools (sha256, tools_json) VALUES (?, ?)", (digest(TOOLS), TOOLS))
        conn.execute("INSERT INTO prefixes (sha256, system_prompt_sha256, tools_sha256, model, created_at) "
                     "VALUES (?, ?, ?, 'm1', ?)", ("a" * 64, digest(PROMPT), digest(TOOLS), now))
        conn.execute("INSERT INTO messages (session_id, seq, kind, created_at, prefix_sha256, prefix_cause) "
                     "VALUES (?, 1, 'prefix', ?, ?, 'prompt')", (sid, now, "a" * 64))
        conn.execute("COMMIT")
    return db


_TEXTS = ("SELECT x.sha256, x.model, pp.system_prompt, pt.tools_json FROM prefixes x "
          "LEFT JOIN prefix_prompts pp ON pp.sha256 = x.system_prompt_sha256 "
          "LEFT JOIN prefix_tools pt ON pt.sha256 = x.tools_sha256 ORDER BY x.sha256")


def test_salvage_carries_a_prefix_with_both_bodies(tmp_path: Path):
    db = _seeded(tmp_path / "home", "s")
    out = tmp_path / "out" / "state.db"
    out.parent.mkdir()
    report = V2StoreAdmin(db, read_only=False).recover_transcripts(db, out)
    assert report["complete"] is True and report["verified"] is True
    for table in ("prefixes", "prefix_prompts", "prefix_tools"):
        assert _raw(out, f"SELECT * FROM {table} ORDER BY sha256") == _raw(db, f"SELECT * FROM {table} ORDER BY sha256")
    assert _raw(out, _TEXTS) == [("a" * 64, "m1", PROMPT, TOOLS)]


def test_the_profile_move_carries_the_body_rows_its_prefixes_name(tmp_path: Path):
    db = _seeded(tmp_path / "home", "mv")
    target = tmp_path / "target"
    target.mkdir()
    StoreHolder(target / "state.db").close()
    target = target / "state.db"
    payload = V2ProfileRepairAdmin(db, read_only=False).export_session_for_move("mv")
    assert payload is not None
    assert [r["sha256"] for r in payload["tables"]["prefix_prompts"]] == [digest(PROMPT)]
    assert [r["sha256"] for r in payload["tables"]["prefix_tools"]] == [digest(TOOLS)]
    imported = V2ProfileRepairAdmin(target, read_only=False).import_moved_session(payload, profile_name="work")
    assert imported == "imported"
    assert _raw(target, _TEXTS) == [("a" * 64, "m1", PROMPT, TOOLS)]
    assert _raw(target, "PRAGMA foreign_key_check") == []


@pytest.mark.parametrize("damage", ["body-missing", "texts-not-hashes"])
def test_the_profile_import_refuses_a_payload_whose_prefix_cannot_land_whole(tmp_path: Path, damage: str):
    from persistence import PermanentStoreError

    db = _seeded(tmp_path / "home", "mv")
    target = tmp_path / "target"
    target.mkdir()
    StoreHolder(target / "state.db").close()
    target = target / "state.db"
    payload = V2ProfileRepairAdmin(db, read_only=False).export_session_for_move("mv")
    if damage == "body-missing":
        payload["tables"]["prefix_tools"] = []
    else:
        payload["tables"]["prefixes"] = [{**row, "system_prompt_sha256": None, "tools_sha256": None,
                                          "system_prompt": PROMPT, "tools_json": TOOLS}
                                         for row in payload["tables"]["prefixes"]]
    with pytest.raises(PermanentStoreError, match="nothing was written"):
        V2ProfileRepairAdmin(target, read_only=False).import_moved_session(payload, profile_name="work")
    assert _raw(target, "SELECT COUNT(*) FROM sessions") == [(0,)]
    assert _raw(target, "SELECT COUNT(*) FROM prefixes") == [(0,)]


# ------------------------------------------------------------------ migration: the bodies forward, the check, reverse

NOW = 1_800_000_000.0
LEGACY_PINNED = ("c-root", "e-root")


@pytest.fixture(scope="module")
def migrated(tmp_path_factory):
    """The legacy shapes fixture migrated into staged files (as ``migrate/conftest.py`` builds it; a conftest is
    never imported as a module, or pytest stops registering its fixtures for its own directory)."""
    import shutil

    import persistence_assembly
    from persistence.sqlite_v2.migrate import _stage
    from persistence.sqlite_v2.migrate._layout import Layout
    from tests.persistence_sqlite_v2.migrate import legacy_fixture

    home = tmp_path_factory.mktemp("migrated") / "home"
    legacy_fixture.build(home)
    # Two legacy sessions pinning the same tool list: the forward step must store its text once and name it twice.
    with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=home), eager=True) as legacy:
        for sid in LEGACY_PINNED:
            legacy.sessions.update_tool_pin(SessionId(sid), json.loads(TOOLS))
        tools_text = legacy.sessions.get(SessionId(LEGACY_PINNED[0])).tool_names
    with closing(sqlite3.connect(home / "state.db")) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode = DELETE")
    backup = home / "backup" / "state.db"
    backup.parent.mkdir()
    shutil.copyfile(home / "state.db", backup)
    layout = Layout(home)
    layout.work.mkdir(parents=True)
    _stage.create_files(layout, backup, now=NOW)
    _stage.migrate(layout, backup, now=NOW, chunk=3)
    _stage.project(layout, now=NOW)
    return backup, layout, tools_text


def test_the_forward_migration_stores_each_distinct_text_once_and_counts_the_bodies(migrated):
    _backup, layout, tools_text = migrated
    state = layout.staged("state.db")
    with closing(sqlite3.connect(layout.work / "work.db")) as work:
        counts = dict(work.execute("SELECT name, n FROM counts"))
    for table, column, cell in (("prefix_prompts", "system_prompt", "system_prompt_sha256"),
                                ("prefix_tools", "tools_json", "tools_sha256")):
        bodies = _raw(state, f"SELECT sha256, {column} FROM {table}")
        assert all(sha == digest(text) for sha, text in bodies)
        named = {r[0] for r in _raw(state, f"SELECT DISTINCT {cell} FROM prefixes WHERE {cell} IS NOT NULL")}
        assert {sha for sha, _text in bodies} == named
        assert counts[table] == len(bodies)
    assert counts["prefix_prompts"] >= 1
    assert _raw(state, "SELECT sha256, tools_json FROM prefix_tools") == [(digest(tools_text), tools_text)]
    for sid in LEGACY_PINNED:
        assert _raw(state, "SELECT x.tools_sha256 FROM messages m CROSS JOIN prefixes x ON x.sha256 = m.prefix_sha256 "
                           "WHERE m.session_id = ? AND m.kind = 'prefix' ORDER BY m.seq DESC LIMIT 1",
                    (sid,)) == [(digest(tools_text),)]
    assert _raw(state, "SELECT pp.system_prompt FROM messages m CROSS JOIN prefixes x ON x.sha256 = m.prefix_sha256 "
                       "CROSS JOIN prefix_prompts pp ON pp.sha256 = x.system_prompt_sha256 "
                       "WHERE m.session_id = 'fold-a' AND m.kind = 'prefix' ORDER BY m.seq LIMIT 1") == [("sp-a",)]


def test_the_c0_check_faults_on_a_prefix_naming_a_missing_body(migrated, tmp_path: Path):
    import shutil

    from persistence.sqlite_v2.migrate import _checks

    backup, layout, _tools_text = migrated
    staged = tmp_path / "staged"
    shutil.copytree(layout.staged_dir, staged)
    with closing(sqlite3.connect(staged / "state.db")) as conn:
        conn.execute("DELETE FROM prefix_prompts")
        conn.commit()
    failed = {c["name"]: c for c in _checks.run_checks(backup, staged)["checks"] if not c["pass"]}
    assert "C0" in failed                     # (M13, the session-record check, sees the lost prompt too)
    assert any(str(e).startswith("state.db:prefix_prompts:missing:") for e in failed["C0"]["examples"]), failed


def test_the_reverse_migration_reads_the_texts_through_the_body_tables(migrated, tmp_path: Path):
    import persistence_assembly
    from persistence.sqlite import SQLiteBackend
    from persistence.sqlite_v2.migrate import _reverse

    _backup, layout, tools_text = migrated
    target = tmp_path / "rollback" / "state.db"
    target.parent.mkdir()
    _reverse.reverse_build(layout.staged_dir, target, now=NOW, chunk=3)
    scope = persistence_assembly.profile_scope(home=target.parent)
    backend = SQLiteBackend({scope.hermes_home_key: target}, read_only=True)
    try:
        sessions = backend.open(scope).sessions
        assert sessions.get(SessionId("fold-a")).system_prompt == "sp-a"
        assert [sessions.get(SessionId(sid)).tool_names for sid in LEGACY_PINNED] == [tools_text] * 2
    finally:
        backend.close()
