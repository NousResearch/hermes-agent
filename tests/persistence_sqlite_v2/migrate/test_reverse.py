"""The reverse migration: the migrated fixture, with a session written through the provider afterwards, rebuilt as a
legacy store that passes the reverse checks and reads back through the legacy provider."""

from __future__ import annotations

import json
import shutil
import sqlite3
from contextlib import closing

import pytest

import persistence_assembly
from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
from persistence.sqlite_v2.ddl.state import RECEIPT_TYPED, receipt_typed
from persistence.sqlite_v2.migrate import _checks, _reverse

from tests.contracts.authority.test_bindings_api_contract import api_binding

from .conftest import NOW


def _failures(report: dict) -> list[dict]:
    return [check for check in report["checks"] if not check["pass"]]


def _write_new_session(v2_dir) -> None:
    from persistence.sqlite_v2 import SQLiteV2Backend

    scope = persistence_assembly.profile_scope(home=v2_dir)
    backend = SQLiteV2Backend({scope.hermes_home_key: v2_dir / "state.db"})
    try:
        store = backend.open(scope)
        store.sessions.create(NewSession(session_id=SessionId("after"), source="cli", model="m-new"))
        question = store.messages.append(SessionId("after"), NewMessage(role="user", content="aftercanary question"))
        answer = store.messages.append(SessionId("after"), NewMessage(role="assistant", content="aftercanary answer"))
        store.messages.set_reaction(SessionId("after"), answer, "👍", author="user")
        assert [r.emoji for r in store.messages.take_unseen_reactions(SessionId("after"))] == ["👍"]
        store.messages.set_reaction(SessionId("after"), question, "🎉", author="user")
        store.usage.queue_usage(SessionId("after"), UsageDelta(
            tokens=TokenCounts(input_tokens=5), api_call_count=1,
            route=BillingRoute(model="m-new", billing_provider="prov", billing_base_url="", billing_mode="api")))
        assert store.usage.flush_usage()
        epoch = store.runtime.begin_epoch(instance_id="instance-a")
        store.bindings.bind_api(epoch=epoch, binding=api_binding("api-1", declared_key="conv-1"))
    finally:
        backend.close()


def _native_tombstone(v2_dir) -> None:
    """A turn tombstone in the record shape the provider's own delete writes (no imported legacy value)."""
    record = {"id": "adm-native", "ordinal": 1, "intent": "prompt", "status": "terminal", "outcome": "completed",
              "result_sha256": None, "result_text": "native result", "admitted_at": NOW, "settled_at": NOW,
              "retired_at": NOW, "owner_epoch": 1, "generation": 0}
    with closing(sqlite3.connect(v2_dir / "state.db")) as conn:
        [principal] = conn.execute("SELECT owner_principal_id FROM sessions WHERE id = 'after'").fetchone()
        conn.execute("INSERT INTO receipts (key, kind, principal_id, session_id, request_id, digest, result_json,"
                     f" created_at, {', '.join(RECEIPT_TYPED)}) VALUES ('turn_tombstone:adm-native', 'turn_tombstone',"
                     f" ?, 'gone-native', 'req-n', 'digest-n', ?, ?, {', '.join('?' * len(RECEIPT_TYPED))})",
                     (principal, json.dumps(record), NOW, *receipt_typed(record)))
        conn.commit()


@pytest.fixture(scope="module")
def reversed_store(migrated, tmp_path_factory):
    _backup, layout = migrated
    root = tmp_path_factory.mktemp("reverse")
    v2_dir = root / "v2"
    shutil.copytree(layout.staged_dir, v2_dir)
    _write_new_session(v2_dir)
    _native_tombstone(v2_dir)
    target = root / "rollback" / "work" / "state.db"
    target.parent.mkdir(parents=True)
    _reverse.reverse_build(v2_dir, target, now=NOW, chunk=3)
    return v2_dir, target


def test_the_rebuilt_store_passes_every_reverse_check(reversed_store):
    v2_dir, target = reversed_store
    report = _checks.run_reverse_checks(v2_dir, target)
    assert report["all_pass"], json.dumps(_failures(report), indent=1, default=str)


def test_a_session_written_after_the_migration_reads_back_through_the_legacy_provider(reversed_store):
    from persistence.sqlite import SQLiteBackend

    _v2_dir, target = reversed_store
    scope = persistence_assembly.profile_scope(home=target.parent)
    backend = SQLiteBackend({scope.hermes_home_key: target}, read_only=True)
    try:
        rows = backend.open(scope).messages.read_transcript(SessionId("after"))
    finally:
        backend.close()
    assert [(r.role, r.content) for r in rows] == [("user", "aftercanary question"),
                                                   ("assistant", "aftercanary answer")]


def test_the_agent_is_told_only_of_the_reactions_it_was_not_told_of_before(reversed_store, tmp_path):
    from persistence.sqlite import SQLiteBackend

    _v2_dir, target = reversed_store
    shutil.copyfile(target, tmp_path / "state.db")
    scope = persistence_assembly.profile_scope(home=tmp_path)
    backend = SQLiteBackend({scope.hermes_home_key: tmp_path / "state.db"})
    try:
        messages = backend.open(scope).messages
        assert [r.emoji for r in messages.take_unseen_reactions(SessionId("after"))] == ["🎉"]
        assert messages.take_unseen_reactions(SessionId("re")) == ()
    finally:
        backend.close()


def test_the_rebuilt_store_holds_the_original_rows_and_keys(migrated, reversed_store):
    backup, _layout = migrated
    _v2_dir, target = reversed_store
    with closing(sqlite3.connect(backup)) as old, closing(sqlite3.connect(target)) as new:
        def keys(conn):
            return {r[0] for r in conn.execute("SELECT key FROM state_meta")}
        assert keys(old) - keys(new) <= {"message_uid_backfill_id"}
        uids = "SELECT message_uid FROM messages WHERE session_id != 'after' ORDER BY message_uid"
        assert [r[0] for r in old.execute(uids)] == [r[0] for r in new.execute(uids)]


def test_api_bindings_written_after_the_migration_read_back_through_the_legacy_provider(reversed_store):
    from persistence.sqlite import SQLiteBackend

    _v2_dir, target = reversed_store
    scope = persistence_assembly.profile_scope(home=target.parent)
    backend = SQLiteBackend({scope.hermes_home_key: target}, read_only=True)
    try:
        assert backend.open(scope).bindings.declared_session("conv-1") == "api-1"
    finally:
        backend.close()
    with closing(sqlite3.connect(target)) as conn:
        [stored] = conn.execute("SELECT value FROM state_meta WHERE key = 'gateway.api.binding.v1.api-1'").fetchone()
    assert json.loads(stored)["declared_key"] == "conv-1"


@pytest.mark.parametrize("configured", ["wal", "delete"])
def test_the_rebuilt_store_takes_the_journal_mode_the_current_store_would(reversed_store, tmp_path, monkeypatch, configured):
    """Where WAL is off or unsafe the current store keeps its file out of it, and never takes one out that is in it."""
    import sqlite_support

    v2_dir, _target = reversed_store
    monkeypatch.setattr(sqlite_support, "resolve_journal_mode", lambda: configured)
    _reverse.reverse_build(v2_dir, tmp_path / "state.db", now=NOW)
    with closing(sqlite3.connect(tmp_path / "state.db")) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == configured
    report = _checks.run_reverse_checks(v2_dir, tmp_path / "state.db")
    assert report["all_pass"], json.dumps(_failures(report), indent=1, default=str)


def test_a_native_turn_tombstone_renders_back_to_its_legacy_key(reversed_store):
    _v2_dir, target = reversed_store
    with closing(sqlite3.connect(target)) as conn:
        [value] = conn.execute(
            "SELECT value FROM state_meta WHERE key = 'gateway.terminal_admission.v1.adm-native'").fetchone()
    row = json.loads(value)
    assert (row["admission_id"], row["target_session_id"], row["request_id"]) == ("adm-native", "gone-native", "req-n")
