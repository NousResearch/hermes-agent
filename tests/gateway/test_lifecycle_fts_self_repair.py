"""The deferred startup check rebuilds a damaged search index by itself when that is the only damage it finds.

The July 2026 stores kept failing the check on ``messages_fts_trigram`` after every restart, and a hand rebuild of
that one index fixed one. The agent now rebuilds the search indexes from the messages through the storage optimizer,
a short transaction at a time, and resumes an interrupted rebuild at the next start. Any other finding, too little
free disk, or a process that may hold an older copy of the file leaves the store as it was.
"""
from __future__ import annotations

import logging
import os
import sqlite3
from types import SimpleNamespace
from pathlib import Path

import pytest

import gateway.lifecycle_ledger as ledger
import persistence.sqlite._holder as holder_module
import persistence.sqlite.admin._doctor as doctor
import persistence.sqlite.admin._maintenance as maintenance
from gateway.lifecycle_ledger import check_state_db_integrity, run_deferred_integrity_check
from storage_errors import fts_index_in_finding
from tests.gateway.test_lifecycle_state_db_check import _DEAD_PID, _exit_diag_records
from tests.persistence_sqlite.admin.test_fts_index_rebuild import (
    LEGACY_FINDING, _store, connect, damage_index_blob, damage_legacy_trigram, hits, leftovers, legacy_store,
    quick_check,
)

_LOGGER = "gateway.lifecycle_ledger"

# The deferred check only scans a WAL store, and PRAGMA integrity_check reports FTS5 index damage from SQLite 3.44.
pytestmark = [pytest.mark.requires_wal,
              pytest.mark.skipif(sqlite3.sqlite_version_info < (3, 44), reason="SQLite before 3.44 skips FTS5 checks")]


@pytest.fixture(autouse=True)
def _no_other_holders(monkeypatch):
    """Nothing else holds these temporary stores; the real scan would walk this host's processes."""
    monkeypatch.setattr(doctor, "foreign_state_db_holders", lambda path: [])
    monkeypatch.setattr(doctor, "iter_deleted_sqlite_sidecar_holders", lambda path: [])
    monkeypatch.setattr(holder_module, "_foreign_state_db_holders", lambda path: [])
    # The rebuild always paces its chunks inside a gateway; the pauses only slow these small stores down.
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_FTS_REBUILD_MIN_PAUSE", 0.0)
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_FTS_REBUILD_DUTY_FACTOR", 0.0)


def _run(home: Path) -> str:
    return run_deferred_integrity_check({"prior_pid": _DEAD_PID}, home=home, deadline_s=60.0)


def _rebuild_records(home: Path) -> list:
    return [r for r in _exit_diag_records(home) if r.get("tag") == "gateway.state_db_fts_rebuild"]


def _tear_an_ordinary_index(path: Path) -> None:
    """Overwrite the root page of one of ``messages``' own b-tree indexes."""
    with connect(path) as conn:
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        root = conn.execute("SELECT rootpage FROM sqlite_master WHERE type = 'index' AND tbl_name = 'messages' "
                            "AND sql IS NOT NULL ORDER BY name LIMIT 1").fetchone()[0]
    with open(path, "r+b") as handle:
        handle.seek((root - 1) * page_size)
        handle.write(b"\xEF" * page_size)


def test_an_index_that_keeps_its_own_text_is_rebuilt_after_the_check(tmp_path, caplog):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        verdict = _run(tmp_path)

    assert verdict == LEGACY_FINDING
    assert any(m.startswith("state.db FAILED integrity check after an unclean gateway exit") for m in caplog.messages)
    assert ("state.db search index messages_fts_trigram is damaged and nothing else is; rebuilding the search "
            "indexes from the messages in short steps" in caplog.messages)
    assert any(m.startswith("state.db search indexes rebuilt from the messages in ")
               and m.endswith("; integrity check now: ok") for m in caplog.messages)
    [record] = _rebuild_records(tmp_path)
    assert (record["indexes"], record["result"], record["state_db_integrity"]) == (
        ["messages_fts_trigram"], "rebuilt", "ok")
    assert check_state_db_integrity(home=tmp_path) == "ok"
    assert hits(path, "zebra") == (29, 29)
    assert leftovers(path) == []


def test_an_external_content_index_is_rebuilt(tmp_path):
    path = _store(tmp_path / "state.db")
    damage_index_blob(path)

    assert fts_index_in_finding(_run(tmp_path)) == "messages_fts_trigram"

    assert [r["result"] for r in _rebuild_records(tmp_path)] == ["rebuilt"]
    assert quick_check(path) == ["ok"]


def test_both_damaged_indexes_are_rebuilt(tmp_path):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    damage_index_blob(path, "messages_fts")

    _run(tmp_path)

    [record] = _rebuild_records(tmp_path)
    assert (record["indexes"], record["result"]) == (["messages_fts", "messages_fts_trigram"], "rebuilt")
    assert quick_check(path) == ["ok"]


def test_damage_outside_the_search_indexes_is_reported_as_today(tmp_path, caplog):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    _tear_an_ordinary_index(path)
    before = path.read_bytes()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        verdict = _run(tmp_path)

    assert verdict != "ok" and fts_index_in_finding(verdict) is None
    assert not any(m.startswith("state.db search ind") for m in caplog.messages)
    assert _rebuild_records(tmp_path) == []
    assert path.read_bytes() == before


def test_a_search_index_finding_beside_other_damage_is_not_rebuilt(tmp_path, caplog):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    _tear_an_ordinary_index(path)
    before = path.read_bytes()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        ledger._rebuild_damaged_search_index(LEGACY_FINDING, home=tmp_path, deadline_s=60.0)

    [record] = _rebuild_records(tmp_path)
    assert record["result"].startswith("not rebuilt: the full check reports ")
    assert any(m.startswith("state.db search index messages_fts_trigram not rebuilt: the full check reports ")
               for m in caplog.messages)
    assert path.read_bytes() == before


def test_too_little_free_disk_leaves_the_store_as_it_was(tmp_path, monkeypatch):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    monkeypatch.setattr(ledger.shutil, "disk_usage", lambda _: SimpleNamespace(total=1, used=1, free=0))

    _run(tmp_path)

    [record] = _rebuild_records(tmp_path)
    assert record["result"].startswith("not rebuilt: the disk has less free space than the store's")
    assert quick_check(path) == [LEGACY_FINDING]


@pytest.mark.parametrize("holder", ["open-file scan failed", "{path} (deleted)", "uninspectable holder: hermes"])
def test_a_holder_that_may_keep_an_older_copy_keeps_the_store_as_it_was(tmp_path, monkeypatch, holder):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    monkeypatch.setattr(doctor, "foreign_state_db_holders",
                        lambda _: [(-1 if "scan" in holder else 4242, holder.format(path=os.path.realpath(path)))])

    _run(tmp_path)

    [record] = _rebuild_records(tmp_path)
    assert record["result"].startswith("not rebuilt: a process may hold an older copy of the file")
    assert quick_check(path) == [LEGACY_FINDING]


def test_another_process_holding_the_current_file_does_not_stop_the_rebuild(tmp_path, monkeypatch):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    monkeypatch.setattr(doctor, "foreign_state_db_holders", lambda _: [(4242, os.path.realpath(path))])

    _run(tmp_path)

    assert [r["result"] for r in _rebuild_records(tmp_path)] == ["rebuilt"]
    assert quick_check(path) == ["ok"]


def test_a_rebuild_cut_off_by_a_restart_resumes_at_the_next_start(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_FTS_REBUILD_CHUNK_ROWS", 5)
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_next_chunk_rows", lambda self, rows, cost, target: 5)
    path = legacy_store(tmp_path / "state.db", rows=60)
    damage_legacy_trigram(path)
    step = maintenance._FtsStorageOptimizer.fts_rebuild_step
    calls = iter(range(10**6))

    def dies_after_two_chunks(self, progress=None):
        if next(calls) == 2:
            raise RuntimeError("process killed")
        return step(self, progress)

    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "fts_rebuild_step", dies_after_two_chunks)
    _run(tmp_path)
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "fts_rebuild_step", step)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        assert _run(tmp_path) == "ok"

    assert [r["result"] for r in _rebuild_records(tmp_path)] == ["not rebuilt: process killed", "rebuilt"]
    assert "state.db search index rebuild did not finish in an earlier run; resuming it" in caplog.messages
    assert quick_check(path) == ["ok"]
    assert hits(path, "zebra") == (59, 59)
    assert leftovers(path) == []


def test_a_resume_finding_damage_outside_the_search_indexes_leaves_the_store_as_it_was(tmp_path, monkeypatch):
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_FTS_REBUILD_CHUNK_ROWS", 5)
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_next_chunk_rows", lambda self, rows, cost, target: 5)
    path = legacy_store(tmp_path / "state.db", rows=60)
    damage_legacy_trigram(path)
    step = maintenance._FtsStorageOptimizer.fts_rebuild_step
    calls = iter(range(10**6))

    def dies_after_two_chunks(self, progress=None):
        if next(calls) == 2:
            raise RuntimeError("process killed")
        return step(self, progress)

    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "fts_rebuild_step", dies_after_two_chunks)
    _run(tmp_path)
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "fts_rebuild_step", step)
    # Damage quick_check does not see, such as an index whose keys no longer match its table.
    full = doctor.DoctorAdmin.integrity_findings
    monkeypatch.setattr(doctor.DoctorAdmin, "integrity_findings", lambda self, **kw: (
        ("row 7 missing from index idx_messages_session",) if kw.get("quick") is False else full(self, **kw)))
    before = path.read_bytes()

    assert _run(tmp_path) == "ok"

    assert [r["result"] for r in _rebuild_records(tmp_path)][-1] == (
        "not rebuilt: the full check reports row 7 missing from index idx_messages_session")
    assert path.read_bytes() == before


def test_a_clean_start_resumes_an_unfinished_rebuild_and_stays_quiet_otherwise(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_FTS_REBUILD_CHUNK_ROWS", 5)
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "_next_chunk_rows", lambda self, rows, cost, target: 5)
    path = legacy_store(tmp_path / "state.db", rows=60)
    damage_legacy_trigram(path)
    step = maintenance._FtsStorageOptimizer.fts_rebuild_step
    calls = iter(range(10**6))

    def dies_after_two_chunks(self, progress=None):
        if next(calls) == 2:
            raise RuntimeError("process killed")
        return step(self, progress)

    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "fts_rebuild_step", dies_after_two_chunks)
    _run(tmp_path)
    monkeypatch.setattr(maintenance._FtsStorageOptimizer, "fts_rebuild_step", step)

    ledger.resume_interrupted_search_index_rebuild(home=tmp_path, deadline_s=60.0)

    assert [r["result"] for r in _rebuild_records(tmp_path)] == ["not rebuilt: process killed", "rebuilt"]
    assert leftovers(path) == []
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=_LOGGER):
        ledger.resume_interrupted_search_index_rebuild(home=tmp_path, deadline_s=60.0)
    assert len(_rebuild_records(tmp_path)) == 2
    assert not any(m.startswith("state.db search ind") for m in caplog.messages)


def test_too_little_free_disk_does_not_stop_a_resume(tmp_path, monkeypatch):
    path = _store(tmp_path / "state.db")
    with connect(path) as conn:
        conn.execute("INSERT INTO state_meta (key, value) VALUES ('fts_self_repair', '1')")
    monkeypatch.setattr(ledger.shutil, "disk_usage", lambda _: SimpleNamespace(total=1, used=1, free=0))

    assert _run(tmp_path) == "ok"

    assert [r["result"] for r in _rebuild_records(tmp_path)] == ["rebuilt"]
