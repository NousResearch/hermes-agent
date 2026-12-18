"""The deferred startup check rebuilds a damaged search index by itself when that is the only damage it finds.

The July 2026 stores kept failing the check on ``messages_fts_trigram`` after every restart, and a hand rebuild of
that one index (FTS5's own ``'rebuild'``) fixed one in 6 seconds. Any other finding, a store too large to rebuild
inside the writers' lock patience, or a rebuild that runs past its budget leaves the file as it was.
"""
from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path

import pytest

import gateway.lifecycle_ledger as ledger
import persistence.sqlite.admin._doctor as doctor
from gateway.lifecycle_ledger import check_state_db_integrity, run_deferred_integrity_check
from storage_errors import fts_index_in_finding
from tests.gateway.test_lifecycle_state_db_check import _DEAD_PID, _exit_diag_records
from tests.persistence_sqlite.admin.test_fts_index_rebuild import (
    LEGACY_FINDING, _store, connect, damage_index_blob, damage_legacy_trigram, legacy_store, quick_check,
)

_LOGGER = "gateway.lifecycle_ledger"

# The deferred check only scans a WAL store.
pytestmark = pytest.mark.requires_wal


@pytest.fixture(autouse=True)
def _no_other_holders(monkeypatch):
    """Nothing else holds these temporary stores; the real scan would walk this host's processes."""
    monkeypatch.setattr(doctor, "foreign_state_db_holders", lambda path: [])
    monkeypatch.setattr(doctor, "iter_deleted_sqlite_sidecar_holders", lambda path: [])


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
    damage_legacy_trigram(legacy_store(tmp_path / "state.db"))

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        verdict = _run(tmp_path)

    assert verdict == LEGACY_FINDING
    assert any(m.startswith("state.db FAILED integrity check after an unclean gateway exit") for m in caplog.messages)
    assert ("state.db search index messages_fts_trigram is damaged and nothing else is; rebuilding it in place"
            in caplog.messages)
    assert any(m.startswith("state.db search index messages_fts_trigram rebuilt in ")
               and m.endswith("; integrity check now: ok") for m in caplog.messages)
    [record] = _rebuild_records(tmp_path)
    assert (record["indexes"], record["result"], record["state_db_integrity"]) == (
        ["messages_fts_trigram"], "rebuilt", "ok")
    assert check_state_db_integrity(home=tmp_path) == "ok"


def test_an_external_content_index_is_rebuilt_from_its_source(tmp_path):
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
    assert record["indexes"] == ["messages_fts", "messages_fts_trigram"]
    assert quick_check(path) == ["ok"]


def test_damage_outside_the_search_indexes_is_reported_as_today(tmp_path, caplog):
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)
    _tear_an_ordinary_index(path)
    before = path.read_bytes()

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        verdict = _run(tmp_path)

    assert verdict != "ok" and fts_index_in_finding(verdict) is None
    assert not any(m.startswith("state.db search index") for m in caplog.messages)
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


def test_a_store_too_large_to_rebuild_in_time_is_left_as_it_was(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger, "FTS_SELF_REPAIR_MAX_BYTES", 1024)
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)

    _run(tmp_path)

    [record] = _rebuild_records(tmp_path)
    assert record["result"].startswith("not rebuilt: ") and "too large to rebuild while Hermes runs" in record["result"]
    assert quick_check(path) == [LEGACY_FINDING]


def test_a_rebuild_past_its_budget_is_rolled_back_and_logged(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(ledger, "FTS_SELF_REPAIR_BUDGET_S", 0.0)
    monkeypatch.setattr(doctor, "_FTS_INDEX_REBUILD_PROGRESS_OPS", 1)
    path = legacy_store(tmp_path / "state.db")
    damage_legacy_trigram(path)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        _run(tmp_path)

    [record] = _rebuild_records(tmp_path)
    assert record["result"].startswith("not rebuilt: rebuilding messages_fts_trigram needs more than")
    assert any(r.levelno == logging.ERROR and r.getMessage().startswith(
        "state.db search index messages_fts_trigram not rebuilt after ") for r in caplog.records)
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
