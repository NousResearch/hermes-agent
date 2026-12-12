"""Tests for state.db health/stats collection (hermes doctor section).

Covers:
- ``_state.dbfile.collect_state_db_stats``: read-only, best-effort stats
  (page_count, freelist, WAL size, journal mode, row counts, FTS presence,
  pending v23 FTS-rebuild bookkeeping).
- ``_state.dbfile.count_db_holders``: best-effort probe for how many processes
  hold the DB file open (/proc on Linux, libproc on macOS; None elsewhere/on error).
- ``hermes_cli.doctor_state._render_state_db_stats``: formatting/threshold helper
  the doctor state.db section prints from.
"""

import json
import sqlite3

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.dbfile import collect_state_db_stats, count_db_holders
from persistence.sqlite.conversation._store.messages import append_message
from persistence.sqlite.conversation._store.sessions import create_session, get_session


@pytest.fixture()
def populated_db(tmp_path):
    """A real state.db built through the backend's session and message writes, then closed."""
    db_path = tmp_path / "state.db"
    db = StoreHolder(db_path)
    create_session(db, "sess-alpha", "cli")
    create_session(db, "sess-beta", "cli")
    append_message(db, "sess-alpha", "user", "hello world one")
    append_message(db, "sess-alpha", "assistant", "hi back")
    append_message(db, "sess-beta", "user", "second session message")
    db.close()
    return db_path


# ── collect_state_db_stats ──────────────────────────────────────────────


def test_collect_stats_sane_values(populated_db):
    stats = collect_state_db_stats(populated_db)

    assert isinstance(stats, dict)
    assert stats["page_count"] and stats["page_count"] > 0
    assert stats["page_size"] and stats["page_size"] > 0
    assert stats["logical_size_bytes"] == stats["page_count"] * stats["page_size"]
    assert isinstance(stats["freelist_count"], int) and stats["freelist_count"] >= 0
    assert isinstance(stats["wal_size_bytes"], int) and stats["wal_size_bytes"] >= 0
    assert isinstance(stats["journal_mode"], str) and stats["journal_mode"]
    assert stats["messages"] >= 3
    assert stats["sessions"] >= 2

    fts = stats["fts_tables"]
    assert set(fts) == {"messages_fts", "messages_fts_trigram"}
    for name, present in fts.items():
        assert isinstance(present, bool), name
    # Layout marker is absent (None) on legacy DBs, an int once stamped.
    assert stats["fts_storage_version"] is None or isinstance(
        stats["fts_storage_version"], int
    )

    # No rebuild pending on a fresh DB.
    assert stats["fts_rebuild_pending"] in (False, None)


def test_collect_stats_is_read_only(populated_db):
    before_bytes = populated_db.read_bytes()
    before_mtime = populated_db.stat().st_mtime_ns

    collect_state_db_stats(populated_db)

    assert populated_db.read_bytes() == before_bytes
    assert populated_db.stat().st_mtime_ns == before_mtime
    # No stray -wal/-shm growth from the probe either: a subsequent normal
    # open must still work.
    db = StoreHolder(populated_db)
    assert get_session(db, "sess-alpha") is not None
    db.close()


def test_collect_and_render_stale_fts_holder_deferral(populated_db):
    conn = sqlite3.connect(str(populated_db))
    conn.execute(
        "INSERT INTO state_meta (key, value) VALUES (?, ?)",
        (
            "fts_rebuild_deferral",
            json.dumps({"attempts": 4, "holder_pids": [4242], "first_seen": 1.0}),
        ),
    )
    conn.commit()
    conn.close()

    stats = collect_state_db_stats(populated_db)
    assert stats["fts_rebuild_deferral"]["attempts"] == 4
    assert stats["fts_rebuild_deferral"]["holder_pids"] == [4242]

    from hermes_cli.doctor_state import _render_state_db_stats

    rendered = _render_state_db_stats(stats)
    warnings = [
        " ".join((text, detail))
        for kind, text, detail in rendered
        if kind == "warn"
    ]
    assert any("4242" in warning and "optimize-storage" in warning for warning in warnings)


def test_collect_stats_missing_file_never_raises(tmp_path):
    stats = collect_state_db_stats(tmp_path / "nope" / "state.db")
    assert isinstance(stats, dict)
    assert stats["page_count"] is None
    assert stats["messages"] is None
    assert stats["logical_size_bytes"] is None


def test_collect_stats_rebuild_pending_flag(populated_db):
    # Simulate the v23 deferred-rebuild bookkeeping directly in state_meta.
    conn = sqlite3.connect(str(populated_db))
    conn.execute(
        "INSERT OR REPLACE INTO state_meta(key, value) VALUES ('fts_rebuild_high_water', '100')"
    )
    conn.execute(
        "INSERT OR REPLACE INTO state_meta(key, value) VALUES ('fts_rebuild_progress', '40')"
    )
    conn.commit()
    conn.close()

    stats = collect_state_db_stats(populated_db)
    assert stats["fts_rebuild_pending"] is True
    assert stats["fts_rebuild_high_water"] == 100
    assert stats["fts_rebuild_progress"] == 40


# ── count_db_holders ────────────────────────────────────────────────────


def _assert_sees_own_open_connection(db_path):
    conn = sqlite3.connect(str(db_path))
    try:
        holders = count_db_holders(db_path)
        assert isinstance(holders, int)
        assert holders >= 1
    finally:
        conn.close()


@pytest.mark.platforms("linux")
def test_count_db_holders_sees_open_connection_linux(populated_db):
    _assert_sees_own_open_connection(populated_db)


@pytest.mark.platforms("macos")
def test_count_db_holders_sees_open_connection_macos(populated_db):
    # #109641: the doctor's holder count was Linux-only, so `hermes doctor` on the platform with
    # every reporter in the deleted-WAL cluster printed no holder row at all.
    _assert_sees_own_open_connection(populated_db)


def test_count_db_holders_missing_path_no_raise(tmp_path):
    holders = count_db_holders(tmp_path / "absent.db")
    assert holders is None or isinstance(holders, int)


# ── doctor rendering helper ─────────────────────────────────────────────


def _base_stats(**overrides):
    stats = {
        "page_count": 100,
        "page_size": 4096,
        "freelist_count": 2,
        "logical_size_bytes": 100 * 4096,
        "wal_size_bytes": 1024,
        "journal_mode": "wal",
        "messages": 42,
        "sessions": 7,
        "fts_tables": {
            "messages_fts": True,
            "messages_fts_trigram": True,
        },
        "fts_storage_version": 1,
        "fts_storage_upgrade_needed": False,
        "fts_rebuild_pending": False,
        "fts_rebuild_high_water": None,
        "fts_rebuild_progress": None,
    }
    stats.update(overrides)
    return stats


def test_render_healthy_stats_no_warnings():
    from hermes_cli.doctor_state import _render_state_db_stats

    lines = _render_state_db_stats(_base_stats(), holders=2)
    kinds = [k for k, *_ in lines]
    assert "warn" not in kinds
    joined = " | ".join(text for _, text, *_ in lines)
    assert "42" in joined  # messages
    assert "7" in joined  # sessions
    assert "wal" in joined.lower()
    assert "2" in joined  # holders


def test_render_warns_on_large_db():
    from hermes_cli.doctor_state import STATE_DB_SIZE_WARN_BYTES, _render_state_db_stats

    big = STATE_DB_SIZE_WARN_BYTES + 1
    lines = _render_state_db_stats(
        _base_stats(logical_size_bytes=big, page_count=big // 4096, page_size=4096),
        holders=None,
    )
    warns = [t for k, t, *rest in lines if k == "warn"] + [
        " ".join(rest) for k, t, *rest in lines if k == "warn"
    ]
    assert warns


def test_render_large_db_with_pending_rebuild_suggests_optimize():
    from hermes_cli.doctor_state import STATE_DB_SIZE_WARN_BYTES, _render_state_db_stats

    big = STATE_DB_SIZE_WARN_BYTES + 1
    lines = _render_state_db_stats(
        _base_stats(logical_size_bytes=big, fts_rebuild_pending=True),
        holders=None,
    )
    blob = " ".join(" ".join(str(p) for p in line) for line in lines)
    assert "optimize-storage" in blob


def test_render_large_db_legacy_trigram_suggests_optimize():
    from hermes_cli.doctor_state import STATE_DB_SIZE_WARN_BYTES, _render_state_db_stats

    big = STATE_DB_SIZE_WARN_BYTES + 1
    lines = _render_state_db_stats(
        _base_stats(logical_size_bytes=big, fts_storage_version=None, fts_storage_upgrade_needed=True),
        holders=None,
    )
    blob = " ".join(" ".join(str(p) for p in line) for line in lines)
    assert "optimize-storage" in blob






def test_render_handles_all_none_stats():
    from hermes_cli.doctor_state import _render_state_db_stats

    empty = {k: None for k in _base_stats()}
    empty["fts_tables"] = None
    lines = _render_state_db_stats(empty, holders=None)
    assert isinstance(lines, list)  # must not raise


# ── oversized-DB advice vs the effective prune setting (#83933) ──────────


def _large_db_row(lines):
    rows = [line for line in lines if "is large" in line[1]]
    assert len(rows) == 1, rows
    return rows[0]


def test_render_large_db_with_auto_prune_on_and_nothing_eligible_is_not_actionable():
    # Regression for #83933: with sessions.auto_prune already on, doctor re-suggested enabling it.
    from hermes_cli.doctor_state import STATE_DB_SIZE_WARN_BYTES, _render_state_db_stats
    from hermes_cli.prune_advisor import Policy

    kind, text, detail = _large_db_row(_render_state_db_stats(
        _base_stats(logical_size_bytes=STATE_DB_SIZE_WARN_BYTES + 1), holders=None,
        prune_policy=Policy(enabled=True, retention_days=90, prunable_sessions=0)))
    assert kind == "info"                      # nothing for the operator to do
    assert "consider enabling" not in detail   # the stale remediation
    assert "retention 90 d" in detail and "cutoff" in detail
    assert text.startswith("state.db is large")


def test_render_large_db_with_auto_prune_on_and_rows_past_the_window_reports_them():
    from hermes_cli.doctor_state import STATE_DB_SIZE_WARN_BYTES, _render_state_db_stats
    from hermes_cli.prune_advisor import Policy

    kind, _text, detail = _large_db_row(_render_state_db_stats(
        _base_stats(logical_size_bytes=STATE_DB_SIZE_WARN_BYTES + 1), holders=None,
        prune_policy=Policy(enabled=True, retention_days=30, prunable_sessions=12)))
    assert kind == "info"
    assert "12" in detail and "retention 30 d" in detail
    assert "consider enabling" not in detail


def test_render_large_db_with_auto_prune_off_still_suggests_enabling():
    from hermes_cli.doctor_state import STATE_DB_SIZE_WARN_BYTES, _render_state_db_stats
    from hermes_cli.prune_advisor import Policy

    kind, _text, detail = _large_db_row(_render_state_db_stats(
        _base_stats(logical_size_bytes=STATE_DB_SIZE_WARN_BYTES + 1), holders=None,
        prune_policy=Policy(enabled=False, retention_days=90)))
    assert kind == "warn"
    assert "consider enabling sessions.auto_prune" in detail


def _home_with_store(tmp_path, sessions_yaml: str):
    """A temp HERMES_HOME holding one closed state.db and the given ``sessions:`` config block."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(sessions_yaml, encoding="utf-8")
    store = StoreHolder(home / "state.db")
    create_session(store, "sess-old", "cli")
    store.close()
    return home


def test_state_db_issue_list_omits_enable_advice_when_pruning_already_runs(tmp_path, monkeypatch):
    from hermes_cli import doctor_state

    home = _home_with_store(tmp_path, "sessions:\n  auto_prune: true\n  retention_days: 90\n")
    monkeypatch.setattr(doctor_state, "STATE_DB_SIZE_WARN_BYTES", 1024)  # any real store is "large"
    issues: list[str] = []
    doctor_state._state_db_stats(issues, home / "state.db")
    assert not any("auto_prune" in issue for issue in issues)


def test_state_db_issue_list_keeps_enable_advice_when_pruning_is_off(tmp_path, monkeypatch):
    from hermes_cli import doctor_state

    home = _home_with_store(tmp_path, "sessions:\n  auto_prune: false\n")
    monkeypatch.setattr(doctor_state, "STATE_DB_SIZE_WARN_BYTES", 1024)
    issues: list[str] = []
    doctor_state._state_db_stats(issues, home / "state.db")
    assert any("enable sessions.auto_prune" in issue for issue in issues)

