"""Profile- and chat-scoped ``sessions.changed`` / ``projects.changed`` notices (HADESK-357 / S5).

Behavior contracts against real temp profile homes and SQLite stores (no mocks on the DB/FS path):
- Multiplexed multi-home gateways attribute each notice to the exact affected profile(s).
- Per-profile monotonic ``seq`` numbers advance independently and coalesce floored bursts without loss.
- Steady-state row updates name exact changed ``session_ids`` with ``tree_changed=False``;
  structural / placement / insert / delete moves set ``tree_changed=True``.
- External/unattributed, bulk (> cap), file-swap/restore, compression-lineage, and explicit
  git/folder invalidations cleanly fall back to ``full_refresh=True``.
- Legacy empty ``{}`` payloads remain valid against the event contracts.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from persistence_assembly import open_persistence, profile_scope
from tui_gateway import server
from tui_gateway.contracts import registry


@pytest.fixture()
def multi_profile_watcher(tmp_path, monkeypatch):
    """Launch home ('default') + two served sibling profiles ('coder', 'ops')."""
    default_home = tmp_path / "default"
    coder_home = tmp_path / "profiles" / "coder"
    ops_home = tmp_path / "profiles" / "ops"
    for home in (default_home, coder_home, ops_home):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("display: {}\n", encoding="utf-8")

    monkeypatch.setattr(server, "_hermes_home", str(default_home))
    monkeypatch.setattr(server, "_served_profile_homes", {coder_home, ops_home})
    monkeypatch.setattr(server, "_cfg_cache", None)
    monkeypatch.setattr(server, "_change_sigs", {})
    monkeypatch.setattr(server, "_change_checked_at", {})
    monkeypatch.setattr(server, "_change_broadcast_at", {})
    monkeypatch.setattr(server, "_sessions_db_sig_cache", {})
    monkeypatch.setattr(
        server,
        "_CHANGE_WATCHES",
        {
            "sessions.changed": server._CHANGE_WATCHES["sessions.changed"],
            "projects.changed": server._CHANGE_WATCHES["projects.changed"],
        },
    )
    if hasattr(server, "_reset_change_notice_state"):
        server._reset_change_notice_state()

    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        server,
        "_broadcast_global_event",
        lambda ev, payload=None: events.append((ev, payload)),
    )
    return {"default": default_home, "coder": coder_home, "ops": ops_home}, events


def _bump_mtime(path: Path, step: int) -> None:
    """Advance file mtime deterministically without wall-clock sleeps (HX013)."""
    st = path.stat()
    ns = st.st_mtime_ns + step * 1_000_000_000
    os.utime(path, ns=(ns, ns))


def _init_minimal_sessions_db(db_path: Path, rows: list[tuple] | None = None) -> None:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "id TEXT PRIMARY KEY, source TEXT DEFAULT 'cli', title TEXT, "
            "started_at REAL DEFAULT 1, ended_at REAL, end_reason TEXT, "
            "parent_session_id TEXT, message_count INTEGER DEFAULT 1, "
            "cwd TEXT, git_branch TEXT, git_repo_root TEXT, "
            "archived INTEGER DEFAULT 0, pinned INTEGER DEFAULT 0, "
            "hidden INTEGER DEFAULT 0, project_id TEXT, "
            "last_activity_at REAL DEFAULT 1)"
        )
        for row in rows or ():
            conn.execute(
                "INSERT INTO sessions(id, title, message_count, cwd, project_id) VALUES (?, ?, ?, ?, ?)",
                row,
            )
        conn.commit()


def _exec_sql(db_path: Path, sql: str, params: tuple = (), *, bump: int = 1) -> None:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(sql, params)
        conn.commit()
    _bump_mtime(db_path, bump)


def _events_of(events: list[tuple[str, dict]], kind: str) -> list[dict]:
    return [payload for ev, payload in events if ev == kind]


def test_multiplexed_sessions_change_names_only_affected_profile_and_chat(multi_profile_watcher):
    homes, events = multi_profile_watcher
    _init_minimal_sessions_db(homes["default"] / "state.db", [("d1", "Default chat", 2, "/work/a", None)])
    _init_minimal_sessions_db(homes["coder"] / "state.db", [("c1", "Coder chat", 2, "/work/b", None)])
    _init_minimal_sessions_db(homes["ops"] / "state.db", [("o1", "Ops chat", 2, "/work/c", None)])

    server._broadcast_watched_changes(now=0.0)
    assert events == []

    # Steady-state message update on coder only (no placement/structural change).
    _exec_sql(homes["coder"] / "state.db", "UPDATE sessions SET message_count = 3, title = 'Coder updated' WHERE id = 'c1'")
    server._broadcast_watched_changes(now=10.0)

    emitted = _events_of(events, "sessions.changed")
    assert len(emitted) == 1
    payload = emitted[0]
    assert payload.get("profiles") == ["coder"]
    assert payload.get("broadcast_id")
    changes = payload.get("changes")
    assert isinstance(changes, list) and len(changes) == 1
    delta = changes[0]
    assert delta["profile"] == "coder"
    assert delta["seq"] == 1
    assert delta["session_ids"] == ["c1"]
    assert delta["full_refresh"] is False
    assert delta["tree_changed"] is False


def test_multiplexed_projects_change_names_only_affected_profile(multi_profile_watcher):
    homes, events = multi_profile_watcher
    for name in ("default", "coder", "ops"):
        (homes[name] / "projects.db").write_bytes(b"seed")

    server._broadcast_watched_changes(now=0.0)
    assert events == []

    (homes["ops"] / "projects.db").write_bytes(b"updated-ops")
    _bump_mtime(homes["ops"] / "projects.db", 2)
    server._broadcast_watched_changes(now=10.0)

    emitted = _events_of(events, "projects.changed")
    assert len(emitted) == 1
    payload = emitted[0]
    assert payload.get("profiles") == ["ops"]
    assert payload.get("profile_seqs") == {"ops": 1}
    assert payload.get("full_refresh") is True
    assert payload.get("broadcast_id")


def test_placement_insert_delete_and_first_message_mark_tree_changed(multi_profile_watcher):
    homes, events = multi_profile_watcher
    db = homes["default"] / "state.db"
    _init_minimal_sessions_db(db, [("s0", "Empty draft", 0, "/repo", None), ("s1", "Chat 1", 2, "/repo", None)])
    server._broadcast_watched_changes(now=0.0)

    # 1. Empty draft gets its first message (0 -> 1): enters projects.tree.
    _exec_sql(db, "UPDATE sessions SET message_count = 1 WHERE id = 's0'", bump=1)
    server._broadcast_watched_changes(now=10.0)
    delta1 = _events_of(events, "sessions.changed")[-1]["changes"][0]
    assert delta1["seq"] == 1
    assert delta1["session_ids"] == ["s0"]
    assert delta1["tree_changed"] is True
    assert delta1["full_refresh"] is False

    # 2. Project membership change on existing chat -> tree_changed=True.
    _exec_sql(db, "UPDATE sessions SET project_id = 'p_123' WHERE id = 's1'", bump=2)
    server._broadcast_watched_changes(now=20.0)
    delta2 = _events_of(events, "sessions.changed")[-1]["changes"][0]
    assert delta2["seq"] == 2
    assert delta2["session_ids"] == ["s1"]
    assert delta2["tree_changed"] is True
    assert delta2["full_refresh"] is False

    # 3. Insert new chat -> tree_changed=True.
    _exec_sql(db, "INSERT INTO sessions(id, title, message_count, cwd) VALUES ('s2', 'New', 1, '/repo')", bump=3)
    server._broadcast_watched_changes(now=30.0)
    delta3 = _events_of(events, "sessions.changed")[-1]["changes"][0]
    assert delta3["seq"] == 3
    assert delta3["session_ids"] == ["s2"]
    assert delta3["tree_changed"] is True
    assert delta3["full_refresh"] is False

    # 4. Delete chat -> deleted_ids names it and tree_changed=True.
    _exec_sql(db, "DELETE FROM sessions WHERE id = 's2'", bump=4)
    server._broadcast_watched_changes(now=40.0)
    delta4 = _events_of(events, "sessions.changed")[-1]["changes"][0]
    assert delta4["seq"] == 4
    assert delta4["deleted_ids"] == ["s2"]
    assert delta4["tree_changed"] is True
    assert delta4["full_refresh"] is False


def test_floor_coalesces_multi_profile_burst_into_union_without_losing_rows(multi_profile_watcher):
    homes, events = multi_profile_watcher
    _init_minimal_sessions_db(homes["default"] / "state.db", [
        ("d1", "D1", 1, "/a", None),
        ("d2", "D2", 1, "/a", None),
        ("d3", "D3", 1, "/a", None),
    ])
    _init_minimal_sessions_db(homes["coder"] / "state.db", [("c1", "C1", 1, "/b", None)])
    server._broadcast_watched_changes(now=0.0)

    # First broadcast at t=10.0 opens the 2.0s floor window.
    _exec_sql(homes["default"] / "state.db", "UPDATE sessions SET title = 'D1-v2' WHERE id = 'd1'", bump=1)
    server._broadcast_watched_changes(now=10.0)
    assert len(_events_of(events, "sessions.changed")) == 1
    assert _events_of(events, "sessions.changed")[0]["changes"][0]["seq"] == 1

    # Inside the 2.0s floor: two writes to default + one write to coder.
    _exec_sql(homes["default"] / "state.db", "UPDATE sessions SET title = 'D2-v2' WHERE id = 'd2'", bump=2)
    server._broadcast_watched_changes(now=10.5)
    assert len(_events_of(events, "sessions.changed")) == 1  # floored

    _exec_sql(homes["default"] / "state.db", "UPDATE sessions SET title = 'D3-v2' WHERE id = 'd3'", bump=3)
    _exec_sql(homes["coder"] / "state.db", "UPDATE sessions SET title = 'C1-v2' WHERE id = 'c1'", bump=1)
    server._broadcast_watched_changes(now=11.0)
    assert len(_events_of(events, "sessions.changed")) == 1  # still floored

    # Window opens at t=12.5: ONE broadcast with the exact union of both profiles & all 3 chats.
    server._broadcast_watched_changes(now=12.5)
    emitted = _events_of(events, "sessions.changed")
    assert len(emitted) == 2
    burst = emitted[1]
    assert burst["profiles"] == ["coder", "default"]
    by_profile = {entry["profile"]: entry for entry in burst["changes"]}
    assert by_profile["coder"]["seq"] == 1
    assert by_profile["coder"]["session_ids"] == ["c1"]
    assert by_profile["default"]["seq"] == 2
    assert by_profile["default"]["session_ids"] == ["d2", "d3"]


def test_real_schema_external_write_attributes_row_and_ignores_heartbeats(multi_profile_watcher):
    homes, events = multi_profile_watcher
    db_path = homes["default"] / "state.db"
    with open_persistence(profile_scope(home=homes["default"]), eager=True):
        with closing(sqlite3.connect(db_path)) as writer:
            writer.execute(
                "INSERT INTO sessions (id, source, started_at, message_count, title) "
                "VALUES ('cli-1', 'cli', 100.0, 2, 'Initial')"
            )
            writer.commit()
    server._broadcast_watched_changes(now=0.0)

    # Heartbeat / activity-only write must still emit nothing.
    _exec_sql(db_path, "UPDATE sessions SET last_activity_at = 999.0 WHERE id = 'cli-1'", bump=1)
    server._broadcast_watched_changes(now=10.0)
    assert _events_of(events, "sessions.changed") == []

    # Out-of-process CLI/cron update on title/message_count emits exact chat id.
    _exec_sql(db_path, "UPDATE sessions SET message_count = 3, title = 'CLI Turn 2' WHERE id = 'cli-1'", bump=2)
    server._broadcast_watched_changes(now=20.0)
    emitted = _events_of(events, "sessions.changed")
    assert len(emitted) == 1
    delta = emitted[0]["changes"][0]
    assert delta["profile"] == "default"
    assert delta["seq"] == 1
    assert delta["session_ids"] == ["cli-1"]
    assert delta["full_refresh"] is False
    assert delta["tree_changed"] is False


def test_bulk_change_and_unreadable_store_fall_back_to_full_refresh(multi_profile_watcher):
    homes, events = multi_profile_watcher
    db = homes["default"] / "state.db"
    _init_minimal_sessions_db(db, [(f"s{i}", f"Chat {i}", 1, "/repo", None) for i in range(80)])
    server._broadcast_watched_changes(now=0.0)

    # Bulk update touching 70 rows (> delta cap) must emit full_refresh=True without huge id list.
    _exec_sql(db, "UPDATE sessions SET title = 'bulk' WHERE id IN (" + ",".join(f"'s{i}'" for i in range(70)) + ")", bump=1)
    server._broadcast_watched_changes(now=10.0)
    bulk = _events_of(events, "sessions.changed")[-1]
    assert bulk["profiles"] == ["default"]
    assert bulk["full_refresh"] is True
    assert bulk["changes"][0]["full_refresh"] is True
    assert bulk["changes"][0].get("session_ids") is None

    # Non-SQLite file move on coder (fallback mtime path) emits full_refresh=True for coder only.
    (homes["coder"] / "state.db").write_text("not-sqlite-v1", encoding="utf-8")
    _bump_mtime(homes["coder"] / "state.db", 2)
    server._broadcast_watched_changes(now=20.0)
    fallback = _events_of(events, "sessions.changed")[-1]
    assert fallback["profiles"] == ["coder"]
    assert fallback["full_refresh"] is True
    assert fallback["changes"][0]["full_refresh"] is True


def test_compression_lineage_change_falls_back_to_full_refresh(multi_profile_watcher):
    homes, events = multi_profile_watcher
    db = homes["default"] / "state.db"
    _init_minimal_sessions_db(db, [("root-1", "Long chat", 10, "/repo", None)])
    server._broadcast_watched_changes(now=0.0)

    # Auto-compression ends parent with end_reason='compression' and inserts continuation child.
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE sessions SET ended_at = 200.0, end_reason = 'compression' WHERE id = 'root-1'")
        conn.execute(
            "INSERT INTO sessions(id, title, message_count, parent_session_id, cwd) "
            "VALUES ('tip-2', 'Long chat', 1, 'root-1', '/repo')"
        )
        conn.commit()
    _bump_mtime(db, 1)
    server._broadcast_watched_changes(now=10.0)

    emitted = _events_of(events, "sessions.changed")[-1]
    assert emitted["profiles"] == ["default"]
    assert emitted["changes"][0]["full_refresh"] is True


def test_db_file_swap_triggers_full_refresh(multi_profile_watcher):
    homes, events = multi_profile_watcher
    db = homes["default"] / "state.db"
    _init_minimal_sessions_db(db, [("s1", "Before restore", 2, "/repo", None)])
    server._broadcast_watched_changes(now=0.0)

    # Atomic rename swap (new inode) simulating backup restore.
    replacement = homes["default"] / "state.db.new"
    _init_minimal_sessions_db(replacement, [("s1", "After restore", 2, "/repo", None)])
    _bump_mtime(replacement, 5)
    replacement.replace(db)

    server._broadcast_watched_changes(now=10.0)
    emitted = _events_of(events, "sessions.changed")[-1]
    assert emitted["profiles"] == ["default"]
    assert emitted["changes"][0]["full_refresh"] is True


def test_monotonic_profile_sequences_and_epoch_watermark_retention(multi_profile_watcher):
    from tui_gateway.change_notice_log import ChangeNoticeLog

    homes, events = multi_profile_watcher
    db = homes["coder"] / "state.db"
    _init_minimal_sessions_db(db, [("c1", "Chat 1", 1, "/repo", None)])
    server._broadcast_watched_changes(now=0.0)

    # Consecutive steady-state updates keep strictly monotonic per-profile seqs.
    for step in range(1, 12):
        _exec_sql(db, "UPDATE sessions SET title = ? WHERE id = 'c1'", (f"v{step}",), bump=1)
        server._broadcast_watched_changes(now=float(step * 10))

    emitted_all = _events_of(events, "sessions.changed")
    assert [item["changes"][0]["seq"] for item in emitted_all] == list(range(1, 12))

    # Per-profile sequence watermarks are retained for the lifetime of the epoch
    # so a returning profile never resets to seq=1 and gets dropped as stale by clients.
    log = ChangeNoticeLog()
    assert log.next_sessions_seq("returning") == 1
    assert log.next_projects_seq("returning") == 1
    for idx in range(150):
        assert log.next_sessions_seq(f"p-{idx}") == 1
        assert log.next_projects_seq(f"p-{idx}") == 1
    assert log.next_sessions_seq("returning") == 2
    assert log.next_projects_seq("returning") == 2


def test_legacy_empty_payload_remains_valid_in_contract():
    registry.check_payload("sessions.changed", {})
    registry.check_payload("projects.changed", {})


def test_payload_builder_error_keeps_watcher_alive_and_retries(multi_profile_watcher, monkeypatch):
    homes, events = multi_profile_watcher
    db = homes["default"] / "state.db"
    _init_minimal_sessions_db(db, [("s1", "Initial", 1, "/repo", None)])
    (homes["coder"] / "projects.db").write_bytes(b"seed")
    server._broadcast_watched_changes(now=0.0)

    # Trigger both a sessions.changed move and a projects.changed move.
    _exec_sql(db, "UPDATE sessions SET title = 'Moved' WHERE id = 's1'", bump=1)
    (homes["coder"] / "projects.db").write_bytes(b"updated-coder")
    _bump_mtime(homes["coder"] / "projects.db", 2)

    orig_sessions_watch = server._CHANGE_WATCHES["sessions.changed"]
    should_fail = {"sessions": True}

    def flaky_diff(before, after):
        if should_fail["sessions"]:
            raise RuntimeError("transient diff failure")
        return orig_sessions_watch[3](before, after)

    monkeypatch.setitem(
        server._CHANGE_WATCHES,
        "sessions.changed",
        (orig_sessions_watch[0], orig_sessions_watch[1], orig_sessions_watch[2], flaky_diff),
    )

    # First pass: sessions.changed payload builder raises, but watcher must stay alive
    # and sibling projects.changed must still broadcast in the same pass.
    server._broadcast_watched_changes(now=10.0)
    assert _events_of(events, "sessions.changed") == []
    proj_events = _events_of(events, "projects.changed")
    assert len(proj_events) == 1
    assert proj_events[0]["profiles"] == ["coder"]

    # Second pass: once the transient error clears, the un-consumed sessions.changed
    # signature retries and broadcasts the moved session without losing the change.
    should_fail["sessions"] = False
    server._broadcast_watched_changes(now=20.0)
    sess_events = _events_of(events, "sessions.changed")
    assert len(sess_events) == 1
    assert sess_events[0]["profiles"] == ["default"]
    assert sess_events[0]["changes"][0]["session_ids"] == ["s1"]


def test_mixed_full_refresh_and_scoped_delta_keeps_scoped_profile_targeted(multi_profile_watcher):
    from tui_gateway.change_notice_log import MAX_DELTA_SESSION_IDS

    homes, events = multi_profile_watcher
    default_db = homes["default"] / "state.db"
    coder_db = homes["coder"] / "state.db"
    _init_minimal_sessions_db(default_db, [("d1", "Default Chat", 1, "/repo/a", None)])
    _init_minimal_sessions_db(
        coder_db,
        [(f"c{i}", f"Coder {i}", 1, "/repo/b", None) for i in range(MAX_DELTA_SESSION_IDS + 5)],
    )
    server._broadcast_watched_changes(now=0.0)

    # Same tick: default has 1 steady-state rename, coder exceeds MAX_DELTA_SESSION_IDS.
    _exec_sql(default_db, "UPDATE sessions SET title = 'Default Renamed' WHERE id = 'd1'", bump=1)
    _exec_sql(coder_db, "UPDATE sessions SET message_count = message_count + 1", bump=1)

    server._broadcast_watched_changes(now=10.0)
    emitted = _events_of(events, "sessions.changed")[-1]
    assert emitted.get("full_refresh") is not True
    by_profile = {entry["profile"]: entry for entry in emitted["changes"]}
    assert by_profile["coder"]["full_refresh"] is True
    assert by_profile["default"]["full_refresh"] is False
    assert by_profile["default"]["tree_changed"] is False
    assert by_profile["default"]["session_ids"] == ["d1"]


def test_read_session_fingerprints_handles_untrackable_connection_error(tmp_path, monkeypatch):
    from hermes_cli.sqlite_safe_read import UntrackableConnectionError
    from tui_gateway import change_notice_log

    db = tmp_path / "state.db"
    _init_minimal_sessions_db(db, [("s1", "Initial", 1, "/repo", None)])

    def raise_untrackable(*_args, **_kwargs):
        raise UntrackableConnectionError("refusing untracked path")

    monkeypatch.setattr(change_notice_log, "connect_tracked", raise_untrackable)
    assert change_notice_log.read_session_fingerprints(db) is None


def test_read_session_fingerprints_percent_encodes_hash_in_db_path(tmp_path):
    from tui_gateway import change_notice_log

    profile_dir = tmp_path / "profile#1"
    profile_dir.mkdir()
    db = profile_dir / "state.db"
    _init_minimal_sessions_db(db, [("s1", "Initial", 1, "/repo", None)])
    fingerprints = change_notice_log.read_session_fingerprints(db)
    assert fingerprints is not None
    assert list(fingerprints.keys()) == ["s1"]


def test_large_profile_diffs_recent_window_instead_of_full_refresh(tmp_path):
    """A 30k-row profile tracks the most recently active rows: a message append is an exact
    delta, a row pushed out of the window is not a deletion, a really deleted row is."""
    from tui_gateway.change_notice_log import (
        MAX_TRACKED_ROWS,
        ChangeNoticeLog,
        ProfileSessionSig,
        diff_profile_sessions,
        read_session_fingerprints,
    )

    total = 30_000
    db = tmp_path / "large_state.db"
    _init_minimal_sessions_db(db)
    with closing(sqlite3.connect(db)) as conn:
        conn.executemany(
            "INSERT INTO sessions(id, title, message_count, cwd, started_at, last_activity_at) VALUES (?, ?, 1, '/repo', ?, ?)",
            ((f"s{i}", f"Chat {i}", float(i), float(i)) for i in range(total)),
        )
        conn.commit()

    log = ChangeNoticeLog()
    state = ProfileSessionSig(db_path=db, db_identity=(1, 1), sig=("revision", (0, 1), (0, 1)))
    state.fingerprints = read_session_fingerprints(db)
    assert state.fingerprints is not None and len(state.fingerprints) == MAX_TRACKED_ROWS

    def step(sql: str, rev: int) -> dict | None:
        nonlocal state
        with closing(sqlite3.connect(db)) as conn:
            conn.execute(sql)
            conn.commit()
        after = ProfileSessionSig(db_path=db, db_identity=(1, 1), sig=("revision", (0, 1), (rev, 1)))
        payload = diff_profile_sessions("default", state, after, log)
        state = after
        return payload

    appended = step(f"UPDATE sessions SET message_count = 2, last_activity_at = 1e9 WHERE id = 's{total - 1}'", 1)
    assert appended == {"profile": "default", "seq": 1, "full_refresh": False, "tree_changed": False, "session_ids": [f"s{total - 1}"]}

    # A new chat pushes the oldest windowed row (s20000) out; that row still exists, so it is not deleted.
    inserted = step("INSERT INTO sessions(id, title, message_count, cwd, last_activity_at) VALUES ('new', 'New', 1, '/repo', 2e9)", 2)
    assert inserted == {"profile": "default", "seq": 2, "full_refresh": False, "tree_changed": True, "session_ids": ["new"]}

    deleted = step("DELETE FROM sessions WHERE id = 's20001'", 3)
    assert deleted is not None and deleted["full_refresh"] is False
    assert deleted["deleted_ids"] == ["s20001"]

    # A change the window cannot attribute (an edit far outside it) still asks for a full refresh.
    outside = step("UPDATE sessions SET archived = 1 WHERE id = 's5'", 4)
    assert outside is not None and outside["full_refresh"] is True


def test_small_profile_diff_unchanged_with_overflow_probe(tmp_path):
    from tui_gateway.change_notice_log import (
        ChangeNoticeLog,
        ProfileSessionSig,
        diff_profile_sessions,
        read_session_fingerprints,
    )

    db = tmp_path / "small_state.db"
    _init_minimal_sessions_db(
        db,
        [
            ("s1", "Chat 1", 1, "/repo", None),
            ("s2", "Chat 2", 1, "/repo", None),
            ("s3", "Chat 3", 1, "/repo", None),
        ],
    )
    before = ProfileSessionSig(
        db_path=db,
        db_identity=(1, 1),
        sig=("revision", (1, 1), (1, 1)),
        fingerprints=read_session_fingerprints(db),
    )
    assert before.fingerprints is not None and len(before.fingerprints) == 3

    with closing(sqlite3.connect(db)) as conn:
        conn.execute("UPDATE sessions SET title = 'Chat 2 renamed' WHERE id = 's2'")
        conn.commit()

    after = ProfileSessionSig(db_path=db, db_identity=(1, 1), sig=("revision", (1, 1), (2, 1)))
    payload = diff_profile_sessions("default", before, after, ChangeNoticeLog())

    assert payload == {
        "profile": "default",
        "seq": 1,
        "full_refresh": False,
        "tree_changed": False,
        "session_ids": ["s2"],
    }
    assert after.fingerprints is not None and len(after.fingerprints) == 3
