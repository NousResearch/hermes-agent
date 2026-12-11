from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.session_recovery import (
    SessionRecoverySafetyError,
    SessionRecoverySourceError,
    inspect_session_database,
    recover_session_database,
)
from persistence.authority.coordination import OwnerStamp
from persistence.sqlite.admin import _recovery
from persistence_assembly import close_stores_under, open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _store(path: Path):
    """A storage handle whose store file is *path*. A handle opens ``<home>/state.db``, so a file with another
    name is written in a home beside it and moved to *path*, with its sidecars, when the handle closes."""
    home = path.parent if path.name == "state.db" else path.parent / f"{path.name}.home"
    home.mkdir(parents=True, exist_ok=True)
    with open_persistence(profile_scope(home=home)) as store:
        yield store
    if home != path.parent:
        close_stores_under(home)
        for suffix in ("", "-wal", "-shm"):
            if (home / f"state.db{suffix}").exists():
                os.replace(home / f"state.db{suffix}", f"{path}{suffix}")


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO state_meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def _make_source(path: Path) -> dict[str, int]:
    with _store(path) as store:
        for session_number in range(3):
            session_id = f"recovery-session-{session_number}"
            seed_session(
                store,
                session_id,
                "cli",
                title=f"Recovery {session_number}",
                cwd=f"/tmp/recovery-{session_number}",
            )
            seed_messages(
                store,
                session_id,
                *(
                    {
                        "role": "user" if message_number % 2 == 0 else "assistant",
                        "content": f"recoverable payload {session_number} {message_number}",
                    }
                    for message_number in range(7)
                ),
            )

        store.routing.prepare_topic_storage()
        raw_holder(store)._execute_write(_seed_source_rows)
    return {"sessions": 3, "messages": 21}


def _seed_source_rows(conn: sqlite3.Connection) -> None:
    _set_meta(conn, "goal:recovery-session-0", '{"status":"active"}')
    conn.execute(
        """
        INSERT INTO telegram_dm_topic_mode (
            chat_id, user_id, enabled, activated_at, updated_at
        ) VALUES (?, ?, 1, ?, ?)
        """,
        ("chat-1", "user-1", 1.0, 2.0),
    )
    conn.execute(
        """
        INSERT INTO telegram_dm_topic_bindings (
            chat_id, thread_id, user_id, session_key, session_id,
            managed_mode, linked_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "chat-1",
            "thread-1",
            "user-1",
            "telegram:user-1:chat-1",
            "recovery-session-0",
            "auto",
            1.0,
            2.0,
        ),
    )
    conn.execute(
        """
        INSERT INTO gateway_routing (
            scope, session_key, entry_json, updated_at
        ) VALUES (?, ?, ?, ?)
        """,
        ("telegram", "telegram:user-1:chat-1", "{}", 2.0),
    )
    conn.execute(
        """
        INSERT INTO async_delegations (
            delegation_id, origin_session, state, dispatched_at, updated_at
        ) VALUES (?, ?, ?, ?, ?)
        """,
        ("delegation-1", "recovery-session-0", "completed", 1.0, 2.0),
    )
    # These are derived transition markers and must not reach the new DB.
    _set_meta(conn, "fts_rebuild_high_water", "999")
    _set_meta(conn, "fts_rebuild_progress", "500")
    _set_meta(conn, "fts_tool_full_content_high_water", "7")


def _orphan_fts_schema(path: Path) -> None:
    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        conn.execute("PRAGMA writable_schema=ON")
        conn.execute(
            "DELETE FROM sqlite_master "
            "WHERE type='table' "
            "AND name IN ('messages_fts', 'messages_fts_trigram')"
        )
        conn.execute("PRAGMA writable_schema=OFF")
    finally:
        conn.close()
def _make_page_spanning_source(
    path: Path,
    message_count: int = 320,
) -> tuple[int, int | None]:
    with _store(path) as store:
        seed_session(
            store,
            "partial-recovery-session",
            "cli",
            cwd="/tmp/partial-recovery",
        )
        seed_messages(
            store,
            "partial-recovery-session",
            *(
                {
                    "role": "user" if message_number % 2 == 0 else "assistant",
                    "content": (
                        f"partial recovery payload {message_number:04d} "
                        + chr(65 + message_number % 26) * 1_500
                    ),
                }
                for message_number in range(message_count)
            ),
        )

    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("VACUUM")
        plan = " ".join(
            str(row[3])
            for row in conn.execute(
                "EXPLAIN QUERY PLAN SELECT COUNT(*) FROM messages"
            ).fetchall()
        )
        count_index = next(
            (
                str(row[0])
                for row in conn.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'index' AND tbl_name = 'messages'"
                ).fetchall()
                if plan.endswith(str(row[0]))
            ),
            None,
        )
        names = ["messages"]
        if count_index is not None:
            names.append(count_index)
        placeholders = ", ".join("?" for _ in names)
        roots = {
            str(row[0]): int(row[1])
            for row in conn.execute(
                "SELECT name, rootpage FROM sqlite_master "
                f"WHERE name IN ({placeholders})",
                tuple(names),
            ).fetchall()
        }
        return roots["messages"], (
            roots[count_index] if count_index is not None else None
        )
    finally:
        conn.close()


def _make_many_sessions_source(
    path: Path,
    session_count: int = 180,
) -> int:
    with _store(path) as store:
        for session_number in range(session_count):
            session_id = f"partial-session-{session_number:04d}"
            seed_session(
                store,
                session_id,
                "cli",
                cwd=f"/tmp/partial-session-{session_number:04d}",
                system_prompt=(
                    f"session payload {session_number:04d} "
                    + chr(65 + session_number % 26) * 1_500
                ),
            )
            seed_messages(store, session_id, {"role": "user", "content": f"message {session_number}"})

    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("VACUUM")
        row = conn.execute(
            "SELECT rootpage FROM sqlite_master "
            "WHERE type = 'table' AND name = 'sessions'"
        ).fetchone()
        assert row is not None
        return int(row[0])
    finally:
        conn.close()


def _btree_leaf_pages(path: Path, root_page: int) -> tuple[int, list[int]]:
    data = path.read_bytes()
    page_size = int.from_bytes(data[16:18], "big")
    if page_size == 1:
        page_size = 65_536
    leaf_pages: list[int] = []
    visited: set[int] = set()

    def visit(page_number: int) -> None:
        if page_number in visited:
            return
        visited.add(page_number)
        page_start = (page_number - 1) * page_size
        header_offset = page_start + (100 if page_number == 1 else 0)
        page_type = data[header_offset]
        cell_count = int.from_bytes(
            data[header_offset + 3 : header_offset + 5],
            "big",
        )
        if page_type in {0x0A, 0x0D}:
            leaf_pages.append(page_number)
            return
        assert page_type in {0x02, 0x05}, (
            f"unexpected table b-tree page type {page_type:#x} "
            f"on page {page_number}"
        )

        pointer_array = header_offset + 12
        for cell_number in range(cell_count):
            pointer_offset = pointer_array + cell_number * 2
            cell_offset = int.from_bytes(
                data[pointer_offset : pointer_offset + 2],
                "big",
            )
            child_offset = page_start + cell_offset
            child_page = int.from_bytes(
                data[child_offset : child_offset + 4],
                "big",
            )
            visit(child_page)
        rightmost_page = int.from_bytes(
            data[header_offset + 8 : header_offset + 12],
            "big",
        )
        visit(rightmost_page)

    visit(root_page)
    return page_size, leaf_pages


def _corrupt_middle_table_leaf(
    path: Path,
    root_page: int,
    *,
    require_interior: bool = True,
) -> int:
    page_size, leaf_pages = _btree_leaf_pages(path, root_page)
    assert leaf_pages
    if require_interior:
        assert len(leaf_pages) >= 3
    leaf_page = leaf_pages[len(leaf_pages) // 2]
    page_start = (leaf_page - 1) * page_size
    header_offset = page_start + (100 if leaf_page == 1 else 0)

    data = bytearray(path.read_bytes())
    assert data[header_offset] in {0x0A, 0x0D}
    # An impossible cell count damages this one middle leaf while preserving
    # the table root and leaves on both sides. This is a physical SQLite page
    # failure, not a mocked cursor exception.
    data[header_offset + 3 : header_offset + 5] = b"\xff\xff"
    path.write_bytes(data)
    return leaf_page


def _corrupt_table_root(path: Path, root_page: int) -> None:
    data = bytearray(path.read_bytes())
    page_size = int.from_bytes(data[16:18], "big")
    if page_size == 1:
        page_size = 65_536
    page_start = (root_page - 1) * page_size
    header_offset = page_start + (100 if root_page == 1 else 0)
    assert data[header_offset] in {0x02, 0x05, 0x0A, 0x0D}
    # Damage the root enough that no rowid bounds can be read. This reproduces
    # a fully failed sessions copy while leaving the messages b-tree intact.
    data[header_offset + 3 : header_offset + 5] = b"\xff\xff"
    path.write_bytes(data)


def test_snapshot_blocks_connections_opened_during_the_copy(
    tmp_path: Path,
) -> None:
    """A connection must not be able to open while raw copy descriptors exist.

    Checking has_live_connection() and then copying leaves a window: a
    connection can open between the two, and the copy's close() cancels its
    POSIX advisory locks. The guard must hold the lifecycle lock across the
    whole bundle copy.

    Runs the copy in a worker thread and pauses it inside the patched copy, so
    the assertion is about lock ordering rather than which thread the
    scheduler happens to resume first: while the copy is parked, a
    connect_tracked() attempt must NOT complete; once released, it must.
    """
    import threading

    from persistence.sqlite.admin import _recovery as recovery_module
    from hermes_cli.sqlite_safe_read import connect_tracked

    source = tmp_path / "racy" / "state.db"
    snapshot_dir = tmp_path / "snapshot"
    snapshot_dir.mkdir()
    _make_source(source)

    inside_copy = threading.Event()
    release_copy = threading.Event()
    connect_attempted = threading.Event()
    connection_opened = threading.Event()
    errors: list[str] = []
    real_copy2 = recovery_module.shutil.copy2

    def slow_copy2(src, dst, *args, **kwargs):
        result = real_copy2(src, dst, *args, **kwargs)
        if str(src).endswith(os.path.join("racy", "state.db")):
            inside_copy.set()
            release_copy.wait(30)
        return result

    def do_copy():
        try:
            recovery_module._copy_source_bundle(source, snapshot_dir)
        except Exception as exc:  # pragma: no cover - surfaced via errors
            errors.append(f"copy failed: {exc}")

    def do_connect():
        # Signal immediately before the blocking call so a timed "still
        # blocked" assertion cannot pass merely because this thread had not
        # been scheduled yet.
        connect_attempted.set()
        try:
            conn = connect_tracked(source, isolation_level=None, timeout=30.0)
            connection_opened.set()
            conn.close()
        except Exception as exc:  # pragma: no cover - surfaced via errors
            errors.append(f"connect failed: {exc}")

    recovery_module.shutil.copy2 = slow_copy2
    copier = threading.Thread(target=do_copy, daemon=True)
    connector = threading.Thread(target=do_connect, daemon=True)
    try:
        copier.start()
        assert inside_copy.wait(30), "copy never reached the patched operation"

        connector.start()
        assert connect_attempted.wait(30), "connector thread never started"
        # The connector is at the lock. While the copy holds it, the
        # connection must not open.
        assert not connection_opened.wait(1.0), (
            "connect_tracked() completed while raw copy descriptors were open "
            "— the guard is not holding the lifecycle lock across the copy"
        )

        release_copy.set()
        # Once the copy finishes and releases the lock, it must open promptly.
        assert connection_opened.wait(30), (
            "connect_tracked() never completed after the copy released the lock"
        )
    finally:
        release_copy.set()
        recovery_module.shutil.copy2 = real_copy2
        copier.join(30)
        connector.join(30)

    assert not errors, errors[0]


def test_partial_recovery_keeps_messages_when_sessions_are_unsalvageable(
    tmp_path: Path,
) -> None:
    """Salvaged messages must survive even when NO session row is recoverable.

    Reported July 2026: a user's recovery copied 20,817 of 20,824 messages,
    then orphan cleanup deleted every one of them because the sessions b-tree
    was damaged worse than the messages b-tree. The output had 0 sessions and
    0 messages — the salvage worked and then threw the result away, which is
    the exact opposite of what --allow-partial is for.

    Messages must be retained under reconstructed placeholder sessions, and
    the placeholder-ness must be reported as loss rather than passed off as a
    clean recovery.
    """
    source = tmp_path / "sessions-destroyed" / "state.db"
    output = tmp_path / "sessions-destroyed-recovered.db"

    messages_per_session = {
        "doomed-session-a": 40,
        "doomed-session-b": 35,
        "doomed-session-c": 45,
    }
    with _store(source) as store:
        for session_id, message_count in messages_per_session.items():
            seed_session(store, session_id, "cli", cwd=f"/tmp/{session_id}")
            seed_messages(
                store,
                session_id,
                *(
                    {"role": "user", "content": f"irreplaceable {session_id} {index}"}
                    for index in range(message_count)
                ),
            )

    # sessions unrecoverable, messages intact — the reported shape.
    conn = sqlite3.connect(str(source), isolation_level=None)
    try:
        conn.execute("DELETE FROM sessions")
    finally:
        conn.close()

    report = recover_session_database(
        source,
        output,
        work_dir=tmp_path,
        chunk_size=16,
        allow_partial=True,
    )

    cleanup = report["orphan_cleanup"]
    assert cleanup["messages_removed"] == 0, (
        "salvaged messages were deleted for lack of a session row"
    )
    assert cleanup["sessions_reconstructed"] == len(messages_per_session)
    assert cleanup["messages_retained"] == 120

    with sqlite3.connect(str(output)) as verify:
        recovered_sessions = verify.execute(
            "SELECT id, source, title, message_count FROM sessions ORDER BY id"
        ).fetchall()
        messages = verify.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    assert messages == 120, f"expected all 120 messages retained, got {messages}"
    assert len(recovered_sessions) == len(messages_per_session)

    # Fabricated sessions must be identifiable and carry collision-safe titles.
    assert {row[0] for row in recovered_sessions} == set(messages_per_session)
    assert {row[1] for row in recovered_sessions} == {"recovered"}
    recovered_titles = [str(row[2]) for row in recovered_sessions]
    assert all(title.startswith("[recovered ") for title in recovered_titles)
    assert len(set(recovered_titles)) == len(recovered_titles)
    assert {
        str(row[0]): int(row[3]) for row in recovered_sessions
    } == messages_per_session

    # Retaining the data is still a lossy outcome and must say so.
    assert report["verification"]["loss_detected"] is True
    assert report["partial"] is True
    assert report["complete"] is False
    assert any(
        "reconstructed as placeholders" in warning
        for warning in report["verification"]["warnings"]
    ), report["verification"]["warnings"]

    # The output must remain structurally sound.
    assert report["verification"]["integrity_check"] == ["ok"]
    assert report["verification"]["foreign_key_check"] == []
    assert report["verified"] is True
    assert report["installed"] is False










def test_cli_allow_partial_salvages_rows_across_a_corrupt_leaf(
    tmp_path: Path,
) -> None:
    source = tmp_path / "corrupt" / "state.db"
    rejected_output = tmp_path / "rejected.db"
    output = tmp_path / "partial-recovered.db"
    message_count = 320
    messages_root, count_index_root = _make_page_spanning_source(
        source,
        message_count,
    )
    corrupt_page = _corrupt_middle_table_leaf(source, messages_root)
    if count_index_root is not None:
        _corrupt_middle_table_leaf(
            source,
            count_index_root,
            require_interior=False,
        )
    source_hash = _sha256(source)

    inspection = inspect_session_database(source, work_dir=tmp_path)
    assert inspection["recoverable"] is False
    assert inspection["tables"]["messages"]["rows"] is None
    with pytest.raises(SessionRecoverySourceError, match="messages"):
        recover_session_database(
            source,
            rejected_output,
            work_dir=tmp_path,
        )
    assert not rejected_output.exists()

    env = os.environ.copy()
    env["HERMES_HOME"] = str(tmp_path / "isolated-hermes-home")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "hermes_cli.main",
            "sessions",
            "recover",
            "--source",
            str(source),
            "--output",
            str(output),
            "--work-dir",
            str(tmp_path),
            "--chunk-size",
            "8",
            "--allow-partial",
        ],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Partial recovery output verified" in result.stdout
    assert "active session database was not changed" in result.stdout
    assert _sha256(source) == source_hash

    report_path = output.with_name(output.name + ".recovery.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["allow_partial"] is True
    assert report["verified"] is True
    assert report["complete"] is False
    assert report["partial"] is True
    assert report["installed"] is False
    assert report["source_unchanged"] is True
    assert report["verification"]["healthy"] is True
    assert report["verification"]["integrity_check"] == ["ok"]
    assert report["verification"]["foreign_key_check"] == []
    assert report["verification"]["table_counts"]["sessions"] == 1

    copied_messages = report["copy"]["messages"]
    assert copied_messages["status"] == "partial"
    assert copied_messages["copied_rows"] < message_count
    assert copied_messages["copied_rows"] > 0
    assert copied_messages["skipped_rowid_ranges"]
    assert any(
        item["low"] <= message_count and item["high"] >= 1
        for item in copied_messages["skipped_rowid_ranges"]
    )
    assert copied_messages["query_limit_reached"] is False

    conn = sqlite3.connect(str(output))
    try:
        recovered_ids = {
            int(row[0]) for row in conn.execute("SELECT id FROM messages")
        }
        assert 1 in recovered_ids
        assert message_count in recovered_ids
        assert len(recovered_ids) == copied_messages["copied_rows"]
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    finally:
        conn.close()

    # Prove the helper damaged an interior data leaf, so successful recovery of
    # the first and last message IDs really crossed the corrupted region.
    assert corrupt_page not in {
        min(_btree_leaf_pages(source, messages_root)[1]),
        max(_btree_leaf_pages(source, messages_root)[1]),
    }


def test_partial_recovery_clears_only_unreadable_system_prompt_refs(
    tmp_path: Path,
) -> None:
    source = tmp_path / "corrupt-system-prompts" / "state.db"
    output = tmp_path / "partial-system-prompts.db"
    session_count = 180
    _make_many_sessions_source(source, session_count)

    conn = sqlite3.connect(str(source), isolation_level=None)
    try:
        row = conn.execute(
            "SELECT rootpage FROM sqlite_master "
            "WHERE type = 'table' AND name = 'system_prompts'"
        ).fetchone()
        assert row is not None
        prompt_root = int(row[0])
    finally:
        conn.close()
    _corrupt_middle_table_leaf(source, prompt_root)

    report = recover_session_database(
        source,
        output,
        work_dir=tmp_path,
        chunk_size=8,
        allow_partial=True,
    )

    assert report["verified"] is True
    assert report["partial"] is True
    assert report["copy"]["sessions"]["status"] == "complete"
    assert report["copy"]["messages"]["status"] == "complete"
    assert report["copy"]["system_prompts"]["status"] == "partial"
    cleared = report["orphan_cleanup"]["session_prompt_refs_cleared"]
    assert 0 < cleared < session_count
    assert report["verification"]["foreign_key_check"] == []

    conn = sqlite3.connect(str(output))
    try:
        assert conn.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == session_count
        retained = conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE system_prompt_hash IS NOT NULL"
        ).fetchone()[0]
        assert retained == session_count - cleared
        assert (
            conn.execute("SELECT COUNT(*) FROM system_prompts").fetchone()[0]
            == retained
        )
    finally:
        conn.close()


def _insert_delivery_obligations(path: Path, rows: list[tuple[object, ...]]) -> None:
    conn = sqlite3.connect(str(path), isolation_level=None)
    try:
        _recovery._AUXILIARY_TABLE_SCHEMAS["delivery_obligations"](conn)
        conn.executemany(
            """INSERT INTO delivery_obligations (
                obligation_id, session_key, platform, chat_id, thread_id,
                content, state, attempts, created_at, updated_at,
                owner_pid, owner_started_at, last_error, adapter_profile
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
    finally:
        conn.close()


def test_recovery_copies_delivery_obligations(tmp_path: Path) -> None:
    """Owed replies must survive salvage — #100313 lost 6 obligation rows."""

    source = tmp_path / "state.db"
    output = tmp_path / "recovered" / "state.db"
    output.parent.mkdir()
    _make_source(source)
    route = {"session_key": "telegram:1:chat-1", "platform": "telegram", "chat_id": "chat-1", "thread_id": None}
    with _store(source) as store:
        store.coordination.record_delivery_obligation(
            obligation_id="ob-batch", owner=OwnerStamp(pid=4242, started_at=99), content="batch reply",
            inbound_ids=["a", "b"], output_payload={"text_complete": False, "attachments": [{"complete": False}]},
            **route,
        )
        store.coordination.mark_obligation_delivered(obligation_id="ob-batch", message_ids=["text"])
    now = 1_720_000_000.0
    _insert_delivery_obligations(
        source,
        [
            (
                "ob-pending",
                "telegram:1:chat-1",
                "telegram",
                "chat-1",
                None,
                "owed reply",
                "pending",
                0,
                now,
                now,
                4242,
                99,
                None,
                "default",
            ),
            (
                "ob-delivered",
                "telegram:1:chat-1",
                "telegram",
                "chat-1",
                None,
                "already sent",
                "delivered",
                1,
                now,
                now + 1,
                None,
                None,
                None,
                "default",
            ),
        ],
    )

    inspection = inspect_session_database(source, work_dir=tmp_path)
    assert inspection["tables"]["delivery_obligations"]["available"] is True
    assert inspection["tables"]["delivery_obligations"]["rows"] == 3

    report = recover_session_database(source, output, work_dir=tmp_path)
    copied = report["copy"]["delivery_obligations"]
    assert copied["status"] == "complete"
    assert copied["copied_rows"] == 3
    assert report["verification"]["table_counts"]["delivery_obligations"] == 3
    assert report["verification"]["table_counts"]["delivery_input_links"] == 2
    assert report["verification"]["table_counts"]["delivery_receipts"] == 1
    assert report["complete"] is True
    assert report["verified"] is True
    assert report["installed"] is False

    conn = sqlite3.connect(str(output))
    try:
        recovered = conn.execute(
            """SELECT obligation_id, state, content, owner_pid, adapter_profile
               FROM delivery_obligations ORDER BY obligation_id"""
        ).fetchall()
    finally:
        conn.close()
    assert recovered == [
        ("ob-batch", "pending", "batch reply", 4242, "default"),
        ("ob-delivered", "delivered", "already sent", None, "default"),
        ("ob-pending", "pending", "owed reply", 4242, "default"),
    ]
    with _store(output) as store:
        coord = store.coordination
        assert coord.inbound_transfer_state(route["session_key"], "a") == "pending"
        assert coord.resolve_reply_receipt(**route, message_id="text") == {
            "obligation_id": "ob-batch", "delivery_state": "pending", "inbound_ids": ["a", "b"],
        }
        assert coord.output_payload("ob-batch") == {"text_complete": True, "attachments": [{"complete": False}]}


def test_recovery_regenerates_rather_than_copies_derived_fts_meta(tmp_path: Path) -> None:
    """Derived FTS markers (including the retired tool high-water key) never reach the new DB."""

    source = tmp_path / "state.db"
    output = tmp_path / "recovered.db"
    _make_source(source)

    report = recover_session_database(source, output, work_dir=tmp_path)
    assert report["complete"] is True

    conn = sqlite3.connect(str(output))
    try:
        keys = {row[0] for row in conn.execute("SELECT key FROM state_meta")}
    finally:
        conn.close()
    assert "goal:recovery-session-0" in keys
    assert not keys & {"fts_rebuild_high_water", "fts_rebuild_progress", "fts_tool_full_content_high_water"}


def test_recovery_without_delivery_ledger_is_not_lossy(tmp_path: Path) -> None:
    """CLI-only stores never created the lazy table; that is not data loss."""

    source = tmp_path / "state.db"
    output = tmp_path / "recovered.db"
    _make_source(source)

    report = recover_session_database(source, output, work_dir=tmp_path)
    assert report["copy"]["delivery_obligations"]["status"] == "missing"
    assert "delivery_obligations" not in report["verification"]["table_counts"]
    assert report["complete"] is True
    assert report["verified"] is True





def test_recovery_flags_delivery_obligation_count_mismatch_as_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A source-vs-destination ledger count mismatch must not verify as complete.

    The destination table is created through the registered initializer; a
    real SQL trigger that silently drops one row stands in for the "rows went
    missing on the way over" failure the verifier has to catch.
    """

    source = tmp_path / "state.db"
    output = tmp_path / "recovered.db"
    _make_source(source)
    now = 1_720_000_000.0
    _insert_delivery_obligations(
        source,
        [
            ("ob-a", "k", "telegram", "chat-1", None, "a", "pending", 0, now, now, None, None, None, "default"),
            ("ob-b", "k", "telegram", "chat-1", None, "b", "pending", 0, now, now, None, None, None, "default"),
        ],
    )

    real_init = _recovery._AUXILIARY_TABLE_SCHEMAS["delivery_obligations"]

    def lossy_init(conn: sqlite3.Connection) -> None:
        real_init(conn)
        conn.execute(
            """CREATE TRIGGER drop_ob_b BEFORE INSERT ON delivery_obligations
               WHEN NEW.obligation_id = 'ob-b' BEGIN SELECT RAISE(IGNORE); END"""
        )

    monkeypatch.setitem(
        _recovery._AUXILIARY_TABLE_SCHEMAS, "delivery_obligations", lossy_init
    )

    report = recover_session_database(source, output, work_dir=tmp_path)
    assert report["verification"]["table_counts"]["delivery_obligations"] == 1
    assert report["complete"] is False
    assert any(
        "delivery_obligations count is 1, expected 2" in error
        for error in report["verification"]["errors"]
    )


def test_lost_and_found_direct_copy_creates_lazy_delivery_ledger(tmp_path: Path) -> None:
    """The .recover lane copies the ledger even though the store never made it."""

    from persistence.sqlite.admin._lost_and_found import _copy_direct_tables

    recovered_source = tmp_path / "lost_and_found.db"
    now = 1_720_000_000.0
    _insert_delivery_obligations(
        recovered_source,
        [
            ("ob-1", "k", "telegram", "chat-1", None, "one", "pending", 0, now, now, None, None, None, "default"),
            ("ob-2", "k", "telegram", "chat-1", None, "two", "failed", 3, now, now, None, None, "boom", "default"),
        ],
    )
    output = tmp_path / "rebuilt" / "state.db"
    with _store(output) as store:
        store.ready()

    lf_conn = sqlite3.connect(str(recovered_source), isolation_level=None)
    dest = sqlite3.connect(str(output), isolation_level=None)
    try:
        assert not dest.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='delivery_obligations'"
        ).fetchall()
        copied = _copy_direct_tables(lf_conn, dest)
        assert copied["delivery_obligations"] == 2
        rows = dest.execute(
            "SELECT obligation_id, state, last_error FROM delivery_obligations ORDER BY obligation_id"
        ).fetchall()
    finally:
        lf_conn.close()
        dest.close()
    assert rows == [("ob-1", "pending", None), ("ob-2", "failed", "boom")]



def test_partial_recovery_skips_phantom_row_rejected_by_destination_schema(
    tmp_path: Path,
) -> None:
    """#102240: a phantom ``sessions`` row with NULL ``started_at`` must be reported as a skipped
    singleton, not abort the whole ``--allow-partial`` run at the exact-lookup boundary."""
    source = tmp_path / "phantom" / "state.db"
    output = tmp_path / "phantom-recovered.db"
    _make_source(source)

    # Relax the source's NOT NULL in place (schema text only, the pages stay identical) so the
    # source can hold a row the destination's canonical schema rejects.
    with sqlite3.connect(str(source), isolation_level=None) as conn:
        conn.execute("PRAGMA writable_schema=ON")
        conn.execute(
            "UPDATE sqlite_master SET sql = replace(sql, 'started_at REAL NOT NULL', 'started_at REAL') "
            "WHERE type = 'table' AND name = 'sessions'"
        )
        version = conn.execute("PRAGMA schema_version").fetchone()[0]
        conn.execute(f"PRAGMA schema_version={version + 1}")
        conn.execute("PRAGMA writable_schema=OFF")
    with sqlite3.connect(str(source), isolation_level=None) as conn:
        conn.execute(
            "INSERT INTO sessions (id, source, started_at, title) VALUES ('phantom', 'cli', NULL, 'Phantom')"
        )
        assert conn.execute("SELECT count(*) FROM sessions").fetchone()[0] == 4

    report = recover_session_database(source, output, work_dir=tmp_path, chunk_size=16, allow_partial=True)

    copied = report["copy"]["sessions"]
    assert copied["status"] == "partial"
    assert copied["copied_rows"] == 3
    assert copied["destination_rejected_rows"] == 1
    assert [item["error"] for item in copied["skipped_rowid_ranges"]] == [
        "destination constraint rejected row: NOT NULL constraint failed: sessions.started_at",
    ]
    assert report["verified"] is True
    with sqlite3.connect(str(output)) as conn:
        assert conn.execute("SELECT count(*) FROM sessions WHERE id = 'phantom'").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM messages").fetchone()[0] == 21



def test_salvage_bounds_damaged_low_edge_from_the_aggregate_not_the_int64_domain(
    tmp_path: Path,
) -> None:
    """#98050: with the leftmost leaf damaged, ``ORDER BY rowid ASC LIMIT 1`` fails while
    ``min(rowid)`` still answers via the covering index. Bisecting from INT64_MIN burned the
    whole 10,000-query budget and lost every row; the aggregate must seed the bound instead."""
    source = tmp_path / "low-edge" / "state.db"
    sessions_root = _make_many_sessions_source(source, session_count=180)
    page_size, leaf_pages = _btree_leaf_pages(source, sessions_root)
    assert len(leaf_pages) >= 3
    first_leaf = leaf_pages[0]
    data = bytearray(source.read_bytes())
    header_offset = (first_leaf - 1) * page_size
    assert data[header_offset] == 0x0D
    data[header_offset + 3 : header_offset + 5] = b"\xff\xff"
    source.write_bytes(data)

    conn = sqlite3.connect(str(source))
    try:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute('SELECT rowid FROM "sessions" ORDER BY rowid ASC LIMIT 1').fetchone()
        bounds = _recovery._salvage_rowid_bounds(conn, "sessions")
        assert bounds["low"] == 1 and bounds["high"] == 180
        assert bounds["fallback_edges"] == []

        destination = sqlite3.connect(":memory:")
        destination.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, started_at REAL)")
        result = _recovery._copy_table_salvage(
            conn, destination, "sessions", chunk_size=16, progress_cb=None, source_rows=180,
        )
    finally:
        conn.close()
    assert result["query_limit_reached"] is False
    assert result["range_queries"] < 200
    # Only the rows on the damaged leaf are lost; everything behind it is recovered.
    assert result["copied_rows"] >= 180 - 60


def test_recover_carries_message_identity_columns(tmp_path):
    """``hermes sessions recover`` copies the compatible columns of ``messages`` into a current-schema
    database: the durable ids (``message_uid``, the merge witness, the tool-call uids) survive with the rows."""
    source = tmp_path / "source" / "state.db"
    with _store(source) as store:
        seed_session(store, "s", "cli", model="m")
        seed_messages(store, "s", {"role": "user", "content": "q"})
        raw_holder(store)._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET absorbed_message_uids = ? WHERE content = 'q'", (json.dumps(["b" * 32]),)))
        seed_messages(
            store, "s",
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "content": "r", "tool_call_id": "call_1", "tool_name": "t"})
        with raw_holder(store)._read_ctx() as conn:
            expected = [dict(r) for r in conn.execute(
                "SELECT role, message_uid, absorbed_message_uids, tool_call_uids, tool_call_uid "
                "FROM messages WHERE session_id = 's' ORDER BY id")]
    assert all(len(r["message_uid"]) == 32 for r in expected)

    output = tmp_path / "recovered" / "state.db"
    output.parent.mkdir()
    report = recover_session_database(source, output, work_dir=tmp_path)
    assert report["complete"] is True

    with _store(output) as recovered:
        with raw_holder(recovered)._read_ctx() as conn:
            got = [dict(r) for r in conn.execute(
                "SELECT role, message_uid, absorbed_message_uids, tool_call_uids, tool_call_uid "
                "FROM messages WHERE session_id = 's' ORDER BY id")]
        assert got == expected
        restored = conversation(recovered, "s")
        assert [m["message_uid"] for m in restored] == [r["message_uid"] for r in expected]
        assert restored[0]["_absorbed_message_uids"] == ["b" * 32]
        assert restored[2]["_tool_call_uid"] == restored[1]["_tool_call_uids"]["call_1"]


def test_recovery_orphan_cleanup_clears_a_dangling_parent(tmp_path):
    """The salvage cleanup relinks a session whose parent was not salvaged, so recovered lineage never dangles."""
    store = storage_handle(tmp_path)
    seed_session(store, "child", "cli")
    conn = sqlite3.connect(str(tmp_path / "state.db"), isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("UPDATE sessions SET parent_session_id = 'gone' WHERE id = 'child'")
        assert _recovery._cleanup_partial_orphans(conn)["sessions_parent_cleared"] == 1
        assert conn.execute("SELECT parent_session_id FROM sessions WHERE id = 'child'").fetchone()[0] is None
    finally:
        conn.close()
