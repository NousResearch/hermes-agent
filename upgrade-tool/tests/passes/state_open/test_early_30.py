"""Schema 30 opens in the dated releases."""

from contextlib import closing
from pathlib import Path
from sqlite3 import connect

import harness
import pytest
from test_0_23_2 import _assert_later
from test_moved import migration
from test_review_regressions import Store
from test_state_open import CACHE, ENGINE, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.home import discover

TARGETS = ("0.21.1", "0.21.2", "0.21.3")


@pytest.mark.parametrize("release", RELEASES[RELEASES.index("0.21.3") :])
def test_early_targets_leave_later_store_untouched(tmp_path: Path, release: str) -> None:
    root = harness.stage("0.20.0", release, tmp_path)
    if release != "0.21.3" or harness.compare_modes():
        _assert_later(root, migration("0.21.2", "0.21.3"))
    _assert_later(root, migration("0.21.0", "0.21.1"))
    _assert_later(root, migration("0.21.1", "0.21.2"))


@pytest.mark.parametrize(
    "lineage,before,after", [p for t in TARGETS for p in harness.pass_pairs("state-open", t)]
)
def test_early_30(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    assert execute(root, move)
    owned = [harness.Owned(CACHE)]
    unowned_exceptions = []
    if after == "0.21.1":
        owned.append(
            harness.Owned(
                "state.db",
                objects=[
                    "sessions",
                    "conversation_generations",
                    "sqlite_autoindex_conversation_generations_1",
                    "idx_sessions_effective_activity",
                    "messages_fts_trigram_src",
                    "messages_fts_insert",
                    "messages_fts_delete",
                    "messages_fts_update",
                    "messages_fts_trigram_insert",
                    "messages_fts_trigram_update",
                    "messages_fts_trigram_delete",
                ],
                tables=["schema_version", "conversation_generations", "messages_fts_trigram_*"],
                columns={"sessions": ["compression_recovery_deadline", "tool_names"]},
                rows={
                    "state_meta": lambda row: (
                        row["key"]
                        in {
                            "fts_storage_version",
                            "fts_tool_full_content_high_water",
                            "db_file_generation",
                        }
                    )
                },
            )
        )
    if after == "0.21.2":
        owned.append(
            harness.Owned(
                "state.db",
                objects=[
                    "messages",
                    "async_delegations",
                    "idx_messages_display_page",
                    "idx_messages_display_backfill",
                    "idx_messages_display_identity",
                    "messages_display_order_insert",
                    "messages_display_visibility_update",
                    "messages_display_identity_update",
                    "messages_display_identity_delete",
                ],
                columns={
                    "async_delegations": ["origin_session_id"],
                },
            )
        )
        # state-open only declares these columns. The later display-index pass populates old rows.
        for home in discover(root).homes:
            db = Store(home.path / "state.db")
            assert (
                db.execute(
                    "SELECT id FROM messages WHERE display_identity IS NOT NULL OR display_order IS NOT NULL"
                )
                == []
            )
        unowned_exceptions.append(
            harness.Owned(
                "state.db",
                columns={"messages": ["display_identity", "display_order"]},
            )
        )
    if after == "0.21.3":
        owned.append(harness.Owned("state.db", objects=[], metadata=True))
    harness.assert_owned_matches(root, lineage, after, owned=owned)

    if after == "0.21.1":
        unowned_exceptions.append(harness.Owned("state.db", pragmas=["application_id"]))
        for home in discover(root).homes:
            db = Store(home.path / "state.db")
            [(token,)] = db.execute("SELECT value FROM state_meta WHERE key='db_file_generation'")
            assert db.execute("PRAGMA application_id") == [((int(token[:8], 16) & 0x7FFFFFFF) or 1,)]
    harness.assert_rest_untouched(root, lineage, before, owned=[*owned, *unowned_exceptions, *ENGINE])
    _assert_later(root, move)


def test_fresh_30(tmp_path: Path) -> None:
    assert execute(tmp_path, migration("0.21.0", "0.21.1")) == [False]
    db = Store(tmp_path / "state.db")
    assert db.execute("SELECT version FROM schema_version") == [(30,)]
    assert db.execute("SELECT value FROM state_meta WHERE key='fts_tool_full_content_high_water'") == [("0",)]
    assert len(db.execute("SELECT value FROM state_meta WHERE key='store_instance_id'")) == 1


def test_212_display_trigger_invalidates_on_metadata_write(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.21.1", "0.21.1", tmp_path)
    assert execute(root, migration("0.21.1", "0.21.2")) == [False]
    db = Store(root / "state.db")
    db.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('session','cli',0);
        INSERT INTO messages(id,session_id,role,content,timestamp,display_identity)
            VALUES(5,'session','user','original',1,X'1234');
        """)
    assert db.execute("SELECT display_order,display_identity FROM messages") == [(5, b"\x12\x34")]
    db.execute("UPDATE messages SET display_metadata='{}' WHERE id=5")
    # v2026.9.11:hermes_state_common.py:603-610 clears both cells.
    assert db.execute("SELECT display_order,display_identity FROM messages") == [(None, None)]


@pytest.mark.skipif(not harness.compare_modes(), reason="native mode bits required")
def test_213_private_regular_store(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.21.2", "0.21.2", tmp_path)
    main = root / "state.db"
    main.chmod(0o644)
    move = migration("0.21.2", "0.21.3")
    assert execute(root, move) == [False]
    assert main.stat().st_mode & 0o777 == 0o600
    _assert_later(root, move)


def test_211_old_tool_tail_is_searchable_but_new_tail_is_not(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.21.0", "0.21.0", tmp_path)
    db = Store(root / "state.db")
    db.execute("INSERT INTO sessions(id,source,started_at) VALUES('session','cli',0)")
    text = "common " * 1200 + "ancienttail"
    for msg in (5, 6):
        if msg == 6:
            execute(root, migration("0.21.0", "0.21.1"))
        with closing(connect(db.path, autocommit=True)) as conn:
            conn.execute(
                "INSERT INTO messages(id,session_id,role,content,timestamp) VALUES(?,'session','tool',?,1)",
                (msg, text),
            )
    assert db.execute("SELECT value FROM state_meta WHERE key='fts_tool_full_content_high_water'") == [("5",)]
    assert db.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'ancienttail'") == [(5,)]
    assert db.execute("SELECT id,content FROM messages ORDER BY id") == [(5, text), (6, text)]


def test_212_zero_frontier_finishes(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.21.1", "0.21.1", tmp_path)
    db = Store(root / "state.db")
    db.execute("INSERT INTO state_meta(key,value) VALUES ('fts_rebuild_high_water','0')")
    assert execute(root, migration("0.21.1", "0.21.2")) == [False]
    assert db.execute("SELECT value FROM state_meta WHERE key LIKE 'fts_rebuild_%'") == []
