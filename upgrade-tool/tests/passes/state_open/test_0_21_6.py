"""The version-31 declaration shared by 0.21.6 through 0.22.2 in data order."""

from pathlib import Path

import harness
import pytest
from test_0_22_1 import _branch_state, crash_then_recover
from test_0_22_1 import test_created as check_created
from test_0_22_1 import writer as writer
from test_0_22_6 import _files, _previous, migration
from test_state_open import ENGINE, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.routines.state_declared_schema import since_0_21_6 as schema

TARGETS = ("0.22.2", "0.22.0", "0.21.7", "0.21.6")


def _owned(prefix: str = "") -> list:
    return [
        harness.Owned(prefix + "cache/schema_columns.json"),
        harness.Owned(
            prefix + "state.db",
            objects=["messages_message_uid_insert", "idx_messages_session_uid", "sessions", "messages"],
            tables=["schema_version", "state_meta"],
            columns={
                "messages": ["message_uid", "absorbed_message_uids", "tool_call_uid", "tool_call_uids"],
                "sessions": ["auto_archived", "compression_overload_streak", "created_source"],
            },
            pragmas=["*"],
            metadata=True,
        ),
    ]


@pytest.mark.parametrize("lineage,before,after", [p for t in TARGETS for p in harness.pairs(t)])
def test_golden(tmp_path: Path, lineage: str, before: str, after: str):
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    assert all(execute(root, move)) is (after != "0.21.6")
    owned = _owned()
    if (root / "profiles/fixture/state.db").exists():
        owned += _owned("profiles/fixture/")
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(root, lineage, before, owned=[*owned, *ENGINE])
    files = _files(root)
    assert all(execute(root, move))
    assert _files(root) == files


@pytest.mark.parametrize(
    "target,lineage,release",
    [
        (target, lineage, release)
        for target in TARGETS
        for lineage in ("0.20.0", "fresh-0.21.1")
        for release in RELEASES[RELEASES.index(target) :]
    ],
)
def test_later(tmp_path, target, lineage, release):
    root = harness.stage(lineage, release, tmp_path)
    files = _files(root)
    assert all(execute(root, migration(_previous(target), target)))
    assert _files(root) == files


@pytest.mark.parametrize("target", TARGETS)
def test_created(tmp_path, target):
    check_created(tmp_path, target)


@pytest.mark.parametrize("target", TARGETS)
def test_recovery(tmp_path, target):
    before = _previous(target)
    lineage = "fresh-0.21.5"
    root = harness.stage(lineage, "0.21.5", tmp_path)
    crash_then_recover(root, before, target)
    harness.assert_owned_matches(root, lineage, target, owned=_owned())
    assert execute(root, migration(before, target)) == [True]


def test_old_declaration_uid_trigger_and_no_runtime_ledger(writer):
    state = _branch_state()
    schema.run_base(writer, state)
    schema.run_columns(writer, state)
    schema.run_deferred(writer, state)
    writer.execute("INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0)")
    writer.execute("INSERT INTO messages(session_id,role,content,timestamp) VALUES ('s','user','legacy',0)")
    writer.execute(
        "INSERT INTO messages(session_id,role,content,timestamp,message_uid) "
        "VALUES ('s','user','identified',1,'supplied')"
    )
    rows = writer.execute(
        "SELECT length(message_uid), absorbed_message_uids FROM messages ORDER BY id"
    ).fetchall()
    assert rows == [(32, None), (8, None)]
    assert writer.execute("SELECT message_uid FROM messages WHERE content='identified'").fetchone() == (
        "supplied",
    )
    assert writer.execute("SELECT auto_archived,compression_overload_streak FROM sessions").fetchone() == (
        0,
        0,
    )
    assert writer.execute("SELECT name FROM sqlite_schema WHERE name='runtime_epoch'").fetchone() is None
    assert writer.execute("SELECT name FROM sqlite_schema WHERE name='idx_messages_session_uid'").fetchone()
    writer.execute(
        "INSERT INTO messages(session_id,role,timestamp,message_uid) VALUES('s','user',2,'supplied')"
    )
    assert writer.execute("SELECT count(*) FROM messages WHERE message_uid='supplied'").fetchone() == (2,)
    cookie = writer.execute("PRAGMA schema_version").fetchone()
    schema.run_deferred(writer, state)
    assert writer.execute("PRAGMA schema_version").fetchone() == cookie
