"""Pre-UID state opens and the original duplicate-title repair."""

from pathlib import Path

import harness
import pytest
from test_0_22_1 import _branch_state, crash_then_recover
from test_0_22_1 import test_created as check_created
from test_0_22_1 import writer as writer
from test_0_22_6 import _files, _previous, migration
from test_state_open import ENGINE, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.routines.sessions_duplicate_titles import since_0_20_0 as titles
from hermes_upgrade.routines.state_fresh_version import since_0_21_1 as fresh
from hermes_upgrade.routines.state_title_unique import since_0_20_0 as unique
from hermes_upgrade.routines.state_version_advance import since_0_21_1 as advance

TARGETS = ("0.21.5", "0.21.4")


def _owned(prefix: str = "") -> list:
    return [
        harness.Owned(prefix + "cache/schema_columns.json"),
        harness.Owned(
            prefix + "state.db",
            objects=[
                "messages_display_identity_update",
                "messages_fts*",
                "sessions",
                "idx_sessions_tool_names",
            ],
            tables=["schema_version", "messages_fts_data", "messages_fts_idx"],
            rows={"state_meta": lambda r: r["key"].startswith("fts_")},
            columns={"sessions": ["transport_profile"]},
            pragmas=["*"],
            metadata=True,
        ),
    ]


@pytest.mark.parametrize("lineage,before,after", [p for t in TARGETS for p in harness.pairs(t)])
def test_golden(tmp_path: Path, lineage: str, before: str, after: str):
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    assert not all(execute(root, move))
    owned = _owned()
    if (root / "profiles/fixture/state.db").exists():
        owned += _owned("profiles/fixture/")
    # This pass builds the FTS5 indexes with this host's SQLite; the golden pages came from the
    # builder's. Compare what the indexes hold and FTS5's integrity check, not page bytes.
    harness.assert_owned_matches(root, lineage, after, owned=owned, fts="logical")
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
    lineage = f"fresh-{before}"
    root = harness.stage(lineage, before, tmp_path)
    crash_then_recover(root, before, target)
    harness.assert_owned_matches(root, lineage, target, owned=_owned())
    assert execute(root, migration(before, target)) == [True]


@pytest.mark.parametrize("blocked", [False, True])
def test_largest_rowid_wins_regardless_of_started_at(writer, blocked):
    writer.executescript("""
        CREATE TABLE sessions(id TEXT PRIMARY KEY, title TEXT, started_at INTEGER);
        INSERT INTO sessions VALUES ('earlier','alias',999),('later','alias',1),('other',NULL,0);
    """)
    if blocked:
        writer.execute("CREATE TRIGGER blocked BEFORE UPDATE ON sessions BEGIN SELECT RAISE(ABORT,'no'); END")
    state = _branch_state()
    unique.run_attempt(writer, state)
    assert state.extra.title_collision
    titles.run(writer, state)
    unique.run_retry(writer, state)
    assert not state.extra.title_collision
    assert writer.execute("SELECT title FROM sessions ORDER BY rowid").fetchall() == [
        ("alias" if blocked else None,),
        ("alias",),
        (None,),
    ]
    assert unique.pending(writer, state) is blocked


def test_fresh_schema_30_has_no_uid_marker(writer):
    fresh.run(writer, _branch_state(None))
    assert writer.execute("SELECT version FROM schema_version").fetchall() == [(30,)]
    assert {r[0] for r in writer.execute("SELECT key FROM state_meta")} == {
        "store_created_at_utc",
        "store_instance_id",
    }


def test_existing_schema_29_advances_to_30(writer):
    writer.execute("INSERT INTO schema_version VALUES (29)")
    advance.run(writer, _branch_state(29))
    assert writer.execute("SELECT version FROM schema_version").fetchall() == [(30,)]
