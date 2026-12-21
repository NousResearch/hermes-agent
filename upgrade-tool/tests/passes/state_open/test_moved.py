"""The package move changes the healthy fixture cache, not the database."""

import json
from pathlib import Path

import harness
import pytest
from test_0_23_2 import _assert_later
from test_review_regressions import Store
from test_state_open import CACHE, ENGINE, assert_created, execute

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.engine.home import discover
from hermes_upgrade.passes import registry

TARGETS = ("0.23.3", "0.23.4", "0.23.5")


def migration(before: str, after: str) -> Migration:
    move = registry.migration(before, after)
    return Migration(
        before, after, tuple(step for step in move.steps if step.id == "state-open"), holds=move.holds
    )


@pytest.mark.parametrize(
    "lineage,before,after", [p for t in TARGETS for p in harness.pass_pairs("state-open", t)]
)
def test_golden_moved_store(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    count = len(discover(root).homes)
    assert execute(root, move) == [after != "0.23.3"] * count
    owned = [harness.Owned(CACHE)] if after == "0.23.3" else []
    harness.assert_owned_matches(root, lineage, after, owned=owned)
    harness.assert_rest_untouched(root, lineage, before, owned=[*owned, *ENGINE])
    assert execute(root, move) == [True] * count


@pytest.mark.parametrize("target", TARGETS)
def test_created_moved_store(tmp_path: Path, target: str) -> None:
    previous = RELEASES[RELEASES.index(target) - 1]
    assert_created(tmp_path, previous, target, migration(previous, target))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("release", RELEASES[RELEASES.index("0.23.3") :])
def test_later_moved_store(tmp_path: Path, target: str, release: str) -> None:
    if RELEASES.index(release) < RELEASES.index(target):
        pytest.skip("not a later stage")
    move = migration(RELEASES[RELEASES.index(target) - 1], target)
    for lineage in harness.lineages():
        if RELEASES.index(lineage.seed) <= RELEASES.index(release):
            _assert_later(harness.stage(lineage.name, release, tmp_path / lineage.name), move)


def test_moved_cache_changes_only_digest(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.23.2", "0.23.2", tmp_path)
    path = root / CACHE
    old = json.loads(path.read_bytes())
    state = root / "state.db"
    before = state.read_bytes()
    execute(root, migration("0.23.2", "0.23.3"))
    expected = "4be103af561c068beeb463890ad96ec527bd75f32e1d051c0c8226bd6662db0c"
    assert old["schema_hash"] != expected
    assert json.loads(path.read_bytes()) == {**old, "schema_hash": expected}
    assert state.read_bytes() == before


def test_retired_marker_rebuilds_already_aligned_index(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.23.3", "0.23.3", tmp_path)
    db = Store(root / "state.db")
    db.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES ('s','cli',0);
        INSERT INTO messages(session_id,role,content,timestamp) VALUES ('s','user','needle',0);
        INSERT INTO messages_fts(messages_fts) VALUES('delete-all');
        INSERT INTO state_meta VALUES ('fts_tool_full_content_high_water','1');
        """)
    assert execute(root, migration("0.23.2", "0.23.3")) == [False]
    assert db.execute("SELECT rowid FROM messages_fts WHERE messages_fts MATCH 'needle'") == [(1,)]
    assert db.execute("SELECT value FROM state_meta WHERE key='fts_tool_full_content_high_water'") == []
