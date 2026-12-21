"""Writable-open changes introduced at schema rung 35."""

from pathlib import Path

import harness
import pytest
from test_0_23_2 import _assert_later
from test_damage import apply
from test_moved import migration
from test_review_regressions import Store
from test_state_open import CACHE, ENGINE, assert_created, execute

from hermes_upgrade import RELEASES

SOURCE = "0.23.6"
TARGET = "1.0.0"
OWNED = [
    harness.Owned(CACHE),
    harness.Owned(
        "state.db",
        objects=[
            "sessions",
            "idx_sessions_project_id",
            "idx_state_meta_local_lineage",
            "idx_state_meta_local_policy_target",
            "idx_state_meta_local_target",
            "sessions_list_revision_update",
        ],
        tables=["schema_version"],
        columns={"sessions": ["model_config", "project_id"]},
    ),
]


@pytest.mark.parametrize("lineage,before,after", harness.pass_pairs("state-open", TARGET))
def test_golden(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    assert not any(execute(root, move))
    assert Store(root / "state.db").execute("SELECT version FROM schema_version") == [(35,)]
    harness.assert_owned_matches(root, lineage, after, owned=OWNED)
    harness.assert_rest_untouched(root, lineage, before, owned=[*OWNED, *ENGINE])
    assert all(execute(root, move))


def test_create(tmp_path: Path) -> None:
    assert_created(tmp_path, SOURCE, TARGET, migration(SOURCE, TARGET))


@pytest.mark.parametrize("release", RELEASES[RELEASES.index(TARGET) :])
def test_later(tmp_path: Path, release: str) -> None:
    move = migration(SOURCE, TARGET)
    for lineage in harness.lineages():
        if RELEASES.index(lineage.seed) <= RELEASES.index(release):
            _assert_later(harness.stage(lineage.name, release, tmp_path / lineage.name), move)


@pytest.mark.parametrize("stamp", [34, 35])
def test_rebind_only_proven_delegate_edges(tmp_path: Path, stamp: int) -> None:
    release = SOURCE if stamp == 34 else TARGET
    root = harness.stage("fresh-" + release, release, tmp_path)
    store = Store(root / "state.db")
    store.executescript("""
        INSERT INTO sessions(id,source,started_at,end_reason,model_config) VALUES
          ('parent','cli',0,'compression','{"_subagent_id":"first"}'),
          ('unknown','cli',0,NULL,'{bad');
        INSERT INTO sessions(id,source,started_at,parent_session_id,model_config) VALUES
          ('later','cli',1,'parent','{}'),
          ('fork','cli',1,'parent','{"_reset_from":"parent"}'),
          ('tool','tool',1,'parent','{}'),
          ('distinct','cli',2,'parent','{"_delegate_from":"else","_subagent_id":"second","keep":1}'),
          ('same','cli',2,'parent','{"_delegate_from":"else","_subagent_id":"first"}'),
          ('segment','cli',2,'parent','{"_delegate_from":"later"}'),
          ('fork-child','cli',2,'parent','{"_delegate_from":"fork"}'),
          ('tool-child','cli',2,'parent','{"_delegate_from":"tool"}'),
          ('unknown-child','cli',2,'unknown','{"_delegate_from":"later"}'),
          ('bad','cli',2,'parent','[1]');
        """)
    assert execute(root, migration(SOURCE, TARGET)) == [stamp == 35]
    assert store.execute(
        "SELECT id,model_config FROM sessions WHERE id IN ('distinct','segment') ORDER BY id"
    ) == [
        (
            "distinct",
            '{"_delegate_from":"parent","_subagent_id":"second","keep":1}'
            if stamp == 34
            else '{"_delegate_from":"else","_subagent_id":"second","keep":1}',
        ),
        ("segment", '{"_delegate_from":"parent"}' if stamp == 34 else '{"_delegate_from":"later"}'),
    ]
    assert store.execute("""SELECT id,model_config FROM sessions
        WHERE id IN ('same','fork-child','tool-child','unknown-child','bad') ORDER BY id""") == [
        ("bad", "[1]"),
        ("fork-child", '{"_delegate_from":"fork"}'),
        ("same", '{"_delegate_from":"else","_subagent_id":"first"}'),
        ("tool-child", '{"_delegate_from":"tool"}'),
        ("unknown-child", '{"_delegate_from":"later"}'),
    ]
    assert execute(root, migration(SOURCE, TARGET)) == [True]


def test_earlier_json_damage_blocks_segment_walk_and_stamp(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.23.6", SOURCE, tmp_path)
    store = Store(root / "state.db")
    store.executescript("""
        UPDATE schema_version SET version=33;
        INSERT INTO sessions(id,source,started_at,created_source,handoff_state,model_config) VALUES
            ('bad','cli',0,'subagent','pending','[ 1 ]'),
            ('parent','cli',0,'cli',NULL,'{"_subagent_id":"one"}');
        INSERT INTO sessions(id,source,started_at,parent_session_id,model_config)
            VALUES ('worker','cli',1,'parent','{"_subagent_id":"two","_delegate_from":"else"}');
        """)
    result = apply(root, migration(SOURCE, TARGET))
    assert [o.message.split(":", 1)[0] for o in result.owed] == ["S11"]
    assert store.execute("SELECT version FROM schema_version") == [(33,)]
    assert store.execute("SELECT model_config FROM sessions WHERE id IN ('bad','worker') ORDER BY id") == [
        ("[ 1 ]",),
        ('{"_subagent_id":"two","_delegate_from":"else"}',),
    ]
