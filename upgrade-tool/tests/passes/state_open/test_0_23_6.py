"""Writable-open changes introduced at schema rung 34."""

from pathlib import Path

import harness
import pytest
from test_0_23_2 import _assert_later
from test_damage import apply
from test_moved import migration
from test_review_regressions import Store
from test_state_open import ENGINE, assert_created, execute

from hermes_upgrade import RELEASES

SOURCE = "0.23.5"
TARGET = "0.23.6"
OWNED = [
    harness.Owned(
        "state.db",
        objects=[
            "idx_sessions_model_config_key_live",
            "sessions_list_revision_insert",
            "sessions_list_revision_delete",
            "sessions_list_revision_update",
        ],
        tables=["schema_version"],
        columns={"sessions": ["model_config"]},
    )
]


@pytest.mark.parametrize("lineage,before,after", harness.pass_pairs("state-open", TARGET))
def test_golden(tmp_path: Path, lineage: str, before: str, after: str) -> None:
    root = harness.stage(lineage, before, tmp_path)
    move = migration(before, after)
    assert not any(execute(root, move))
    assert Store(root / "state.db").execute("SELECT version FROM schema_version") == [(34,)]
    harness.assert_owned_matches(root, lineage, after, owned=OWNED)
    harness.assert_rest_untouched(root, lineage, before, owned=[*OWNED, *ENGINE])
    assert all(execute(root, move))


def test_create(tmp_path: Path) -> None:
    assert_created(tmp_path, SOURCE, TARGET, migration(SOURCE, TARGET))


def test_adopt_pending_handoff(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.23.5", SOURCE, tmp_path)
    store = Store(root / "state.db")
    store.execute("""INSERT INTO sessions(id,source,started_at,created_source,handoff_state)
                  VALUES('worker','cli',0,'subagent','pending')""")
    assert execute(root, migration(SOURCE, TARGET)) == [False]
    assert store.execute("SELECT model_config FROM sessions") == [('{"_chat_adopted":true}',)]


@pytest.mark.parametrize("release", RELEASES[RELEASES.index(TARGET) :])
def test_later(tmp_path: Path, release: str) -> None:
    move = migration(SOURCE, TARGET)
    for lineage in harness.lineages():
        if RELEASES.index(lineage.seed) <= RELEASES.index(release):
            _assert_later(harness.stage(lineage.name, release, tmp_path / lineage.name), move)


@pytest.mark.parametrize("data", ["[1]", "7", "{bad"])
def test_eligible_damaged_handoff_withholds_stamp(tmp_path: Path, data: str) -> None:
    root = harness.stage("fresh-0.23.5", SOURCE, tmp_path)
    store = Store(root / "state.db")
    store.execute(f"""INSERT INTO sessions(id,source,started_at,created_source,handoff_state,model_config)
                  VALUES('worker','cli',0,'subagent','failed','{data}')""")
    result = apply(root, migration(SOURCE, TARGET))
    assert [o.message.split(":", 1)[0] for o in result.owed] == ["S11"]
    assert store.execute("SELECT version FROM schema_version") == [(33,)]
    assert store.execute("SELECT model_config FROM sessions") == [(data,)]


def test_handoff_guards_and_list_revision(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.23.5", SOURCE, tmp_path)
    store = Store(root / "state.db")
    store.executescript("""
       INSERT INTO sessions(id,source,started_at,created_source,handoff_state,end_reason,model_config) VALUES
         ('a','cli',0,'subagent','running','compression',NULL),
         ('b','cli',0,'subagent','completed','compression',NULL),
         ('c','cli',0,'subagent','failed','compression',NULL),
         ('d','cli',0,'subagent','running',NULL,'{"_chat_adopted":false}'),
         ('e','cli',0,'subagent','failed',NULL,'{"_delegate_from":"p"}'),
         ('f','cli',0,'subagent','other',NULL,NULL),
         ('g','cli',0,'cli','pending',NULL,NULL),
         ('h','cli',0,'subagent','completed',NULL,'{"_delegate_from":"","_chat_adopted":null}');
       INSERT INTO sessions(id,source,started_at,parent_session_id,model_config) VALUES
         ('a-child','cli',1,'a','{"_reset_from":"somewhere-else"}'),
         ('b-child','tool',1,'b',NULL),
         ('c-child','cli',1,'c','{"_branched_from":"c"}');
       """)
    assert execute(root, migration(SOURCE, TARGET)) == [False]
    assert store.execute("SELECT id,json_type(model_config,'$._chat_adopted') FROM sessions ORDER BY id") == [
        ("a", None),
        ("a-child", None),
        ("b", "true"),
        ("b-child", None),
        ("c", "true"),
        ("c-child", None),
        ("d", "false"),
        ("e", None),
        ("f", None),
        ("g", None),
        ("h", "true"),
    ]
    store.executescript("""
        INSERT INTO sessions(id,source,started_at) VALUES('revision','cli',0);
        UPDATE sessions SET title=title WHERE id='revision';
        UPDATE sessions SET model_config='{}' WHERE id='revision';
        UPDATE sessions SET title='different' WHERE id='revision';
        DELETE FROM sessions WHERE id='revision';
        """)
    assert store.execute("SELECT value FROM state_meta WHERE key='sessions_list_revision'") == [("3",)]
