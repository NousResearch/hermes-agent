"""Independent checks of dormant data and shapes absent from the driver."""

import sqlite3
from contextlib import closing
from shutil import copyfile

from harness import stage

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.home import discover


def test_advanced_stamp_over_old_structure(tmp_path):
    root = stage("0.20.0", "0.20.0", tmp_path)
    (root / "config.yaml").write_text("_config_version: 57\nsecurity: {tirith_enabled: false}\n")
    with closing(sqlite3.connect(root / "state.db", autocommit=True)) as db:
        db.execute("update schema_version set version=35")
    result = detect(discover(root))
    assert result.level("root", "state.db") == "0.20.0"
    assert result.level("root", "config.yaml") == "0.21.5"


def test_board_and_room_members(tmp_path):
    root = stage("1.0.2", "1.0.2", tmp_path / "new")
    old = stage("0.20.1", "0.20.1", tmp_path / "old")
    board = "kanban/boards/sample/kanban.db"
    copyfile(old / board, root / board)
    with closing(sqlite3.connect(root / "state.db", autocommit=True)) as db:
        db.execute("insert into hosted_room_policy_transcript_state values ('earlier',1)")
    result = detect(discover(root), from_release="0.21.1")
    assert result.conflicts == (("root", board),)
    assert result.level("root", "kanban.db") == "1.0.0"
    assert result.level("root", board) == "0.20.1"
    assert result.level("root", "state.db#fixture") == "0.23.1"
    assert result.level("root", "state.db#earlier") == "0.21.0"
    assert result.detected == "0.20.1"


def test_other_stamps_and_unknown_ddl(tmp_path):
    root = stage("1.0.2", "1.0.2", tmp_path)
    changes = {
        "state.db": "create table unknown_table(id int)",
        "verification_evidence.db": "update meta set value='2' where key='schema_version'",
        "telemetry/shared_metrics/metrics.sqlite3": (
            "update telemetry_state set value='3' where key='schema_version'"
        ),
        "shared-state.db": "update hosted_room_policy_transcript_state set schema_version=6",
    }
    for path, sql in changes.items():
        with closing(sqlite3.connect(root / path, autocommit=True)) as db:
            db.execute(sql)
    result = detect(discover(root), force_older_data=True)
    assert set(result.too_new) == {("root", path) for path in changes}
    assert not result.allowed


def test_dormant_ledger(tmp_path):
    root = stage("0.20.0", "1.0.2", tmp_path)
    with closing(sqlite3.connect(root / "state.db", autocommit=True)) as db:
        db.execute("ALTER TABLE delivery_obligations DROP COLUMN adapter_profile")
    result = detect(discover(root))
    assert result.level("root", "state.db") == "1.0.1"
    assert result.level("root", "state.db:delivery_obligations") == "0.20.0"
    assert result.start == "0.20.0"


def test_optional_receipts(tmp_path):
    path = tmp_path / "mcp-tokens/example.client-binding.json"
    path.parent.mkdir()
    path.write_text("{}")
    assert detect(discover(tmp_path)).no_evidence
    path.write_text('{"client_id":"old","evidence":"https://example.invalid"}')
    (tmp_path / "auth.json").write_text('{"version":1,"plugin_oauth":{"example":{"access_token":"test"}}}')
    (tmp_path / "profiles/.deleted").mkdir(parents=True)
    (tmp_path / "profiles/.deleted/former").write_text("deleted\n")
    (tmp_path / "free_tier").mkdir()
    (tmp_path / "free_tier/connector_offer.json").write_text('{"first_task_at":1234}')
    result = detect(discover(tmp_path))
    assert result.level("root", "profiles/.deleted/former") == "0.23.4"
    assert result.level("root", "free_tier/connector_offer.json") == "0.22.5"
    assert result.level("root", "auth.json") == "0.22.3"
    assert result.level("root", "mcp-tokens/example.client-binding.json") == "1.0.1"
    assert result.allowed
