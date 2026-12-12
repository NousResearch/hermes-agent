"""Exercise board members through the engine rather than writing to original stores."""

import hashlib
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest
from harness import Owned

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import plan, registry
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.board_open import BINDING, VARIANTS
from hermes_upgrade.passes.machine import Machine


def migrate(root: Path, target: str) -> tuple[bool, tuple]:
    (step,) = (s for s in registry.steps(target) if s.id == "board-open")
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, (step,))
    install = discover(root)
    reporter = Mock(spec=api.Reporter)
    result = run(install, [migration], reporter=reporter, evidence=detect(install))
    return reporter.step_finished.call_args.kwargs["skipped"], result.owed


def test_first_start_creates_default_and_listed_named_boards(tmp_path: Path) -> None:
    named = tmp_path / "kanban/boards/sample"
    named.mkdir(parents=True)
    (named / "board.json").write_text('{"db_path":"not-the-board.db"}')
    archived = tmp_path / "kanban/boards/old"
    archived.mkdir()
    (archived / "board.json").write_text('{"archived":true}')
    assert migrate(tmp_path, "0.20.1") == (False, ())
    assert not (archived / "kanban.db").exists()
    assert not (tmp_path / "not-the-board.db").exists()
    for path in (tmp_path / "kanban.db", named / "kanban.db"):
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            assert db.execute("select count(*) from tasks").fetchone() == (0,)
            assert db.execute("select count(*) from kanban_notify_subs").fetchone() == (0,)
    assert migrate(tmp_path, "0.20.1") == (True, ())


@pytest.mark.parametrize(
    "pair",
    [pair for target in RELEASES[1:] for pair in harness.pairs(target)],
    ids=lambda p: f"{p.to_release}/{p.lineage}",
)
def test_golden(pair: harness.Pair, tmp_path: Path) -> None:
    root = harness.stage(pair.lineage, pair.from_release, tmp_path / "input")
    assert not migrate(root, pair.to_release)[1]
    compare_board_open(root, pair)
    assert migrate(root, pair.to_release) == (True, ())


def test_index_only_damage_is_backed_up_before_reindex(tmp_path: Path) -> None:
    path = tmp_path / "kanban.db"
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute("CREATE TABLE fixture(x TEXT)")
        db.execute("INSERT INTO fixture VALUES (5)")
        # Index bytes disagree with the release's builtin NOCASE collation.
        db.create_collation("NOCASE", lambda a, b: (b > a) - (b < a))
        db.execute("CREATE INDEX idx_fixture ON fixture(x COLLATE NOCASE)")
        db.executemany("INSERT INTO fixture VALUES (?)", [(1,), (2,), (3,)])
    with closing(sqlite3.connect(path)) as db:
        messages = db.execute("PRAGMA integrity_check").fetchall()
        assert messages and all("missing from index idx_fixture" in row[0] for row in messages)
    original = path.read_bytes()
    name = f"kanban.db.corrupt.{hashlib.sha256(original).hexdigest()[:16]}.bak"
    assert migrate(tmp_path, "0.20.1") == (False, ())
    assert (tmp_path / name).read_bytes() == original
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert db.execute("SELECT x FROM fixture ORDER BY x").fetchall() == [("1",), ("2",), ("3",), ("5",)]
    assert migrate(tmp_path, "0.20.1") == (True, ())


# DRIVER.md:73,424,626,2129 calls board connect/init; the TUI witness at 0.23.1 is not part of that open.
def compare_board_open(root: Path, pair: harness.Pair) -> None:
    owned = []
    # Tagged open additions on the settled predecessor images. Other routes, including
    # the 0.23.1 TUI rekey, are not part of this ownership (DRIVER.md:1667).
    for path in ("kanban.db", "kanban/boards/sample/kanban.db"):
        objects = []
        columns = {}
        if pair.to_release == "0.20.1":  # kanban_db.py:2674-2728 (v2026.8.13)
            objects = ["kanban_notify_subs"]
            columns = {"kanban_notify_subs": ["delivery_mode", "user_id_alt"]}
        elif pair.to_release == "0.21.1":  # kanban_db_connect.py:862-903 (v2026.9.7)
            objects = ["tasks", "kanban_notify_subs"]
            columns = {"tasks": ["completion_contract"], "kanban_notify_subs": ["last_ping_event_id"]}
        elif pair.to_release == "0.21.4":  # kanban_db_connect.py:752-935 (v2026.9.21)
            objects = ["tasks", "task_runs"]
            columns = {"tasks": ["worker_started_at"], "task_runs": ["worker_started_at"]}
        elif pair.to_release == "1.0.0":  # kanban_db_connect.py:967-972,1026-1029 (v1.0.0)
            objects = ["tasks", "idx_events_non_heartbeat"]
            columns = {"tasks": ["scheduled_until"]}
        owned.append(Owned(path, objects=objects, columns=columns, pragmas=["journal_mode"]))
    harness.assert_owned_matches(root, pair.lineage, pair.to_release, owned=owned)
    # Engine store staging recovers and checkpoints the original family (staging.py:325-351).
    # The driver kept an opener alive through tar capture. A missing sidecar is correct only when
    # the main now contains its logical contents, compared above and in the unowned row check.
    consumed = []
    for key in harness.expected(pair.lineage, pair.from_release):
        if (
            key.endswith(("kanban.db-wal", "kanban.db-shm", "kanban.db-journal"))
            and not (root / key).exists()
        ):
            consumed.append(Owned(key))
    harness.assert_rest_untouched(
        root,
        pair.lineage,
        pair.from_release,
        owned=[*owned, *consumed, Owned(".upgrade"), Owned(".upgrade/**")],
    )


def test_later_root_board_does_not_veto_a_named_sibling(tmp_path: Path) -> None:
    root = harness.stage("0.20.0", "0.20.0", tmp_path / "input")
    install = discover(root)
    board = root / "kanban.db"
    before = board.read_bytes()
    evidence = Mock(spec=api.Evidence)
    evidence.later_than.side_effect = lambda home, datum, target: datum == "kanban.db"
    (step,) = (s for s in registry.steps("0.20.1") if s.id == "board-open")
    run(
        install,
        [api.Migration("0.20.0", "0.20.1", (step,))],
        reporter=Mock(spec=api.Reporter),
        evidence=evidence,
    )
    assert board.read_bytes() == before
    with closing(sqlite3.connect(root / "kanban/boards/sample/kanban.db")) as db:
        assert db.execute(
            "SELECT 1 FROM pragma_table_info('kanban_notify_subs') WHERE name = 'delivery_mode'"
        ).fetchone() == (1,)


@pytest.mark.parametrize("lineage", ["0.20.0", "0.20.1", "fresh-0.20.0"])
@pytest.mark.parametrize("release", RELEASES[1:])
def test_level_and_second_open_are_read_only(tmp_path: Path, release: str, lineage: str) -> None:
    root = harness.stage(lineage, release, tmp_path)
    files = [p for p in root.rglob("kanban.db")]
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in files]
    assert migrate(root, "0.20.1") == (True, ())
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in files] == before


def test_mixed_board_levels_only_skip_the_newer_member(tmp_path: Path) -> None:
    root = harness.stage("0.20.0", "0.20.0", tmp_path / "input")
    newer = harness.stage("fresh-1.0.2", "1.0.2", tmp_path / "newer")
    default = root / "kanban.db"
    default.write_bytes((newer / "kanban.db").read_bytes())
    # Positive proof of a later board must veto write even when a base index is missing.
    with closing(sqlite3.connect(default, autocommit=True)) as db:
        db.execute("DROP INDEX idx_tasks_status")
    before = default.read_bytes(), default.stat().st_mtime_ns
    assert migrate(root, "0.20.1") == (False, ())
    assert (default.read_bytes(), default.stat().st_mtime_ns) == before
    with closing(sqlite3.connect(root / "kanban/boards/sample/kanban.db")) as db:
        assert db.execute("SELECT DISTINCT delivery_mode FROM kanban_notify_subs").fetchall() == [("notify",)]


def test_crash_recovers_whole_board_family(tmp_path: Path) -> None:
    pair = next(p for p in harness.pairs("0.20.1") if p.lineage == "0.20.0")
    root = harness.stage(pair.lineage, pair.from_release, tmp_path / "input")
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_board_open import migrate,Path,sys; migrate(Path(sys.argv[1]),'0.20.1')",
            str(root),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        check=False,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "0",
        },
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert result and result.outcome == "completed"
    compare_board_open(root, pair)
    assert migrate(root, pair.to_release) == (True, ())


@pytest.mark.parametrize("target", ["0.20.1", "0.21.1", "0.21.4", "1.0.0"])
def test_absent_default_matches_fresh_release_target(tmp_path: Path, target: str) -> None:
    root = tmp_path / "home"
    root.mkdir()
    assert migrate(root, target) == (False, ())
    assert not harness.differences(root, f"fresh-{target}", target, data=["kanban.db"])
    assert migrate(root, target) == (True, ())


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_first_open_uses_injected_creation_mask(tmp_path: Path) -> None:
    # The tagged parent mkdir uses 0777 and SQLite opens with 0666, both before umask.
    root = tmp_path / "home"
    root.mkdir()
    pin = root / "subdir/nested/kanban.db"
    (root / ".env").write_text(f"HERMES_KANBAN_DB={pin}\n")
    binding = replace(BINDING, machine=replace(Machine.current(), umask=0o027))
    reg = Registry(plan.PLANS, plan.PASSES, {"board-open": binding}, VARIANTS)
    install = discover(root)
    m = api.Migration("0.20.0", "0.20.1", reg.complete_steps("0.20.1"))
    assert not run(install, [m], reporter=Mock(spec=api.Reporter), evidence=detect(install)).owed
    assert pin.stat().st_mode & 0o777 == 0o640
    assert pin.parent.stat().st_mode & 0o777 == 0o750
    assert pin.parent.parent.stat().st_mode & 0o777 == 0o750


def test_a_header_fault_holds_only_that_board(tmp_path: Path) -> None:
    bad = tmp_path / "kanban.db"
    data = b"not SQLite"
    bad.write_bytes(data)
    named = tmp_path / "kanban/boards/sample"
    named.mkdir(parents=True)
    (named / "board.json").write_text("{}")
    skipped, owed = migrate(tmp_path, "0.20.1")
    assert not skipped
    assert len(owed) == 1 and owed[0].kind == "damaged" and "K01" in owed[0].message
    assert bad.read_bytes() == data
    assert (named / "kanban.db").is_file()


def test_read_only_notifier_does_not_create_default(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(
        "kanban:\n  dispatch_in_gateway: false\n  notify_in_gateway: true\n"
    )
    assert migrate(tmp_path, "0.21.4") == (True, ())
    assert not (tmp_path / "kanban.db").exists()


def test_heartbeat_index_is_recreated_after_drifted_event_rebuild(tmp_path: Path) -> None:
    path = tmp_path / "kanban.db"
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript("""
          CREATE TABLE task_events(id TEXT PRIMARY KEY, task_id TEXT NOT NULL, kind TEXT NOT NULL,
            payload TEXT, created_at INTEGER NOT NULL);
          CREATE INDEX idx_events_non_heartbeat ON task_events(task_id, id) WHERE kind != 'heartbeat';
          INSERT INTO task_events VALUES('old1','t','heartbeat','a',0),('old2','t','ready','b',1);
        """)
    assert migrate(tmp_path, "1.0.0") == (False, ())
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT id,kind,payload FROM task_events ORDER BY id").fetchall() == [
            (1, "heartbeat", "a"),
            (2, "promoted", "b"),
        ]
        assert db.execute(
            "SELECT id FROM task_events INDEXED BY idx_events_non_heartbeat WHERE kind != 'heartbeat'"
        ).fetchone() == (2,)
    assert migrate(tmp_path, "1.0.0") == (True, ())


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_owned_board_mode_repair_is_needed_without_schema_changes(tmp_path: Path) -> None:
    root = harness.stage("fresh-0.20.1", "0.20.1", tmp_path)
    path = root / "kanban.db"
    path.chmod(0o444)
    assert migrate(root, "0.20.1") == ((os.getuid() == 0), ())
    assert path.stat().st_mode & 0o777 == (0o444 if os.getuid() == 0 else 0o644)
    assert migrate(root, "0.20.1") == (True, ())


@pytest.mark.parametrize("target,opens_stub", [("0.21.5", True), ("0.21.6", False)])
def test_discovery_no_longer_recognizes_db_only_named_stubs(
    tmp_path: Path, target: str, opens_stub: bool
) -> None:
    stub = tmp_path / "kanban/boards/stub/kanban.db"
    stub.parent.mkdir(parents=True)
    stub.touch()
    assert migrate(tmp_path, target) == (False, ())
    assert bool(stub.stat().st_size) == opens_stub
    assert (tmp_path / "kanban.db").is_file()
    assert not (stub.parent / "board.json").exists()


@pytest.mark.parametrize(
    "target,mount,configured,expected",
    [
        ("0.21.2", "virtiofs", "", "wal"),
        ("0.21.3", "virtiofs", "", "delete"),
        ("0.23.1", "nfs", "", "wal"),
        ("0.23.2", "nfs", "", "delete"),
        ("0.23.2", "nfs", "wal", "wal"),
        ("0.23.2", "", "delete", "delete"),
    ],
)
def test_journal_gate_uses_installation_mount(
    tmp_path: Path, target: str, mount: str, configured: str, expected: str
) -> None:
    if configured:
        (tmp_path / "config.yaml").write_text(f"database: {{journal_mode: {configured}}}\n")

    def mount_type(location: str) -> str:
        assert location == str(tmp_path / "kanban.db")
        return mount

    machine = replace(Machine.current(), sqlite_version=(3, 54, 1), mount_type=mount_type)
    binding = replace(BINDING, machine=machine)
    reg = Registry(plan.PLANS, plan.PASSES, {"board-open": binding}, VARIANTS)
    m = api.Migration(RELEASES[RELEASES.index(target) - 1], target, reg.complete_steps(target))
    installation = discover(tmp_path)
    assert not run(installation, [m], reporter=Mock(spec=api.Reporter), evidence=detect(installation)).owed
    with closing(sqlite3.connect(tmp_path / "kanban.db")) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == (expected,)
