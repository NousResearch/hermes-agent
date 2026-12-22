"""Fault and host-input decisions at the open boundary."""

import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_board_faults import Fault
from test_board_open import migrate

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import HomeView, Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import evaluate_notices, run
from hermes_upgrade.passes import registry
from hermes_upgrade.passes.board_open_memory import (
    busy_timeout,
    write_txn,
)
from hermes_upgrade.passes.machine import Machine


def test_live_adapter_gate_prevents_notifier_open_even_with_subscribers(tmp_path: Path):
    # v1.0.2:gateway/kanban_watchers_notifier.py:271-301 returns before board probing.
    (tmp_path / "config.yaml").write_text("kanban: {dispatch_in_gateway: false, notify_in_gateway: true}\n")
    board = tmp_path / "kanban.db"
    with closing(sqlite3.connect(board, autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE kanban_notify_subs(platform, notifier_profile);
            INSERT INTO kanban_notify_subs VALUES('discord','configured-profile');
        """)
    original = board.read_bytes()
    assert migrate(tmp_path, "1.0.2") == (True, ())
    assert board.read_bytes() == original


@pytest.mark.parametrize("pin_kind", ["external", "absent", "inside", "inside-link", "disabled", "relative"])
def test_external_board_notice_uses_persisted_startup_selection(tmp_path: Path, pin_kind: str):
    root = tmp_path / "home"
    root.mkdir()
    external = tmp_path / "outside.db"
    external.write_bytes(b"not a board; must not be opened")
    if pin_kind in {"external", "disabled"}:
        pin = external
        if pin_kind == "disabled":
            (root / "config.yaml").write_text("kanban: {dispatch_in_gateway: false}\n")
    elif pin_kind == "inside":
        pin = root / "custom.db"
    elif pin_kind == "inside-link":
        pin = root / "alias.db"
        try:
            pin.symlink_to(root / "custom.db")
        except OSError, NotImplementedError:
            pytest.skip("file links unavailable")
    elif pin_kind == "relative":
        pin = Path("relative.db")
    else:
        pin = None
    if pin is not None:
        (root / ".env").write_text(f"HERMES_KANBAN_DB={pin}\n")
    install = discover(root)
    evidence = detect(install)
    step = next(s for s in registry.steps("1.0.2") if s.id == "board-open")
    notices = tuple(n for n in registry.notices("1.0.2") if n.id == "kanban-external-board")
    assert len(notices) == 1
    migration = Migration("1.0.1", "1.0.2", (step,), notices=notices)
    expected = (
        [
            "A configured Kanban board was left untouched because it is outside this installation. "
            "Back it up and upgrade it separately."
        ]
        if pin_kind == "external"
        else []
    )
    assert [o.message for o in evaluate_notices(install, [migration], evidence=evidence)] == expected
    assert not (root / "kanban.db").exists()
    reporter = Mock(spec=Reporter)
    assert [
        o.message for o in run(install, [migration], reporter=reporter, evidence=evidence).owed
    ] == expected
    if pin_kind == "external":
        assert reporter.step_finished.call_args.kwargs["skipped"]
    assert external.read_bytes() == b"not a board; must not be opened"


@pytest.mark.parametrize("failure", ["BEGIN IMMEDIATE", "COMMIT"])
@pytest.mark.parametrize("recover", [True, False])
def test_kanban_boundary_retry_order_and_budget(failure, recover):
    # v1.0.2:kanban_db_connect.py:1257-1277,1324-1343; exactly five retries, statements never replayed.
    count = 5 if recover else 6
    db = Fault(
        {failure: [sqlite3.OperationalError("database is locked")] * count, "PRAGMA journal_mode": ["wal"]}
    )
    pauses = []
    machine = replace(Machine.current(), pause=lambda seconds: pauses.append((len(db.calls), seconds)))
    home = Mock(spec=HomeView)

    def write():
        with write_txn(db, home, "kanban.db", machine):
            db.execute("WRITE ONCE")

    if recover:
        write()
    else:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            write()
    expected = ["BEGIN IMMEDIATE"] * (6 if failure == "BEGIN IMMEDIATE" else 1)
    if recover or failure == "COMMIT":
        expected += ["WRITE ONCE"] + ["COMMIT"] * (6 if failure == "COMMIT" else 1)
    expected += ["PRAGMA journal_mode"] if recover else (["ROLLBACK"] if failure == "COMMIT" else [])
    assert db.calls == expected
    assert [index for index, _ in pauses] == list(
        range(3 if failure == "COMMIT" else 1, 8 if failure == "COMMIT" else 6)
    )
    assert all(0.020 <= seconds <= 0.150 for _, seconds in pauses)


@pytest.mark.parametrize("value,expected", [("", 120000), ("0", 120000), ("-1", 120000), (" 27 ", 27)])
def test_busy_timeout_invalid_and_below_minimum_use_release_default(value, expected):
    # v1.0.2:hermes_cli/kanban_db.py:79-90 does not clamp; it uses the default.
    home = Mock(spec=HomeView)
    home.is_file.return_value = False
    assert busy_timeout(home, replace(Machine.current(), hermes_env=lambda _: value)) == expected
