import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import evaluate_notices
from hermes_upgrade.passes import registry
from hermes_upgrade.passes.machine import Machine


@pytest.mark.parametrize("case, report", [
    ("historical-board", True), ("other-pin", True), ("normalized-pin", True),
    ("percent-literal", False), ("wrong-receipt", True), ("completed", False),
    ("secondary", True), ("blob", False), ("ordinary", False), ("relative-pin", True),
    ("ascii-board", True), ("ascii-board-receipt", False), ("ascii-board-wrong-receipt", True),
    ("underscore-pin", False), ("tilde-pin", True), ("unresolved-pin", True),
])
def test_read_only_notice_without_running_any_pass(tmp_path, case, report, monkeypatch):
    home = tmp_path / "profiles/worker" if case == "secondary" else tmp_path
    home.mkdir(parents=True, exist_ok=True)
    path = home / "state.db"
    prefix = str(tmp_path / "kanban/workspaces")
    cwd = prefix + "/child"
    receipt = None
    if case.startswith("ascii-board"):
        prefix = str(tmp_path / "kanban/boards/old/workspaces")
        folded = str(tmp_path / "KANBAN/BOARDS/old/WORKSPACES")
        cwd = folded + "/child"
        if case != "ascii-board":
            receipt = prefix if case == "ascii-board-receipt" else folded
    elif case in {"tilde-pin", "unresolved-pin"}:
        if case == "tilde-pin":
            cwd = str(tmp_path / "account/pinned/child")
        (home / ".env").write_text("HERMES_KANBAN_WORKSPACES_ROOT=~/pinned\n")
        machine = replace(Machine.current(), expand_user=lambda path: (
            str(tmp_path / "account/pinned") if path == "~/pinned" and case == "tilde-pin" else None
        ))
        monkeypatch.setattr(Machine, "current", staticmethod(lambda: machine))
    elif case == "underscore-pin":
        cwd = "abXcd/child"
        (home / ".env").write_text("HERMES_KANBAN_WORKSPACES_ROOT=ab_cd\n")
    elif case == "relative-pin":
        cwd = "scratch/child"
        (home / ".env").write_text("HERMES_KANBAN_WORKSPACES_ROOT=./scratch\n")
    elif case == "historical-board":
        cwd = str(tmp_path / "kanban/boards/old/workspaces/child")
    elif case == "other-pin":
        (home / ".env").write_text("HERMES_KANBAN_WORKSPACES_ROOT=/unrelated\n")
    elif case in {"normalized-pin", "percent-literal"}:
        prefix = str(tmp_path / "spot%test")
        cwd = (prefix if case == "normalized-pin" else prefix.replace("%", "ZZ")) + "/child"
        (home / ".env").write_text(f"HERMES_KANBAN_WORKSPACES_ROOT={prefix}//./\n")
    elif case == "blob":
        cwd = cwd.encode()
    elif case == "ordinary":
        cwd = str(tmp_path / "elsewhere/kanban/workspaces/child")
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT, cwd TEXT)")
        db.execute("CREATE TABLE state_meta (key TEXT PRIMARY KEY,value TEXT)")
        db.execute("INSERT INTO sessions VALUES ('candidate','cli',?)", (cwd,))
        if receipt is not None or case in {"wrong-receipt", "completed"}:
            db.execute("INSERT INTO state_meta VALUES (?,?)", (
                "kanban_worker_source_retagged:" + (receipt or prefix),
                "01" if case == "wrong-receipt" else "1",
            ))
    installation = discover(tmp_path)
    full = registry.migration("0.22.0", "0.22.2")
    (notice,) = [row for row in full.notices if row.id == "state-backfills-worker-prefix"]
    run = Migration(full.source, full.target, (), notices=(notice,))
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    owed = evaluate_notices(installation, [run], evidence=detect(installation))
    assert bool(owed) == report
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before
