"""``hermes_cli.import_record``: each home's record of its own imports, written by ``hermes import``."""

import json
import os
import zipfile
from argparse import Namespace
from pathlib import Path

import pytest

from gateway.status import get_process_start_time
from hermes_cli import import_record

ACTION = "a" * 32


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_ACTION_ID", raising=False)
    return home


def _recorded(monkeypatch, run, keep_host=True):
    monkeypatch.setattr("hermes_cli.backup.run_import", run)
    return import_record.run_recorded_import(Namespace(keep_host=keep_host))


def test_an_import_is_running_while_it_runs_and_ends_with_its_exit_code_and_undo_point(home, monkeypatch):
    seen = {}

    def run(_args):
        seen["running"] = import_record.running(home)
        import_record.record_undo_point(Path("/backups/undo.zip"), Path("/source.zip"))

    assert _recorded(monkeypatch, run) is None

    assert seen["running"].pid == os.getpid()
    (entry,) = import_record.read_record(home)
    assert entry.status() == {"action_id": None, "running": False, "exit_code": 0, "interrupted": False,
                              "undo_archive": "/backups/undo.zip"}
    assert import_record.running(home) is None


def test_child_cannot_restore_if_dashboard_died_before_registering_it(home, monkeypatch):
    monkeypatch.setenv("HERMES_ACTION_ID", ACTION)
    assert _recorded(monkeypatch, lambda args: pytest.fail("orphan restored")) == 1
    assert not import_record.read_record(home)


def _raise(exc):
    def run(_args):
        raise exc
    return run


@pytest.mark.parametrize(("run", "code", "raised"), [
    (lambda _args: 1, 1, None),
    (_raise(SystemExit(2)), 2, SystemExit),
    (_raise(SystemExit(None)), 0, SystemExit),
    (_raise(SystemExit("refused")), 1, SystemExit),
    (_raise(RuntimeError("crash")), 1, RuntimeError),
])
def test_every_way_an_import_ends_is_recorded_and_still_reaches_the_caller(home, monkeypatch, run, code, raised):
    if raised is None:
        assert _recorded(monkeypatch, run) == code
    else:
        with pytest.raises(raised):
            _recorded(monkeypatch, run)
    entry, = import_record.read_record(home)
    assert entry.exit_code == code


def _write(home, *entries):
    path = import_record.record_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([{"pid": os.getpid(), "start_time": None, "keep_host": True, **entry}
                                for entry in entries]))


def test_an_import_whose_process_is_gone_is_interrupted_not_running(home):
    # Its pid now belongs to another process: a different start time.
    _write(home, {"action_id": ACTION, "start_time": (get_process_start_time(os.getpid()) or 0) + 1})
    entry = import_record.find(home, ACTION)
    assert entry.status()["interrupted"] is True and entry.status()["running"] is False
    assert import_record.running(home) is None


DONE = {"exit_code": 0}


@pytest.mark.parametrize(("entries", "superseded"), [
    ([{"undo_archive": "/b/A.zip", **DONE}], False),
    ([{"undo_archive": "/b/A.zip", **DONE}, {"undo_archive": "/b/B.zip", **DONE}], True),
    # A keep-host import that refused before its undo point changed nothing.
    ([{"undo_archive": "/b/A.zip", **DONE}, {"exit_code": 1}], False),
    # Any other later import replaced the agent.
    ([{"undo_archive": "/b/A.zip", **DONE}, {"keep_host": False, **DONE}], True),
    # The undo itself takes an undo point: undoing twice is refused.
    ([{"undo_archive": "/b/A.zip", "exit_code": 1}, {"undo_archive": "/b/U.zip", **DONE}], True),
    # An archive the record never saw as an undo point is not judged.
    ([{"undo_archive": "/b/B.zip", **DONE}], False),
    ([], False),
])
def test_an_undo_point_is_superseded_only_by_an_import_that_changed_the_agent(home, entries, superseded):
    _write(home, *entries)
    assert import_record.undo_superseded(home, "/b/A.zip") is superseded


def test_plain_import_only_retires_undo_after_admission(home, tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    undo = str(home / "backups" / "undo.zip")
    _write(home, {"undo_archive": undo, **DONE})
    archive = tmp_path / "restore.zip"
    args = Namespace(zipfile=str(archive), force=True)
    with pytest.raises(SystemExit):
        import_record.run_recorded_import(args)
    assert not import_record.undo_superseded(home, undo)

    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("config.yaml", "model: {}\n")
    assert import_record.run_recorded_import(args) is None
    assert import_record.undo_superseded(home, undo)


def test_only_the_unfinished_undo_can_continue(home):
    _write(home, {"undo_archive": "A.zip", **DONE}, {"undo_archive": "U.zip", "source": "A.zip", "exit_code": 1})
    marker = home / "backups" / ".transfer-unfinished"
    marker.write_text("U.zip")
    assert not import_record.undo_superseded(home, "A.zip")
    marker.unlink()
    assert import_record.undo_superseded(home, "A.zip")


def test_external_provider_cannot_restore_import_state(home, tmp_path):
    from hermes_cli.backup_restore import ExternalRestoreRoots

    roots = ExternalRestoreRoots(tmp_path, frozenset({home}), home)
    members = ["_external/hermes/Backups/Imports.json", "_external/hermes/backups/imports.json"]
    assert roots.plan(members, "_external/").skipped == set(members)


def test_an_import_never_replaces_the_record_of_the_home_it_runs_in(home, tmp_path, monkeypatch):
    """A crafted archive carrying a record (backups/ is never backed up) leaves the live one."""
    from hermes_cli.backup import run_import

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (home / "config.yaml").write_text("model: {}\n")
    archive = tmp_path / "crafted.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("config.yaml", "model: {}\n")
        zf.writestr("Backups/Imports.json", "[]")
        zf.writestr("backups/imports.json", json.dumps([{"pid": 1, "action_id": "f" * 32, "keep_host": True}]))
    _write(home, {"action_id": ACTION, **DONE})

    run_import(Namespace(zipfile=str(archive), force=True))

    assert [entry.action_id for entry in import_record.read_record(home)] == [ACTION]
    alias = home / "Backups" / "Imports.json"
    assert not alias.exists() or alias.samefile(import_record.record_path(home))
