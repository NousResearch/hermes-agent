"""The phase engine end to end: a full run, determinism under the run clock, the stale-run
rule, and reruns of a finished run. The command runs in a subprocess through ``kill_wrapper``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from persistence.sqlite_v2.migrate._engine import PHASES
from persistence.sqlite_v2.migrate._layout import V2_FILES, Layout
from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    return kw.build_template(tmp_path_factory.mktemp("engine") / "template" / "home")


@pytest.fixture
def home(template, tmp_path) -> Path:
    return kw.copy_home(template, tmp_path / "case" / "home")


def _ledger(home: Path) -> dict:
    return json.loads(Layout(home).migration_json.read_text())


def test_full_run_switches_and_cleans_up(home):
    done = kw.run(home, {})
    assert done.returncode == 0, done.stdout + done.stderr
    layout = Layout(home)
    led = _ledger(home)
    assert led["phase"] == "done"
    assert [p for p in PHASES if led["phases"][p]["status"] != "done"] == []
    assert kw.provider(home) == "sqlite-v2" and kw.store_kind(home / "state.db") == "v2"
    assert all((home / name).exists() for name in V2_FILES)
    checks = json.loads(layout.checks_json.read_text())
    assert checks["all_pass"] is True and checks["staged_fingerprint"] == led["phases"]["P5"]["staged_fingerprint"]
    assert json.loads(layout.switch_json.read_text())["state"] == "configured"
    assert not layout.staged_dir.exists() and not layout.work_db.exists()
    assert kw.invariant(home) == []
    assert "✓ Migrated" in done.stdout and "--rollback restore" in done.stdout


def test_two_uninterrupted_runs_write_identical_v2_files(template, tmp_path):
    """The run clock is the only 'now' the migrator writes: same fixture, same clock, same bytes."""
    prints = []
    for leg in ("a", "b"):
        home = kw.copy_home(template, tmp_path / leg / "home")
        done = kw.run(home, {})
        assert done.returncode == 0, done.stdout + done.stderr
        prints.append(_ledger(home)["phases"]["P5"]["staged_fingerprint"])
    assert prints[0] == prints[1]


def test_rerun_of_a_finished_run_does_nothing(home):
    assert kw.run(home, {}).returncode == 0
    digest = {name: kw.sha(home / name) for name in V2_FILES}
    again = kw.run(home, {})
    assert again.returncode == 0 and "already on the sqlite-v2 provider" in again.stdout
    assert {name: kw.sha(home / name) for name in V2_FILES} == digest


def test_stale_run_restarts_from_a_new_backup(home):
    """Between runs: the live store written after a killed run's backup makes the rerun move that run's work
    aside, keep its backup, and start over at P1."""
    done = kw.run(home, {"kind": "point", "target": "P6:done", "marker": str(home.parent / "m.json")})
    assert done.returncode == -9, done.stdout + done.stderr
    [first] = Layout(home).backups()
    kw.write_live(home)
    again = kw.run(home, {})
    assert again.returncode == 0, again.stdout + again.stderr
    backups = Layout(home).backups()
    assert len(backups) == 2 and first in backups
    led = _ledger(home)
    assert led["previous_backups"] == [first.name] and led["backup"]["dir"] != first.name
    assert "store changed after the last attempt's backup" in again.stdout and first.name in again.stdout
    assert len(list(Layout(home).work.glob("work.stale-*"))) == 1
    assert kw.provider(home) == "sqlite-v2"


def test_stale_run_refuses_at_the_switch(home):
    """Inside a run: a write to the live store between P1 and P7 makes P7 refuse with config sqlite; the
    rerun takes a new backup and keeps the old one."""
    done = kw.run(home, {"kind": "write_live", "target": "P6:done", "home": str(home)})
    assert done.returncode == 1, done.stdout + done.stderr
    assert "(changed)" in done.stdout
    assert kw.provider(home) == "sqlite" and kw.store_kind(home / "state.db") == "legacy"
    assert not Layout(home).switch_json.exists() or json.loads(Layout(home).switch_json.read_text()).get(
        "state") in (None, "planned")
    again = kw.run(home, {})
    assert again.returncode == 0, again.stdout + again.stderr
    assert len(Layout(home).backups()) == 2 and kw.provider(home) == "sqlite-v2"


def test_status_reports_the_ledgers(home):
    done = kw.run(home, {"kind": "point", "target": "P3:entry", "marker": str(home.parent / "m.json")})
    assert done.returncode == -9
    status = kw.run(home, {"argv": ["sessions", "migrate-store", "--status"]})
    assert status.returncode == 0
    report = json.loads(status.stdout[status.stdout.index("{"):])
    assert report["store"] == "legacy" and report["migration"]["phases"]["P2"]["status"] == "done"
    assert len(report["backups"]) == 1
