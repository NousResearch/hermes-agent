"""``hermes sessions migrate-store`` exit codes: every refusal and failure path returns 1
(never ``None``, which ``hermes_cli.main`` maps to 0), a decline 0, a prompt nobody can answer 1, Ctrl-C 130. The real
CLI entry runs in a subprocess through ``kill_wrapper``."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from persistence.sqlite_v2.migrate._layout import Layout
from tests.persistence_sqlite_v2.migrate import kill_wrapper as kw

PLAIN = ["sessions", "migrate-store"]


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> Path:
    return kw.build_template(tmp_path_factory.mktemp("command") / "template" / "home")


@pytest.fixture
def home(template, tmp_path) -> Path:
    return kw.copy_home(template, tmp_path / "case" / "home")


def _nothing_written(home: Path) -> None:
    assert not Layout(home).work.exists() and Layout(home).backups() == [] and kw.provider(home) == "sqlite"


def test_refusal_exits_1(tmp_path):
    empty = tmp_path / "empty" / "home"
    empty.mkdir(parents=True)
    done = kw.run(empty, {})
    assert done.returncode == 1 and "(no_store)" in done.stdout


def test_failure_exits_1_and_names_the_resume(home):
    done = kw.run(home, {"kind": "raise", "target": "persistence.sqlite.admin._backup:_safe_copy_db"})
    assert done.returncode == 1, done.stdout + done.stderr
    assert "injected failure" in done.stdout and "re-run the same command to resume" in done.stdout
    assert kw.provider(home) == "sqlite" and kw.invariant(home) == []


def test_a_failure_inside_the_switch_says_the_store_does_not_open_yet(home):
    """The store is replaced and the setting is not written: the message must not call the store in use complete."""
    done = kw.run(home, {"kind": "raise", "target": "hermes_cli.sessions_migrate_store:write_provider"})
    assert done.returncode == 1 and kw.store_kind(home / "state.db") == "v2" and kw.provider(home) == "sqlite"
    assert "cannot open its sessions until then" in done.stdout and "complete" not in done.stdout, done.stdout
    assert kw.run(home, {}).returncode == 0 and kw.provider(home) == "sqlite-v2"


def test_failed_checks_exit_1(home):
    done = kw.run(home, {"kind": "corrupt", "target": "P4:done", "home": str(home)})
    assert done.returncode == 1 and "(checks_failed)" in done.stdout


def test_ctrl_c_exits_130(home):
    done = kw.run(home, {"kind": "point", "target": "P3:entry", "signal": "INT", "marker": str(home.parent / "m")})
    assert done.returncode == 130, done.stdout + done.stderr
    assert "Interrupted" in done.stdout and "re-run the same command to resume" in done.stdout
    assert kw.run(home, {}).returncode == 0


def test_decline_exits_0_and_writes_nothing(home):
    done = kw.run(home, {"argv": PLAIN}, stdin="n\n")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Cancelled." in done.stdout
    _nothing_written(home)


def test_unanswerable_prompt_exits_1(home):
    done = kw.run(home, {"argv": PLAIN})  # stdin is /dev/null
    assert done.returncode == 1, done.stdout + done.stderr
    assert "--yes" in done.stdout
    _nothing_written(home)


def test_yes_at_the_prompt_runs(home):
    done = kw.run(home, {"argv": PLAIN}, stdin="y\n")
    assert done.returncode == 0, done.stdout + done.stderr
    assert kw.provider(home) == "sqlite-v2"


def test_bad_rollback_mode_and_status_exit_codes(home):
    assert kw.run(home, {"argv": [*PLAIN, "--rollback"]}).returncode == 1
    assert kw.run(home, {"argv": [*PLAIN, "--rollback", "sideways"]}).returncode == 1
    assert kw.run(home, {"argv": [*PLAIN, "--status"]}).returncode == 0
    resumed = kw.run(home, {"argv": [*PLAIN, "--resume", "--yes"]})
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    shown = kw.run(home, {"argv": [*PLAIN, "--help"]})
    assert shown.returncode == 0 and "--rollback" in shown.stdout


@pytest.mark.platforms("windows")
def test_a_config_marked_read_only_is_refused_before_anything_is_written(home):
    """Windows refuses to replace such a file, so the setting could not be written after the store has switched."""
    config = home / "config.yaml"
    config.write_text("model: x\n", encoding="utf-8")
    config.chmod(stat.S_IREAD)
    try:
        done = kw.run(home, {})
        assert done.returncode == 1 and "marked read-only" in done.stdout, done.stdout + done.stderr
        _nothing_written(home)
    finally:
        config.chmod(stat.S_IREAD | stat.S_IWRITE)
    assert kw.run(home, {}).returncode == 0


def test_dispatcher_does_not_open_the_store_first(home, monkeypatch):
    """A ``_PRE_DB_HANDLERS`` action: the command refuses wrong_provider before any provider opens the store."""
    from hermes_cli import sessions_cmd

    assert "migrate-store" in sessions_cmd._PRE_DB_HANDLERS
    assert "migrate-store" not in sessions_cmd._DB_HANDLERS
    kw.write_config(home, "sqlite-v2")
    digest = kw.sha(home / "state.db")
    done = kw.run(home, {})
    assert done.returncode == 1 and "(wrong_provider)" in done.stdout
    assert kw.sha(home / "state.db") == digest
