"""Where a full backup is restored: ``hermes backup`` packs every profile, ``hermes import`` writes into the home it
runs under, and for a bare ``hermes`` the saved profile choice (``hermes profile use``) picks that home.

Regression for #181408."""

import os
import shlex
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import pytest


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    """An installation with the profiles ``default`` and ``work``; ``work`` is the saved choice."""
    import hermes_cli.backup as backup_mod

    root = tmp_path / ".hermes"
    for name, home in (("default", root), ("work", root / "profiles" / "work")):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
        (home / "SOUL.md").write_text(name, encoding="utf-8")
    (root / "active_profile").write_text("work\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("hermes_constants._get_platform_default_hermes_home", lambda: root)
    monkeypatch.setattr(backup_mod, "_revive_gateway_after_import", lambda _home: None)
    return root


def _full_backup(home: Path, monkeypatch, capsys) -> str:
    """Back up into ``full.zip``, with *home*'s profile active, and return the command it prints."""
    from hermes_cli.backup import run_backup

    monkeypatch.setenv("HERMES_HOME", str(home))
    assert run_backup(Namespace(output="full.zip"))
    return capsys.readouterr().out.partition("Restore with: ")[2].splitlines()[0]


def _typed(line: str, monkeypatch, *, force: bool):
    """Run ``hermes ... import <zip>`` as a new shell would: the CLI's own choice of profile first."""
    from hermes_cli.backup import run_import
    from hermes_cli.main import _apply_profile_override

    argv = shlex.split(line.replace("\\", "/"))
    home = argv.pop(0).partition("=")[2] if argv[0].startswith("HERMES_HOME=") else ""
    monkeypatch.setenv("HERMES_HOME", home)
    monkeypatch.setattr("hermes_cli.main._explicit_cli_profile", None)
    monkeypatch.setattr(sys, "argv", argv)
    _apply_profile_override()
    assert sys.argv[1] == "import"
    return run_import(Namespace(zipfile=sys.argv[2], force=force))


def _souls(home: Path) -> list[str]:
    return [(home / rel).read_text(encoding="utf-8") for rel in ("SOUL.md", "profiles/work/SOUL.md")]


def test_a_full_backup_replaces_the_active_profile_only_when_told_and_its_printed_command_restores_all(
        root, monkeypatch, capsys):
    restore = _full_backup(root / "profiles" / "work", monkeypatch, capsys)
    (root / "SOUL.md").write_text("default, later", encoding="utf-8")
    (root / "profiles/work/SOUL.md").write_text("work, later", encoding="utf-8")
    shutil.copy("full.zip", "full 2.zip")

    with pytest.raises(SystemExit) as refused:  # --force, as in a script or the dashboard: nobody is asked
        _typed("hermes import 'full 2.zip'", monkeypatch, force=True)
    assert refused.value.code == 1
    asked = []
    monkeypatch.setattr("builtins.input", lambda question: asked.append(question) or "")
    _typed("hermes import 'full 2.zip'", monkeypatch, force=False)
    assert "'work'" in asked[0]
    advised = [line.partition("its own place: ")[2] for line in capsys.readouterr().out.splitlines()]
    refused_advice, asked_advice = filter(None, advised)
    assert refused_advice == asked_advice
    assert _souls(root) == ["default, later", "work, later"]
    assert not (root / "profiles/work/profiles").exists()

    for command in (restore, asked_advice):
        (root / "profiles/work/SOUL.md").write_text("work, later", encoding="utf-8")
        assert _typed(command, monkeypatch, force=True) is None
        assert _souls(root) == ["default", "work"]


@pytest.mark.parametrize("folder", ["restore-test", ".hermes/profiles/work/workspace/restore-test"])
def test_a_trial_restore_into_a_separate_home_is_not_stopped(root, tmp_path, monkeypatch, capsys, folder):
    """Also in a folder an agent made below its own home: no profile lives there."""
    _full_backup(root, monkeypatch, capsys)
    (root / "profiles/work/SOUL.md").write_text("work, later", encoding="utf-8")
    from hermes_cli.backup import run_import

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / folder))
    assert run_import(Namespace(zipfile="full.zip", force=True)) is None
    assert _souls(tmp_path / folder) == ["default", "work"]
    assert _souls(root) == ["default", "work, later"]


@pytest.mark.platforms("posix")
def test_under_a_custom_root_every_printed_command_reaches_it_from_a_plain_shell(root, tmp_path, monkeypatch, capsys):
    """``HERMES_HOME=/srv/team hermes ...`` sets it for one command: pasted without it, ``-p default`` meant the
    unrelated ``~/.hermes``, which the command then overwrote."""
    from types import SimpleNamespace

    from hermes_cli.backup_keep_host.policy import KeepHostImport
    team = tmp_path / "team root"
    shutil.copytree(root, team)
    restore = _full_backup(team / "profiles" / "work", monkeypatch, capsys)
    shutil.copy("full.zip", "team's full.zip")
    for home in (root, team):
        for soul in (home / "SOUL.md", home / "profiles/work/SOUL.md"):
            soul.write_text("later", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(team / "profiles" / "work"))
    from hermes_cli.backup import run_import
    with pytest.raises(SystemExit):
        run_import(Namespace(zipfile="team's full.zip", force=True))
    advice = capsys.readouterr().out.partition("its own place: ")[2].splitlines()[0]

    for command in (restore, advice):
        (team / "SOUL.md").write_text("later", encoding="utf-8")
        assert _typed(command, monkeypatch, force=True) is None
        assert _souls(team) == ["default", "work"] and _souls(root) == ["later", "later"]

    monkeypatch.setattr("hermes_cli.backup.run_import", lambda args: None)
    for home in (team, team / "profiles" / "work"):
        monkeypatch.setenv("HERMES_HOME", str(home))
        undo = KeepHostImport._undo_command(SimpleNamespace(root=home, undo=Path("full.zip")))
        _typed(undo, monkeypatch, force=True)
        assert Path(os.environ["HERMES_HOME"]) == home
