"""Home maintenance in a run that ignores config.yaml (``--ignore-user-config``, ``HERMES_IGNORE_USER_CONFIG=1``).

Such a run refuses its own config.yaml writes, so the revision's config migration cannot run there. It
stays owed, and the first start that reads the file does it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import boot_bootstrap, post_update
from hermes_cli.config import DEFAULT_CONFIG
from hermes_cli.config_version_stamp import read_config_version_stamp


@pytest.mark.parametrize("ignore", [
    lambda mp: mp.setenv("HERMES_IGNORE_USER_CONFIG", "1"),
    lambda mp: mp.setattr("sys.argv", ["hermes", "--ignore-user-config", "status"]),
    lambda mp: mp.setattr("sys.argv", ["hermes", "--safe-mode", "status"]),
    lambda mp: mp.setattr("sys.argv", ["hermes", "chat", "--ignore-user-conf"]),
    lambda mp: mp.setattr("sys.argv", ["hermes", "--safe-m", "chat"]),
], ids=["env", "flag", "safe-mode", "abbreviated-flag", "abbreviated-safe-mode"])
def test_a_start_that_ignores_the_config_leaves_its_migration_to_the_next_start(tmp_path, monkeypatch, ignore):
    home, install, outdated = _outdated_home(tmp_path, monkeypatch)

    with monkeypatch.context() as ignoring:
        ignore(ignoring)
        assert boot_bootstrap.run_boot_bootstrap(install) == {"home": "config-ignored"}
    assert (home / "config.yaml").read_text(encoding="utf-8") == outdated
    assert not boot_bootstrap.record_path(install).exists()

    monkeypatch.setattr("sys.argv", ["hermes", "status"])
    boot_bootstrap.run_boot_bootstrap(install)
    stamp, latest = read_config_version_stamp()
    assert stamp == latest


def test_a_flag_spelled_after_the_argument_terminator_still_migrates(tmp_path, monkeypatch):
    _, install, _ = _outdated_home(tmp_path, monkeypatch)
    monkeypatch.setattr("sys.argv", ["hermes", "sessions", "rename", "abc", "--", "--safe-mode"])
    boot_bootstrap.run_boot_bootstrap(install)
    stamp, latest = read_config_version_stamp()
    assert stamp == latest


def _outdated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    outdated = f"_config_version: {int(DEFAULT_CONFIG['_config_version']) - 1}\n"
    (home / "config.yaml").write_text(outdated, encoding="utf-8")
    install = tmp_path / "payload"
    install.mkdir()
    (install / "install-stamp.json").write_text(
        json.dumps({"commit": "aaaa1111", "payload": "full", "updateMechanism": "electron-updater"}), encoding="utf-8")
    monkeypatch.setattr(post_update, "BOOT_HOME_STEPS", (("migrate_config", post_update.step_migrate_config),))
    return home, install, outdated
