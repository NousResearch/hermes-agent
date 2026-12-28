"""Copying a profile while one of its plugins is being installed, updated or removed.

The plugin commands work in a temporary folder beside the plugins and delete it when they finish. A copy
that has started reading that folder fails with it, so every whole-profile copy leaves those folders out.
"""

import os
import shutil
import tarfile
from pathlib import Path

import pytest

from hermes_cli.plugin_identity import plugin_staging_dirs
from hermes_cli.profile_transfer import stage_profile
from hermes_cli.profiles import create_profile, export_profile, get_profile_dir

STAGING = (".install-k3j9x_q1", ".update-k3j9x_q1", ".notes.remove-k3j9x_q1")
RECORD = '{"notes": {"source": "https://example.invalid/notes.git"}}'


def _export(name: str, tmp_path: Path) -> Path:
    archive = export_profile(name, str(tmp_path / "out.tar.gz"))
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(tmp_path / "out", filter="data")
    return tmp_path / "out" / name


def _transfer(name: str, tmp_path: Path) -> Path:
    stage_profile(name, tmp_path / "staged")
    return tmp_path / "staged"


def _clone_all(name: str, tmp_path: Path) -> Path:
    return create_profile("copy", clone_from=name, clone_all=True, no_alias=True)


@pytest.mark.parametrize("name", ["default", "coder"])
@pytest.mark.parametrize("copy", [_export, _transfer, _clone_all])
def test_a_plugin_change_finishing_mid_copy_does_not_fail_the_copy(tmp_path, monkeypatch, name, copy):
    home = tmp_path / "home"
    (home / ".hermes").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    if name != "default":
        create_profile(name, no_alias=True)
    profile = get_profile_dir(name)
    (profile / "config.yaml").write_text("model: test\n", encoding="utf-8")
    plugins = profile / "plugins"
    for folder in ("notes", *(f"{staging}/plugin" for staging in STAGING)):
        (plugins / folder).mkdir(parents=True)
        (plugins / folder / "plugin.yaml").write_text("name: notes\n", encoding="utf-8")
    (plugins / ".install-metadata.json").write_text(RECORD, encoding="utf-8")

    scandir = os.scandir

    def finishing(path="."):
        # The plugin command deletes its folder just as the copy opens it.
        if not isinstance(path, int) and Path(os.fspath(path)).parent == plugins and Path(path).name in STAGING:
            shutil.move(path, tmp_path / f"finished{Path(path).name}")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", finishing)
    copied = copy(name, tmp_path) / "plugins"

    assert sorted(entry.name for entry in copied.iterdir()) == [".install-metadata.json", "notes"]
    assert (copied / "notes" / "plugin.yaml").is_file()
    assert (copied / ".install-metadata.json").read_text(encoding="utf-8") == RECORD


def test_a_folder_deleted_right_after_it_was_listed_is_left_out(tmp_path):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / ".install-metadata.json").write_text(RECORD, encoding="utf-8")
    listed = [".install-metadata.json", "notes", *STAGING]  # none of the folders exist any more
    assert plugin_staging_dirs(str(plugins), listed, tmp_path) == set(STAGING)
    assert plugin_staging_dirs(str(tmp_path / "workspace"), listed, tmp_path) == set()
