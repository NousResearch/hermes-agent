"""Copying a profile while one of its plugins is being installed, updated or removed.

The plugin commands keep working copies beside the plugins and delete them when they finish. A copy that has
started reading one fails with it, so every copy of a profile leaves them out.
"""

import os
import shutil
import tarfile
from pathlib import Path

import pytest

from hermes_cli.plugin_identity import plugin_working_copies
from hermes_cli.profile_transfer import stage_profile
from hermes_cli.profiles import create_profile, export_profile, get_profile_dir

WORKING_FOLDERS = (".install-k3j9x_q1", ".update-k3j9x_q1", ".notes.remove-k3j9x_q1", ".previous-" + "0a" * 16)
WORKING_FILE = ".publish-k3j9x_q1"
LOOKALIKE_FOLDERS = (".remove-background", ".previous-notes", ".publish-markdown")
LOOKALIKE_FILE = ".publish-user-notes"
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


def _clone(name: str, tmp_path: Path) -> Path:
    return create_profile("copy", clone_from=name, clone_config=True, no_alias=True)


@pytest.mark.parametrize("name", ["default", "coder"])
@pytest.mark.parametrize("copy", [_export, _transfer, _clone_all, _clone])
def test_a_plugin_change_finishing_mid_copy_does_not_fail_the_copy(tmp_path, monkeypatch, name, copy):
    home = tmp_path / "home"
    (home / ".hermes").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    if name != "default":
        create_profile(name, no_alias=True)
    profile = get_profile_dir(name)
    (profile / "config.yaml").write_text("model: test\n", encoding="utf-8")
    (profile / WORKING_FILE).write_text("model: test\n", encoding="utf-8")
    plugins = profile / "plugins"
    for folder in ("notes", *LOOKALIKE_FOLDERS, *(f"{working}/plugin" for working in WORKING_FOLDERS)):
        (plugins / folder).mkdir(parents=True)
        (plugins / folder / "plugin.yaml").write_text("name: notes\n", encoding="utf-8")
    for file in (".install-metadata.json", WORKING_FILE, LOOKALIKE_FILE):
        (plugins / file).write_text(RECORD, encoding="utf-8")

    scandir = os.scandir

    def finishing(path="."):
        # The plugin command deletes its folder just as the copy opens it.
        if not isinstance(path, int) and Path(os.fspath(path)).parent == plugins and Path(path).name in WORKING_FOLDERS:
            shutil.move(path, tmp_path / f"finished{Path(path).name}")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", finishing)
    copied = copy(name, tmp_path)

    assert not (copied / WORKING_FILE).exists()
    assert {entry.name for entry in (copied / "plugins").iterdir()} == {
        ".install-metadata.json", LOOKALIKE_FILE, *LOOKALIKE_FOLDERS, "notes"}
    assert (copied / "plugins" / "notes" / "plugin.yaml").is_file()
    assert (copied / "plugins" / ".install-metadata.json").read_text(encoding="utf-8") == RECORD


def test_a_folder_deleted_right_after_it_was_listed_is_left_out(tmp_path):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / ".install-metadata.json").write_text(RECORD, encoding="utf-8")
    listed = [".install-metadata.json", "notes", *WORKING_FOLDERS]  # none of the folders exist any more
    assert plugin_working_copies(str(plugins), listed, tmp_path) == set(WORKING_FOLDERS)
    assert plugin_working_copies(str(tmp_path / "workspace"), listed, tmp_path) == set()


@pytest.mark.platforms("posix")
def test_a_users_link_named_like_an_install_folder_is_kept(tmp_path):
    (tmp_path / "plugins").mkdir()
    (tmp_path / "plugins" / ".install-userlink").symlink_to(tmp_path, target_is_directory=True)
    assert plugin_working_copies(str(tmp_path / "plugins"), [".install-userlink"], tmp_path) == set()


@pytest.mark.platforms("windows")
def test_a_users_junction_named_like_an_install_folder_is_kept(tmp_path):
    import _winapi

    (tmp_path / "plugins").mkdir()
    _winapi.CreateJunction(str(tmp_path), str(tmp_path / "plugins" / ".install-userlink"))
    assert plugin_working_copies(str(tmp_path / "plugins"), [".install-userlink"], tmp_path) == set()


def test_a_users_folder_named_like_a_working_file_is_kept(tmp_path):
    (tmp_path / ".publish-markdown").mkdir()
    assert plugin_working_copies(str(tmp_path), [".publish-markdown"], tmp_path) == set()
