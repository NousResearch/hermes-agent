"""An installed plugin tree this process cannot read fails the update, before anything is staged (#168540).

The dashboard path over a real install (both kinds) is covered next to its ``installed`` fixture in
``test_plugin_update_transaction.py``."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

import pytest

from hermes_cli.plugins_cmd import PluginOperationError
from hermes_cli.plugins_cmd_update import _pull_plugin_update
from hermes_cli.plugins_transaction import _require_readable_plugin_dir, update_plugin
from hermes_dir_acl import unusable_dir_remedy


def _cannot_list(monkeypatch, path: Path) -> None:
    """Make listing *path* fail the way a directory an elevated run left behind does: ``os.walk`` lists
    through ``os.scandir``, and that is the only thing stood in for."""
    real = os.scandir

    def scandir(entry=".", *args, **kwargs):
        if isinstance(entry, (str, os.PathLike)) and Path(os.fspath(entry)) == path:
            raise PermissionError(13, "Permission denied", str(path))
        return real(entry, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", scandir)


def _installed_tree(parent: Path) -> Path:
    target = parent / "plugins" / "example"
    (target / "data" / "locked").mkdir(parents=True)
    (target / ".venv" / "Lib").mkdir(parents=True)
    (target / "plugin.yaml").write_text("name: example\n", encoding="utf-8")
    return target


def _no_staging(monkeypatch) -> list:
    """Record every staging folder the update paths would create; the refusals below must create none."""
    import pm.filesystem

    calls: list = []
    real = pm.filesystem.staging_dir

    def record(parent, prefix):
        calls.append((parent, prefix))
        return real(parent, prefix)

    monkeypatch.setattr(pm.filesystem, "staging_dir", record)
    return calls


def test_a_readable_tree_is_accepted(tmp_path):
    assert _require_readable_plugin_dir(_installed_tree(tmp_path)) is None


def test_an_unreadable_entry_is_named_with_its_repair(tmp_path, monkeypatch):
    target = _installed_tree(tmp_path)
    locked = (target / "data" / "locked").resolve()
    _cannot_list(monkeypatch, locked)

    with pytest.raises(PluginOperationError) as excinfo:
        _require_readable_plugin_dir(target)

    assert excinfo.value.failure_class == "permission"
    message = str(excinfo.value)
    assert "'data/locked' in it cannot be read" in message
    assert "Nothing was changed" in message
    assert unusable_dir_remedy(locked) in message


def test_an_unreadable_root_is_refused_too(tmp_path, monkeypatch):
    target = _installed_tree(tmp_path)
    _cannot_list(monkeypatch, target.resolve())

    with pytest.raises(PluginOperationError) as excinfo:
        _require_readable_plugin_dir(target)
    assert "its folder cannot be read" in str(excinfo.value)


def test_the_dirs_a_carry_never_enters_are_not_walked(tmp_path, monkeypatch):
    """An unreadable ``.venv/`` entry is what an elevated run leaves behind; the carry prunes it, and so
    must the check, or every such plugin stops updating over a directory nothing reads."""
    target = _installed_tree(tmp_path)
    _cannot_list(monkeypatch, (target / ".venv" / "Lib").resolve())

    assert _require_readable_plugin_dir(target) is None


def test_a_missing_target_is_left_to_the_callers_not_found_refusal(tmp_path):
    assert _require_readable_plugin_dir(tmp_path / "absent") is None


def test_update_plugin_refuses_before_it_stages_anything(tmp_path, monkeypatch):
    target = _installed_tree(tmp_path)
    _cannot_list(monkeypatch, (target / "data" / "locked").resolve())
    staged = _no_staging(monkeypatch)

    with pytest.raises(PluginOperationError) as excinfo:
        update_plugin(target)

    assert "cannot be read" in str(excinfo.value)
    assert staged == []
    assert list(target.parent.iterdir()) == [target]


def test_a_reclone_update_is_refused_before_any_clone(tmp_path, monkeypatch):
    """A subdirectory install carries no ``.git``; its update re-clones the source and met the installed
    tree only in ``_carry_user_files``."""
    target = _installed_tree(tmp_path)
    _cannot_list(monkeypatch, (target / "data" / "locked").resolve())
    staged = _no_staging(monkeypatch)

    with pytest.raises(PluginOperationError) as excinfo:
        _pull_plugin_update(target, lambda rec: "pinned", lambda: "not git")

    assert "cannot be read" in str(excinfo.value)
    assert staged == []
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.platforms("windows")
def test_a_directory_this_user_cannot_list_is_refused_for_real(tmp_path):
    """The reported state, not a stand-in: a subdirectory whose DACL names only SYSTEM."""
    target = _installed_tree(tmp_path)
    locked = target / "data" / "locked"
    subprocess.run(["icacls", str(locked), "/inheritance:r", "/grant:r", "SYSTEM:F"], check=True, capture_output=True)
    try:
        try:
            os.listdir(locked)
        except OSError:
            pass
        else:
            pytest.skip("precondition failed: this identity still lists a SYSTEM-only directory")
        with pytest.raises(PluginOperationError) as excinfo:
            _require_readable_plugin_dir(target)
        assert excinfo.value.failure_class == "permission"
        assert "'data/locked' in it cannot be read" in str(excinfo.value)
        assert f'icacls "{locked}" /reset /t' in str(excinfo.value)
    finally:
        subprocess.run(["icacls", str(locked), "/reset", "/t", "/c", "/q"], check=False, capture_output=True)
