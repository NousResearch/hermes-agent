"""Preflight checks the actual replace location without creating a test file."""

import os
from pathlib import Path

from hermes_upgrade.engine.external import ExternalLocation
from hermes_upgrade.engine.home import discover
from hermes_upgrade.preflight import externals


def test_first_existing_ancestor(tmp_path, monkeypatch):
    root = tmp_path / 'home'
    root.mkdir()
    existing = tmp_path / 'existing'
    existing.mkdir()
    marker = existing / 'new' / 'nested' / 'marker'
    entry = ExternalLocation('id', 'Marker', (str(marker), str(root)))
    calls = []

    def access(path, mode):
        calls.append((path, mode))
        return False

    monkeypatch.setattr(externals, '_access', access)
    problem, = externals.check(discover(root), [entry])
    assert problem.code == 'external-not-writable' and problem.paths == (str(marker),)
    assert calls == [(existing, os.W_OK | os.X_OK)]
    assert not list(existing.iterdir()) and not list(root.iterdir())


def test_directory_symlink_is_refused_and_dangling_symlink_is_checked(tmp_path, symlinks):
    root = tmp_path / 'home'
    root.mkdir()
    target_dir = tmp_path / 'dir'
    target_dir.mkdir()
    target = tmp_path / 'other' / 'marker'
    link, dangling = tmp_path / 'link', tmp_path / 'dangling'
    link.symlink_to(target_dir, target_is_directory=True)
    dangling.symlink_to(target)
    findings = externals.check(discover(root), [
        ExternalLocation(str(path.name), 'Marker', (str(path),)) for path in (link, dangling)
    ])
    assert [entry.paths for entry in findings] == [(str(link),)]
    assert not target.parent.exists() and not list(target_dir.iterdir())


def test_regular_file_cannot_be_a_parent(tmp_path):
    root = tmp_path / 'home'
    root.mkdir()
    regular = tmp_path / 'regular'
    regular.write_bytes(b'old')
    marker = Path(regular, 'child', 'marker')
    entry = ExternalLocation('id', 'Marker', (str(marker),))
    assert externals.check(discover(root), [entry])[0].paths == (str(marker),)
    assert regular.read_bytes() == b'old'
