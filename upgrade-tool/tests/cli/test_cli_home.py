"""Exercise resolution without consulting the test runner's user profile."""

import os
import sys
import tempfile
from pathlib import Path

import pytest

from hermes_upgrade import cli


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    for key in ('HOME', 'USERPROFILE', 'LOCALAPPDATA', 'HERMES_HOME', 'XDG_STATE_HOME', 'TMPDIR',
                'TEMP', 'TMP', 'HERMES_GATEWAY_LOCK_DIR'):
        monkeypatch.setenv(key, str(tmp_path / key))
        (tmp_path / key).mkdir()
    monkeypatch.setenv('HERMES_DATA_DIR_SUFFIX', '-dev')
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path / 'TMPDIR'))
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize('platform', ['linux', 'darwin', 'android', 'win32'])
def test_platform_default(platform, monkeypatch, tmp_path):
    personal = tmp_path / ('USERPROFILE' if os.name == 'nt' else 'HOME')
    if platform == 'win32':
        assert cli.platform_home(platform) == tmp_path / 'LOCALAPPDATA/hermes-dev'
        monkeypatch.setenv('LOCALAPPDATA', '   ')
        assert cli.platform_home(platform) == personal / 'AppData/Local/hermes-dev'
    else:
        assert cli.platform_home(platform) == personal / '.hermes-dev'


def test_resolution(tmp_path, monkeypatch):
    assert cli.resolve_home(None) == tmp_path / 'HERMES_HOME'
    monkeypatch.setenv('HERMES_HOME', '  $HOME/override  ')
    assert cli.resolve_home(None) == tmp_path / 'HOME/override'
    assert cli.resolve_home('~/explicit') == Path.home() / 'explicit'
    monkeypatch.setenv('HERMES_HOME', '   ')
    assert cli.resolve_home(None) == cli.platform_home(sys.platform)


def test_default_access_only_in_sandbox(tmp_path, monkeypatch, capsys):
    # Check actual file opens and directory reads, not just the resolver's return value.
    roots = [tmp_path / 'HERMES_HOME', cli.platform_home(sys.platform)]
    for root in roots:
        root.mkdir(exist_ok=True)
        (root / 'config.yaml').write_text('_config_version: 33\n')
    accessed = []
    for name in ('open', 'scandir', 'listdir', 'stat', 'lstat', 'access'):
        original = getattr(os, name)

        def track(path, *args, original=original, **kwargs):
            if not isinstance(path, int):
                accessed.append(Path(os.fsdecode(path)).absolute())
            return original(path, *args, **kwargs)

        monkeypatch.setattr(os, name, track)
    original_open = Path.open

    def opening(path, *args, **kwargs):
        accessed.append(path.absolute())
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', opening)
    for root in roots:
        if root == roots[-1]:
            monkeypatch.delenv('HERMES_HOME')
        assert cli.main(['status']) == 0
        assert root / 'config.yaml' in accessed
    assert not capsys.readouterr().err
    # realpath stats ancestors on the way down, but must never inspect their other children.
    # argparse looks up message catalogues (*.mo) for the process locale; that is not home data.
    assert not [p for p in accessed
                if not p.is_relative_to(tmp_path) and p not in tmp_path.parents and p.suffix != '.mo']
