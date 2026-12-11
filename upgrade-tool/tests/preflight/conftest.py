import os
from pathlib import Path, UnsupportedOperation

import pytest


@pytest.fixture
def symlinks(tmp_path: Path) -> None:
    if 'symlinks' in os.environ.get('HERMES_UPGRADE_TEST_DISABLE', '').split(','):
        pytest.skip('symlinks disabled by test override')
    link = tmp_path / 'probe-link'
    try:
        link.symlink_to('absent')
    except (OSError, UnsupportedOperation, NotImplementedError) as exc:
        pytest.skip(f'cannot create symlinks here: {exc}')
    link.unlink()


@pytest.fixture(autouse=True)
def isolate_rendezvous(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every OS-user rendezvous lookup inside this test's throwaway directory."""
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
