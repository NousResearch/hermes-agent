"""``hermes import`` file modes for members with no live file at the target."""

import os
import stat
import zipfile
from argparse import Namespace
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("posix")  # POSIX permission bits


@pytest.mark.parametrize("umask, expected", [
    # (umask, {member: restored mode}); owner-only +x in the archive never gains group/other +x,
    # and a umask that hides group/other read hides their +x too.
    (0o022, {"run.sh": 0o755, "evil.sh": 0o755, "own.sh": 0o744}),
    (0o077, {"run.sh": 0o700, "evil.sh": 0o700, "own.sh": 0o700}),
])
def test_new_file_keeps_archive_exec_bits_but_never_setuid(tmp_path, monkeypatch, umask, expected):
    """A fresh home gets +x from the archive (scripts run), never setuid/setgid/sticky."""
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    zip_path = tmp_path / "backup.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("state.db", "")
        for name, mode in (("scripts/run.sh", 0o100775), ("scripts/evil.sh", 0o107775),
                           ("scripts/own.sh", 0o100744)):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = mode << 16
            zf.writestr(info, "#!/bin/sh\n")

    from hermes_cli.backup import run_import
    old_umask = os.umask(umask)
    try:
        run_import(Namespace(zipfile=str(zip_path), force=True))
    finally:
        os.umask(old_umask)

    for name, want in expected.items():
        mode = stat.S_IMODE((hermes_home / "scripts" / name).stat().st_mode)
        assert mode == want, f"{name}: 0o{mode:o} != 0o{want:o}"
