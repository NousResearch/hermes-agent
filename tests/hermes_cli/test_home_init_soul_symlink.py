"""Home initialization must survive a SOUL.md symlink the seed cannot write through.

A cyclic ``SOUL.md -> SOUL.md`` link (ELOOP) or a link dangling into a missing directory
(ENOENT) made the first-run seed raise OSError, which ``initialize_home`` turned into
``HomeInitializationError`` on every gateway spawn (launchd exit-75 relaunch storm). The seed
now replaces such a link with the default identity file; a link that resolves is operator
wiring and stays a link.
"""

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli.config import DEFAULT_SOUL_MD, _ensure_default_soul_md
from hermes_cli.config_home import initialize_home

_SUBDIRS = ("cron", "sessions", "logs", "memories")


@pytest.mark.parametrize("target", ["SOUL.md", "missing-dir/SOUL.md"], ids=["cyclic", "dangling"])
def test_initialize_home_replaces_unwritable_soul_symlink(tmp_path, target):
    home = tmp_path / ".hermes"
    home.mkdir()
    soul = home / "SOUL.md"
    soul.symlink_to(home / target)

    initialize_home(home, _SUBDIRS, set())

    assert not soul.is_symlink()
    assert soul.read_text(encoding="utf-8") == DEFAULT_SOUL_MD
    assert not [p for p in home.iterdir() if p.name.startswith(".SOUL.md.")]


@pytest.mark.platforms("posix")
def test_soul_md_named_pipe_is_left_alone_without_blocking(tmp_path):
    """A FIFO at SOUL.md must not hang the seed (#180417).

    ``exists()`` is true for a named pipe, so the seeding read has to refuse the file type
    before opening it: opening a FIFO read-only blocks until a writer appears, which is never
    in a gateway that only wants the profile's identity file. Run out of process so a
    regression fails on the timeout instead of wedging the whole test run.
    """
    home = tmp_path / ".hermes"
    home.mkdir()
    soul = home / "SOUL.md"
    os.mkfifo(soul)

    code = (
        "import sys; from pathlib import Path; "
        "from hermes_cli.config import _ensure_default_soul_md; "
        "_ensure_default_soul_md(Path(sys.argv[1])); print('returned')"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code, str(home)],
            cwd=Path(__file__).resolve().parents[2], stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=10, check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("_ensure_default_soul_md blocked on a FIFO SOUL.md instead of leaving it alone")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "returned"
    assert stat.S_ISFIFO(os.lstat(soul).st_mode)


def test_soul_symlink_to_customized_file_is_left_alone(tmp_path):
    """Control: a resolving link survives and its content is untouched."""
    home = tmp_path / ".hermes"
    home.mkdir()
    target = tmp_path / "shared-identity.md"
    target.write_text("custom identity\n", encoding="utf-8")
    soul = home / "SOUL.md"
    soul.symlink_to(target)

    _ensure_default_soul_md(home)
    initialize_home(home, _SUBDIRS, set())

    assert soul.is_symlink()
    assert soul.read_text(encoding="utf-8") == "custom identity\n"
