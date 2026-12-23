"""The per-command wrapper on Git Bash, where every fork costs 25-60 ms (#160925)."""

import codecs
import os
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from terminal_backends.environment_output import _BoundedOutputCollector, _drain_fd_windows
from terminal_backends.local import LocalEnvironment

pytestmark = pytest.mark.platforms("windows")


@pytest.fixture
def env(tmp_path):
    environment = LocalEnvironment(cwd=str(tmp_path))
    yield environment
    environment.cleanup()


def test_wrapper_forks_nothing_of_its_own(env, tmp_path):
    script = env._wrap_command("true", str(tmp_path))
    assert "mktemp" not in script
    assert script != env._wrap_command("true", str(tmp_path))  # a fresh temp name per command


def test_state_and_directory_persist_and_no_temp_is_left(env, tmp_path):
    (tmp_path / "sub dir").mkdir()
    assert env.execute("export KEPT='a b'; cd 'sub dir'; (exit 7)")["returncode"] == 7
    result = env.execute('printf "%s|" "$KEPT"; pwd')
    assert result["output"].startswith("a b|") and result["output"].rstrip().endswith("/sub dir")
    snapshot = Path(env._snapshot_path)
    assert not list(snapshot.parent.glob(f"{snapshot.name}.tmp.*"))


def test_directory_marker_ignores_a_shadowed_cd(env, tmp_path):
    (tmp_path / "inner").mkdir()
    env.execute("cd inner; cd() { echo hijacked; }; CDPATH=/")
    assert Path(env.cwd).name == "inner"


def test_drain_keeps_late_output_after_exit():
    """Output that arrives within the post-exit grace period is still captured."""
    read_end, write_end = os.pipe()
    proc = MagicMock()
    proc.poll.return_value = 0
    output = _BoundedOutputCollector(1000)

    def write_late():
        time.sleep(0.15)  # health: allow HX013 -- output arriving during the drain's 0.3 s grace is the behaviour under test
        os.write(write_end, b"late")

    writer = threading.Thread(target=write_late)
    try:
        writer.start()
        _drain_fd_windows(proc, read_end, output, codecs.getincrementaldecoder("utf-8")("replace"))
        assert "late" in output.render()
    finally:
        writer.join()
        os.close(read_end)
        os.close(write_end)
