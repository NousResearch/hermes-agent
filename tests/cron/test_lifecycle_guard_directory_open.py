"""Directory references are skipped before any reader process starts, and the scripts after them
are still read."""

from pathlib import Path

import pytest

from cron import lifecycle_guard


@pytest.mark.parametrize("symlink", [False, pytest.param(True, marks=pytest.mark.platforms("posix"))])
def test_directory_reference_is_skipped_before_open(tmp_path, monkeypatch, symlink):
    directory = tmp_path / "Application Data"
    directory.mkdir()
    candidate = directory
    if symlink:
        candidate = tmp_path / "linked-data"
        candidate.symlink_to(directory, target_is_directory=True)

    spawned: list[Path] = []
    real_argv = lifecycle_guard._reader_argv

    def recording_argv(path, limit):
        spawned.append(Path(path))
        return real_argv(path, limit)

    monkeypatch.setattr(lifecycle_guard, "_reader_argv", recording_argv)
    assert lifecycle_guard._read_referenced_script(candidate) == (None, False)

    command = f"python3 - <<'PY'\nfrom pathlib import Path\nprint(Path('{candidate}').is_dir())\nPY"
    assert lifecycle_guard.scan_gateway_lifecycle(command, cwd=str(tmp_path)) == (False, None)
    assert spawned == []

    # A directory reference must not stop the walk from reading the regular script after it.
    script = tmp_path / "lifecycle.sh"
    script.write_text("hermes gateway " + "restart\n", encoding="utf-8")
    command = f"python3 - <<'PY'\nprint(open('{candidate}'))\nPY\nbash {script}"
    assert lifecycle_guard.scan_gateway_lifecycle(command, cwd=str(tmp_path)) == (True, None)
    assert spawned == [script]


@pytest.mark.platforms("posix")
def test_non_directory_special_file_still_fails_closed(tmp_path):
    fifo = tmp_path / "not-a-script"
    lifecycle_guard.os.mkfifo(fifo)
    assert lifecycle_guard._read_referenced_script(fifo) == (None, True)
