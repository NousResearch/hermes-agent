"""Tests for terminal truncation spill + metadata (deferred retrieval)."""

import json
import os
from pathlib import Path

import pytest

from tools.terminal_tool import terminal_tool


@pytest.fixture
def small_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    from hermes_constants import hermes_home_key
    import tools.results as lim
    monkeypatch.setattr(lim, "_cached_limits", {hermes_home_key(): {
        "max_bytes": 2000, "max_lines": 2000, "max_line_length": 2000,
    }})
    return tmp_path


def test_same_second_spills_keep_both_outputs(small_cap, monkeypatch):
    from types import SimpleNamespace
    from terminal_backends import environment_output as output

    monkeypatch.setattr(output, "time", SimpleNamespace(time=lambda: 1700000000))
    # Two distinct processes can share the low bits of their object addresses.
    monkeypatch.setattr(output, "id", lambda proc: 1234, raising=False)
    paths = []
    for marker in ("first", "second"):
        collector = output._new_output_collector(object(), bounded_capture=True)
        collector.append(marker * 3000)
        collector.render()
        path = collector.close_spill()
        assert path is not None
        paths.append(Path(path))
    assert [p.read_text() for p in paths] == ["first" * 3000, "second" * 3000]


class TestTruncationSpill:
    @pytest.mark.platforms("linux")
    def test_truncated_output_has_metadata_and_spill(self, small_cap):
        r = json.loads(terminal_tool(
            "python3 -c \"print('marker_head'); [print(f'row_{i}', 'x'*80) for i in range(200)]; print('marker_tail')\"",
            task_id="t-spill-1"))
        assert r["exit_code"] == 0
        assert "OUTPUT TRUNCATED" in r["output"]
        assert r["output_total_chars"] > 2000
        p = Path(r["full_output_path"])
        assert p.exists()
        full = p.read_text()
        assert "marker_head" in full and "marker_tail" in full
        # The spill contains rows that were cut from the visible window.
        assert "row_100 " in full
        assert "read_file" in r["truncation_note"]

    def test_small_output_has_no_metadata(self, small_cap):
        r = json.loads(terminal_tool("echo tiny", task_id="t-spill-2"))
        assert r["exit_code"] == 0
        assert "full_output_path" not in r
        assert "output_total_chars" not in r

    @pytest.mark.platforms("linux")
    def test_spill_is_redacted(self, small_cap):
        r = json.loads(terminal_tool(
            "python3 -c \"print('sk-proj-' + 'a1B2c3D4e5F6g7H8i9J0' * 3); [print('pad', 'y'*90) for i in range(200)]\"",
            task_id="t-spill-3"))
        p = Path(r["full_output_path"])
        full = p.read_text()
        assert "a1B2c3D4e5F6g7H8i9J0a1B2c3D4e5F6g7H8i9J0" not in full

    def test_old_spills_cleaned(self, small_cap, tmp_path):
        spill_dir = tmp_path / ".hermes" / "cache" / "terminal-output"
        spill_dir.mkdir(parents=True, exist_ok=True)
        stale = spill_dir / "out-1-2-dead.log"
        stale.write_text("old")
        os.utime(stale, (1, 1))
        json.loads(terminal_tool(
            "python3 -c \"[print('z'*90) for i in range(200)]\"", task_id="t-spill-4"))
        assert not stale.exists()

    @pytest.mark.platforms("linux")
    def test_failed_command_still_gets_spill(self, small_cap):
        r = json.loads(terminal_tool(
            "python3 -c \"[print('e'*90) for i in range(200)]; import sys; sys.exit(3)\"",
            task_id="t-spill-5"))
        assert r["exit_code"] == 3
        assert Path(r["full_output_path"]).exists()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("connection", ["up", "lost", "soft interrupt", "stop", "disk full"])
def test_remote_reader_gets_this_commands_masked_output_and_nothing_else(small_cap, monkeypatch, connection):
    """read_file runs where the command ran (#154749): it gets a masked copy there, never the host's path,
    and no other file from the host's cache."""
    from terminal_backends.environment_output import _finalize_wait_result, _new_output_collector
    from terminal_backends.local import LocalEnvironment
    from tools.context import is_interrupted, set_interrupt
    from tools.terminal_tool_result import finalize_foreground_result

    remote_tmp = small_cap / "remote"

    class Remote(LocalEnvironment):
        uses_host_filesystem = False

        def get_temp_dir(self):
            return str(remote_tmp)

    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    other = small_cap / ".hermes" / "cache" / "terminal-output" / "out-1-1-other.log"
    other.parent.mkdir(parents=True)
    other.write_text("another command's output")
    remote_tmp.mkdir()
    env = Remote(cwd=str(small_cap), timeout=30)
    secret = "sk-proj-" + "a1B2c3D4e5F6g7H8i9J0" * 3
    collector = _new_output_collector(object(), True)
    collector.append(f"{secret}\n" + "row\n" * 3000 + "last row\n")
    env.execute("export KEPT=1")
    snapshot, cwd = Path(env._snapshot_path), env.cwd
    before = (snapshot.stat().st_ino, snapshot.read_text())
    if connection == "lost":
        monkeypatch.setattr(env, "_run_bash", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("gone")))
    if connection == "disk full":  # some bytes land, then the write fails
        spawn = env._run_bash
        monkeypatch.setattr(env, "_run_bash", lambda script, **k: spawn(
            "cat() { head -c 1024; return 1; }\n" + script, **k))
    if connection in ("soft interrupt", "stop"):
        set_interrupt(True, hard=connection == "stop")
    try:
        r = json.loads(finalize_foreground_result(
            command="show", result=_finalize_wait_result(collector, collector.render(), 0), env=env, env_type="ssh",
            effective_task_id="t", task_id="t", session_id="t", session_key="k", workdir=None, command_cwd=None,
            approval_note=None))
        # The copy leaves the shell state a concurrent command may be writing, and the interrupt, as they were.
        assert (snapshot.stat().st_ino, snapshot.read_text()) == before and env.cwd == cwd
        assert is_interrupted() is (connection in ("soft interrupt", "stop"))
    finally:
        set_interrupt(False)
        env.cleanup()
    assert r["exit_code"] == 0 and "last row" in r["output"]
    copies = [p for p in remote_tmp.rglob("out-*") if p.is_file()]
    if connection in ("lost", "stop", "disk full"):
        assert "full_output_path" not in r and "unavailable" in r["truncation_note"]
        assert copies == []  # no partial file either
        return
    copy = Path(r["full_output_path"])
    assert copies == [copy]
    text = copy.read_text()
    assert text.count("row\n") == 3001 and secret not in text
    assert str(copy) in r["truncation_note"]
