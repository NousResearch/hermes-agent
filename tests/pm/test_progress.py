"""Contained child output: CI keeps every line, interactive runs never hide a failure."""

import io
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from pm import progress
from pm.progress import _HEARTBEAT_SECONDS, LiveTail, run_contained, verbose_output


def test_ci_streams_and_an_explicit_choice_overrides_it():
    assert verbose_output({"CI": "true"}) and verbose_output({"GITHUB_ACTIONS": "true"})
    assert not verbose_output({}) and not verbose_output({"CI": "0"})
    assert not verbose_output({"CI": "1", "HERMES_VERBOSE": "0"})
    assert verbose_output({"HERMES_VERBOSE": "1"})


@pytest.mark.parametrize("fails", [False, True])
def test_contained_run_shows_output_only_when_the_child_fails(monkeypatch, fails):
    monkeypatch.setenv("HERMES_VERBOSE", "0")
    stream = io.StringIO()
    script = f"import sys\nfor i in range(200): print('noise', i)\nprint('the real error')\nsys.exit({fails:d})"
    command = [sys.executable, "-c", script]
    if fails:
        with pytest.raises(subprocess.CalledProcessError):
            run_contained(command, "Installing things", stream=stream)
    else:
        run_contained(command, "Installing things", stream=stream)
    text = stream.getvalue()
    assert "→ Installing things" in text
    assert ("the real error" in text) is fails
    assert "noise 0" not in text, "the failure tail stays bounded"


def test_default_heartbeat_constant_is_bounded():
    assert 0 < _HEARTBEAT_SECONDS < 600


@pytest.mark.parametrize("bad", [-1, -0.5, float("nan"), float("inf"), float("-inf"), True, False])
def test_heartbeat_seconds_validation(monkeypatch, bad):
    monkeypatch.setenv("HERMES_VERBOSE", "0")
    with pytest.raises(ValueError):
        LiveTail("Step", io.StringIO(), heartbeat_seconds=bad)
    with pytest.raises(ValueError):
        run_contained([sys.executable, "-c", "pass"], "Step", stream=io.StringIO(), heartbeat_seconds=bad)
    monkeypatch.setenv("HERMES_VERBOSE", "1")
    with pytest.raises(ValueError):
        run_contained([sys.executable, "-c", "pass"], "Step", stream=io.StringIO(), heartbeat_seconds=bad)


def test_non_tty_heartbeat_pacing_and_disable(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(progress.time, "monotonic", lambda: now[0])

    paced = io.StringIO()
    tail = LiveTail("Syncing", paced, heartbeat_seconds=5.0)
    now[0] = 104.9
    tail.write("early line\n")
    now[0] = 105.0
    tail.write("first heartbeat\n")
    now[0] = 109.9
    tail.write("skipped line\n")
    now[0] = 110.5
    tail.write("second heartbeat\n")
    tail.close(True)

    assert paced.getvalue().splitlines() == [
        "→ Syncing…",
        "→ Syncing… first heartbeat",
        "→ Syncing… second heartbeat",
        "✓ Syncing",
    ]

    disabled = io.StringIO()
    quiet = LiveTail("Syncing", disabled, heartbeat_seconds=0)
    now[0] = 500.0
    quiet.write("ignored line\n")
    quiet.close(True)

    assert disabled.getvalue().splitlines() == [
        "→ Syncing…",
        "✓ Syncing",
    ]


@pytest.mark.parametrize("prints_once", [False, True])
def test_silent_child_emits_no_extra_heartbeats(monkeypatch, prints_once):
    monkeypatch.setenv("HERMES_VERBOSE", "0")
    stream = io.StringIO()
    body = "import time\n" + ("print('initial', flush=True)\n" if prints_once else "") + "time.sleep(0.25)\n"
    run_contained([sys.executable, "-c", body], "Waiting", stream=stream, heartbeat_seconds=0.05)
    lines = stream.getvalue().splitlines()
    assert lines[0] == "→ Waiting…" and lines[-1] == "✓ Waiting"
    heartbeats = lines[1:-1]
    if prints_once:
        assert heartbeats in ([], ["→ Waiting… initial"])
    else:
        assert heartbeats == []


def test_hide_ordering_keeps_failure_tail_without_emitting(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(progress.time, "monotonic", lambda: now[0])

    non_tty = io.StringIO()
    tail = LiveTail("Build", non_tty, hide=lambda line: "secret" in line, heartbeat_seconds=5.0)
    now[0] = 110.0
    tail.write("secret token=xyz\n")
    now[0] = 120.0
    tail.write("visible progress\n")
    tail.close(False)

    lines = non_tty.getvalue().splitlines()
    assert "→ Build… secret token=xyz" not in lines
    assert "→ Build… visible progress" in lines
    assert "    secret token=xyz" in lines

    class TtyStream(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty = TtyStream()
    now[0] = 200.0
    tty_tail = LiveTail("Build", tty, hide=lambda line: "secret" in line, heartbeat_seconds=5.0)
    now[0] = 201.0
    tty_tail.write("secret token=xyz\n")
    now[0] = 202.0
    tty_tail.write("visible progress\n")
    tty_tail.close(False)

    tty_text = tty.getvalue()
    assert "→ Build… secret token=xyz" not in tty_text
    assert "→ Build… visible progress" in tty_text
    assert "    secret token=xyz" in tty_text


def test_bare_cr_split_crlf_and_utf8_via_read1(monkeypatch):
    monkeypatch.setenv("HERMES_VERBOSE", "0")
    popen_calls: list[dict] = []
    chunks = iter([b"step 1\r", b"step 2\r\n", b"caf\xc3", b"\xa9\n", b""])

    class FakeStdout:
        def __init__(self):
            self.closed = False

        def read1(self, _size: int) -> bytes:
            return next(chunks)

        def read(self, _size: int) -> bytes:
            raise AssertionError("expected read1 to be preferred over read")

        def close(self) -> None:
            self.closed = True

    class FakeProc:
        def __init__(self):
            self.stdout = FakeStdout()

        def wait(self, timeout=None) -> int:
            return 1

    fake_proc = FakeProc()

    def fake_popen(cmd, **kwargs):
        popen_calls.append(kwargs)
        return fake_proc

    monkeypatch.setattr(progress.subprocess, "Popen", fake_popen)
    stream = io.StringIO()
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        run_contained(["fake-cmd"], "Decoding", stream=stream)

    assert len(popen_calls) == 1
    assert "text" not in popen_calls[0] and "encoding" not in popen_calls[0]
    assert fake_proc.stdout.closed
    assert exc_info.value.output == "step 1\nstep 2\ncafé"


def test_stdlib_only_import_and_kill_child_fallback(tmp_path):
    stage = tmp_path / "stage"
    (stage / "pm").mkdir(parents=True)
    shutil.copy2(Path(progress.__file__), stage / "pm" / "progress.py")

    script = """
import sys

class BlockHermesCli:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'hermes_cli' or fullname.startswith('hermes_cli.'):
            raise ImportError('hermes_cli blocked')

sys.meta_path.insert(0, BlockHermesCli())
import pm.progress
assert 'hermes_cli' not in sys.modules

class DummyProc:
    def __init__(self, fail_kill=False):
        self.killed = False
        self.fail_kill = fail_kill
    def kill(self):
        self.killed = True
        if self.fail_kill:
            raise OSError('already gone')

proc = DummyProc()
pm.progress._kill_child(proc)
assert proc.killed
pm.progress._kill_child(DummyProc(fail_kill=True))
"""
    result = subprocess.run(
        [sys.executable, "-S", "-c", script],
        cwd=stage,
        env=dict(os.environ, PYTHONPATH=str(stage)),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("mode", ["keyboard_interrupt", "broken_pipe"])
def test_cancellation_kills_child_waits_bounded_and_preserves_exception(monkeypatch, mode):
    monkeypatch.setenv("HERMES_VERBOSE", "0")
    events: list[tuple] = []

    class FakeStdout:
        def __init__(self):
            self.calls = 0

        def read1(self, _size: int) -> bytes:
            if mode == "keyboard_interrupt":
                raise KeyboardInterrupt()
            self.calls += 1
            if self.calls == 1:
                now[0] += 1.0
                return b"trigger heartbeat\n"
            return b""

        def close(self) -> None:
            events.append(("stdout_close",))

    class FakeProc:
        def __init__(self):
            self.stdout = FakeStdout()

        def wait(self, timeout=None) -> int:
            events.append(("wait", timeout))
            raise subprocess.TimeoutExpired(["fake"], timeout)

    fake_proc = FakeProc()
    monkeypatch.setattr(progress.subprocess, "Popen", lambda *a, **kw: fake_proc)
    monkeypatch.setattr(progress, "_kill_child", lambda proc: events.append(("kill", proc)))

    now = [100.0]
    monkeypatch.setattr(progress.time, "monotonic", lambda: now[0])

    class FailingSink:
        def __init__(self):
            self.writes = 0

        def isatty(self) -> bool:
            return False

        def write(self, text: str) -> int:
            self.writes += 1
            if mode == "broken_pipe" and self.writes >= 2:
                raise BrokenPipeError("sink closed")
            return len(text)

        def flush(self) -> None:
            return None

    sink = FailingSink()
    now[0] = 200.0
    expected_exc = KeyboardInterrupt if mode == "keyboard_interrupt" else BrokenPipeError
    with pytest.raises(expected_exc):
        run_contained(["fake-cmd"], "Cancelling", stream=sink, heartbeat_seconds=1.0)

    assert ("kill", fake_proc) in events
    assert ("wait", 5) in events
    assert ("stdout_close",) in events
    if mode == "broken_pipe":
        assert sink.writes >= 3, "tail.close(False) ran and its secondary BrokenPipeError was suppressed"
