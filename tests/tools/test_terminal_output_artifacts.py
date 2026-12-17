import hashlib
import json
import os
import shlex
import sys
from pathlib import Path

from hermes_constants import hermes_home_key
from tools import results as tool_output_limits
from tools.builtin.files.tool import read_file_tool
from tools.terminal_tool import terminal_tool


def test_terminal_spill_is_readable_as_an_opaque_artifact(tmp_path, monkeypatch):
    home = tmp_path / "fixture-home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(tool_output_limits, "_cached_limits", {hermes_home_key(): {
        "max_bytes": 2000, "max_lines": 2000, "max_line_length": 2000,
    }})
    script = "print('start'); [print(f'fixture_row_{i}', 'x'*80) for i in range(200)]; print('end')"
    command = f"{shlex.quote(Path(sys.executable).as_posix())} -c {shlex.quote(script)}"
    result = json.loads(terminal_tool(command, task_id="terminal-artifact-fixture"))
    assert result["exit_code"] == 0, result
    assert "OUTPUT TRUNCATED" in result["output"]
    artifact = result["output_artifact"]
    assert artifact["capture_capped"] is False
    assert artifact["uri"].startswith("hermes-artifact://terminal-output/")
    assert "full_output_path" not in result
    page = json.loads(read_file_tool(artifact["uri"], offset=102, limit=2, task_id="terminal-artifact-fixture"))
    assert "fixture_row_100" in page["content"]
    assert page["artifact_ref"] == artifact["uri"]
    assert page["total_lines"] == 202
    assert page["next_offset"] == 104
    tail = json.loads(read_file_tool(artifact["uri"], offset=-1, task_id="terminal-artifact-fixture"))
    assert tail["content"] == "202|end"

    stored, = (home / "cache" / "artifacts" / "terminal-output").glob("*.txt")
    data = stored.read_bytes()
    assert b"__HERMES_CWD_" not in data and b"__HERMES_PIPE_" not in data
    assert artifact["size"] == len(data)
    assert artifact["sha256"] == hashlib.sha256(data).hexdigest()
    assert not list((home / "cache" / "terminal-output").glob("out-*.log"))

    with monkeypatch.context() as foreign:
        foreign.setenv("HERMES_HOME", str(tmp_path / "another-profile"))
        assert "error" in json.loads(read_file_tool(artifact["uri"], task_id="terminal-artifact-fixture"))

    os.utime(stored, (1, 1))
    assert "expired" in json.loads(read_file_tool(artifact["uri"], task_id="terminal-artifact-fixture"))["error"]


def test_discarded_spill_does_not_reopen_after_late_output(tmp_path):
    from terminal_backends.environment_output import _BoundedOutputCollector

    path = tmp_path / "private.log"
    collector = _BoundedOutputCollector(20, spill_path=path)
    collector.append("a" * 100)
    assert not path.exists()
    collector.discard_spill()
    collector.append("b" * 100)
    assert collector.close_spill() is None
    assert not path.exists()


def test_capture_stays_in_memory_until_redaction(tmp_path, monkeypatch):
    from terminal_backends.environment_output import _new_output_collector
    from tools.terminal_output_artifacts import publish_terminal_output, read_terminal_output

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: 128)
    monkeypatch.setattr("agent.redact._redact_enabled", lambda: False)
    collector = _new_output_collector(object(), True)
    secret = "sk-proj-" + "a1B2c3D4e5F6g7H8i9J0" * 3
    for chunk in ("a" * 20000 + "\n" + secret[:23], secret[23:] + "\n" + "b" * 20000):
        collector.append(chunk)
        assert not list((tmp_path / "cache").rglob("out-*.log"))
    collector.render()
    capture = collector.close_spill()
    assert capture is not None
    assert secret not in repr(capture)
    artifact = publish_terminal_output(capture, collector.total_chars, "fixture", ())
    assert capture.closed
    data = read_terminal_output(artifact["uri"])
    assert b"a" * 100 in data and b"b" * 100 in data
    assert secret.encode() not in data
    assert b"a1B2c3D4e5F6g7H8" not in data


def test_capture_cap_and_preview_truncation_are_distinct(tmp_path, monkeypatch):
    from terminal_backends.environment_output import _new_output_collector, _finalize_wait_result
    from tools.terminal_output_artifacts import read_terminal_output
    from tools.terminal_tool_result import finalize_foreground_result

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: 128)
    prefix = "first row\n" * 40
    limit = len(prefix) + 16
    for extra in ("", "sk-proj-" + "a1B2c3D4e5F6g7H8i9J0" * 3 + "\n" + "z" * 500):
        collector = _new_output_collector(object(), True)
        monkeypatch.setattr(collector, "_SPILL_CAP_CHARS", limit)
        collector.append(prefix)
        collector.append(extra or "x" * 16)
        result = _finalize_wait_result(collector, collector.render(), 0)
        response = json.loads(finalize_foreground_result(
            command="fixture", result=result, env=None, env_type="local", effective_task_id="cap",
            task_id="cap", session_id=None, session_key="cap", workdir=None,
            command_cwd=None, approval_note=None,
        ))
        artifact = response["output_artifact"]
        assert artifact["capture_capped"] is bool(extra)
        assert ("Only a prefix" in response["truncation_note"]) is bool(extra)
        data = read_terminal_output(artifact["uri"]).decode()
        if extra:
            assert data.startswith(prefix) and "remaining output unavailable" in data
            assert "sk-proj-" not in data and "z" * 50 not in data
        else:
            assert data == prefix + "x" * 16


def test_plugin_replacement_drops_original_capture(tmp_path, monkeypatch):
    from terminal_backends.environment_output import _new_output_collector, _finalize_wait_result
    from tools.terminal_tool_result import finalize_foreground_result

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: 128)
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda *a, **kw: ["filtered"])
    collector = _new_output_collector(object(), True)
    collector.append("private text\n" * 100)
    result = _finalize_wait_result(collector, collector.render(), 0)
    capture = result["_terminal_capture"]
    response = json.loads(finalize_foreground_result(
        command="fixture", result=result, env=None, env_type="local", effective_task_id="replace",
        task_id="replace", session_id=None, session_key="replace", workdir=None,
        command_cwd=None, approval_note=None,
    ))
    assert capture.closed
    assert response["output"] == "filtered"
    assert "output_artifact" not in response
    assert not list((tmp_path / "cache" / "artifacts").rglob("*.txt"))


def test_single_line_pages_round_trip_without_backend_io(tmp_path, monkeypatch):
    from terminal_backends.environment_output import _new_output_collector
    from tools.terminal_output_artifacts import publish_terminal_output

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("tools.results.get_max_bytes", lambda: 1000)
    monkeypatch.setattr("tools.builtin.files.tool.get_max_line_length", lambda: 2000)
    text = json.dumps({"data": "x" * 300_000 + "CENTER" + "y" * 300_000})
    collector = _new_output_collector(object(), True)
    collector.append(text)
    collector.render()
    ref = publish_terminal_output(collector.close_spill(), collector.total_chars, "fixture", ())["uri"]

    def no_backend(*args, **kwargs):
        raise AssertionError("artifact lookup should precede backend path resolution")

    monkeypatch.setattr("tools.builtin.files.tool._hosted_tilde", no_backend)
    offset = 1
    pieces = []
    while True:
        page = json.loads(read_file_tool(ref, offset=offset, limit=17, task_id="remote"))
        pieces.extend(line.partition("|")[2] for line in page["content"].splitlines())
        if not page["truncated"]:
            break
        assert offset < page["next_offset"] <= page["total_lines"]
        offset = page["next_offset"]
    assert "".join(pieces) == text
