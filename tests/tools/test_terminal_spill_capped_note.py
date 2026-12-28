"""A capped spill must be advertised as partial, not full output (#109757).

Terminal overflow is buffered privately, then published as a redacted artifact.
A capped capture must be labeled partial. A failed write must not advertise
any artifact. The kernel tests exercise the separate stdout file path.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from terminal_backends.environment_output import (
    _BoundedOutputCollector,
    _finalize_wait_result,
)
from tools.terminal_output_artifacts import read_terminal_output
from tools.terminal_tool_result import finalize_foreground_result


def _finalize_collector_output(collector, tmp_path):
    raw = _finalize_wait_result(collector, collector.render(), 0)
    return json.loads(
        finalize_foreground_result(
            command="printf example",
            result=raw,
            env=SimpleNamespace(cwd=str(tmp_path)),
            env_type="local",
            effective_task_id="fixture",
            task_id="fixture",
            session_id=None,
            session_key="fixture",
            workdir=None,
            command_cwd=str(tmp_path),
            approval_note=None,
        )
    )


def test_partial_terminal_spill_is_not_advertised_as_full_output(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    directory = tmp_path / "cache" / "terminal-output"
    collector = _BoundedOutputCollector(100, directory)
    collector._SPILL_CAP_CHARS = 500
    collector.append("abc " * 1000)
    result = _finalize_collector_output(collector, tmp_path)

    assert result["full_output_capped"] is True
    assert result["output_artifact"]["capture_capped"] is True
    note = result["truncation_note"].lower()
    assert "full output" not in note and "capped" in note
    content = read_terminal_output(result["output_artifact"]["uri"])
    assert content.startswith(b"abc " * 125) and b"remaining output unavailable" in content

    full = _BoundedOutputCollector(100, directory)
    source = "abc " * 100
    full.append(source)
    full_result = _finalize_collector_output(full, tmp_path)
    assert read_terminal_output(full_result["output_artifact"]["uri"]).decode() == source
    assert "full_output_capped" not in full_result
    assert full_result["output_artifact"]["capture_capped"] is False


def test_failed_terminal_artifact_write_keeps_preview_without_a_handle(tmp_path, monkeypatch):
    def fail_write(*args, **kwargs):
        raise OSError("disk gone")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("tools.terminal_output_artifacts.atomic_write_bytes", fail_write)
    collector = _BoundedOutputCollector(100, tmp_path / "cache" / "terminal-output")
    collector.append("start" + "abc " * 100 + "end")
    result = _finalize_collector_output(collector, tmp_path)
    assert "start" in result["output"] and "end" in result["output"]
    assert "output_artifact" not in result and "full_output_path" not in result
    assert "could not be saved" in result["truncation_note"]


def test_capped_execute_code_stdout_spill_is_flagged_incomplete(tmp_path, monkeypatch):
    from tools import code_execution_tool as cet

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cet, "MAX_STDOUT_BYTES", 100)
    monkeypatch.setattr(cet, "MAX_SPILLED_STDOUT_BYTES", 500)

    _, capped = cet._truncate_stdout_text("x" * 1000)
    assert capped["stdout_spill_capped"] is True
    assert "FULL output" not in capped["warning"] and "INCOMPLETE" in capped["warning"]
    assert "[... spill capped" in Path(capped["stdout_spill_path"]).read_text(encoding="utf-8")

    _, full = cet._truncate_stdout_text("y" * 300)
    assert "stdout_spill_capped" not in full
    assert "FULL output" in full["warning"]
    assert Path(full["stdout_spill_path"]).read_text(encoding="utf-8") == "y" * 300


def test_capped_session_kernel_spill_is_flagged_incomplete(tmp_path, monkeypatch):
    """The session kernel, which runs every local cell, writes its own spill file with its own cap."""
    from tests.tools.test_code_kernel import _kernel_config, _run
    from tools.code_kernel import shutdown_all_kernels

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    shutdown_all_kernels()
    try:
        with _kernel_config():
            capped = _run("print('x' * 5_100_000 + 'THE_END')")
            full = _run("print('y' * 1_100_000 + 'THE_END')")
    finally:
        shutdown_all_kernels()
    assert capped["stdout_spill_capped"] is True
    assert "FULL output" not in capped["warning"] and "INCOMPLETE" in capped["warning"]
    assert "THE_END" not in Path(capped["stdout_spill_path"]).read_text(encoding="utf-8")
    assert "stdout_spill_capped" not in full and "FULL output saved" in full["warning"]
    assert "THE_END" in Path(full["stdout_spill_path"]).read_text(encoding="utf-8")


@pytest.mark.parametrize("char", ["x", "\u00e9"], ids=["no-file", "saved-file"])
def test_output_clipped_by_a_remote_kernel_is_never_called_full(tmp_path, monkeypatch, char):
    """The remote runner returns only the head. ASCII fits the inline cap (no file); multibyte text is saved."""
    from tools.code_execution_tool import _finish_remote_kernel_result

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def finish(clipped):
        cell = {"status": "success", "stdout": char * 50_000, "stdout_clipped": clipped}
        return json.loads(_finish_remote_kernel_result(cell, timeout=5, exec_start=0.0))

    clipped, whole = finish(True), finish(False)
    assert clipped["stdout_truncated"] is True and "Only the start" in clipped["warning"]
    assert "FULL output" not in clipped["warning"]
    assert "stdout_bytes_omitted" not in clipped and "stdout_bytes_omitted" in whole  # the real total is unknown
    assert ("stdout_spill_capped" in clipped) == ("stdout_spill_path" in clipped) == (char != "x")
    assert "stdout_spill_capped" not in whole and "Only the start" not in whole.get("warning", "")
