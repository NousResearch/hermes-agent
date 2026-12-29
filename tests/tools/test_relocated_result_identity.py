"""A saved result is found again after the Hermes home moves, but only when its bytes prove it is the one named."""

import json
from pathlib import Path

import pytest

from tools import results
from tools.builtin.files.tool import read_file_tool
from tools.results import extract_persisted_path, maybe_persist_tool_result, write_pruned_original


def _body(who):
    return "".join(f"{who} line {i}\n" for i in range(400))


def _save(kind, who):
    """Save under the active home and return the host path a transcript would record."""
    if kind == "ordinary":
        return extract_persisted_path(maybe_persist_tool_result(_body(who), "terminal", "call_1", threshold=100))
    return write_pruned_original(_body(who), "s1", "terminal", "call_1")[0]


@pytest.mark.parametrize("kind", ["ordinary", "pruned"])
def test_a_moved_result_reads_back_from_either_end(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "old"))
    pointer = _save(kind, "mine")
    (tmp_path / "old").rename(tmp_path / "new")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "new"))
    results._file_digest.cache_clear()
    assert "mine line 0" in json.loads(read_file_tool(pointer, task_id="head"))["content"]
    tail = json.loads(read_file_tool(pointer, offset=-3, task_id="tail"))["content"]
    assert "mine line 399" in tail and "mine line 0" not in tail
    assert results._file_digest.cache_info().misses == 1  # a later page does not hash the file again


@pytest.mark.parametrize("kind", ["ordinary", "pruned"])
def test_a_same_named_file_with_other_bytes_is_not_returned(tmp_path, monkeypatch, kind):
    """The path still wins while it exists; once it is gone, another profile's file of that name is no substitute."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "old"))
    pointer = Path(_save(kind, "mine"))
    other = tmp_path / "new" / pointer.relative_to(tmp_path / "old")
    other.parent.mkdir(parents=True)
    other.write_text(_body("someone else"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "new"))
    assert "mine line 0" in json.loads(read_file_tool(str(pointer), task_id="in place"))["content"]
    pointer.unlink()
    page = json.loads(read_file_tool(str(pointer), task_id="moved"))
    assert page["expired"] is True and "someone else" not in json.dumps(page)
