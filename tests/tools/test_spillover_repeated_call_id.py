"""Two sessions of one profile can use the same tool call id: each keeps its own spilled result."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from tools.results import extract_persisted_path, get_spillover_dir, maybe_persist_tool_result


def _spill(text, call_id="call_0"):
    return extract_persisted_path(maybe_persist_tool_result(text, "terminal", call_id, threshold=1_000))


def test_a_repeated_call_id_keeps_the_earlier_sessions_result(tmp_path, monkeypatch):
    from tools.builtin.files.tool import read_file_tool

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    bodies = [f"{who} result\n" * 200 for who in ("first", "second", "third")]
    paths = [_spill(body) for body in bodies]

    assert len(set(paths)) == 3
    for who, path in zip(("first", "second", "third"), paths):
        assert f"{who} result" in json.loads(read_file_tool(path, limit=5))["content"]


def test_the_same_result_saved_again_keeps_its_path(tmp_path, monkeypatch):
    """A retried request must render the same bytes, and must not pile up copies."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    first, other = "first\n" * 400, "other\n" * 400
    paths = [_spill(first), _spill(other), _spill(first), _spill(other)]

    assert paths[:2] == paths[2:]
    assert Path(paths[0]).name == "call_0.txt" and len(list(get_spillover_dir().iterdir())) == 2


def test_reused_result_survives_first_cleanup_before_transcript_save(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    old = get_spillover_dir() / "call_0.txt"
    old.parent.mkdir(parents=True, exist_ok=True)
    body = "reused\n" * 400
    old.write_bytes(body.encode())
    os.utime(old, (1, 1))
    reused = Path(_spill(body))
    _spill("new\n" * 400, "call_1")
    assert reused.read_bytes() == body.encode()
    assert reused.stat().st_mtime > 1


def test_retry_during_unfinished_fallback_still_gets_a_link(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    original = _spill("old\n" * 500)
    body = "same retry\n" * 500
    claimed, release = Event(), Event()

    def pause_after_create(path, mode):
        stream = open(path, mode)
        if not claimed.is_set():
            claimed.set()
            assert release.wait(10)
        return stream

    monkeypatch.setattr("tools.results.open", pause_after_create, raising=False)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(_spill, body)
        try:
            assert claimed.wait(10)
            retry = _spill(body)
            assert retry and Path(retry).read_bytes() == body.encode()
        finally:
            release.set()
    assert Path(first.result()).read_bytes() == body.encode()
    assert Path(original).read_bytes() == b"old\n" * 500


def test_simultaneous_results_keep_their_own_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    bodies = [f"version {n}\n" * 2000 for n in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(_spill, bodies))
    assert [Path(p).read_bytes() for p in paths] == [body.encode() for body in bodies]
