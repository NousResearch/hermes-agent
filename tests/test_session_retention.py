"""Pruned-session file removal is id-scoped even when the id carries glob metacharacters.

``request_dump_<id>_*.json`` was interpolated unescaped, so an id containing ``[``/``?``/``*`` was
a PATTERN: its own dumps were left behind and another session's could be matched instead.
"""

from __future__ import annotations

import os
import sys

from persistence import SessionArtifacts
from session_retention import remove_session_files


def test_remove_session_files_escapes_glob_metacharacters(tmp_path):
    tricky, neighbour = "sess-[ab]-1", "sess-a-1"
    for session_id in (tricky, neighbour):
        (tmp_path / f"{session_id}.jsonl").write_text("{}\n", encoding="utf-8")
        (tmp_path / f"request_dump_{session_id}_0.json").write_text("{}", encoding="utf-8")

    remove_session_files(tmp_path, [tricky])

    assert not (tmp_path / f"{tricky}.jsonl").exists()
    assert not (tmp_path / f"request_dump_{tricky}_0.json").exists(), "own dump was not matched"
    assert (tmp_path / f"{neighbour}.jsonl").exists()
    assert (tmp_path / f"request_dump_{neighbour}_0.json").exists(), "neighbour's dump was removed"


def test_remove_session_files_removes_legacy_session_prefix_snapshot(tmp_path):
    # Older builds wrote the transcript snapshot as session_<id>.json; the
    # remover only swept <id>.json/<id>.jsonl, so the snapshot (which can
    # carry plaintext secrets) survived every delete/prune.
    sid = "abc123"
    (tmp_path / f"session_{sid}.json").write_text('{"messages": [{"content": "secret"}]}', encoding="utf-8")

    remove_session_files(tmp_path, [sid])

    assert not (tmp_path / f"session_{sid}.json").exists()


def test_removing_many_sessions_lists_the_transcript_directory_once(tmp_path):
    # A bulk prune of N sessions rescanned the whole transcript directory N times
    # (one request_dump glob per id); on a large backlog that is N full listings.
    sessions_dir = tmp_path / "sessions"  # the harness parks HERMES_HOME in tmp_path itself
    sessions_dir.mkdir()
    removed = [f"cron_job{i}_20261130_0800" for i in range(40)]
    kept = [f"cron_job{i}_20261130_0900" for i in range(40)]
    for sid in removed + kept:
        (sessions_dir / f"{sid}.jsonl").write_text("{}\n", encoding="utf-8")
        (sessions_dir / f"request_dump_{sid}_20261130_080001_000001.json").write_text("{}", encoding="utf-8")
    scans = []
    watching = [True]

    def _audit(event, args):
        if watching[0] and event in ("os.scandir", "os.listdir") and isinstance(args[0], (str, os.PathLike)) \
                and os.path.normpath(args[0]) == os.fspath(sessions_dir):
            scans.append(event)

    sys.addaudithook(_audit)  # audit hooks cannot be removed; ``watching`` retires this one
    try:
        SessionArtifacts(sessions_dir).remove_for(removed)
    finally:
        watching[0] = False

    assert len(scans) == 1
    assert sorted(p.name for p in sessions_dir.iterdir()) == sorted(
        [f"{sid}.jsonl" for sid in kept] + [f"request_dump_{sid}_20261130_080001_000001.json" for sid in kept])


def test_removal_never_leaves_the_directory_or_touches_the_routing_file(tmp_path):
    """Session ids arrive from imported exports; ``../auth`` used to unlink ``<home>/auth.json``."""
    directory = tmp_path / "sessions"
    directory.mkdir()
    outside = [tmp_path / "auth.json", tmp_path / "absolute.jsonl", directory / "sessions.json", directory / "kept.json"]
    own = directory / "plain.json"
    for path in [*outside, own]:
        path.write_text("{}", encoding="utf-8")

    remove_session_files(directory, ["../auth", str(tmp_path / "absolute"), "sessions", "./kept",
                                     str(directory / "kept"), "plain"])

    assert [path for path in outside if not path.exists()] == []
    assert not own.exists()


def test_removal_keeps_the_dumps_of_a_session_whose_id_only_starts_the_same(tmp_path):
    names = [f"request_dump_{sid}_{stamp}.json" for sid in ("foo", "foo_bar") for stamp in ("1", "20261225_120000_123456")]
    for name in names:
        (tmp_path / name).write_text("{}", encoding="utf-8")

    remove_session_files(tmp_path, ["foo"])

    assert sorted(path.name for path in tmp_path.glob("request_dump_*")) == sorted(names[2:])
