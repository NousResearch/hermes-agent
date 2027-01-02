"""Pruned-session file removal is id-scoped even when the id carries glob metacharacters.

``request_dump_<id>_*.json`` was interpolated unescaped, so an id containing ``[``/``?``/``*`` was
a PATTERN: its own dumps were left behind and another session's could be matched instead.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

from agent.agent_runtime_helpers import dump_api_request_debug
from persistence import SessionArtifacts
from session_rescue import divert_session_transcript_jsonl
from session_retention import remove_session_files
from session_rules.session_files import session_file_stem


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


def _request_dump(directory, sid):
    agent = SimpleNamespace(
        api_mode="chat_completions", base_url="https://provider.invalid/v1", client=SimpleNamespace(),
        session_id=sid, logs_dir=directory, log_prefix="", verbose_logging=False,
        _mask_api_key_for_logs=lambda _key: "masked", _vprint=lambda _message: None)
    return dump_api_request_debug(agent, {"model": "test", "messages": []}, reason="test")


def test_removal_finds_the_request_dump_of_an_id_with_other_characters(tmp_path):
    dump = _request_dump(tmp_path, "agent:main:team.chat")
    assert dump is not None and dump.name.startswith("request_dump_agent_main_team_chat~")
    remove_session_files(tmp_path, ["agent:main:team"])
    assert dump.exists()
    remove_session_files(tmp_path, ["agent:main:team.chat"])
    assert not dump.exists()


@pytest.mark.parametrize("other", ["generated", "generated-uppercase", "padded"])
def test_removing_a_session_keeps_the_files_of_one_with_a_similar_id(tmp_path, other):
    first = "../outside"
    second = {"generated": session_file_stem(first), "generated-uppercase": session_file_stem(first).upper(),
              "padded": f"{first} "}[other]
    for folder, gone, kept in (("one", first, second), ("two", second, first)):
        sessions_dir = tmp_path / folder / "sessions"
        sessions_dir.mkdir(parents=True)
        files = {sid: [_request_dump(sessions_dir, sid)] for sid in (gone, kept)}
        if other != "padded":  # a rescue drops outer spaces, so it is shared there
            for sid, paths in files.items():
                paths.append(divert_session_transcript_jsonl(sid, [{"role": "user"}], sessions_dir=sessions_dir))
        assert len({path.name.lower() for paths in files.values() for path in paths}) == sum(map(len, files.values()))
        remove_session_files(sessions_dir, [gone])
        assert not any(path.exists() for path in files[gone])
        assert all(path.exists() for path in files[kept])


def test_removing_a_padded_id_keeps_the_files_of_the_bare_id(tmp_path):
    # Both ids can name a stored session.
    names = {"s1.jsonl", "session_s1.json", "request_dump_s1_0.json"}
    for name in names:
        (tmp_path / name).write_text("{}", encoding="utf-8")

    remove_session_files(tmp_path, ["s1 ", " s1"])

    assert {path.name for path in tmp_path.iterdir() if path.is_file()} == names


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
