"""Pruned-session file removal is id-scoped even when the id carries glob metacharacters.

``request_dump_<id>_*.json`` was interpolated unescaped, so an id containing ``[``/``?``/``*`` was
a PATTERN: its own dumps were left behind and another session's could be matched instead.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

from agent.agent_runtime_helpers import dump_api_request_debug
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


def test_removal_finds_the_request_dump_of_an_id_with_other_characters(tmp_path):
    agent = SimpleNamespace(
        api_mode="chat_completions", base_url="https://provider.invalid/v1", client=SimpleNamespace(),
        session_id="agent:main:team.chat", logs_dir=tmp_path, log_prefix="", verbose_logging=False,
        _mask_api_key_for_logs=lambda _key: "masked", _vprint=lambda _message: None)
    dump = dump_api_request_debug(agent, {"model": "test", "messages": []}, reason="test")
    assert dump is not None and dump.name.startswith("request_dump_agent_main_team_chat_")
    remove_session_files(tmp_path, ["agent:main:team"])
    assert dump.exists()
    remove_session_files(tmp_path, ["agent:main:team.chat"])
    assert not dump.exists()


def test_removing_a_padded_id_keeps_the_files_of_the_bare_id(tmp_path):
    # Both ids can name a stored session; the safe name ignores the padding, so it belongs to the bare one.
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
