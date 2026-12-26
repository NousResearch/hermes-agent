"""`hermes sessions export` single-file formats accept a directory as OUTPUT."""

import json
import sys

import hermes_cli.main as main_mod
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


def _export(monkeypatch, *argv):
    # One stored session, found by its id prefix.
    with open_persistence(profile_scope()) as store:
        seed_session(store, "sess-123", "cli")
        seed_messages(store, "sess-123", {"role": "user", "content": "hi"})
    monkeypatch.setattr(sys, "argv", ["hermes", "sessions", "export", "--session-id", "sess", *argv])
    main_mod.main()


def test_jsonl_export_into_directory_writes_default_named_file(monkeypatch, tmp_path):
    out_dir = tmp_path / "saved"
    out_dir.mkdir()

    _export(monkeypatch, f"{out_dir}/")

    written = out_dir / "hermes_session_sess-123.jsonl"
    assert json.loads(written.read_text(encoding="utf-8"))["id"] == "sess-123"


def test_bulk_trace_dash_streams_jsonl_without_writing_files(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with open_persistence(profile_scope()) as store:
        for sid in ("first", "second"):
            seed_session(store, sid, "cli")
            seed_messages(store, sid, {"role": "user", "content": "요약해 줘"})
            store.sessions.end(sid, "exit")
    monkeypatch.setattr(sys, "argv", [
        "hermes", "sessions", "export", "--format", "trace", "--source", "cli", "-",
    ])

    main_mod.main()

    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert sorted(row["sessionId"] for row in rows) == ["first", "second"]
    assert not (tmp_path / "session-exports").exists()
