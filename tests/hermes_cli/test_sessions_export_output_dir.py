"""`hermes sessions export` single-file formats accept a directory as OUTPUT."""

import json
import sys

import pytest

import hermes_cli.main as main_mod
from persistence_assembly import open_persistence, profile_scope
from session_rules.session_files import session_file_stem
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


@pytest.mark.parametrize("argv", [
    ("--format", "md", "--session-id", "../outside"),
    ("--format", "qmd", "--source", "cli"),
    ("--format", "trace", "--session-id", "../outside"),
    ("--format", "trace", "--source", "cli"),
], ids=["md-one", "qmd-filter", "trace-one", "trace-filter"])
def test_a_path_shaped_id_is_exported_inside_the_directory(monkeypatch, tmp_path, argv):
    """Imported ids may hold separators; the export file name must not leave the chosen folder."""
    out_dir = tmp_path / "parent" / "saved"
    out_dir.mkdir(parents=True)
    with open_persistence(profile_scope()) as store:
        for sid in ("../outside", "plain.id"):
            seed_session(store, sid, "cli", end_reason="done")
            seed_messages(store, sid, {"role": "user", "content": f"text of {sid}"})
    monkeypatch.setattr(sys, "argv", ["hermes", "sessions", "export", *argv, f"{out_dir}/"])
    main_mod.main()

    assert [path.name for path in out_dir.parent.iterdir()] == ["saved"]
    texts = {path.name: path.read_text(encoding="utf-8") for path in out_dir.iterdir() if path.name != "manifest.jsonl"}
    assert sum("text of ../outside" in text for text in texts.values()) == 1
    if "--source" in argv:  # ids that are plain file names keep them
        assert any(name.startswith(("plain.id-", "plain.id.trace")) for name in texts)


@pytest.mark.parametrize("fmt", ["md", "qmd", "trace"])
def test_every_session_gets_its_own_export_file(monkeypatch, tmp_path, fmt):
    """Neither an id spelled like another id's generated name nor outer spaces may share a file, and a long
    id in a script with several bytes per character still fits the file system's name limit."""
    out_dir = tmp_path / "saved"
    ids = ["../outside", session_file_stem("../outside"), "a/b", "a/b ", "./" + "\u6f22" * 81]
    with open_persistence(profile_scope()) as store:
        for number, sid in enumerate(ids):
            seed_session(store, sid, "cli", end_reason="done")
            seed_messages(store, sid, {"role": "user", "content": f"text number {number}."})
    monkeypatch.setattr(sys, "argv", ["hermes", "sessions", "export", "--format", fmt, "--source", "cli", f"{out_dir}/"])
    main_mod.main()

    texts = [path.read_text(encoding="utf-8") for path in out_dir.iterdir() if path.name != "manifest.jsonl"]
    assert len(texts) == len(ids)
    for number in range(len(ids)):
        assert sum(f"text number {number}." in text for text in texts) == 1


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
