"""Tests for /save — the conversation snapshot slash command.

Regression: the old implementation wrote ``hermes_conversation_<ts>.json``
to the current working directory (CWD). Users who ran /save expected the
file to be discoverable via ``hermes sessions browse``, but CWD-resident
snapshots are not indexed in the state DB and are generally invisible.
The fix writes snapshots under ``~/.hermes/sessions/saved/`` and prints
the absolute path plus the resume hint for the live session.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    # Clear any cached hermes_home computation
    import hermes_constants
    if hasattr(hermes_constants, "_hermes_home_cache"):
        hermes_constants._hermes_home_cache = None
    return home


def _make_stub_cli(history):
    """Build a minimal object exposing just what save_conversation uses."""
    return SimpleNamespace(
        conversation_history=history,
        model="test-model",
        session_id="20260101_120000_abc123",
        session_start=datetime(2026, 1, 1, 12, 0, 0),
    )


def test_save_conversation_writes_under_hermes_home(hermes_home, tmp_path, monkeypatch, capsys):
    """Snapshot must land under ~/.hermes/sessions/saved/, not CWD."""
    # Change CWD to a different directory to prove the file does NOT go there.
    work = tmp_path / "somewhere-else"
    work.mkdir()
    monkeypatch.chdir(work)

    import cli

    stub = _make_stub_cli([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ])

    # Call the unbound method against our stub.
    cli.HermesCLI.save_conversation(stub, "/save json")

    # File must NOT be in CWD
    cwd_leak = list(work.glob("hermes_conversation_*.json"))
    assert not cwd_leak, f"snapshot leaked to CWD: {cwd_leak}"

    # File MUST be under ~/.hermes/sessions/saved/
    saved_dir = hermes_home / "sessions" / "saved"
    assert saved_dir.is_dir(), "expected saved/ subdirectory to be created"
    files = list(saved_dir.glob("hermes_conversation_*.json"))
    assert len(files) == 1, files

    payload = json.loads(files[0].read_text())
    assert payload["model"] == "test-model"
    # /save now emits the canonical export_session shape: the session id
    # lives under "id" (was "session_id" in the legacy snapshot format).
    assert payload["id"] == "20260101_120000_abc123"
    assert payload["messages"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]

    # User-facing message must include the absolute path AND the resume hint.
    out = capsys.readouterr().out
    assert str(files[0]) in out, out
    assert "hermes --resume 20260101_120000_abc123" in out, out


def test_save_conversation_empty_history_does_nothing(hermes_home, capsys):
    import cli

    stub = _make_stub_cli([])
    cli.HermesCLI.save_conversation(stub, "/save json")

    saved_dir = hermes_home / "sessions" / "saved"
    assert not saved_dir.exists() or not list(saved_dir.iterdir())
    out = capsys.readouterr().out
    assert "No conversation to save" in out




def test_save_conversation_bad_format_shows_usage(hermes_home, capsys):
    import cli

    stub = _make_stub_cli([{"role": "user", "content": "hi"}])
    cli.HermesCLI.save_conversation(stub, "/save pdf")

    saved_dir = hermes_home / "sessions" / "saved"
    assert not saved_dir.exists() or not list(saved_dir.iterdir())
    out = capsys.readouterr().out
    assert "Usage:" in out


def test_save_named_file_never_replaces_an_existing_one_unless_overwrite(hermes_home, tmp_path, monkeypatch, capsys):
    """`/save md notes.md` beside an existing notes.md keeps it and writes notes-2.md;
    a trailing `overwrite` is the explicit opt-in to replace it."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    (work / "notes.md").write_text("MY NOTES", encoding="utf-8")
    import cli

    stub = _make_stub_cli([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    cli.HermesCLI.save_conversation(stub, "/save md notes.md")
    assert (work / "notes.md").read_text(encoding="utf-8") == "MY NOTES"
    assert "hello" in (work / "notes-2.md").read_text(encoding="utf-8")
    assert "notes.md already existed" in capsys.readouterr().out

    cli.HermesCLI.save_conversation(stub, "/save md notes.md overwrite")
    assert "hello" in (work / "notes.md").read_text(encoding="utf-8")
    assert not (work / "notes-3.md").exists() and not (work / "overwrite").exists()

    (work / "docs").mkdir()
    capsys.readouterr()
    cli.HermesCLI.save_conversation(stub, "/save md docs")
    assert "Failed to save" in capsys.readouterr().out
    assert not (work / "docs-2").exists()


def test_save_keeps_a_file_another_process_creates_while_the_export_renders(hermes_home, tmp_path):
    """The name is claimed by the write itself, so two saves racing for notes.md both survive."""
    from hermes_cli.cli_session_mixin import _write_save

    target = tmp_path / "notes.md"

    def render():
        target.write_text("THE OTHER SAVE", encoding="utf-8")
        return "MINE"

    _write_save(None, "md", str(target), render)
    assert target.read_text(encoding="utf-8") == "THE OTHER SAVE"
    assert (tmp_path / "notes-2.md").read_text(encoding="utf-8") == "MINE"
