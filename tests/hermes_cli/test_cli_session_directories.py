"""Session lists identify saved workspaces without losing long directory paths."""

import os

import pytest

from cli import HermesCLI
from hermes_cli.gateway_session_store import SurfaceLabelReader
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session

LEAD = "      Working directory: "
HANG = " " * len(LEAD)


@pytest.fixture
def store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path / "home")) as handle:
        yield handle


def _cli_for(store):
    cli_obj = HermesCLI.__new__(HermesCLI)
    # The CLI's gateway session store serves its listings through this reader.
    cli_obj._session_db = SurfaceLabelReader(store)
    cli_obj.session_id = "current_session"
    cli_obj._agent_running = False
    cli_obj._pending_resume_sessions = None
    cli_obj.conversation_history = []
    return cli_obj


def _seed(store, session_id, cwd, title=None):
    seed_session(store, session_id, "cli", cwd=cwd, title=title)
    seed_messages(store, session_id, {"role": "user", "content": "hello"})


def _render_list(cli_obj, caller):
    """Show recent sessions through bare /resume or through an empty chat's history."""
    if caller == "resume":
        cli_obj._handle_resume_command("/resume")
    else:
        cli_obj.show_history()


def _set_terminal_width(monkeypatch, width):
    monkeypatch.setattr(
        "hermes_cli.cli_session_mixin.shutil.get_terminal_size",
        lambda fallback=(80, 24): os.terminal_size((width, 24)),
    )


def _directory_under(lines, session_id):
    """The lines printed under a session's row for its directory."""
    start = next(index for index, line in enumerate(lines) if session_id in line) + 1
    assert lines[start].startswith(LEAD)
    end = start + 1
    while end < len(lines) and lines[end].startswith(HANG):
        end += 1
    return lines[start:end]


def _unfold(directory_lines):
    return "".join(line[len(LEAD):] for line in directory_lines)


@pytest.mark.parametrize("caller", ["resume", "history"])
@pytest.mark.parametrize("width", [80, 140, 240])
def test_session_lists_preserve_full_saved_directories(store, tmp_path, monkeypatch, capsys, caller, width):
    directories = [
        str(tmp_path / "Projects" / ("long-codebase-" + "x" * 100) / "[bold] My Project"),
        str(tmp_path / "Projects" / "another-codebase" / "feature-Δ"),
        # Short enough for one line at any tested width.
        "/w/My Repo",
    ]
    ids = ["20260101_010000_abc123", "20260101_020000_def456", "20260101_030000_ghi789"]
    for session_id, directory in zip(ids, directories):
        _seed(store, session_id, directory, title=f"Code work {session_id[-6:]}")
    _set_terminal_width(monkeypatch, width)

    cli_obj = _cli_for(store)
    _render_list(cli_obj, caller)
    output = capsys.readouterr().out
    lines = output.splitlines()

    for session_id, directory in zip(ids, directories):
        assert f"Code work {session_id[-6:]}" in output
        directory_lines = _directory_under(lines, session_id)
        # Folding keeps every character, spaces and literal Rich markup included.
        assert _unfold(directory_lines) == directory
        assert all(len(line) <= width for line in directory_lines)
    assert LEAD + "/w/My Repo" in lines
    assert "Example: /resume 2" in output
    if caller == "resume":
        assert cli_obj._pending_resume_sessions is not None
        assert cli_obj._pending_resume_sessions == cli_obj._list_recent_sessions(limit=10)


@pytest.mark.parametrize("cwd", [None, ""])
def test_unrecorded_directory_does_not_use_current_codebase(store, tmp_path, monkeypatch, capsys, cwd):
    current_codebase = tmp_path / "unrelated-current-codebase"
    current_codebase.mkdir()
    monkeypatch.chdir(current_codebase)
    _seed(store, "legacy_session", cwd)

    _cli_for(store)._handle_resume_command("/resume")
    output = capsys.readouterr().out

    assert _unfold(_directory_under(output.splitlines(), "legacy_session")) == "(not recorded)"
    assert str(current_codebase) not in output
