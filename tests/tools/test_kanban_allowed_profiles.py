"""Orchestrator discovery of board-eligible agent profiles."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_boards as kbb


@pytest.fixture
def tool_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK"):
        monkeypatch.delenv(name, raising=False)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    kb.create_board("alpha")
    kb.set_current_board("alpha")
    for name in ("lead", "security"):
        profile = home / "profiles" / name
        profile.mkdir(parents=True)
        (profile / "config.yaml").write_text("{}\n", encoding="utf-8")
    return home


def _dispatch(board: str | None = None) -> dict:
    import tools.kanban_tools  # noqa: F401 -- registers the tool
    from tools.registry import registry

    args = {} if board is None else {"board": board}
    result = registry.dispatch("kanban_allowed_profiles", args)
    return json.loads(result) if isinstance(result, str) else result


def test_unrestricted_discovery_lists_effective_profiles(tool_home):
    payload = _dispatch()

    assert payload["policy"] == "unrestricted"
    assert payload["count"] is None
    assert {row["name"] for row in payload["allowed_profiles"]} >= {"lead", "security"}


def test_restricted_discovery_lists_only_effective_profiles(tool_home):
    kb.write_board_metadata("alpha", allowed_profiles=["lead", "security"])
    (tool_home / "config.yaml").write_text(
        "kanban:\n  dispatch_profiles: [lead]\n", encoding="utf-8",
    )

    payload = _dispatch("alpha")

    assert payload["policy"] == "restricted"
    assert [row["name"] for row in payload["allowed_profiles"]] == ["lead"]
    assert payload["count"] == 1


def test_empty_discovery_returns_no_profiles(tool_home):
    kb.write_board_metadata("alpha", allowed_profiles=[])

    payload = _dispatch("alpha")

    assert payload["policy"] == "empty"
    assert payload["allowed_profiles"] == []
    assert payload["count"] == 0


def test_invalid_policy_discovery_returns_an_error(tool_home):
    kbb.board_metadata_path("alpha").write_text("{broken", encoding="utf-8")

    payload = _dispatch("alpha")

    assert "invalid" in payload["error"]
