"""Board-scoped feature gates: ``kanban.<key>`` = list of board slugs."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban as kc
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_ops import board_feature_allowed


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _write_config(home: Path, body: str) -> None:
    (home / "config.yaml").write_text(body, encoding="utf-8")


def test_absent_key_allows_every_board(kanban_home):
    assert board_feature_allowed("stage_boards", board="guzzle") is True
    assert board_feature_allowed("stage_boards", board="divvy") is True


def test_listed_boards_only(kanban_home):
    _write_config(kanban_home, "kanban:\n  stage_boards:\n    - guzzle\n")
    assert board_feature_allowed("stage_boards", board="guzzle") is True
    assert board_feature_allowed("stage_boards", board="GUZZLE") is True
    assert board_feature_allowed("stage_boards", board="divvy") is False
    assert board_feature_allowed("stage_boards", board="default") is False


def test_comma_string_form(kanban_home):
    _write_config(kanban_home, "kanban:\n  schedule_hints_boards: guzzle, hermes\n")
    assert board_feature_allowed("schedule_hints_boards", board="hermes") is True
    assert board_feature_allowed("schedule_hints_boards", board="divvy") is False


def test_stage_flag_refused_on_a_board_outside_the_list(kanban_home):
    _write_config(kanban_home, "kanban:\n  stage_boards:\n    - guzzle\n")
    out = kc.run_slash("create 'gated task' --stage 'plan::do it'")
    assert "not enabled for this board" in out
