"""Skills whose SKILL.md declares a prose ``schedule:`` trigger reach the specifier as context."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_specify as spec
from tools.skills_tool import clear_skills_cache, skill_schedule_triggers


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    clear_skills_cache()
    yield home
    clear_skills_cache()


def _write_skill(home: Path, name: str, frontmatter: str) -> None:
    d = home / "skills" / "demo" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: demo\n{frontmatter}---\n\nbody\n", encoding="utf-8")


def _fake_aux_response(content: str):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = content
    return resp


def test_skill_schedule_triggers_reads_only_skills_that_declare_one(kanban_home):
    _write_skill(kanban_home, "demo-trigger", 'schedule: "When the board is empty"\n')
    _write_skill(kanban_home, "demo-plain", "")
    clear_skills_cache()

    rows = skill_schedule_triggers()

    assert rows == [{"name": "demo-trigger", "schedule": "When the board is empty"}]


def test_specify_prompt_includes_declared_schedules_as_context(kanban_home):
    _write_skill(kanban_home, "demo-trigger", 'schedule: "When the board is empty"\n')
    clear_skills_cache()
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="rough idea", body="body text", triage=True)

    mock_fn = MagicMock(return_value=_fake_aux_response(
        '{"title": "Tight title", "body": "**Goal** — x"}'))
    with patch("agent.auxiliary_client.call_llm", mock_fn):
        out = spec.specify_task(tid)

    assert out.ok
    user_msg = mock_fn.call_args.kwargs["messages"][1]["content"]
    system_msg = mock_fn.call_args.kwargs["messages"][0]["content"]
    assert "Declared skill schedules" in user_msg
    assert "demo-trigger: When the board is empty" in user_msg
    assert "never invent" in system_msg.lower()
