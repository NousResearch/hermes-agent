"""A child composed with no project context files must say so in the log.

The gap these cover: ``_build_child_system_prompt`` appends the workspace's project context files
when discovery loads them and stays silent when it does not, so afterwards "the child followed the
repo's conventions" and "the child never saw them" are indistinguishable. The diagnostic reports
what was observed -- no project context files were loaded -- and which way that happened: no
workspace resolved, discovery disabled by host policy, discovery raised, or discovery returned
nothing. An empty return from discovery does not establish that the workspace has no context file.
"""

from __future__ import annotations

import logging

import pytest

from agent import prompt_builder
from agent.subagents import progress

LOGGER = "agent.subagents.spawn"  # progress.py's logger (log-record parity with the origin module)


@pytest.fixture(autouse=True)
def _fresh_warning_scope():
    """The suppression map is process-wide state; give every test its own."""
    progress._WARNED_MISSING_PROJECT_CONTEXT.clear()
    yield
    progress._WARNED_MISSING_PROJECT_CONTEXT.clear()


@pytest.fixture
def warnings(caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)

    def read() -> list[str]:
        return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and r.name == LOGGER]

    return read


def _build(**kwargs) -> str:
    return progress._build_child_system_prompt(**kwargs)


def test_warns_when_no_workspace_resolved(warnings):
    prompt = _build()
    msgs = warnings()
    assert len(msgs) == 1, msgs
    assert msgs[0].startswith("no project context files were loaded for this delegated child")
    assert "no workspace resolved" in msgs[0]
    assert "Project Context" not in prompt


def test_warns_when_discovery_returns_no_context_files(tmp_path, warnings):
    prompt = _build(workspace_path=str(tmp_path))
    msgs = warnings()
    assert len(msgs) == 1, msgs
    assert msgs[0].startswith("no project context files were loaded for this delegated child")
    assert str(tmp_path) in msgs[0] and "returned none" in msgs[0]
    assert "Project Context" not in prompt


def test_quiet_when_context_files_load(tmp_path, warnings):
    (tmp_path / "AGENTS.md").write_text("CONVENTION-SENTINEL-12345\n", encoding="utf-8")
    prompt = _build(workspace_path=str(tmp_path))
    assert warnings() == []
    assert "CONVENTION-SENTINEL-12345" in prompt


def test_names_policy_disabled_discovery(tmp_path, warnings, monkeypatch):
    """A policy-disabled host gets an empty string from discovery too; the line has to say which."""
    monkeypatch.setattr(prompt_builder, "context_files_discovery_disabled", lambda: True)
    prompt = _build(workspace_path=str(tmp_path))
    msgs = warnings()
    assert len(msgs) == 1, msgs
    assert "disabled on this host" in msgs[0] and str(tmp_path) in msgs[0]
    assert "Project Context" not in prompt


def test_names_a_failed_discovery_without_breaking_the_prompt(tmp_path, warnings, monkeypatch):
    def boom(**_kwargs):
        raise OSError("permission denied reading AGENTS.md")

    monkeypatch.setattr(prompt_builder, "build_context_files_prompt", boom)
    prompt = _build(workspace_path=str(tmp_path))
    msgs = warnings()
    assert len(msgs) == 1, msgs
    assert "raised" in msgs[0] and "permission denied reading AGENTS.md" in msgs[0]
    assert "You are a focused subagent" in prompt and "Project Context" not in prompt


def test_warning_is_scoped_to_the_parent_session_and_workspace(tmp_path, warnings):
    """One self-contained task must not consume the only diagnostic for an unrelated conversation."""
    other = tmp_path / "other"
    other.mkdir()
    _build(workspace_path=str(tmp_path), owner_session_id="session-1")
    _build(workspace_path=str(tmp_path), owner_session_id="session-1")  # same pair: one line
    assert len(warnings()) == 1
    _build(workspace_path=str(tmp_path), owner_session_id="session-2")  # unrelated conversation
    assert len(warnings()) == 2
    _build(workspace_path=str(other), owner_session_id="session-1")  # unrelated workspace
    assert len(warnings()) == 3


def test_warning_never_leaks_into_the_prompt(warnings):
    prompt = _build()
    assert warnings(), "guard test: this build must have warned"
    assert "no project context files were loaded" not in prompt
