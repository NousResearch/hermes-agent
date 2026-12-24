"""A routed review or ``/btw`` fork builds its own system prompt, so it must follow the session's context-file
opt-out (``--ignore-rules``): the parent's cached prompt, which already honours it, is not shared with it."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest

import agent.background_review as bg_review
from run_agent import AIAgent
from tests.agent.test_background_review_routed_effort import ROUTED_RUNTIME as _ROUTED

ROUTED_RUNTIME = {**_ROUTED, "base_url": "https://openrouter.ai/api/v1"}


@pytest.mark.parametrize("opted_out", [True, False])
def test_routed_fork_follows_the_sessions_context_file_opt_out(tmp_path, monkeypatch, opted_out):
    project = tmp_path / "project"
    project.mkdir()
    (project / "AGENTS.md").write_text("PROJECT-RULE-MARKER\n", encoding="utf-8")
    Path(os.environ["HERMES_HOME"], "SOUL.md").write_text("PERSONA-MARKER\n", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", str(project))
    parent = AIAgent(api_key="test-key", base_url=ROUTED_RUNTIME["base_url"], model="test/model",
                     quiet_mode=True, skip_memory=True, skip_context_files=opted_out)

    with patch.object(bg_review, "_resolve_review_runtime", return_value=ROUTED_RUNTIME):
        fork, _rt, routed = bg_review.build_cache_parity_fork(parent, {}, max_iterations=1)

    assert routed
    prompt = fork._build_system_prompt()
    for marker in ("PROJECT-RULE-MARKER", "PERSONA-MARKER"):
        assert (marker in prompt) is not opted_out


def test_routed_fork_keeps_the_persona_when_only_context_files_are_skipped(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "AGENTS.md").write_text("PROJECT-RULE-MARKER\n", encoding="utf-8")
    Path(os.environ["HERMES_HOME"], "SOUL.md").write_text("PERSONA-MARKER\n", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", str(project))
    parent = AIAgent(api_key="test-key", base_url=ROUTED_RUNTIME["base_url"], model="test/model",
                     quiet_mode=True, skip_memory=True, skip_context_files=True, load_soul_identity=True)

    with patch.object(bg_review, "_resolve_review_runtime", return_value=ROUTED_RUNTIME):
        fork, _rt, _routed = bg_review.build_cache_parity_fork(parent, {}, max_iterations=1)

    prompt = fork._build_system_prompt()
    assert "PERSONA-MARKER" in prompt
    assert "PROJECT-RULE-MARKER" not in prompt
