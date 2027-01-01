"""Classic-CLI /bg without a gateway session: the run it builds here keeps the chat's --ignore-rules choice."""
from unittest.mock import patch

import pytest

import cli as cli_module
from tests.hermes_cli.test_cli_approval_ui import _make_background_cli_stub


@pytest.mark.parametrize("toolsets", [["memory"], ["hermes-cli"], None])  # None: `-t all`
@pytest.mark.parametrize("isolated", [False, True])
def test_background_run_keeps_the_chats_memory_choice(monkeypatch, tmp_path, isolated, toolsets):
    from agent.system_prompt import _memory_parts
    from run_agent import AIAgent
    from tests.agent.test_skip_memory_store import _FakeOpenAI

    (tmp_path / "memories").mkdir()
    (tmp_path / "memories" / "MEMORY.md").write_text("bg-memory-sentinel\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", _FakeOpenAI)
    runs = []

    def record(agent, **kwargs):
        runs.append((" ".join(_memory_parts(agent)), agent._memory_store is not None))
        return {"final_response": "done", "messages": []}

    monkeypatch.setattr(AIAgent, "run_conversation", record)
    cli = _make_background_cli_stub()
    cli.enabled_toolsets = toolsets
    cli.ignore_rules = isolated
    with patch.object(cli_module, "_cprint"), patch.object(cli_module, "ChatConsole"):
        cli._handle_background_command("/bg do work")
        for thread in list(cli._background_tasks.values()):
            thread.join(timeout=30)
    [(shown, has_store)] = runs
    assert ("bg-memory-sentinel" in shown) is not isolated
    assert has_store  # the memory tool still works
