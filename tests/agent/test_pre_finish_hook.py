"""``pre_finish`` keeps a text-only turn going; ``pre_verify`` still waits for file edits."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_cli import plugins
from run_agent import AIAgent

BROKEN = "```mermaid\nflowchart LR\n  A -->\n```"
FIXED = "```mermaid\nflowchart LR\n  A --> B\n```"
HINT = "diagram 1 fails: edge has no target; resend it fixed"


def _response(content):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        model="test/model", usage=None,
    )


@pytest.fixture
def hooks(monkeypatch):
    manager = plugins.PluginManager()
    manager._discovered = True
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    return manager._hooks


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    with (
        patch("model_tools.get_tool_definitions", return_value=[]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        instance = AIAgent(
            session_id="pre-finish-test", api_key="test-key",
            base_url="https://example.invalid/v1", provider="openai-compat",
            model="test/model", max_iterations=6, quiet_mode=True,
            skip_context_files=True, skip_memory=True,
        )
    instance._cached_system_prompt = "stable test prompt"
    instance._session_db = None
    instance.save_trajectories = False
    instance.compression_enabled = False
    instance._cleanup_task_resources = lambda *_a, **_kw: None
    instance._save_trajectory = lambda *_a, **_kw: None
    return instance


def _script(agent, replies):
    seen = []

    def model_call(api_kwargs):
        seen.append([dict(m) for m in api_kwargs["messages"]])
        return _response(replies[min(len(seen), len(replies)) - 1])

    agent._interruptible_api_call = model_call
    return seen


def test_pre_finish_continues_text_turn_without_edits(agent, hooks):
    calls = {"pre_verify": [], "pre_finish": []}
    hooks["pre_verify"] = [lambda **kw: calls["pre_verify"].append(kw)]

    def check(final_response, changed_paths, attempt, **_kw):
        calls["pre_finish"].append((final_response, changed_paths, attempt))
        return {"action": "continue", "message": HINT} if "A -->\n" in final_response else None

    hooks["pre_finish"] = [check]
    seen = _script(agent, [BROKEN, FIXED])

    result = agent.run_conversation("draw the flow")

    assert calls["pre_verify"] == []
    # agent.max_finish_nudges defaults to 1: the revised answer is not sent back again.
    assert calls["pre_finish"] == [(BROKEN, [], 0)]
    assert seen[1][-1] == {"role": "user", "content": HINT}
    assert result["final_response"] == FIXED
    assert HINT not in [m.get("content") for m in result["messages"]]


def test_pre_verify_and_pre_finish_share_max_verify_nudges(agent, hooks):
    calls = []

    def hook(name, keep_going):
        def check(attempt, changed_paths, **_kw):
            calls.append((name, attempt, changed_paths))
            return {"action": "continue", "message": HINT} if keep_going(attempt) else None
        return check

    hooks["pre_verify"] = [hook("pre_verify", lambda attempt: attempt == 0)]
    hooks["pre_finish"] = [hook("pre_finish", lambda _attempt: True)]
    seen = _script(agent, ["one", "two", "three", "four", "five"])
    answer = agent._interruptible_api_call

    def edit_then_answer(api_kwargs):
        agent._turn_file_mutation_paths = {"src/app.py"}
        return answer(api_kwargs)

    agent._interruptible_api_call = edit_then_answer
    with (
        patch("agent.verify_hooks.max_verify_nudges", return_value=3),
        patch("agent.verify_hooks.max_finish_nudges", return_value=3),
    ):
        result = agent.run_conversation("fix the flow")

    edited = ["src/app.py"]
    assert calls == [
        ("pre_verify", 0, edited),
        ("pre_verify", 1, edited), ("pre_finish", 1, edited),
        ("pre_verify", 2, edited), ("pre_finish", 2, edited),
    ]
    assert len(seen) == 4
    assert result["final_response"] == "four"


def test_pre_finish_is_bounded_visible_and_yields_to_stop(agent, hooks):
    calls, statuses = [], []
    agent._emit_status = statuses.append

    def always(attempt, **_kw):
        calls.append(attempt)
        return {"action": "continue", "message": "Add a source link for each claim."}

    hooks["pre_finish"] = [always]
    seen = _script(agent, ["no sources", "with sources", "again"])

    result = agent.run_conversation("summarize the paper")

    # Default agent.max_finish_nudges = 1: one extra pass, shown with its reason, then the answer stands.
    assert len(seen) == 2 and result["final_response"] == "with sources"
    assert statuses == ["↻ Checking the answer again (1/1): Add a source link for each claim."]

    # An explicit stop wins: the hook is not consulted and the draft finishes as is.
    calls.clear()
    answer = agent._interruptible_api_call

    def stopped(api_kwargs):
        reply = answer(api_kwargs)
        agent._interrupt_requested = True
        return reply

    agent._interruptible_api_call = stopped
    seen.clear()
    agent.run_conversation("summarize it again")
    assert calls == [] and len(seen) == 1
