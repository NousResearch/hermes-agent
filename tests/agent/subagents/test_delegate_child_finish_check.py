"""A ``pre_finish`` hook checks a delegated child's answer before the child is released.

Driven through the real delegate lifecycle (``_build_child_agent`` → ``_run_child_lifecycle``) with a scripted
model: the hook sees it is judging a subagent, sends a well-formed but incomplete review back once to the SAME
child (its own budget), the parent gets ONE result whose ``finish_check`` names the evidence gap apart from any
output-schema verdict, and a stopped child is released without the check.
"""
from types import SimpleNamespace

import pytest

from hermes_cli import plugins

INCOMPLETE = '{"verdict": "approve", "tests_run": []}'
COMPLETE = '{"verdict": "approve", "tests_run": ["tests/test_parser.py"]}'
GAP = "You promised to run tests/test_parser.py; run it and list it in tests_run."
SCHEMA = {"type": "object", "required": ["verdict", "tests_run"],
          "properties": {"verdict": {"type": "string"}, "tests_run": {"type": "array"}}}


def _response(content):
    message = SimpleNamespace(content=content, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                           model="test/model", usage=None)


@pytest.fixture
def delegate(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_VERIFY_ON_STOP", "0")
    manager = plugins.PluginManager()
    manager._discovered = True
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    from run_agent import AIAgent
    from agent.subagents import spawn
    from agent.subagents.results import _run_child_lifecycle
    kw = dict(api_key="k", base_url="https://example.invalid/v1", provider="openrouter", api_mode="chat_completions",
              model="test/model", platform="cli", quiet_mode=True, skip_context_files=True, skip_memory=True,
              save_trajectories=False, enabled_toolsets=["file"])
    parent = AIAgent(session_id="parent", **kw)
    built = [parent]

    def run(replies, *, schema=None, max_iterations=6, on_call=None):
        child = spawn._build_child_agent(task_index=0, goal="review the parser change", context=None,
                                         toolsets=["file"], model=None, max_iterations=max_iterations,
                                         task_count=1, parent_agent=parent)
        built.append(child)
        child._delegate_output_schema = schema
        child._session_db = None
        seen = []

        def model_call(api_kwargs):
            seen.append(api_kwargs["messages"][-1])
            if on_call:
                on_call(child)
            return _response(replies[min(len(seen), len(replies)) - 1])

        child._interruptible_api_call = model_call
        child._interruptible_streaming_api_call = lambda api_kwargs, **_kw: model_call(api_kwargs)
        return _run_child_lifecycle(0, "review the parser change", child, parent), seen

    yield manager._hooks, run
    for agent in built:
        agent.close()


def test_child_answer_is_checked_once_in_the_same_child_and_delivered_once(delegate):
    hooks, run = delegate
    calls = []

    def promised_test(final_response, is_subagent=None, **_kw):
        calls.append((final_response, is_subagent))
        return {"action": "continue", "message": GAP} if is_subagent and '"tests_run": []' in final_response else None

    hooks["pre_finish"] = [promised_test]
    entry, seen = run([INCOMPLETE, COMPLETE, "unused"], schema=SCHEMA)

    assert calls == [(INCOMPLETE, True)]  # default agent.max_finish_nudges = 1: one correction only
    assert len(seen) == 2 and seen[1]["content"] == GAP  # the same child got the gap as its next turn
    assert entry["status"] == "completed" and entry["summary"] == COMPLETE
    assert entry["schema_valid"] is True  # both drafts were well-formed: the gap is not a schema failure
    assert entry["finish_check"] == {"sent_back": 1, "reasons": [GAP]}


def test_stopped_or_out_of_budget_child_is_released_without_the_check(delegate):
    hooks, run = delegate
    calls = []
    hooks["pre_finish"] = [lambda **kw: calls.append(kw) or {"action": "continue", "message": GAP}]

    def stop(child):
        child._interrupt_requested = True

    stopped, seen = run([INCOMPLETE, COMPLETE], on_call=stop)
    assert calls == [] and len(seen) == 1 and "finish_check" not in stopped

    spent, seen = run([INCOMPLETE, COMPLETE], max_iterations=1)
    assert calls == [] and len(seen) == 1
    assert spent["summary"] == INCOMPLETE and "finish_check" not in spent
