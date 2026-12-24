"""Sibling subagents send one shared prompt prefix and one cache scope.

Providers that cache automatically match only inside the scope the client sends, and only up to
the first byte that differs. A child's task context used to sit in its system prompt (ahead of the
tools on OpenAI-family models) under a per-child scope, so siblings shared nothing.
"""

import json
import os
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def test_siblings_send_one_system_prompt_and_get_their_context_in_the_user_turn():
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
    from agent.subagents.spawn import delegate_task

    home = Path(os.environ["HERMES_HOME"])
    with FakeLLMServer([]) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW)
        srv.push(Text("first done"), Text("second done"))
        db = open_persistence(profile_scope(home=home))
        parent = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                         session_db=db, persistence=db, session_id="parent", quiet_mode=True, platform="cli")
        parent._ensure_db_session()
        delegate_task(goal="count the files", context="The parent is auditing numbers.", parent_agent=parent)
        delegate_task(goal="find the flaky test", context="The parent is fixing the gateway.", parent_agent=parent)
        parent.close()
        first, second = srv.main_requests()

    assert first["messages"][0] == second["messages"][0]
    assert first["tools"] == second["tools"]
    assert "auditing numbers" not in str(first["messages"][0])
    task = first["messages"][1]
    assert task["role"] == "user" and task["content"] == "CONTEXT:\nThe parent is auditing numbers.\n\nTASK:\ncount the files"
    assert "The parent is fixing the gateway." in second["messages"][1]["content"]


@pytest.mark.parametrize("read_on_retry", [False, True], ids=["text-only", "extra-read"])
def test_schema_correction_turn_carries_the_contract_even_after_a_compaction(read_on_retry):
    """The contract lives in the first user turn. The one correction turn continues that conversation
    and pastes the contract again, because a long first turn is compacted before the retry is sent."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home
    from agent.subagents.spawn import delegate_task

    home = Path(os.environ["HERMES_HOME"])
    schema = {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}
    paths = [home / f"part-{i}.txt" for i in range(10)]
    retry_path = home / "correction.txt"
    for path in paths:
        path.write_text(f"{path.name} filler for the transcript\n" * 400)

    def prompt_tokens(body):
        return len(json.dumps(body)) // 4

    with FakeLLMServer([], prompt_tokens_fn=prompt_tokens) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW
                          + "compression:\n  threshold_tokens: 12000\n")
        srv.push(*(ToolCall("read_file", {"path": str(path)}) for path in paths), Text("there are three"))
        if read_on_retry:
            retry_path.write_text("count: 3")
            srv.push(ToolCall("read_file", {"path": str(retry_path)}))
        srv.push(Text('{"count": 3}'))
        db = open_persistence(profile_scope(home=home))
        parent = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                         session_db=db, persistence=db, session_id="parent", quiet_mode=True, platform="cli")
        parent._ensure_db_session()
        entry = json.loads(delegate_task(goal="count the files", context="Only count .py files.", output_schema=schema,
                                         parent_agent=parent))["results"][0]
        parent.close()
        requests = srv.main_requests()

    # Compression can shrink the request without removing message rows.
    before, correction = requests[len(paths):len(paths) + 2]
    assert entry["schema_valid"] is True and entry["schema_retries"] == 1
    assert prompt_tokens(correction) < prompt_tokens(before), "the retry was expected to compact"
    assert "OUTPUT CONTRACT" in correction["messages"][-1]["content"] and '"count"' in correction["messages"][-1]["content"]
    trace = entry["tool_trace"]
    assert len(trace) == (11 if read_on_retry else 10)
    expected = paths + ([retry_path] if read_on_retry else [])
    assert [item["input_summary"]["targets"]["path"] for item in trace] == [str(path) for path in expected]
    assert all(item["tool"] == "read_file" and item["status"] == "ok" and item["result_bytes"] > 0 for item in trace)
    assert "filler for the transcript" not in json.dumps(trace)


def test_continued_child_without_tool_rounds_uses_the_returned_transcript():
    """A runtime reporting only through its transcript must not lose calls made after resume."""
    from agent.subagents.spawn import _run_single_child
    from tests.tools.test_delegate import _make_mock_parent

    def read(call_id, path):
        fn = {"name": "read_file", "arguments": json.dumps({"path": path})}
        return [{"role": "assistant", "tool_calls": [{"id": call_id, "function": fn}]},
                {"role": "tool", "tool_call_id": call_id, "content": "ok"}]

    history = read("previous", "previous.txt")
    child = MagicMock(_credential_pool=None, _delegate_role="leaf", session_id="continued-child",
                      _delegate_continue_history=history)
    child.run_conversation.return_value = {
        "final_response": "done", "completed": True, "api_calls": 1, "messages": history + read("new", "new.txt"),
    }
    entry = _run_single_child(0, "continue", child, _make_mock_parent())
    assert [row["input_summary"]["targets"]["path"] for row in entry["tool_trace"]] == ["previous.txt", "new.txt"]


def test_parallel_children_keep_separate_tool_traces(fake_llm, tmp_path):
    from agent.subagents.spawn import delegate_task
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import Text, ToolCall

    paths = [tmp_path / "left.txt", tmp_path / "right.txt"]
    for path in paths:
        path.write_text(path.name)
    both_read = threading.Barrier(2, timeout=15)

    def respond(request):
        messages = request["body"]["messages"]
        if any(m["role"] == "tool" for m in messages):
            # Neither child can finish before both have recorded their own call.
            both_read.wait()
            return Text("done")
        task = next(m["content"] for m in messages if m["role"] == "user")
        path = next(path for path in paths if path.name in task)
        return ToolCall("read_file", {"path": str(path)})

    fake_llm.reset(script=respond)
    parent = AIAgent(provider="custom", base_url=fake_llm.base_url, api_key="sk-fake-e2e", model="fake-model",
                     quiet_mode=True, platform="cli", skip_context_files=True, skip_memory=True)
    try:
        tasks = [{"goal": f"Read {path.name}"} for path in paths]
        results = json.loads(delegate_task(tasks=tasks, parent_agent=parent))["results"]
    finally:
        parent.close()
    for result, path in zip(results, paths, strict=True):
        assert result["status"] == "completed"
        assert [row["input_summary"]["targets"]["path"] for row in result["tool_trace"]] == [str(path)]


def test_a_shared_brief_is_one_cacheable_prefix_for_every_sibling():
    """Siblings given one context send it as the same leading bytes, as their own marked part on a marker route."""
    from agent.prompt_caching import apply_anthropic_cache_control
    from agent.subagents.progress import child_task_message

    brief = "Repo layout and rules: " + "x" * 2000
    one, two = (child_task_message(goal, brief) for goal in ("find the bug", "write the test"))

    def first_user_parts(content):
        planned = apply_anthropic_cache_control([{"role": "system", "content": "sys"}, {"role": "user", "content": content}])
        return planned[1]["content"]

    parts_one, parts_two = first_user_parts(one), first_user_parts(two)
    assert parts_one[0] == parts_two[0] and brief in parts_one[0]["text"] and "cache_control" in parts_one[0]
    assert parts_one[1]["text"].endswith("find the bug")
    assert first_user_parts(child_task_message("lone task", None))[0]["text"] == "lone task"


def test_a_steered_child_keeps_its_brief_through_a_second_compaction():
    """After a steer, compaction restates the steer as the in-flight turn; the brief must not go into the summary."""
    from unittest.mock import patch

    from agent.context_compressor import ContextCompressor
    from agent.prompt_builder import steer_user_row

    brief = "CONTEXT:\nRULE-IN-THE-MIDDLE " + "detail " * 300 + "\n\nTASK:\ncount the files"
    rounds = []
    for i in range(30):
        cid = f"c{i}"
        rounds += [{"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function",
                    "function": {"name": "terminal", "arguments": "{}"}}]},
                   {"role": "tool", "tool_call_id": cid, "content": "output " * 200}]
    from session_rules.turns import _CODEX_INCOMPLETE_NUDGE

    messages = [{"role": "system", "content": "sys"},
                {"role": "user", "content": brief, "message_uid": "brief-1"}] + rounds[:22]
    messages += [{"role": "user", "content": _CODEX_INCOMPLETE_NUDGE}] + rounds[22:24]
    messages += [{"role": "assistant", "content": "Still working"}] + rounds[24:26]

    with patch("agent.context_compressor.get_model_context_length", return_value=100000):
        child = ContextCompressor(model="test", quiet_mode=True, protect_first_n=3, protect_last_n=6)
    child.pin_task_turn = True
    child.tail_token_budget = 1
    with patch("agent.context_compressor.call_llm", side_effect=RuntimeError("no provider")):
        first = child.compress(messages)
        out = child.compress(first + [steer_user_row("also check the tests")] + rounds[26:])

    from session_rules.turns import _INFLIGHT_TASK_REPLAY_HEADER, _SUMMARY_END_MARKER

    assert child.compression_count == 2
    summary = next(i for i, row in enumerate(first) if _SUMMARY_END_MARKER in str(row.get("content")))
    reminder = first[-1]
    assert summary < len(first) - 1
    _, header, instruction = reminder["content"].partition(_INFLIGHT_TASK_REPLAY_HEADER)
    assert header and instruction.strip()
    assert reminder.get("display_kind") == "hidden"
    assert "last user message before the compaction summary" in instruction
    assert sum(str(row.get("content")).count(brief) for row in first) == 1
    for window in (first, out):
        assert window[1]["content"] == brief
        assert [i for i, row in enumerate(window) if row.get("message_uid") == "brief-1"] == [1]
    assert "also check the tests" in str(out)


def test_codex_siblings_share_the_session_header_the_backend_caches_under():
    from agent.chat_completion_helpers import _build_api_kwargs_for_mode
    from run_agent import AIAgent
    from agent.subagents.spawn import _build_child_agent

    route = {"provider": "openai-codex", "base_url": "https://chatgpt.com/backend-api/codex", "api_key": "fake",
             "api_mode": "codex_responses", "model": "gpt-5.4"}
    parent = AIAgent(**route, session_id="parent", quiet_mode=True, platform="cli", skip_memory=True)

    def request(agent):
        return _build_api_kwargs_for_mode(agent, [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}])

    children = [
        _build_child_agent(task_index=i, goal="g", context=f"context {i}", toolsets=None, model=None,
                           max_iterations=5, task_count=2, parent_agent=parent)
        for i in range(2)
    ]
    one, two = (request(child) for child in children)
    own = request(parent)
    # A child that lands on a slot-keyed route (xAI) after it was built goes back to its own scope.
    from agent.prompt_cache_scope import resolve_prompt_cache_scope
    children[0].provider, children[0].base_url = "xai", "https://api.x.ai/v1"
    isolated = resolve_prompt_cache_scope(children[0])
    for agent in (*children, parent):
        agent.close()

    assert children[0].session_id != children[1].session_id
    assert one["extra_headers"]["session_id"] == two["extra_headers"]["session_id"]
    assert one["prompt_cache_key"] == two["prompt_cache_key"]
    # The delegation tree gets its own scope; the parent keeps its physical session id.
    assert own["extra_headers"]["session_id"] == "parent" != one["extra_headers"]["session_id"]
    assert own["prompt_cache_key"] != one["prompt_cache_key"]
    assert isolated == children[0].session_id


@pytest.mark.parametrize("issuer", ["codex_backend", "other:https://api.openai.com/v1"])
@pytest.mark.parametrize("prefill", [[], [{"role": "user", "content": "Count vowels"},
                                 {"role": "assistant", "content": "Two"}],
                             [{"role": "user", "content": "Count vowels"},
                              {"role": "assistant", "content": "Two"},
                              {"role": "user", "content": "Example"}]], ids=["none", "pair", "merged"])
def test_native_checkpoint_keeps_child_contract_and_goal_after_newer_steer(issuer, prefill):
    import logging

    from agent.codex_responses_adapter import _chat_messages_to_responses_input
    from agent.delegation_context import delegated_child_context
    from agent.native_compaction import RETAINED_USER_MESSAGE_TOKEN_BUDGET, _approx_tokens
    from agent.subagents.output_schema import append_output_contract
    from agent.subagents.progress import child_task_message
    from agent.turn_request_assembly import assemble_api_request
    from run_agent import AIAgent

    goal = "Return the file count as JSON"
    schema = {"type": "integer"}
    context = append_output_contract("文" * RETAINED_USER_MESSAGE_TOKEN_BUDGET * 2, schema)
    brief = child_task_message(goal, context)
    cp = {"type": "compaction", "encrypted_content": "synthetic_checkpoint"}
    steer = "Include hidden files"

    def replay():
        messages = [
            {"role": "user", "content": brief},
            {"role": "assistant", "content": "Working"},
            {"role": "user", "content": steer},
            {"role": "assistant", "content": "Checking", "codex_reasoning_items": [cp]},
        ]
        codex = issuer == "codex_backend"
        agent = AIAgent(provider="openai-codex" if codex else "openai", model="gpt-5.4",
                        base_url="https://chatgpt.com/backend-api/codex" if codex else "https://api.openai.com/v1",
                        api_key="fake", api_mode="codex_responses", quiet_mode=True, skip_memory=True,
                        prefill_messages=prefill)
        try:
            agent._current_turn_timestamp = 1.0
            request = assemble_api_request(
                agent, messages=messages, current_turn_user_idx=2, _ext_prefetch_cache=None,
                _plugin_user_context=None, active_system_prompt="sys", pending_moa_prepared_request=None,
                request_logger=logging.getLogger(__name__),
            )
            items = _chat_messages_to_responses_input(
                request.api_messages, current_issuer_kind=issuer, native_compaction_eligible=True,
            )
        finally:
            agent.close()
        assert "_delegated_brief" not in str(items) and "_delegated_brief" not in str(messages)

        def user_text(item):
            content = item["content"]
            return content if isinstance(content, str) else content[0]["text"]

        assert items[0] == cp and user_text(items[2]) == steer
        text = user_text(items[1])
        assert _approx_tokens(text) + _approx_tokens(steer) <= RETAINED_USER_MESSAGE_TOKEN_BUDGET
        return text

    with delegated_child_context("child"):
        retained = replay()
    assert retained.endswith(goal) and append_output_contract(None, schema) in retained
    ordinary = replay()
    prefix = "Example\n\n" if prefill and prefill[-1]["role"] == "user" else ""
    assert ordinary and (prefix + brief).startswith(ordinary) and not ordinary.endswith(goal)
