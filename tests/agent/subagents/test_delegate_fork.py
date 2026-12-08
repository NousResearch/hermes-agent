"""delegate_task ``fork: true``: the child starts from the parent's conversation and, on the parent's route,
sends the parent's exact prompt prefix (system prompt, tools[], transcript) so its first request reads the
parent's prompt cache.

The end-to-end cases run a real parent ``AIAgent`` turn against a loopback provider: the parent's model calls
``read_file`` and ``delegate_task(fork=true)`` in one assistant turn, the real tool loop dispatches them, and the
forked child runs through the real spawn path. Only the model is scripted.
"""

import itertools
import json
import os
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agent.subagents.child_run import _SchemaOutcome, _build_result_entry
from agent.subagents.spawn import _build_child_agent
from tests.tools.test_delegate import _make_mock_parent

_FORK_MARK = "[Forked subagent]"
_PARENT_ASK = "Read notes.txt, then fork a worker to report the codeword."


def _is_child(body):
    """The forked child's requests: its directive (the fork notice) is one of its user turns."""
    return any(m.get("role") == "user" and _FORK_MARK in json.dumps(m.get("content")) for m in body["messages"])


@contextmanager
def _session(responder, *, extra_config="", joined=True):
    """A real parent on a loopback provider; ``joined`` runs delegations inside the tool call (as an inline
    gateway session does) so the tool result carries each child's result entry."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
    from tests.fakes.fake_llm_provider import FakeLLMServer, write_hermes_home

    home = Path(os.environ["HERMES_HOME"])
    (home / "notes.txt").write_text("codeword AZURE\n")
    with FakeLLMServer(lambda record: responder(record["body"], home)) as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW + extra_config)
        db = open_persistence(profile_scope(home=home))
        parent = AIAgent(provider="custom", base_url=srv.base_url, api_key="sk-fake-e2e", model="fake-model",
                         session_db=db, persistence=db, session_id="parent", quiet_mode=True, platform="cli")
        with patch("tools.delegate_task_tool.session_joins_delegation", return_value=joined):
            try:
                yield parent, srv, db
            finally:
                parent.close()


def _parent_forks(body, home, *, child=None, task=None):
    """Parent turn 1: a sibling read_file and a forked delegation in ONE assistant message; turn 2: done."""
    from tests.fakes.fake_llm_provider import Text, ToolCall

    if _is_child(body):
        return child(body) if child else Text("AZURE", cached_tokens=90)
    if body["messages"][-1]["role"] == "user":
        return ToolCall("read_file", {"path": str(home / "notes.txt")}, parallel=[
            ("delegate_task", {"tasks": [task or {"goal": "Report the codeword from notes.txt", "fork": True}]})])
    return Text("parent done")


def _delegate_result(out):
    row = next(m for m in out["messages"] if m.get("role") == "tool" and m.get("name") == "delegate_task")
    return json.loads(row["content"])


def test_forked_child_request_starts_with_the_parents_exact_prefix_and_closes_every_call():
    with _session(_parent_forks) as (parent, srv, _db):
        out = parent.run_conversation(_PARENT_ASK)
        requests = srv.main_requests()
    parent_first, parent_next = (r for r in requests if not _is_child(r))
    child_first = next(r for r in requests if _is_child(r))

    # Byte-level prefix: system prompt, tools[] (content and order) and the parent's whole last request.
    assert child_first["messages"][0] == parent_first["messages"][0]
    assert json.dumps(child_first["tools"]) == json.dumps(parent_first["tools"])
    prefix = parent_first["messages"]
    assert child_first["messages"][:len(prefix)] == prefix
    # The triggering assistant turn goes out exactly as the parent's own next request sends it.
    turn = child_first["messages"][len(prefix)]
    assert turn == parent_next["messages"][len(prefix)]
    assert [tc["function"]["name"] for tc in turn["tool_calls"]] == ["read_file", "delegate_task"]

    # Every call of that turn is closed by a tool row, in call order, before the child's one directive.
    closing = child_first["messages"][len(prefix) + 1:]
    assert [m["role"] for m in closing] == ["tool", "tool", "user"]
    assert [m["tool_call_id"] for m in closing[:2]] == [tc["id"] for tc in turn["tool_calls"]]
    assert "AZURE" in closing[0]["content"]  # the sibling had finished: its real result is kept
    assert closing[1]["content"].startswith("Forked: this delegation was handed to the subagent")
    directive = closing[2]["content"]
    assert "do not delegate further" in directive and directive.endswith("Report the codeword from notes.txt")
    assert "WORKSPACE PATH" in directive or "focused subagent" in directive

    entry = _delegate_result(out)["results"][0]
    assert entry["status"] == "completed" and entry["summary"] == "AZURE"
    assert (entry["forked"], entry["fork_prefix"]) == (True, "shared")
    assert entry["fork_first_call_tokens"]["cache_read"] == 90
    assert entry["tool_trace"] == []  # the parent's calls in the copied prefix are not the child's work


def test_a_sibling_still_running_is_closed_as_not_available():
    """A parallel round: the sibling has no result yet when the parent forks, so the copy records it as not run."""
    from agent.subagents.fork import parent_snapshot

    parent = _make_mock_parent()
    parent._cached_system_prompt, parent._cached_system_prompt_static, parent.ephemeral_system_prompt = "SYS", None, None
    parent.tools = []
    calls = [{"id": "r1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
             {"id": "d1", "type": "function", "function": {"name": "delegate_task", "arguments": "{}"}},
             {"id": "w1", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}]
    live = [{"role": "user", "content": "go", "_db_persisted": True, "_row_id": 7, "message_uid": "u1"},
            {"role": "assistant", "content": "", "tool_calls": calls, "_db_persisted": True}]
    parent._session_messages = live
    snap = parent_snapshot(parent)

    assert snap.tool_call_ids == ("r1", "d1", "w1")
    assert [(m["tool_call_id"], m["content"].split(":")[0]) for m in snap.messages[2:]] == [
        ("r1", "Not available"), ("d1", "Forked"), ("w1", "Not available")]
    # The parent's durable-row bookkeeping does not ride into the child's store; the live rows are untouched.
    assert snap.messages[0] == {"role": "user", "content": "go"}
    assert live[0]["_row_id"] == 7 and len(live) == 2 and live[1]["tool_calls"] is calls


def _child_calls_restricted_tools(body):
    from tests.fakes.fake_llm_provider import Text, ToolCall

    if body["messages"][-1]["role"] == "user":
        return ToolCall("clarify", {"questions": [{"question": "which file?"}]}, parallel=[
            ("memory", {"action": "add", "target": "memory", "content": "x"}),
            ("delegate_task", {"tasks": [{"goal": "recurse into another worker"}]})])
    return Text("AZURE")


def test_restricted_tools_stay_advertised_and_are_refused_when_called():
    with _session(lambda body, home: _parent_forks(body, home, child=_child_calls_restricted_tools)) as (parent, srv, _db):
        out = parent.run_conversation(_PARENT_ASK)
        child_requests = [r for r in srv.main_requests() if _is_child(r)]

    first, second = child_requests
    advertised = [t["function"]["name"] for t in first["tools"]]
    assert {"clarify", "memory", "delegate_task"} <= set(advertised)
    assert [t["function"]["name"] for t in second["tools"]] == advertised  # still the parent's list on turn 2
    results = {m["tool_call_id"]: m["content"] for m in second["messages"] if m["role"] == "tool"}
    calls = {tc["id"]: tc["function"]["name"] for tc in second["messages"][-4]["tool_calls"]}
    refused = {calls[cid]: text for cid, text in results.items() if cid in calls}
    assert set(refused) == {"clarify", "memory", "delegate_task"}
    for name, text in refused.items():
        assert f"Tool '{name}' is not available to this forked subagent" in text
    assert "may not delegate" in refused["delegate_task"]
    assert "These tools are listed above but refused here" in first["messages"][-1]["content"]
    assert _delegate_result(out)["results"][0]["summary"] == "AZURE"


def test_child_compaction_never_touches_the_parent_transcript_or_its_rows():
    from tests.fakes.fake_llm_provider import Text, ToolCall
    from tests.fixtures.storage_read import conversation

    def child(body):
        reads = sum(1 for m in body["messages"] if m.get("role") == "tool") - 2
        if reads < 10:
            return ToolCall("read_file", {"path": str(Path(os.environ["HERMES_HOME"]) / "big.txt"), "offset": 1 + reads})
        return Text("AZURE")

    (Path(os.environ["HERMES_HOME"]) / "big.txt").write_text("filler line for the transcript\n" * 400)
    config = "compression:\n  threshold_tokens: 16000\n"
    with _session(lambda body, home: _parent_forks(body, home, child=child), extra_config=config) as (parent, srv, db):
        srv.prompt_tokens_fn = lambda body: len(json.dumps(body["messages"])) // 4
        out = parent.run_conversation(_PARENT_ASK)
        entry = _delegate_result(out)["results"][0]
        child_requests = [r for r in srv.main_requests() if _is_child(r)]
        parent_rows = conversation(db, "parent")

    sizes = [len(r["messages"]) for r in child_requests]
    assert any(b < a for a, b in itertools.pairwise(sizes)), f"the child was expected to compact: {sizes}"
    # The parent's live transcript is its own turn only, and its stored rows match it one for one.
    roles = [m["role"] for m in out["messages"]]
    assert roles == ["user", "assistant", "tool", "tool", "assistant"]
    assert [r["role"] for r in parent_rows] == roles
    assert all(_FORK_MARK not in json.dumps(r.get("content")) for r in parent_rows)
    assert entry["status"] == "completed" and entry["summary"] == "AZURE"


def test_continue_on_a_finished_fork_resends_the_parent_prefix():
    from agent.subagents.spawn import delegate_task
    from tests.fakes.fake_llm_provider import Text

    def responder(body, home):
        if _is_child(body) and body["messages"][-1].get("content") == "And the second word?":
            return Text("NONE")
        return _parent_forks(body, home)

    with _session(responder) as (parent, srv, _db):
        out = parent.run_conversation(_PARENT_ASK)
        sid = _delegate_result(out)["results"][0]["subagent_id"]
        first_child = next(r for r in srv.main_requests() if _is_child(r))
        result = json.loads(delegate_task(action="continue", subagent_id=sid, message="And the second word?",
                                          parent_agent=parent))
        again = srv.main_requests()[-1]

    assert result["results"][0]["summary"] == "NONE"
    assert again["messages"][0] == first_child["messages"][0]
    assert again["tools"] == first_child["tools"]
    # The child's own saved transcript holds the forked prefix, so the follow-up replays it verbatim.
    assert again["messages"][:len(first_child["messages"])] == first_child["messages"]
    assert again["messages"][-1] == {"role": "user", "content": "And the second word?"}


def test_allow_fork_false_runs_a_blank_child_and_says_why():
    with _session(_parent_forks, extra_config="delegation:\n  allow_fork: false\n") as (parent, srv, _db):
        out = parent.run_conversation(_PARENT_ASK)
        parent_first = srv.main_requests()[0]
        child = next(r for r in srv.main_requests()[1:] if r["messages"][-1]["role"] == "user"
                     and "notes.txt" in json.dumps(r["messages"][-1]) and len(r["messages"]) == 2)

    task = next(t for t in parent_first["tools"] if t["function"]["name"] == "delegate_task")
    assert "fork" not in task["function"]["parameters"]["properties"]["tasks"]["items"]["properties"]
    assert child["messages"][0] != parent_first["messages"][0]
    entry = _delegate_result(out)["results"][0]
    assert (entry["forked"], entry["fork_fallback"]) == (False, "disabled")


def test_a_fork_outside_a_model_turn_falls_back_to_a_blank_child():
    from agent.subagents.fork import plan_fork

    parent = _make_mock_parent()
    parent._session_messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    child = MagicMock()
    state = plan_fork(child, parent, "INSTRUCTIONS", leaf=True)
    assert state.report() == {"forked": False, "fork_fallback": "no_parent_turn"}
    assert state.history is None


@pytest.mark.parametrize(("parent_tokens", "trigger", "fork_ran"), [
    (100_000, 400_000, True),  # under both limits
    (130_000, 400_000, False),  # over the absolute 128K cap
    (60_000, 100_000, False),  # over half the child's compaction trigger
])
def test_a_large_parent_prefix_runs_the_child_blank(parent_tokens, trigger, fork_ran):
    from agent.subagents.fork import plan_fork

    parent = _forkable_parent()
    parent.context_compressor.last_prompt_tokens = parent_tokens
    child = MagicMock()
    child.context_compressor.threshold_tokens = trigger
    state = plan_fork(child, parent, "INSTRUCTIONS", leaf=True)
    assert (state.fallback is None) is fork_ran
    if not fork_ran:
        assert state.report() == {"forked": False, "fork_fallback": "prefix_too_large"} and state.history is None


def _forkable_parent():
    parent = _make_mock_parent()
    parent._cached_system_prompt, parent._cached_system_prompt_static = "PARENT SYSTEM", "PARENT"
    parent.ephemeral_system_prompt, parent.reasoning_config = None, {"effort": "medium"}
    parent.tools = [{"type": "function", "function": {"name": n, "parameters": {"type": "object"}}}
                    for n in ("delegate_task", "read_file", "memory")]
    call = {"id": "d1", "type": "function", "function": {"name": "delegate_task", "arguments": "{}"}}
    parent._session_messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": [call]}]
    return parent


@pytest.mark.parametrize("routed", [False, True])
def test_only_a_fork_on_the_parents_route_adopts_its_prefix(routed):
    parent = _forkable_parent()
    child = MagicMock()
    for attr in ("model", "provider", "base_url", "api_mode", "reasoning_config"):
        setattr(child, attr, getattr(parent, attr))
    child.model = "other/model" if routed else parent.model
    child._cached_system_prompt, child.ephemeral_system_prompt, child._delegate_profile_home = None, "CHILD PROMPT", None
    child.tools, child.valid_tool_names = [parent.tools[1]], {"read_file"}
    with patch("run_agent.AIAgent", return_value=child):
        _build_child_agent(task_index=0, goal="g", context=None, toolsets=None, model="test-model", max_iterations=5,
                           parent_agent=parent, task_count=1, fork=True)

    report = child._delegate_fork.report()
    assert report["forked"] is True and child._delegate_fork.history[-1]["tool_call_id"] == "d1"
    if routed:  # the conversation still comes along; the system prompt stays the child's own
        assert report["fork_prefix"] == "route_mismatch"
        assert (child._cached_system_prompt, child.ephemeral_system_prompt) == (None, "CHILD PROMPT")
        assert child._delegate_resume["fork"] == {}  # still a fork when continued: its task turn stays unpinned
        return
    assert report["fork_prefix"] == "shared"
    assert (child._cached_system_prompt, child._cached_system_prompt_static) == ("PARENT SYSTEM", "PARENT")
    assert child.ephemeral_system_prompt is None and child.tools == parent.tools
    assert child.valid_tool_names == {"delegate_task", "read_file", "memory"}
    assert set(child._fork_tool_refusals) == {"delegate_task", "memory"}
    assert child.context_compressor.pin_task_turn is False


def test_a_continued_fork_off_the_parents_route_keeps_its_task_turn_unpinned():
    from agent.subagents.fork import repin_continued_child

    parent, child = _forkable_parent(), MagicMock()
    child.context_compressor.pin_task_turn, child._delegate_resume = True, {}
    repin_continued_child(child, parent, {})
    assert child.context_compressor.pin_task_turn is False
    assert child._delegate_resume["fork"] == {}  # and the next continue knows it too
    assert child._cached_system_prompt != "PARENT SYSTEM"


def test_the_prefix_gate_neither_holds_nor_follows_a_shared_prefix_fork():
    from agent.subagents.fork import ForkState
    from agent.subagents.prefix_gate import PrefixCacheGate

    def child(forked):
        c = MagicMock(provider="p", base_url="u", model="m", api_mode="chat_completions", _use_prompt_caching=True)
        c._delegate_fork = ForkState(history=[], prefix="shared") if forked else None
        return c

    blank_leader, fork_sibling, blank_sibling = child(False), child(True), child(False)
    gate = PrefixCacheGate.for_children([(0, {}, blank_leader), (1, {}, fork_sibling), (2, {}, blank_sibling)], 5.0)
    assert gate is not None and not gate.follows(fork_sibling) and gate.follows(blank_sibling)
    assert PrefixCacheGate.for_children([(0, {}, child(True)), (1, {}, blank_sibling)], 5.0) is None


def test_inherited_prefix_is_excluded_from_the_childs_tool_trace():
    from agent.subagents.fork import ForkState

    history = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "p1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "p1", "content": "x"}]
    child = MagicMock()
    child._delegate_fork = ForkState(history=history, prefix="shared")
    own = {"id": "k1", "type": "function", "function": {"name": "search_files", "arguments": "{}"}}
    result = {"final_response": "done", "completed": True, "messages": history + [
        {"role": "user", "content": "task"}, {"role": "assistant", "content": "", "tool_calls": [own]},
        {"role": "tool", "tool_call_id": "k1", "content": "[]"}, {"role": "assistant", "content": "done"}]}
    entry = _build_result_entry(child, result, 0, 1.0, _SchemaOutcome(None, None, [], 0))
    assert [t["tool"] for t in entry["tool_trace"]] == ["search_files"]
    assert entry["forked"] is True and entry["fork_prefix"] == "shared"


def _wire_request(agent, messages, user_idx):
    """The provider payload the turn loop's request phases build for ``messages`` (no network)."""
    import time

    from agent.turn_api_request import build_request_payload
    from agent.turn_context import _PER_TURN_RESET_STATE
    from agent.turn_request_assembly import assemble_api_request

    for name, value in _PER_TURN_RESET_STATE:
        setattr(agent, name, value)
    agent._current_turn_timestamp, agent._disable_streaming = time.time(), True
    agent._current_turn_id = agent._current_task_id = agent._current_api_request_id = "probe"
    assembled = assemble_api_request(
        agent, messages=messages, current_turn_user_idx=user_idx, _ext_prefetch_cache=None, _plugin_user_context=None,
        moa_config=None, active_system_prompt=agent._cached_system_prompt, original_user_message=None,
        pending_moa_prepared_request=None, request_logger=MagicMock(),
    )
    return build_request_payload(
        agent, api_messages=assembled.api_messages, _moa_prepared_request=None, tools_for_api=assembled.tools_for_api,
        system_message=None, api_call_count=1, api_request_id="probe", effective_task_id="probe", turn_id="probe",
    ).api_kwargs


def _without_markers(value):
    """Rows with their rolling cache breakpoints removed; a marked string row is sent as one text block, which
    is the same content as the bare string."""
    if isinstance(value, dict):
        if isinstance(value.get("content"), str):
            value = {**value, "content": [{"type": "text", "text": value["content"]}]}
        return {k: _without_markers(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_without_markers(v) for v in value]
    return value


@pytest.mark.parametrize("route", [
    {"provider": "anthropic", "base_url": "https://api.anthropic.com", "api_mode": "anthropic_messages",
     "model": "claude-sonnet-4-5"},
    {"provider": "openai-codex", "base_url": "https://chatgpt.com/backend-api/codex", "api_mode": "codex_responses",
     "model": "gpt-5.4"},
])
def test_fork_prefix_matches_on_the_messages_and_responses_wires(route):
    """The child's payload carries the parent's system blocks (with their cache breakpoints) and tools[]
    byte for byte. Message breakpoints roll with the tail on every request, the parent's own next one
    included, so the prefix rows are compared without them."""
    from run_agent import AIAgent

    parent = AIAgent(**route, api_key="fake", session_id="parent", quiet_mode=True, platform="cli", skip_memory=True)
    user = {"role": "user", "content": "Read notes.txt, then fork a worker."}
    call = {"id": "call_d1", "type": "function", "function": {"name": "delegate_task", "arguments": '{"tasks": []}'}}
    parent._cached_system_prompt = parent._build_system_prompt(None)
    parent_request = _wire_request(parent, [user], 0)
    parent._session_messages = [user, {"role": "assistant", "content": "", "tool_calls": [call]}]

    child = _build_child_agent(task_index=0, goal="Report the codeword", context=None, toolsets=None, model=None,
                               max_iterations=5, task_count=1, parent_agent=parent, fork=True)
    assert child._delegate_fork.prefix == "shared"
    from agent.subagents.fork import fork_turn
    history, directive = fork_turn(child, "Report the codeword")
    child_request = _wire_request(child, [*history, {"role": "user", "content": directive}], len(history))

    system_key = "system" if "system" in parent_request else "instructions"
    assert json.dumps(child_request[system_key]) == json.dumps(parent_request[system_key])
    assert json.dumps(child_request["tools"]) == json.dumps(parent_request["tools"])
    # The cache-routing key (Responses prompt_cache_key) is the parent's, not the children's shared one.
    assert child_request.get("prompt_cache_key") == parent_request.get("prompt_cache_key")
    rows = "messages" if "messages" in parent_request else "input"
    shared = len(parent_request[rows])
    assert _without_markers(child_request[rows][:shared]) == _without_markers(parent_request[rows])
    child.close()
    parent.close()


def test_a_single_goal_call_that_sets_fork_keeps_the_flag():
    from tools.delegate_task_tool import _model_tasks

    assert _model_tasks({"goal": "g", "context": "c", "fork": "true"}) == [{"goal": "g", "context": "c", "fork": "true"}]
    assert _model_tasks({"goal": "g"}) is None  # no fork: the legacy shape is left to the normal path
    assert _model_tasks({"tasks": [{"goal": "t", "fork": True}], "goal": "g", "fork": False}) == [{"goal": "t", "fork": True}]
