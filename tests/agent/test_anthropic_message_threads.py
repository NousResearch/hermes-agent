"""Anthropic message threads on the native Messages path (#148119): opt-in config, create then
continue with only the new messages, a new thread on any binding change or history rewrite, and
graceful fallback to full requests on thread errors."""

import copy
from types import SimpleNamespace

import pytest

from agent.anthropic_message_threads import (
    MESSAGE_THREADS_BETA,
    MessageThreadState,
    send_agent_request,
    send_threaded,
)

SYSTEM = [{"type": "text", "text": "You are Hermes.", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
TOOLS = [{"name": "terminal", "description": "run", "input_schema": {"type": "object"}}]
BASE_BETAS = ["interleaved-thinking-2025-05-14"]


class ThreadError(Exception):
    """Shape of an ``anthropic.APIStatusError`` carrying a thread ``error_code``."""

    def __init__(self, status, code=None, message="thread error"):
        super().__init__(message)
        self.status_code = status
        details = {"error_code": code} if code else {}
        self.body = {"type": "error", "error": {"type": "invalid_request_error", "message": message, "details": details}}


def reply(message_id, *, tool_id=None, stop_reason=None):
    content = [SimpleNamespace(type="text", text="ok")]
    if tool_id:
        content.append(SimpleNamespace(type="tool_use", id=tool_id, name="terminal", input={}))
    return SimpleNamespace(id=message_id, content=content,
                           stop_reason=stop_reason or ("tool_use" if tool_id else "end_turn"))


def assistant(tool_id, *, thinking=False):
    blocks = [{"type": "thinking", "thinking": "hmm", "signature": "sig"}] if thinking else []
    blocks += [{"type": "text", "text": "ok"}, {"type": "tool_use", "id": tool_id, "name": "terminal", "input": {}}]
    return {"role": "assistant", "content": blocks}


def tool_result(tool_id):
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": "done"}]}


def marked(message):
    """Hermes's rolling breakpoint on a message's last block."""
    message = copy.deepcopy(message)
    if isinstance(message["content"], str):
        message["content"] = [{"type": "text", "text": message["content"]}]
    message["content"][-1]["cache_control"] = {"type": "ephemeral", "ttl": "1h"}
    return message


def full_request(messages, **overrides):
    kwargs = {"model": "claude-opus-5-5", "max_tokens": 4096, "system": SYSTEM, "tools": TOOLS,
              "thinking": {"type": "adaptive"}, "messages": messages}
    kwargs.update(overrides)
    return kwargs


class Wire:
    """Records every request that went out and answers from a script."""

    def __init__(self, *outcomes):
        self.sent = []
        self.outcomes = list(outcomes)

    def __call__(self, kwargs):
        self.sent.append(copy.deepcopy(kwargs))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def thread_of(kwargs):
    return (kwargs.get("extra_body") or {}).get("thread")


def send(state, kwargs, wire, credential="pool:a"):
    return send_threaded(state, kwargs, wire, credential=credential, base_betas=BASE_BETAS)


USER1 = {"role": "user", "content": "list the files"}
TURN1 = [marked(USER1)]
TURN2 = [USER1, assistant("t1"), marked(tool_result("t1"))]
TURN3 = [USER1, assistant("t1"), tool_result("t1"), assistant("t2"), marked(tool_result("t2"))]


def two_turns(state, wire, *, second=TURN2, credential="pool:a", **overrides):
    send(state, full_request(TURN1, **overrides), wire)
    return send(state, full_request(second, **overrides), wire, credential=credential)


def test_first_request_creates_and_next_sends_only_new_messages():
    state, wire = MessageThreadState(enabled=True), Wire(reply("msg_1", tool_id="t1"), reply("msg_2"))
    assert two_turns(state, wire).id == "msg_2"

    create, cont = wire.sent
    assert thread_of(create) == {"type": "create"}
    assert create["system"] == SYSTEM and create["tools"] == TOOLS
    assert [m["role"] for m in create["messages"]] == ["user"]
    assert MESSAGE_THREADS_BETA in create["extra_headers"]["anthropic-beta"].split(",")
    assert BASE_BETAS[0] in create["extra_headers"]["anthropic-beta"]

    assert thread_of(cont) == {"type": "continue", "previous_message_id": "msg_1"}
    assert "system" not in cont and "tools" not in cont
    assert cont["messages"] == [tool_result("t1")]  # only the new message, breakpoint dropped
    assert cont["thinking"] == create["thinking"] and cont["model"] == create["model"]
    assert cont["extra_headers"] == create["extra_headers"]


def test_thread_caches_with_a_fixed_top_level_marker_instead_of_rolling_message_breakpoints():
    state, wire = MessageThreadState(enabled=True), Wire(reply("msg_1", tool_id="t1"), reply("msg_2"))
    two_turns(state, wire)
    for request in wire.sent:
        assert request["extra_body"]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
        assert all("cache_control" not in str(m) for m in request["messages"])


def test_continues_across_moving_breakpoints_and_dropped_replayed_thinking():
    state = MessageThreadState(enabled=True)
    wire = Wire(reply("msg_1", tool_id="t1"), reply("msg_2", tool_id="t2"), reply("msg_3"))
    send(state, full_request(TURN1), wire)
    send(state, full_request([USER1, assistant("t1", thinking=True), marked(tool_result("t1"))]), wire)
    # Next turn: the breakpoint moved on and the older reply's thinking is no longer replayed.
    send(state, full_request(TURN3), wire)
    assert thread_of(wire.sent[2]) == {"type": "continue", "previous_message_id": "msg_2"}
    assert wire.sent[2]["messages"] == [tool_result("t2")]


@pytest.mark.parametrize("change", [
    pytest.param({"credential": "pool:b"}, id="credential-pool-rotation"),
    pytest.param({"model": "claude-sonnet-5-5"}, id="model-switch"),
    pytest.param({"system": [{"type": "text", "text": "new prompt"}]}, id="system-prompt-change"),
    pytest.param({"tools": TOOLS + [{"name": "web", "input_schema": {"type": "object"}}]}, id="toolset-change"),
    pytest.param({"output_config": {"effort": "high"}}, id="effort-change"),
])
def test_a_binding_change_starts_a_new_thread(change):
    state, wire = MessageThreadState(enabled=True), Wire(reply("msg_1", tool_id="t1"), reply("msg_2"))
    credential = change.pop("credential", "pool:a")
    send(state, full_request(TURN1), wire)
    send(state, full_request(TURN2, **change), wire, credential=credential)
    second = wire.sent[1]
    assert thread_of(second) == {"type": "create"}
    assert len(second["messages"]) == 3 and "system" in second


def test_context_compression_starts_a_new_thread_from_the_compacted_history():
    state = MessageThreadState(enabled=True)
    wire = Wire(reply("msg_1", tool_id="t1"), reply("msg_2", tool_id="t2"), reply("msg_3"))
    send(state, full_request(TURN1), wire)
    send(state, full_request(TURN2), wire)
    summary = {"role": "user", "content": "[Summary of earlier turns] listed the files"}
    send(state, full_request([summary, assistant("t2"), tool_result("t2")]), wire)
    assert thread_of(wire.sent[2]) == {"type": "create"}
    assert wire.sent[2]["messages"][0]["content"] == summary["content"]


def test_a_rewritten_reply_is_not_continued():
    state, wire = MessageThreadState(enabled=True), Wire(reply("msg_1", tool_id="t1"), reply("msg_2"))
    # Hermes dropped the tool call it received (e.g. failed validation): the thread holds a different reply.
    two_turns(state, wire, second=[USER1, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "go"}])
    assert thread_of(wire.sent[1]) == {"type": "create"}


@pytest.mark.parametrize("first", [
    pytest.param(reply("msg_1", stop_reason="refusal"), id="refusal"),
    pytest.param(reply("msg_1", tool_id="t1", stop_reason="max_tokens"), id="tool-call-cut-by-max-tokens"),
    pytest.param(None, id="interrupted"),
])
def test_a_reply_the_thread_cannot_continue_from_starts_a_new_thread(first):
    state, wire = MessageThreadState(enabled=True), Wire(first, reply("msg_2"))
    two_turns(state, wire)
    assert thread_of(wire.sent[1]) == {"type": "create"}


@pytest.mark.parametrize("code", ["thread_not_found", "thread_already_continued", "thread_continue_in_flight"])
def test_a_lost_thread_is_replayed_in_full_within_the_same_call(code):
    status = 404 if code == "thread_not_found" else 400
    state = MessageThreadState(enabled=True)
    wire = Wire(reply("msg_1", tool_id="t1"), ThreadError(status, code), reply("msg_2", tool_id="t2"), reply("msg_3"))
    assert two_turns(state, wire).id == "msg_2"
    replay = wire.sent[2]
    assert thread_of(replay) == {"type": "create"}
    assert len(replay["messages"]) == 3 and replay["system"] == SYSTEM
    send(state, full_request(TURN3), wire)  # the replayed thread is continued afterwards
    assert thread_of(wire.sent[3]) == {"type": "continue", "previous_message_id": "msg_2"}


@pytest.mark.parametrize("error", [
    pytest.param(ThreadError(400, "thread_unsupported_request"), id="unsupported-request"),
    pytest.param(ThreadError(400, message=f"capability_rejected: beta_header:{MESSAGE_THREADS_BETA}"),
                 id="beta-header-rejected"),
])
def test_a_request_the_api_cannot_thread_falls_back_to_full_requests_for_the_session(error):
    state = MessageThreadState(enabled=True)
    wire = Wire(error, reply("msg_1", tool_id="t1"), reply("msg_2"))
    two_turns(state, wire)
    unthreaded_first, unthreaded_second = wire.sent[1:]
    assert unthreaded_first == full_request(TURN1)  # the request exactly as Hermes built it
    assert unthreaded_second == full_request(TURN2)
    assert not state.active


def test_a_thread_lost_again_right_after_a_replay_goes_unthreaded():
    state = MessageThreadState(enabled=True)
    wire = Wire(reply("msg_1", tool_id="t1"), ThreadError(404, "thread_not_found"), reply("msg_2", tool_id="t2"),
                ThreadError(404, "thread_not_found"), reply("msg_3"))
    two_turns(state, wire)
    send(state, full_request(TURN3), wire)
    assert wire.sent[-1] == full_request(TURN3)
    assert not state.active


def test_other_errors_reach_the_caller_unchanged():
    state = MessageThreadState(enabled=True)
    overloaded = ThreadError(529, message="overloaded")
    wire = Wire(overloaded)
    with pytest.raises(ThreadError) as raised:
        send(state, full_request(TURN1), wire)
    assert raised.value is overloaded and len(wire.sent) == 1


# ── agent integration: config and route gates (real config loading in a temp HERMES_HOME) ──


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def native_agent(base_url=None):
    return SimpleNamespace(api_mode="anthropic_messages", provider="anthropic", _anthropic_base_url=base_url,
                           _anthropic_api_key="sk-ant-api03-test", _credential_pool_entry_id=None,
                           _is_anthropic_oauth=False, _oauth_1m_beta_disabled=False, log_prefix="")


def test_threads_are_off_by_default(hermes_home):
    wire = Wire(reply("msg_1"))
    send_agent_request(native_agent(), full_request(TURN1), wire)
    assert wire.sent == [full_request(TURN1)]


def test_opting_in_threads_native_anthropic_requests(hermes_home):
    (hermes_home / "config.yaml").write_text("anthropic:\n  message_threads: auto\n", encoding="utf-8")
    agent, wire = native_agent(), Wire(reply("msg_1", tool_id="t1"), reply("msg_2"))
    send_agent_request(agent, full_request(TURN1), wire)
    send_agent_request(agent, full_request(TURN2), wire)
    assert thread_of(wire.sent[0]) == {"type": "create"}
    assert thread_of(wire.sent[1]) == {"type": "continue", "previous_message_id": "msg_1"}


def test_anthropic_compatible_endpoints_are_never_threaded(hermes_home):
    (hermes_home / "config.yaml").write_text("anthropic:\n  message_threads: auto\n", encoding="utf-8")
    wire = Wire(reply("msg_1"))
    send_agent_request(native_agent("https://api.minimax.io/anthropic"), full_request(TURN1), wire)
    assert wire.sent == [full_request(TURN1)]
