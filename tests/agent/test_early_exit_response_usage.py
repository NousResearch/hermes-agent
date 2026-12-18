"""Refused, length-stopped and usage-less responses are billed: the real loop books each one once in
the session counters and state.db, while only a response whose output the transcript keeps may
become the context anchor."""

import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest
from openai.types.chat import ChatCompletion

from agent.usage_anchor import anchored_reading
from tests.agent.test_steer_stop_finalizer import SessionDB, _agent
from tests.fakes.fake_llm_provider import write_hermes_home

KEYS = ("api_call_count", "input_tokens", "output_tokens", "cache_read_tokens")
_CUT_ARGS = '{"path":"/wo'


def _usage(completion=5):
    return {"prompt_tokens": 4200, "completion_tokens": completion, "total_tokens": 4200 + completion,
            "prompt_tokens_details": {"cached_tokens": 4096}}


def _reply(i, step):
    msg, finish, usage = {"role": "assistant", "content": "Done."}, "stop", _usage()
    if step in ("cut", "cutbig", "missing"):
        finish = "length"
        msg = {"role": "assistant", "content": None, "tool_calls": [{"id": "call_a", "type": "function", "function": {
            "name": "read_file", "arguments": _CUT_ARGS}}]}
        usage = None if step == "missing" else _usage(1000 if step == "cutbig" else 5)
    elif step == "baretool":  # a complete tool call from a provider that omits usage
        finish, usage = "tool_calls", None
        msg = {"role": "assistant", "content": None, "tool_calls": [{"id": "call_b", "type": "function", "function": {
            "name": "read_file", "arguments": '{"path":"/work/example"}'}}]}
    elif step in ("refuse", "barerefuse"):
        finish, msg = "content_filter", {"role": "assistant", "content": ""}
    if step.startswith("bare"):  # barestop / barerefuse: a provider that omits usage
        usage = None
    return ChatCompletion(id=f"c{i}", model="test/model", created=100, object="chat.completion",
                          choices=[{"index": 0, "message": msg, "finish_reason": finish}], usage=usage)


@pytest.fixture
def run(tmp_path):
    db = SessionDB(tmp_path / "state.db")
    agent = _agent(db)
    agent.max_tokens = 1000
    agent.tools = [{"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}}}}}]
    seen = []

    def ledger():
        assert db._store.usage.flush_usage()
        with closing(sqlite3.connect(f"file:{tmp_path / 'state.db'}?mode=ro", uri=True)) as conn:
            row = conn.execute(f"select {', '.join(KEYS)} from sessions where id=?", (agent.session_id,)).fetchone()
        memory = (agent.session_api_calls, agent.session_input_tokens, agent.session_output_tokens,
                  agent.session_cache_read_tokens)
        assert tuple(v or 0 for v in row) == memory  # state.db agrees with the in-memory counters
        return memory

    def go(*turns):
        history = []
        with patch("agent.title_generator.maybe_auto_title", return_value=None):
            for stages in turns:
                stages = list(stages)

                def call(kw, stages=stages):
                    sent = [m for m in kw["messages"] if m.get("role") != "system"]
                    seen.append(anchored_reading(sent, agent._usage_anchor))
                    return _reply(len(seen) - 1, stages.pop(0))

                agent._interruptible_api_call = call
                agent._interruptible_streaming_api_call = lambda kw, on_first_delta=None, call=call: call(kw)
                history = agent.run_conversation("Task", conversation_history=history)["messages"]
                assert not stages
        return history

    yield agent, go, ledger, seen
    db.close()


def test_cut_tool_call_retry_books_both_calls_and_never_anchors_dropped_output(run):
    _, go, ledger, seen = run
    go(["cutbig", "stop"])
    assert ledger() == (2, 208, 1005, 8192)
    # The retry resends the same 4,200-token prompt: the dropped 1,000-token fragment is not context.
    assert seen[1] is None or seen[1][0] <= 4200


def test_repeated_cuts_are_each_booked_once(run):
    _, go, ledger, _ = run
    go(["cut", "cut", "stop"])
    assert ledger() == (3, 312, 15, 12288)


def test_usage_less_call_reaches_state_db(run):
    _, go, ledger, _ = run
    go(["missing", "stop"])
    assert ledger() == (2, 104, 5, 4096)


def test_refusal_is_booked_and_keeps_the_accepted_anchor(run):
    agent, go, ledger, _ = run
    history = go(["stop"], ["refuse"])
    assert ledger() == (2, 208, 10, 8192)
    # The refused turn is left out of the transcript; the previous accepted reading still prices it.
    assert anchored_reading(history, agent._usage_anchor) == (4205, "provider_usage")


def test_dropped_cut_never_triggers_compression_on_the_next_tool_round(run):
    agent, go, ledger, _ = run
    agent.compression_enabled = True
    agent.context_compressor.threshold_tokens = 4700  # real prompt 4,200 + dropped 1,000 output would cross it
    compress = []
    agent._compress_context = lambda messages, system, *a, **kw: (
        compress.append(kw.get("trigger")) or (messages, agent._cached_system_prompt))
    with patch("tools.calls.handle_function_call", return_value="OK"):
        go(["cutbig", "baretool", "stop"])
    assert compress == []
    assert ledger() == (3, 208, 1005, 8192)


@pytest.mark.parametrize("step", ["barestop", "barerefuse"])
def test_usage_less_voice_turn_is_booked_on_the_voice_route_without_renaming_the_session(
        run, tmp_path, monkeypatch, step):
    agent, go, ledger, _ = run
    voice = "http://127.0.0.1:9/voice/v1"
    monkeypatch.setenv("HERMES_HOME", str(write_hermes_home(tmp_path / ".hermes", "http://127.0.0.1:9/v1", extra_config=(
        f"auxiliary:\n  voice_chat:\n    provider: custom\n    base_url: {voice}\n    model: voice-model\n"
        f"    api_key: sk-fake-voice\ncustom_providers:\n  - name: voice\n    base_url: {voice}\n"
        "    models:\n      voice-model:\n        context_length: 128000\n"))))
    agent._voice_turn_pending = True
    go([step])
    assert ledger()[0] == 1
    with closing(sqlite3.connect(f"file:{tmp_path / 'state.db'}?mode=ro", uri=True)) as conn:
        model = conn.execute("select model from sessions where id=?", (agent.session_id,)).fetchone()[0]
        routes = conn.execute("select task, model, api_call_count from session_model_usage where session_id=?",
                              (agent.session_id,)).fetchall()
    # The call is attributed to the voice route; the session keeps its own model.
    assert (model, routes) == ("test/model", [("voice_chat", "voice-model", 1)])
