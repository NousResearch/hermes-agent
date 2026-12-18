"""Refused, length-stopped and usage-less responses are billed: the real loop books each one once in
the session counters and state.db, while only a response whose output the transcript keeps may
become the context anchor."""

import sqlite3
from contextlib import closing
from unittest.mock import patch

import pytest
from openai.types.chat import ChatCompletion

from agent.model_metadata import estimate_messages_tokens_rough
from agent.turn_final_response import _MERGED_PRIOR_CONTEXT_HEADER
from agent.usage_anchor import anchored_reading, persisted_anchor_tokens, restore_usage_anchor
from tests.agent.test_steer_stop_finalizer import SessionDB, _agent
from tests.fakes.fake_llm_provider import write_hermes_home

KEYS = ("api_call_count", "input_tokens", "output_tokens", "cache_read_tokens")
_CUT_ARGS = '{"path":"/wo'


def _usage(completion=5):
    return {"prompt_tokens": 4200, "completion_tokens": completion, "total_tokens": 4200 + completion,
            "prompt_tokens_details": {"cached_tokens": 4096}}


def _call(call_id, arguments):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": call_id, "type": "function", "function": {
        "name": "read_file", "arguments": arguments}}]}


def _text(content):
    return {"role": "assistant", "content": content}


_ECHO = _text(_MERGED_PRIOR_CONTEXT_HEADER + "test")  # a compaction handoff echo: discarded for a retry
# step (``bare`` prefix: a provider that omits usage) -> (message, finish_reason, completion tokens)
_STEPS = {
    "stop": (_text("Done."), "stop", 5),
    "cut": (_call("call_a", _CUT_ARGS), "length", 5),
    "cutbig": (_call("call_a", _CUT_ARGS), "length", 1000),
    "missing": (_call("call_a", _CUT_ARGS), "length", None),
    "baretool": (_call("call_b", '{"path":"/work/example"}'), "tool_calls", None),  # complete call
    "refuse": (_text(""), "content_filter", 5),
    "think": (_text("<think>internal</think>"), "stop", 1000),  # reasoning-only: discarded for a retry
    "echo": (_ECHO, "stop", 1000),
    "barelong": (_text(" ".join(str(n) for n in range(2000))), "stop", None),  # accepted answer
}


def _reply(i, step):
    msg, finish, completion = _STEPS.get(step) or _STEPS[step.removeprefix("bare")]
    usage = None if step.startswith("bare") or completion is None else _usage(completion)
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


@pytest.mark.parametrize("stages", [["think", "barelong"], ["echo", "barelong"], ["echo", "bareecho", "barelong"]],
                         ids=["reasoning-only", "handoff-echo", "echo-repeat"])
def test_discarded_reply_leaves_only_its_prompt_and_the_accepted_reply_is_estimated(run, stages):
    agent, go, _, _ = run
    history = go(stages)
    # Retried output is not context; the usage-less answer that replaced it is, at its own size.
    expected = (4200 + estimate_messages_tokens_rough(history[1:]), "provider_usage_plus_estimate")
    assert anchored_reading(history, agent._usage_anchor) == expected
    db = agent._session_db
    assert persisted_anchor_tokens(db, agent.session_id, history, persistence=db._store) == expected[0]
    agent._usage_anchor = agent._turn_base_usage_anchor = None
    restore_usage_anchor(agent, history)  # a resumed process prices it the same way
    assert anchored_reading(history, agent._usage_anchor) == expected


@pytest.mark.parametrize(("answer", "route"), [("barestop", "test/model"), ("stop", "alt/model")],
                         ids=["usage-less-fallback", "metered-fallback"])
def test_discarded_primary_reply_keeps_its_measured_route_until_the_fallback_reports(run, answer, route):
    from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY

    agent = run[0]
    agent._fallback_chain = [{"provider": "custom", "model": "alt/model", "base_url": "https://alt.invalid/v1",
                              "api_key": "sk-fake-alt"}]
    steps = []

    def call(kw):  # the primary keeps answering reasoning-only until the loop moves to the fallback
        steps.append("think" if agent.model == "test/model" else answer)
        return _reply(len(steps), steps[-1])

    agent._interruptible_api_call = call
    agent._interruptible_streaming_api_call = lambda kw, on_first_delta=None: call(kw)
    with patch("agent.title_generator.maybe_auto_title", return_value=None):
        agent.run_conversation("Task", conversation_history=[])
    assert agent.model == "alt/model" and steps[-2:] == ["think", answer]
    db = agent._session_db
    db._store.usage.flush_usage()
    # The context route names the model whose reading the anchor holds: the primary's prompt price is
    # not the fallback's until the fallback itself reports usage.
    assert db._store.sessions.get_model_config_value(agent.session_id, CONTEXT_ROUTE_MODEL_CONFIG_KEY)["model"] == route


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
