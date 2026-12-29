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
from agent.compaction.context_accounting import anchored_reading, persisted_anchor_tokens, restore_usage_anchor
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
    "cuttext": (_text("Part 1. "), "length", 1000),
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


@pytest.mark.parametrize("step", ["stop", "barestop"])
def test_lazy_session_row_during_voice_turn_keeps_session_model(run, tmp_path, monkeypatch, step):
    """If the initial session-row create fails transiently and usage accounting retries
    ``_ensure_db_session()`` mid-voice-turn, ``sessions.model`` still records the session's own model."""
    agent, go, ledger, _ = run
    voice = "http://127.0.0.1:9/voice/v1"
    monkeypatch.setenv("HERMES_HOME", str(write_hermes_home(tmp_path / ".hermes", "http://127.0.0.1:9/v1", extra_config=(
        f"auxiliary:\n  voice_chat:\n    provider: custom\n    base_url: {voice}\n    model: voice-model\n"
        f"    api_key: sk-fake-voice\ncustom_providers:\n  - name: voice\n    base_url: {voice}\n"
        "    models:\n      voice-model:\n        context_length: 128000\n"))))

    sessions_writer = agent._session_db._store.sessions
    real_create = sessions_writer.create
    pre_voice_failures = 0

    def flaky_create(*args, **kwargs):
        nonlocal pre_voice_failures
        if getattr(agent, "_turn_route_task", "") != "voice_chat":
            pre_voice_failures += 1
            raise sqlite3.OperationalError("database is locked")
        return real_create(*args, **kwargs)

    monkeypatch.setattr(sessions_writer, "create", flaky_create)
    agent._cached_system_prompt = "You are helpful.\nModel: test/model\nProvider: openrouter"
    agent._voice_turn_pending = True
    go([step])
    assert pre_voice_failures >= 1
    assert ledger()[0] == 1
    with closing(sqlite3.connect(f"file:{tmp_path / 'state.db'}?mode=ro", uri=True)) as conn:
        model, stored_prompt = conn.execute(
            "select s.model, COALESCE(sp.prompt, s.system_prompt) "
            "from sessions s left join system_prompts sp on sp.hash = s.system_prompt_hash "
            "where s.id=?",
            (agent.session_id,),
        ).fetchone()
        routes = conn.execute("select task, model, api_call_count from session_model_usage where session_id=?",
                              (agent.session_id,)).fetchall()
    assert (model, routes) == ("test/model", [("voice_chat", "voice-model", 1)])
    assert stored_prompt == "You are helpful.\nModel: test/model\nProvider: openrouter"


def test_refusal_fallback_books_each_attempt_with_cost_and_anchor_parity(run, tmp_path, monkeypatch):
    from decimal import Decimal

    from agent import turn_usage
    from agent.usage_pricing import CostResult

    agent, go, ledger, seen = run
    agent._has_pending_fallback = lambda: not getattr(agent, "_fallback_activated", False)

    def activate_fallback(reason=None):
        if getattr(agent, "_fallback_activated", False):
            return False
        agent._fallback_activated = True
        agent.model = "fallback/model"
        return True

    agent._try_activate_fallback = activate_fallback

    def fake_cost(_model, _usage, **_kw):
        amount = Decimal("0.03") if agent.model == "fallback/model" else Decimal("0.02")
        return CostResult(amount_usd=amount, status="estimated", source="official_docs_snapshot", label=f"${amount:.2f}")

    monkeypatch.setattr(turn_usage, "estimate_usage_cost", fake_cost)
    history = go(["stop"], ["refuse", "stop"])

    assert ledger() == (3, 312, 15, 12288)
    assert seen[0] is None
    # Both the refused attempt and the fallback retry inherit the prior accepted anchor (4205 + new user msg est).
    assert seen[1] == seen[2] and seen[1] is not None and seen[1][1] == "provider_usage_plus_estimate"
    assert anchored_reading(history, agent._usage_anchor) == (4205, "provider_usage")
    with closing(sqlite3.connect(f"file:{tmp_path / 'state.db'}?mode=ro", uri=True)) as conn:
        cost_usd, cost_status = conn.execute(
            "select estimated_cost_usd, cost_status from sessions where id=?", (agent.session_id,)
        ).fetchone()
    assert pytest.approx(cost_usd) == 0.07
    assert pytest.approx(agent.session_estimated_cost_usd) == 0.07
    assert (cost_status, agent.session_cost_status, agent.session_cost_source) == (
        "estimated", "estimated", "official_docs_snapshot",
    )


def test_length_text_continuation_books_both_attempts_without_premature_anchor_or_compression(run):
    agent, go, ledger, seen = run
    agent.compression_enabled = True
    agent.context_compressor.threshold_tokens = 4700
    compress = []
    agent._compress_context = lambda messages, system, *a, **kw: (
        compress.append(kw.get("trigger")) or (messages, agent._cached_system_prompt))
    history = go(["cuttext", "stop"])
    assert compress == []
    assert seen == [None, None]
    assert ledger() == (2, 208, 1005, 8192)
    assistant_texts = [m["content"] for m in history if m.get("role") == "assistant"]
    assert assistant_texts == ["Part 1.", "Done."]


def test_non_chat_derive_finish_reason_maps_codex_tool_length_and_anthropic_refusal():
    from types import SimpleNamespace

    from agent.transports.anthropic import AnthropicTransport
    from agent.transports.codex import ResponsesApiTransport
    from agent.turn_response_check import _derive_finish_reason

    codex_agent = SimpleNamespace(
        api_mode="codex_responses",
        _get_transport=lambda: ResponsesApiTransport(),
    )
    codex_tool_incomplete = SimpleNamespace(
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
        output=[SimpleNamespace(type="function_call", call_id="c1", name="read_file", arguments='{"path":"/a')],
    )
    codex_text_incomplete = SimpleNamespace(
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
        output=[SimpleNamespace(type="message", content=[SimpleNamespace(type="output_text", text="partial")])],
    )
    assert _derive_finish_reason(codex_agent, codex_tool_incomplete, []) == ("length", False)
    assert _derive_finish_reason(codex_agent, codex_text_incomplete, []) == ("incomplete", False)

    anthropic_agent = SimpleNamespace(
        api_mode="anthropic_messages",
        _get_transport=lambda: AnthropicTransport(),
    )
    anthropic_refusal = SimpleNamespace(stop_reason="refusal", content=[])
    assert _derive_finish_reason(anthropic_agent, anthropic_refusal, []) == ("content_filter", False)
