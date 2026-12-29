"""Model authorship note: the new model is told which model wrote earlier assistant turns."""

from types import SimpleNamespace

from agent.turn_context import (
    _apply_model_authorship_note,
    record_model_authorship,
)


class _FakeMeta:
    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def set(self, key, value):
        self.data[key] = value


def _agent(model, provider, sid="s1", meta=None, base_url=None):
    agent = SimpleNamespace(model=model, provider=provider, session_id=sid)
    if meta is not None:
        agent.persistence = SimpleNamespace(state_meta=meta)
    if base_url is not None:
        agent.base_url = base_url
    return agent


def _pairs(rows):
    return [(r["model"], r["provider"]) for r in rows]


def _wire(text="next"):
    return [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": text},
    ]


def test_no_note_without_recorded_assistant_reply():
    agent = _agent("deepseek-flash", "deepseek")
    wire = _wire()
    _apply_model_authorship_note(agent, wire, 2)
    assert wire[-1]["content"] == "next"


def test_no_note_without_earlier_assistant_turns():
    agent = _agent("gpt-6.3-astra", "openai-codex")
    record_model_authorship(agent)
    wire = [{"role": "user", "content": "first real turn"}]
    _apply_model_authorship_note(agent, wire, 0)
    assert wire[0]["content"] == "first real turn"


def test_switch_names_previous_author_once():
    agent = _agent("gpt-6.3-astra", "openai-codex")
    record_model_authorship(agent)
    agent.model, agent.provider = "deepseek-flash", "deepseek"
    wire = _wire()
    _apply_model_authorship_note(agent, wire, 2)
    text = wire[-1]["content"]
    assert text.startswith("next\n\n[Note:")
    assert "recorded assistant authors in this conversation include gpt-6.3-astra via openai-codex" in text
    assert "latest recorded assistant reply was produced by gpt-6.3-astra via openai-codex." in text
    assert "current model is deepseek-flash via deepseek" in text
    assert "do not treat replies by other models as your own" in text
    # A rebuild from the original history applies the note exactly once.
    fresh = _wire()
    _apply_model_authorship_note(agent, fresh, 2)
    assert fresh[-1]["content"].count("[Note:") == 1


def test_build_does_not_advance_recorded_author():
    """A request that fails/retries must not be recorded as the author."""
    agent = _agent("gpt-6.3-astra", "openai-codex")
    record_model_authorship(agent)
    agent.model, agent.provider = "deepseek-flash", "deepseek"
    _apply_model_authorship_note(agent, _wire(), 2)
    assert _pairs(agent._authorship_authors_cache[1]) == [("gpt-6.3-astra", "openai-codex")]
    assert "deepseek-flash" not in str(agent._authorship_authors_cache)


def test_steady_state_keeps_older_author_reminder():
    agent = _agent("gpt-6.3-astra", "openai-codex")
    record_model_authorship(agent)
    agent.model, agent.provider = "deepseek-flash", "deepseek"
    _apply_model_authorship_note(agent, _wire(), 2)
    record_model_authorship(agent)  # B actually replied
    wire = _wire("second turn under B")
    _apply_model_authorship_note(agent, wire, 2)
    text = wire[-1]["content"]
    assert "include gpt-6.3-astra via openai-codex, deepseek-flash via deepseek" in text
    assert "latest recorded assistant reply was produced by deepseek-flash via deepseek (you)" in text
    assert "Earlier replies may have different authors" in text
    assert "claim those earlier replies" not in text


def test_restored_primary_names_fallback_as_author():
    agent = _agent("gpt-6.3-astra", "openai-codex")
    record_model_authorship(agent)
    agent.model, agent.provider = "deepseek-flash", "deepseek"
    _apply_model_authorship_note(agent, _wire(), 2)
    record_model_authorship(agent)
    agent.model, agent.provider = "gpt-6.3-astra", "openai-codex"
    wire = _wire("q2")
    _apply_model_authorship_note(agent, wire, 2)
    text = wire[-1]["content"]
    assert "latest recorded assistant reply was produced by deepseek-flash via deepseek." in text
    assert "current model is gpt-6.3-astra via openai-codex" in text


def test_third_model_only_blames_most_recent_author():
    agent = _agent("model-a", "pa")
    record_model_authorship(agent)
    agent.model, agent.provider = "model-b", "pb"
    _apply_model_authorship_note(agent, _wire(), 2)
    record_model_authorship(agent)
    agent.model, agent.provider = "model-c", "pc"
    wire = _wire("q3")
    _apply_model_authorship_note(agent, wire, 2)
    text = wire[-1]["content"]
    assert "latest recorded assistant reply was produced by model-b via pb." in text
    assert "include model-a via pa, model-b via pb" in text
    assert "current model is model-c via pc" in text
    assert "may have different authors" in text


def test_list_content_is_replaced_not_mutated():
    agent = _agent("gpt-6.3-astra", "openai-codex")
    record_model_authorship(agent)
    agent.model, agent.provider = "deepseek-flash", "deepseek"
    parts = [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "x"}}]
    wire = [{"role": "assistant", "content": "a"}, {"role": "user", "content": parts}]
    _apply_model_authorship_note(agent, wire, 1)
    assert len(parts) == 2  # caller-held list untouched
    assert len(wire[-1]["content"]) == 3 and "[Note:" in wire[-1]["content"][-1]["text"]


def test_previous_author_survives_agent_recreation_via_state_meta():
    meta = _FakeMeta()
    first = _agent("gpt-6.3-astra", "openai-codex", meta=meta)
    record_model_authorship(first)
    # Gateway eviction: a brand-new agent instance with no in-memory author tracking.
    second = _agent("deepseek-v4.1-flash", "opencode-go", meta=meta)
    wire = _wire("q2")
    _apply_model_authorship_note(second, wire, 2)
    text = wire[-1]["content"]
    assert "latest recorded assistant reply was produced by gpt-6.3-astra via openai-codex." in text
    assert "current model is deepseek-v4.1-flash via opencode-go" in text


def test_build_api_messages_puts_note_on_wire_copy_only():
    """End-to-end through build_api_messages: note lands on the current user wire message, never in history."""
    from agent.turn_context import build_api_messages

    class _Agent:
        api_mode = "chat_completions"
        ephemeral_system_prompt = None
        _compression_warning = None
        _current_turn_timestamp = 10_000.0
        model = "gpt-6.3-astra"
        provider = "openai-codex"
        session_id = "s-wire"

        @staticmethod
        def _copy_reasoning_content_for_api(_source, _target):
            return None

        @staticmethod
        def _should_sanitize_tool_calls():
            return False

    history = [
        {"role": "user", "content": "hi", "timestamp": 9_100.0},
        {"role": "assistant", "content": "hello", "timestamp": 9_101.0},
        {"role": "user", "content": "next", "timestamp": 9_102.0},
    ]
    agent = _Agent()
    record_model_authorship(agent)

    def wire():
        return build_api_messages(agent, history, current_turn_user_idx=2, ext_prefetch_cache="",
                                  plugin_user_context="", active_system_prompt="")[0]

    assert wire()[-1]["content"] == "next"
    agent.model, agent.provider = "deepseek-flash", "deepseek"
    sent = wire()
    assert "produced by gpt-6.3-astra via openai-codex." in sent[-1]["content"]
    assert "current model is deepseek-flash via deepseek" in sent[-1]["content"]
    assert history[-1]["content"] == "next"  # durable history untouched
    assert _pairs(agent._authorship_authors_cache[1]) == [("gpt-6.3-astra", "openai-codex")]  # build did not record B


def test_aba_does_not_claim_older_turns_all_belong_to_b():
    agent = _agent("model-a", "pa")
    record_model_authorship(agent)
    agent.model, agent.provider = "model-b", "pb"
    _apply_model_authorship_note(agent, _wire(), 2)
    record_model_authorship(agent)
    agent.model, agent.provider = "model-a", "pa"
    record_model_authorship(agent)
    wire = _wire("later turn under A")
    _apply_model_authorship_note(agent, wire, 2)
    text = wire[-1]["content"]
    assert "include model-b via pb, model-a via pa" in text
    assert "latest recorded assistant reply was produced by model-a via pa (you)" in text
    assert "Earlier replies may have different authors" in text


def test_ledger_keeps_only_four_most_recent_authors():
    meta = _FakeMeta()
    agent = _agent("m1", "p", meta=meta)
    for i in range(1, 6):
        agent.model, agent.provider = f"m{i}", "p"
        record_model_authorship(agent)
    assert [m for m, _ in _pairs(agent._authorship_authors_cache[1])] == ["m2", "m3", "m4", "m5"]
    assert [m for m, _ in _pairs(_authorship(_agent("m5", "p", meta=meta)))] == ["m2", "m3", "m4", "m5"]


def test_cache_is_bound_to_session_id():
    meta = _FakeMeta()
    meta.set("model_authorship:s1", '{"authors": [{"model": "old", "provider": "p"}]}')
    meta.set("model_authorship:s2", '{"authors": [{"model": "other", "provider": "p"}]}')
    agent = _agent("m1", "p", sid="s1", meta=meta)
    assert _pairs(_authorship(agent)) == [("old", "p")]
    agent.session_id = "s2"
    assert _pairs(_authorship(agent)) == [("other", "p")]


def _authorship(agent):
    from agent.turn_context import _authorship_authors
    return _authorship_authors(agent)


def test_legacy_single_object_state_is_ignored():
    meta = _FakeMeta()
    meta.set("model_authorship:s1", '{"model": "unverified", "provider": "p"}')
    agent = _agent("m1", "p", meta=meta)
    assert _authorship(agent) == []


def test_note_goes_to_current_user_when_tool_rows_follow():
    agent = _agent("model-a", "pa")
    record_model_authorship(agent)
    agent.model, agent.provider = "model-b", "pb"
    wire = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "current"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "content": "receipt"},
    ]
    _apply_model_authorship_note(agent, wire, 2)
    assert wire[2]["content"].startswith("current\n\n[Note:")
    assert wire[0]["content"] == "old"


def test_no_note_without_current_turn_user():
    agent = _agent("model-a", "pa")
    record_model_authorship(agent)
    agent.model, agent.provider = "model-b", "pb"
    wire = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "current"},
        {"role": "assistant", "content": "tail"},
    ]
    _apply_model_authorship_note(agent, wire, None)  # continuation with no current user turn
    assert wire[0]["content"] == "old" and wire[2]["content"] == "current"


def test_long_model_names_compare_after_normalization():
    long_name = "m" * 130
    agent = _agent(long_name, "p")
    record_model_authorship(agent)
    wire = _wire()
    _apply_model_authorship_note(agent, wire, 2)
    assert wire[-1]["content"] == "next"


def test_projection_stripping_history_tail_still_targets_current_user():
    """Replay cleanup can drop rows before the current turn; the note must follow the last user row."""
    from agent.turn_context import build_api_messages

    class _Agent:
        api_mode = "chat_completions"
        ephemeral_system_prompt = None
        _compression_warning = None
        _current_turn_timestamp = 10_000.0
        model = "gpt-6.3-astra"
        provider = "openai-codex"
        session_id = "s-strip"

        @staticmethod
        def _copy_reasoning_content_for_api(_source, _target):
            return None

        @staticmethod
        def _should_sanitize_tool_calls():
            return False

    history = [
        {"role": "user", "content": "older", "timestamp": 9_100.0},
        {"role": "assistant", "content": "older reply", "timestamp": 9_101.0},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "dangling", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
        {"role": "user", "content": "current", "timestamp": 9_102.0},
    ]
    agent = _Agent()
    record_model_authorship(agent)
    agent.model, agent.provider = "deepseek-flash", "deepseek"
    sent, _ = build_api_messages(agent, history, current_turn_user_idx=3, ext_prefetch_cache="",
                                 plugin_user_context="", active_system_prompt="")
    # The dangling tool call is repaired by inserting an orphan-recovery tool row: the
    # projection is now longer and the original index 3 no longer names the current user.
    assert len(sent) > len(history) and sent[3]["role"] == "tool"
    assert sent[-1]["role"] == "user" and sent[-1]["content"].startswith("current\n\n[Note:")
    assert history[0]["content"] == "older" and history[-1]["content"] == "current"


def test_build_assistant_message_records_the_responding_model(monkeypatch):
    """After fallback swaps self.model, the accepted message records the fallback model."""
    from agent import chat_completion_helpers
    from agent.reasoning_params import ReasoningParamsMixin
    from agent.turn_context import _authorship_authors

    class _Fake(ReasoningParamsMixin):
        model = "gpt-6.3-astra"
        provider = "openai-codex"
        session_id = "s-fallback"
        _hold_stream = False
        _last_response_reasoning_tokens = 0

    fake = _Fake()
    monkeypatch.setattr(chat_completion_helpers, "build_assistant_message",
                        lambda _self, _msg, _finish: {"role": "assistant", "content": "hi"})
    ReasoningParamsMixin._build_assistant_message(fake, object(), "stop")
    assert _pairs(_authorship_authors(fake)) == [("gpt-6.3-astra", "openai-codex")]
    fake.model, fake.provider = "deepseek-flash", "deepseek"
    ReasoningParamsMixin._build_assistant_message(fake, object(), "stop")
    assert _pairs(_authorship_authors(fake)) == [("gpt-6.3-astra", "openai-codex"), ("deepseek-flash", "deepseek")]


def test_real_fallback_activation_then_message_records_fallback(monkeypatch):
    """Real AIAgent: activation swaps model/provider; the next message records the fallback."""
    from agent import chat_completion_helpers
    from agent.error_classifier import FailoverReason
    from agent.turn_context import _authorship_authors
    from run_agent import AIAgent

    fallback = {
        "provider": "custom",
        "model": "fixture-fallback",
        "base_url": "http://127.0.0.1:9/fallback/v1",
        "api_key": "fixture-fallback-key",
    }
    agent = AIAgent(
        provider="custom", model="fixture-primary", api_key="fixture-primary-key",
        base_url="http://127.0.0.1:9/primary/v1", api_mode="chat_completions",
        fallback_model=fallback, enabled_toolsets=[], quiet_mode=True,
        skip_context_files=True, skip_memory=True, skip_background_review=True,
    )
    try:
        assert agent.model == "fixture-primary"
        assert agent._try_activate_fallback(reason=FailoverReason.rate_limit)
        assert agent.model == "fixture-fallback"
        monkeypatch.setattr(chat_completion_helpers, "build_assistant_message",
                            lambda _self, _msg, _finish: {"role": "assistant", "content": "fallback reply"})
        agent._build_assistant_message(object(), "stop")
        assert _pairs(_authorship_authors(agent)) == [("fixture-fallback", "custom")]
    finally:
        try:
            agent.close()
        except Exception:
            pass


def test_provider_alias_on_same_endpoint_is_one_author():
    meta = _FakeMeta()
    url = "https://opencode.ai/zen/go/v1"
    agent = _agent("deepseek-v4.1-flash", "custom", meta=meta, base_url=url)
    record_model_authorship(agent)
    agent.provider = "custom:opencode-go"
    record_model_authorship(agent)
    from agent.turn_context import _authorship_authors
    rows = _authorship_authors(agent)
    assert len(rows) == 1 and rows[0]["provider"] == "custom:opencode-go"
    wire = _wire("still same model")
    _apply_model_authorship_note(agent, wire, 2)
    assert wire[-1]["content"] == "still same model"  # no phantom switch note


def test_same_model_on_different_endpoint_is_a_different_author():
    meta = _FakeMeta()
    agent = _agent("deepseek-v4.1-flash", "custom", meta=meta, base_url="https://a.example/v1")
    record_model_authorship(agent)
    agent.base_url = "https://b.example/v1"
    record_model_authorship(agent)
    from agent.turn_context import _authorship_authors
    assert len(_authorship_authors(agent)) == 2


def test_alias_merge_survives_state_meta_round_trip():
    meta = _FakeMeta()
    url = "https://opencode.ai/zen/go/v1/"
    first = _agent("deepseek-v4.1-flash", "custom", meta=meta, base_url=url)
    record_model_authorship(first)
    second = _agent("deepseek-v4.1-flash", "custom:opencode-go", meta=meta, base_url=url.rstrip("/"))
    wire = _wire()
    _apply_model_authorship_note(second, wire, 2)
    assert wire[-1]["content"] == "next"
