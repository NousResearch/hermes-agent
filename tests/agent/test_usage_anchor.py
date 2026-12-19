"""Usage-anchored context accounting (agent/usage_anchor.py).

Context-size checks anchor on the provider-reported ``usage.prompt_tokens``
of the last main-loop response and estimate ONLY the messages appended
since. These tests cover:

  * anchor + delta arithmetic (exact base, small estimated delta);
  * the image-heavy divergence the anchor eliminates (flat 1500/image
    heuristic vs provider truth);
  * fallback to full estimation when no anchor exists (first request,
    usage-less providers);
  * invalidation when compaction rewrites the transcript (content fingerprint
    fails closed) while a DB-reloaded transcript with the same content still
    matches (the gateway re-reads history every turn);
  * persistence on the session row and restore in a fresh process;
  * the preflight consumer (_preflight_request_tokens) preferring the
    anchor, plus a sabotage check proving the anchored path (not the
    heuristic) produces the number.
"""

from types import SimpleNamespace

import pytest

from agent.model_metadata import estimate_messages_tokens_rough
from agent.turn_context import _preflight_request_tokens
from agent.usage_anchor import (
    anchored_context_tokens,
    capture_usage_anchor,
    persisted_anchor_tokens,
    restore_usage_anchor,
    set_usage_anchor,
)


def _delta_from_queue_kwargs(kwargs):
    """The interface delta carrying exactly the store's ``queue_token_counts`` keywords."""
    from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
    kwargs = dict(kwargs)
    tokens = TokenCounts(**{key: kwargs.pop(key) for key in (
        "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")})
    route = BillingRoute(**{key: kwargs.pop(key) for key in (
        "model", "billing_provider", "billing_base_url", "billing_mode")})
    return UsageDelta(tokens=tokens, route=route, **kwargs)


def _msg(role, content):
    return {"role": role, "content": content}


def _image_msg():
    # ~40KB of fake base64 — the rough estimator charges a flat 1500
    # tokens per image part regardless of true provider accounting.
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "look at this"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + "A" * 40000},
            },
        ],
    }


def _plain_history():
    return [_msg("user", "start"), _msg("assistant", "hello"), _msg("user", "do the thing"), _msg("assistant", "done")]


def _history_with_images(n_images=10):
    msgs = [_msg("user", "start")]
    for i in range(n_images):
        msgs.append(_msg("assistant", f"taking screenshot {i}"))
        msgs.append(_image_msg())
    msgs.append(_msg("assistant", "done looking"))
    return msgs


class TestAnchorArithmetic:
    def test_anchor_plus_small_delta(self):
        messages = _history_with_images(10)
        anchor = capture_usage_anchor(50_000, 250, messages)
        assert anchor is not None
        assert anchor["prompt_tokens"] == 50_000
        assert anchor["base_count"] == len(messages)

        # Main loop appends the response's own assistant reply, then a tool
        # result / user follow-up.
        messages.append(_msg("assistant", "the anchored reply itself"))
        messages.append(_msg("user", "short follow-up"))

        anchored = anchored_context_tokens(messages, anchor)
        assert anchored is not None
        # Exact base + completion; the assistant reply at base_count is
        # covered by completion_tokens, so only the follow-up is estimated.
        delta_est = estimate_messages_tokens_rough([messages[-1]])
        assert anchored == 50_000 + 250 + delta_est
        assert delta_est < 50  # the estimated window is one small message

    def test_image_heavy_divergence_eliminated(self):
        messages = _history_with_images(10)
        # Provider ground truth: say the real prompt was 12,000 tokens
        # (providers often charge far less than 1500/image, or the images
        # were downscaled). The heuristic charges 10 * 1500 + text.
        anchor = capture_usage_anchor(12_000, 100, messages)
        messages.append(_msg("assistant", "reply"))
        messages.append(_msg("user", "ok"))

        rough = estimate_messages_tokens_rough(messages)
        anchored = anchored_context_tokens(messages, anchor)
        assert rough >= 15_000  # flat 1500 x 10 images dominates
        assert anchored is not None
        assert anchored < 12_200
        # The whole-history heuristic diverges by thousands of tokens;
        # the anchored figure is provider truth + a tiny delta.
        assert rough - anchored > 2_800

    def test_no_usage_returns_none(self):
        messages = [_msg("user", "hi")]
        assert capture_usage_anchor(0, 0, messages) is None
        assert capture_usage_anchor(None, None, messages) is None
        assert capture_usage_anchor("garbage", 1, messages) is None

    def test_missing_anchor_falls_back(self):
        messages = _history_with_images(2)
        assert anchored_context_tokens(messages, None) is None


def test_persisted_anchor_matches_prior_encoding_and_detects_nested_edits():
    messages = [
        {"role": "user", "content": "café\n漢", "timestamp": 123},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t", "content": "a\udfff", "api_content": "ok"},
    ]
    # Captured by b5aad5e931 before the encoder change.
    anchor = {
        "prompt_tokens": 30000, "completion_tokens": 50, "base_count": 3, "base_last_role": "tool",
        "base_last_fp": "b5775d5cb7d288f31f4ab5c2b8682a3444f0a4c949b600913a7f1d44fe9d5118",
        "base_prefix_fp": "6bf118bcc72bbc306f6c6b83b89c180ff39ec83990957801b09c0f44553a49ef",
    }
    assert capture_usage_anchor(30000, 50, messages) == anchor
    assert anchored_context_tokens(messages, anchor) == 30050
    messages[1]["tool_calls"][0]["function"]["arguments"] = "[]"
    assert anchored_context_tokens(messages, anchor) is None


def test_last_tool_payload_is_serialized_once_per_anchor_operation():
    class ToolResult:
        conversions = 0

        def __str__(self):
            self.conversions += 1
            return "result"

    result = ToolResult()
    messages = [{"role": "user", "content": "check"}, {"role": "tool", "content": result}]
    anchor = capture_usage_anchor(100, 5, messages)
    assert result.conversions == 1
    assert anchored_context_tokens(messages, anchor) == 105
    assert result.conversions == 2

    class ReplacingResult:
        def __str__(self):
            messages[-1] = {"role": "tool", "content": "new result"}
            return "result"

    messages[-1]["content"] = ReplacingResult()
    assert anchored_context_tokens(messages, anchor) is None


class TestAnchorInvalidation:
    def test_compaction_rewrite_fails_closed(self):
        messages = _history_with_images(4)
        anchor = capture_usage_anchor(30_000, 50, messages)
        # Compaction: transcript rebuilt as a new, shorter list.
        compacted = [
            _msg("user", "summary handoff"),
            _msg("assistant", "[compressed summary]"),
        ]
        assert anchored_context_tokens(compacted, anchor) is None

    def test_middle_splice_shifts_base_and_fails_closed(self):
        messages = _history_with_images(4)
        anchor = capture_usage_anchor(30_000, 50, messages)
        # Micro-compact style splice: middle window replaced by one marker.
        spliced = messages[:1] + [_msg("assistant", "[marker]")] + messages[5:]
        assert anchored_context_tokens(spliced, anchor) is None

    def test_prefix_rewrite_preserving_base_message_fails_closed(self):
        messages = _plain_history()
        anchor = capture_usage_anchor(30_000, 50, messages)
        # A stale anchor can otherwise survive compaction when the single
        # checked row at base_count - 1 lands in the protected tail. The old
        # prefix no longer matches the provider-priced request, even though the
        # base row still has the same role/content fingerprint.
        compacted = [
            _msg("user", "summary handoff"),
            _msg("assistant", "[compressed summary]"),
            _msg("user", "new follow-up"),
            dict(messages[-1]),
        ]
        compacted.append(_msg("user", "post-anchor text must not be added to the stale base"))
        assert anchored_context_tokens(compacted, anchor) is None

    def test_reloaded_transcript_with_same_content_still_matches(self):
        """The gateway re-reads history from the DB every turn (fresh dicts, extra
        persistence keys); identity must survive that or every gateway turn falls
        back to the whole-history estimate."""
        messages = _history_with_images(4)
        anchor = capture_usage_anchor(30_000, 50, messages)
        reloaded = [dict(m, timestamp=1.0, _row_id=i) for i, m in enumerate(messages)]
        assert anchored_context_tokens(reloaded, anchor) == 30_050
        edited = [dict(m) for m in messages]
        edited[-1] = dict(edited[-1], content="different last message")
        assert anchored_context_tokens(edited, anchor) is None

    def test_persist_and_restore_across_processes(self, tmp_path):
        """A fresh agent (desktop per-turn ``serve``, ``--resume``) adopts the persisted anchor
        while the durable transcript still matches, and clears it once it does not."""
        from persistence_assembly import open_persistence, profile_scope
        from tests.fixtures.storage_read import conversation
        from tests.fixtures.storage_seed import seed_messages, seed_session

        db = open_persistence(profile_scope(home=tmp_path))
        sid = "anchor-restore"
        seed_session(db, sid, "cli")
        messages = _plain_history()
        for m in messages:
            seed_messages(db, sid, {"role": m["role"], "content": m["content"]})
        durable = conversation(db, sid)
        live = SimpleNamespace(session_id=sid, _session_db=db, persistence=db, _persist_disabled=False,
                               _usage_anchor=None)
        set_usage_anchor(live, capture_usage_anchor(10_000, 20, durable))

        fresh = SimpleNamespace(session_id=sid, _session_db=db, persistence=db, _persist_disabled=False,
                                _usage_anchor=None)
        restore_usage_anchor(fresh, conversation(db, sid))
        assert fresh._usage_anchor is not None
        assert anchored_context_tokens(conversation(db, sid), fresh._usage_anchor) == 10_020

        set_usage_anchor(live, None)  # compaction / reset clears the row too
        stale = SimpleNamespace(session_id=sid, _session_db=db, persistence=db, _persist_disabled=False,
                                _usage_anchor=None)
        restore_usage_anchor(stale, durable)
        assert stale._usage_anchor is None
        db.close()

    def test_persist_and_restore_through_the_writer_handle(self, tmp_path):
        """An agent with a writer's storage handle beside its store writes and reads the anchor through it."""
        import persistence_assembly
        from tests.fixtures.storage_read import conversation
        from tests.fixtures.storage_seed import seed_messages, seed_session

        db = persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=tmp_path))
        sid = "anchor-handle"
        seed_session(db, sid, "cli")
        for m in _plain_history():
            seed_messages(db, sid, {"role": m["role"], "content": m["content"]})
        durable = conversation(db, sid)
        with persistence_assembly.open_persistence(persistence_assembly.profile_scope(home=tmp_path)) as handle:
            def agent():
                return SimpleNamespace(session_id=sid, _session_db=db, persistence=handle, _persist_disabled=False,
                                       _usage_anchor=None)
            live = agent()
            set_usage_anchor(live, capture_usage_anchor(10_000, 20, durable))
            assert db.sessions.get_model_config_value(sid, "_usage_anchor") is not None
            assert persisted_anchor_tokens(db, sid, durable, persistence=handle) == 10_020

            fresh = agent()
            restore_usage_anchor(fresh, durable)
            assert anchored_context_tokens(durable, fresh._usage_anchor) == 10_020

            set_usage_anchor(live, None)
            assert persisted_anchor_tokens(db, sid, durable, persistence=handle) is None
        db.close()


class TestPreflightConsumer:
    def _agent(self, anchor):
        return SimpleNamespace(
            _usage_anchor=anchor,
            tools=None,
            api_mode="",
            provider="openai",
        )

    def test_preflight_prefers_anchor(self):
        messages = _history_with_images(10)
        anchor = capture_usage_anchor(50_000, 250, messages)
        messages.append(_msg("assistant", "reply"))
        messages.append(_msg("user", "ok"))
        agent = self._agent(anchor)

        got = _preflight_request_tokens(agent, messages, "SYSTEM PROMPT " * 500)
        expected = anchored_context_tokens(messages, anchor)
        assert got == expected
        # The anchored figure ignores the (already-counted) system prompt
        # text passed in — provider usage includes the real one.
        assert 50_000 < got < 50_500

    def test_preflight_falls_back_without_anchor(self):
        messages = _history_with_images(3)
        agent = self._agent(None)
        got = _preflight_request_tokens(agent, messages, "sys")
        # Pure heuristic: flat image cost dominates.
        assert got >= 4_500

    def test_sabotage_disabling_anchor_changes_result(self):
        """Prove the anchored path produced the number: with the anchor
        removed (the sabotage), the same inputs yield the heuristic figure,
        which diverges by thousands of tokens on an image-heavy history."""
        messages = _history_with_images(10)
        anchor = capture_usage_anchor(12_000, 100, messages)
        messages.append(_msg("assistant", "reply"))
        messages.append(_msg("user", "ok"))

        anchored_result = _preflight_request_tokens(
            self._agent(anchor), messages, ""
        )
        sabotaged_result = _preflight_request_tokens(
            self._agent(None), messages, ""
        )
        assert sabotaged_result - anchored_result > 2_800


class TestCompressionTriggerUsesAnchor:
    def test_threshold_decision_flips_with_anchor(self):
        """An image-heavy history the heuristic pushes over a 15K threshold
        stays under it when the provider reports the real 12K prompt."""
        messages = _history_with_images(10)
        anchor = capture_usage_anchor(12_000, 100, messages)
        messages.append(_msg("assistant", "reply"))

        threshold = 15_000
        heuristic = estimate_messages_tokens_rough(messages)
        anchored = anchored_context_tokens(messages, anchor)
        assert heuristic >= threshold  # old behavior: spurious compression
        assert anchored is not None and anchored < threshold


class TestCodexAppServerAnchor:
    """The codex_app_server runtime bypasses the conversation loop, so its
    usage recording is the only site that can maintain agent._usage_anchor.
    Without it, hermes-mode preflight falls back to the rough mirror-transcript
    heuristic, which grows monotonically (native compaction preserves the
    mirror) and fires thread compaction on tiny real threads (#100381)."""

    def _agent(self, anchor=None):
        return SimpleNamespace(
            _usage_anchor=anchor,
            session_api_calls=0,
            session_prompt_tokens=0,
            session_completion_tokens=0,
            session_total_tokens=0,
            session_input_tokens=0,
            session_output_tokens=0,
            session_cache_read_tokens=0,
            session_cache_write_tokens=0,
            session_reasoning_tokens=0,
            context_compressor=None,
            event_callback=None,
            _session_db=None,
            model="codex-test-model",
            provider="openai",
            base_url=None,
        )

    def _turn(self, usage):
        return SimpleNamespace(token_usage_last=usage, model_context_window=None)

    def _usage(self, input_tokens=12_000, output_tokens=100):
        return {
            "inputTokens": input_tokens,
            "cachedInputTokens": 0,
            "outputTokens": output_tokens,
            "reasoningOutputTokens": 0,
            "totalTokens": input_tokens + output_tokens,
        }

    def test_turn_usage_sets_anchor(self):
        from agent.codex_runtime import _record_codex_app_server_usage

        messages = _history_with_images(10)
        agent = self._agent()

        _record_codex_app_server_usage(
            agent, self._turn(self._usage()), messages=messages
        )

        anchor = agent._usage_anchor
        assert anchor is not None
        assert anchor["prompt_tokens"] == 12_000
        assert anchor["base_count"] == len(messages)

        # The next turn's preflight estimate anchors on provider truth plus
        # only the appended delta — not the flat-1500-per-image heuristic.
        messages.append(_msg("user", "follow-up"))
        got = _preflight_request_tokens(agent, messages, "")
        assert 12_000 < got < 12_200

    def test_turn_usage_is_queued_through_the_writer_handle(self):
        """With a writer's handle beside the store, the per-call delta goes to the handle's usage queue
        carrying every keyword the store's queue would have received."""
        from unittest.mock import MagicMock

        from agent.codex_runtime import _record_codex_app_server_usage

        recorded = []
        for persistence in (None, SimpleNamespace(read_only=False, usage=MagicMock(), sessions=MagicMock())):
            agent = self._agent()
            agent._session_db, agent._session_db_created, agent.session_id, agent.platform = MagicMock(), True, "s1", "cli"
            agent.persistence = persistence
            _record_codex_app_server_usage(agent, self._turn(self._usage()), messages=_plain_history())
            recorded.append(agent)
        store_agent, handle_agent = recorded

        handle_agent._session_db.queue_token_counts.assert_not_called()
        (sid, delta), _ = handle_agent.persistence.usage.queue_usage.call_args
        (store_sid,), kwargs = store_agent._session_db.queue_token_counts.call_args
        assert sid == store_sid == "s1"
        assert delta == _delta_from_queue_kwargs(kwargs)

    def test_usage_less_turn_keeps_previous_anchor(self):
        from agent.codex_runtime import _record_codex_app_server_usage

        messages = _history_with_images(2)
        prior = capture_usage_anchor(9_000, 50, messages)
        agent = self._agent(anchor=prior)

        _record_codex_app_server_usage(agent, self._turn(None), messages=messages)

        assert agent._usage_anchor is prior

    def test_the_app_server_reported_window_is_saved_for_an_idle_read(self, tmp_path, monkeypatch):
        """The app-server reports the turn's window itself (no resolver lookup): that window is saved beside the
        route for an idle read, while a catalog guess or a window merely assigned to the compressor is not."""
        from agent import model_metadata
        from agent.codex_runtime import _record_codex_app_server_usage
        from agent.context_compressor import ContextCompressor
        from agent.usage_anchor import persist_usage_anchor
        from persistence.workers.vocabulary import CONTEXT_ROUTE_MODEL_CONFIG_KEY
        from gateway.session_tui_reads import _idle_lookup

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        url, model = "https://gateway.example/v1", "gpt-6-sol"
        monkeypatch.setattr(model_metadata, "fetch_endpoint_model_metadata", lambda *a, **k: {model: {"id": model}})
        monkeypatch.setattr(model_metadata, "_query_ollama_api_show", lambda *a, **k: None, raising=False)
        monkeypatch.setattr("agent.agent_init_session.agent_interface", lambda agent: None)
        monkeypatch.setattr("agent.codex_runtime._queue_token_counts", lambda *a, **k: None)
        compressor = ContextCompressor(model=model, base_url=url, provider="custom", quiet_mode=True)
        assert compressor.context_length == 1_050_000  # the catalog's name match: a guess for this endpoint
        patches = []
        agent = self._agent()
        agent.model, agent.provider, agent.base_url, agent.session_id = model, "custom", url, "s1"
        agent.context_compressor = compressor
        agent._session_db = SimpleNamespace(patch_session_model_config=lambda sid, p: patches.append(p))
        anchor = capture_usage_anchor(100, 10, _plain_history())

        def saved():
            persist_usage_anchor(agent, anchor)
            return patches[-1][CONTEXT_ROUTE_MODEL_CONFIG_KEY].get("context_length")

        assert saved() is None
        compressor.context_length = 777_000  # assigned, not reported by any source
        assert saved() is None
        turn = SimpleNamespace(token_usage_last=self._usage(), model_context_window=500_000)
        _record_codex_app_server_usage(agent, turn, messages=_plain_history())
        assert compressor.context_length == 500_000 and saved() == 500_000
        config = {"model": {"default": model, "provider": "custom", "base_url": url}}
        row = SimpleNamespace(model_config={CONTEXT_ROUTE_MODEL_CONFIG_KEY: patches[-1][CONTEXT_ROUTE_MODEL_CONFIG_KEY]})
        assert _idle_lookup(config, model, row) == 500_000


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
