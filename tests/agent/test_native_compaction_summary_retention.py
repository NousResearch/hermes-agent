"""Tests for native compaction summary retention during pre-checkpoint pruning (#90975).

``prune_pre_checkpoint_items`` previously dropped every pre-checkpoint item
whose ``role`` was not ``"user"`` — which silently deleted Hermes' own local
compression summaries (``role="assistant"``) from the wire on every native
compaction turn. These tests cover the fix's summary retention path, its
reliance on the canonical ``agent.context_compressor`` provenance check (not
an ad-hoc heuristic), framing-preserving elision, and idempotency.
"""

from copy import deepcopy

import pytest

from agent.compaction.attempt import SKILL_SAFETY_RULE
from session_rules.turns import (
    LEGACY_SUMMARY_PREFIX, _HISTORICAL_SUMMARY_PREFIXES,
    classify_summary_content, is_compaction_summary_message,
)

from agent.context_compressor import (
    COMPRESSED_SUMMARY_METADATA_KEY,
    ContextCompressor,
    SUMMARY_PREFIX,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
)
from agent.compaction.native_compaction import (
    RETAINED_SUMMARY_TOKEN_BUDGET,
    _approx_tokens,
    _extract_item_text,
    _is_summary_item,
    prune_pre_checkpoint_items,
)


def _standalone_summary_content(body: str = "## Active Task\nstuff") -> str:
    return f"{SUMMARY_PREFIX}\n{body}\n\n{_SUMMARY_END_MARKER}"


def _merged_summary_content(tail: str = "preserved prior turn") -> str:
    return (
        f"{_MERGED_PRIOR_CONTEXT_HEADER}\n{tail}\n\n"
        f"{_MERGED_SUMMARY_DELIMITER}\n\n"
        f"{SUMMARY_PREFIX}\nbody\n\n{_SUMMARY_END_MARKER}"
    )


class TestIsSummaryItemCanonical:
    """`_is_summary_item` must delegate to the canonical provenance check —
    exact metadata flag or the canonical prefix classifier — never an
    ad-hoc heuristic (#90975 blocking review)."""

    def test_truthy_metadata_flag_detected(self):
        assert _is_summary_item({COMPRESSED_SUMMARY_METADATA_KEY: True}) is True

    def test_standalone_content_detected_without_metadata(self):
        # The wire sanitizers strip underscore keys, so content-only
        # detection must still work on the canonical prefix.
        assert _is_summary_item({"role": "assistant", "content": _standalone_summary_content()}) is True

    def test_merged_content_detected_without_metadata(self):
        assert _is_summary_item({"role": "assistant", "content": _merged_summary_content()}) is True

    def test_malformed_inputs_are_not_summaries(self):
        assert _is_summary_item(None) is False
        assert _is_summary_item(123) is False
        assert _is_summary_item({}) is False


class TestIsSummaryItemNegativeWitnesses:
    """Content that merely resembles a summary must never be promoted to
    durable retained history — that is authority drift (#90975 blocking
    review, required item 4)."""

    def test_summary_heading_in_ordinary_user_text_is_not_a_summary(self):
        item = {"role": "user", "content": "## Summary\nplease summarize the PR for me"}
        assert _is_summary_item(item) is False

    def test_false_valued_metadata_flag_is_not_a_summary(self):
        item = {"role": "assistant", "content": "hi", COMPRESSED_SUMMARY_METADATA_KEY: False}
        assert _is_summary_item(item) is False

    def test_arbitrary_underscore_summary_key_is_not_a_summary(self):
        item = {"role": "assistant", "content": "hi", "_my_custom_summary_flag": True}
        assert _is_summary_item(item) is False

    def test_non_hermes_assistant_content_is_not_a_summary(self):
        item = {"role": "assistant", "content": "Conversation Summary: I finished the task."}
        assert _is_summary_item(item) is False


class TestExtractItemTextVariations:
    def test_multipart_list_content(self):
        item = {
            "content": [
                {"type": "input_text", "text": "Part 1"},
                {"type": "text", "text": "Part 2"},
                {"type": "other", "output_text": "Part 3"},
            ]
        }
        assert _extract_item_text(item) == "Part 1 Part 2 Part 3"

    def test_output_text_fallback(self):
        assert _extract_item_text({"output_text": "Output fallback"}) == "Output fallback"

    def test_malformed_or_empty(self):
        assert _extract_item_text({"content": None}) is None
        assert _extract_item_text({"content": []}) is None
        assert _extract_item_text(None) is None
        assert _extract_item_text("string_item") is None


class TestPrunePreCheckpointItemsRetainsSummaries:
    def test_retains_summary_and_user_in_original_order(self):
        summary_content = _standalone_summary_content("Step 1 complete")
        items = [
            {"role": "user", "content": "User Ask 1"},
            {"role": "assistant", "content": summary_content, COMPRESSED_SUMMARY_METADATA_KEY: True},
            {"role": "user", "content": "User Ask 2"},
            {"role": "assistant", "content": "Normal chatter to prune"},
            {"type": "compaction", "encrypted_content": "blob_cp"},
            {"role": "user", "content": "User Ask 3"},
        ]

        pruned = prune_pre_checkpoint_items(items, retained_user_token_budget=1000)

        assert pruned[0]["type"] == "compaction"
        contents = [m.get("content") for m in pruned[1:]]
        assert contents == [
            "User Ask 1",
            summary_content,
            "User Ask 2",
            "User Ask 3",
        ]

    def test_role_agnostic_retention_does_not_touch_user_budget(self):
        summary_content = _standalone_summary_content("x" * 2000)
        items = [
            {"role": "assistant", "content": summary_content, COMPRESSED_SUMMARY_METADATA_KEY: True},
            {"role": "user", "content": "short ask"},
            {"type": "compaction", "encrypted_content": "blob_cp"},
        ]

        pruned = prune_pre_checkpoint_items(
            items, retained_user_token_budget=10, retained_summary_token_budget=10_000
        )

        contents = [m.get("content") for m in pruned]
        assert summary_content in contents
        assert "short ask" in contents


class TestPrunePreCheckpointItemsSummaryBudget:
    checkpoint = {"type": "compaction", "encrypted_content": "blob_cp"}
    budget = 600

    @pytest.mark.parametrize("char", ["x", "\u0416"])
    def test_oversized_summary_keeps_framed_head_once(self, char):
        text = _standalone_summary_content("FIRST LINE\n" + char * 4000)
        summary = {"role": "assistant", "content": text}
        ask = {"role": "user", "content": "Old ask"}
        notice = {"role": "user", "content": "Background notification"}
        items = [summary, ask, summary, self.checkpoint, notice]
        original = deepcopy(items)
        result = prune_pre_checkpoint_items(items, retained_summary_token_budget=self.budget)
        assert items == original
        assert len(result) == 4
        assert result == [self.checkpoint, ask, result[2], notice]
        content = result[2]["content"]
        assert content.startswith(SUMMARY_PREFIX)
        assert "FIRST LINE" in content and "chars omitted here" in content
        assert content.endswith(_SUMMARY_END_MARKER)
        assert _approx_tokens(content) <= self.budget
        assert classify_summary_content(content) == "standalone"
        assert is_compaction_summary_message(result[2])
        assert prune_pre_checkpoint_items(result, retained_summary_token_budget=self.budget) == result

    def test_merged_source_sheds_prior_context(self):
        source = {"role": "tool", "content": _merged_summary_content("prior " * 1000),
                  COMPRESSED_SUMMARY_METADATA_KEY: True}
        result = prune_pre_checkpoint_items(
            [{"type": "function_call_output"}, self.checkpoint],
            item_sources=[source, None], retained_summary_token_budget=self.budget,
        )
        assert result[1]["content"] == _standalone_summary_content("body")
        assert _approx_tokens(result[1]["content"]) <= self.budget

    @pytest.mark.parametrize("kind", [None, "input_text", "output_text"])
    def test_live_request_and_part_shape_survive(self, kind):
        tail = "\n\nLIVE REQUEST  \n"
        text = _standalone_summary_content("x" * 4000) + tail
        part = {"type": kind, "text": text, "extra": 1}
        item = {"role": "assistant" if kind == "output_text" else "user",
                "content": [part] if kind else text, COMPRESSED_SUMMARY_METADATA_KEY: True}
        original = deepcopy(item)
        result = prune_pre_checkpoint_items([item, self.checkpoint], retained_summary_token_budget=self.budget)
        assert item == original
        content = result[1]["content"]
        if kind:
            assert content == [{"type": kind, "text": content[0]["text"]}]
            content = content[0]["text"]
        assert content.endswith(_SUMMARY_END_MARKER + tail)
        assert _approx_tokens(content) <= self.budget

    def _prune(self, *contents, budget=600):
        items = [{"role": "assistant", "content": c, COMPRESSED_SUMMARY_METADATA_KEY: True} for c in contents]
        return prune_pre_checkpoint_items([*items, self.checkpoint], retained_summary_token_budget=budget)

    def test_nested_merged_carrier_uses_last_handoff(self):
        prior = _merged_summary_content("older context")
        text = f"{_MERGED_PRIOR_CONTEXT_HEADER}\n{prior}\n\n{_MERGED_SUMMARY_DELIMITER}"
        text += "\n\n" + _standalone_summary_content("ACTIVE " + "x" * 4000)
        kept = self._prune("  " + text)[1]["content"]
        assert kept.startswith(SUMMARY_PREFIX + "\nACTIVE ") and "chars omitted here" in kept
        assert classify_summary_content(kept) == "standalone"
        assert _approx_tokens(kept) <= self.budget

    def test_ambiguous_boundaries_are_dropped(self):
        quoted = _standalone_summary_content("quote " + _SUMMARY_END_MARKER + "x" * 4000)
        tail = _standalone_summary_content("x" * 4000) + "\n\nREQUEST " + _MERGED_SUMMARY_DELIMITER
        late_quote = _standalone_summary_content("x" * 4000 + _SUMMARY_END_MARKER + " quoted history")
        assert self._prune(late_quote) == [self.checkpoint]
        assert self._prune(quoted) == [self.checkpoint]
        assert self._prune(tail) == [self.checkpoint]

    def test_exact_fit_after_shedding_prior(self):
        standalone = _standalone_summary_content("body")
        merged = _merged_summary_content("x" * 4000)
        assert self._prune(merged, budget=_approx_tokens(standalone))[1]["content"] == standalone

    @pytest.mark.parametrize("prefix", [_HISTORICAL_SUMMARY_PREFIXES[0], LEGACY_SUMMARY_PREFIX], ids=["historical", "legacy"])
    def test_old_prefixes_survive(self, prefix):
        text = _standalone_summary_content("x" * 4000).replace(SUMMARY_PREFIX, prefix)
        kept = self._prune("  " + text)[1]["content"]
        assert kept.startswith(prefix) and "chars omitted here" in kept
        assert classify_summary_content(kept) == "standalone"
        assert _approx_tokens(kept) <= self.budget

    def test_attached_skill_safety_rule_survives(self):
        text = _standalone_summary_content("x" * 4000 + "\n\n" + SKILL_SAFETY_RULE)
        kept = self._prune(text, budget=800)[1]["content"]
        assert kept.index("chars omitted here") < kept.index(SKILL_SAFETY_RULE)
        assert _approx_tokens(kept) <= 800

    @pytest.mark.parametrize("with_image", [False, True])
    def test_chat_source_is_flattened(self, with_image):
        parts = [{"type": "text", "text": _standalone_summary_content("x" * 4000)}]
        if with_image:
            parts.append({"type": "image_url", "image_url": {"url": "synthetic"}})
        source = {"role": "user", "content": parts, COMPRESSED_SUMMARY_METADATA_KEY: True}
        result = prune_pre_checkpoint_items(
            [{"type": "message"}, self.checkpoint], item_sources=[source, None],
            retained_summary_token_budget=self.budget,
        )
        kept = result[1]["content"]
        assert result[1]["role"] == "user" and isinstance(kept, str)
        assert "chars omitted here" in kept and _approx_tokens(kept) <= self.budget

    def test_multipart_item_is_not_rewritten(self):
        parts = [{"type": "output_text", "text": _standalone_summary_content("x" * 4000)},
                 {"type": "output_text", "text": "second part"}]
        assert self._prune(parts) == [self.checkpoint]

    def test_unsafe_newest_leaves_budget_and_logs_counts_once(self, caplog):
        text = _standalone_summary_content("x" * 4000)
        with caplog.at_level("INFO", logger="agent.compaction.native_compaction"):
            result = self._prune(text, "unsafe private text " * 300)
        assert "chars omitted here" in result[1]["content"]
        logs = [m for m in caplog.messages if m.startswith("Native checkpoint retention:")]
        assert len(logs) == 1 and "elided 1" in logs[0] and "dropped 1" in logs[0]
        assert "private text" not in logs[0]

    def test_unsafe_elision_still_drops_summary(self):
        text = _standalone_summary_content("x" * 4000)
        mixed = [{"type": "input_text", "text": text}, {"type": "input_image"}]
        for content, budget in [(text, 10), (text.split(_SUMMARY_END_MARKER)[0], self.budget),
                                (mixed, self.budget), ("unknown" + text, self.budget)]:
            item = {"role": "assistant", "content": content, COMPRESSED_SUMMARY_METADATA_KEY: True}
            assert prune_pre_checkpoint_items([item, self.checkpoint], retained_summary_token_budget=budget) == [self.checkpoint]


class TestPrunePreCheckpointItemsIdempotency:
    def test_duplicate_summary_text_is_not_retained_twice(self):
        """A repeated checkpoint sequence can leave the same summary text
        present at more than one pre-checkpoint position; retention must
        stay idempotent rather than duplicate it (#90975 blocking review,
        required item 5)."""
        summary_content = _standalone_summary_content("same body")
        items = [
            {"role": "assistant", "content": summary_content, COMPRESSED_SUMMARY_METADATA_KEY: True},
            {"role": "user", "content": "mid ask"},
            {"role": "assistant", "content": summary_content, COMPRESSED_SUMMARY_METADATA_KEY: True},
            {"type": "compaction", "encrypted_content": "blob_cp"},
            {"role": "user", "content": "Ask"},
        ]

        pruned = prune_pre_checkpoint_items(items)

        matches = [m for m in pruned if m.get("content") == summary_content]
        assert len(matches) == 1

    def test_re_pruning_an_already_pruned_result_is_stable(self):
        summary_content = _standalone_summary_content("stable body")
        items = [
            {"role": "assistant", "content": summary_content, COMPRESSED_SUMMARY_METADATA_KEY: True},
            {"role": "user", "content": "ask"},
            {"type": "compaction", "encrypted_content": "blob_cp"},
        ]

        once = prune_pre_checkpoint_items(items)
        twice = prune_pre_checkpoint_items(once)
        assert once == twice


class TestPrunePreCheckpointItemsLiveCompressorEmissions:
    """Exercise the real ``ContextCompressor`` marker renderer instead of a
    hand-built stand-in, for both standalone and merge-into-tail shapes
    (#90975 blocking review, required item 5)."""

    def test_standalone_live_marker_is_retained(self):
        rendered = ContextCompressor._with_summary_prefix("Live handoff body")
        assert ContextCompressor.classify_summary_content(rendered) == "standalone"

        items = [
            {"role": "assistant", "content": rendered, COMPRESSED_SUMMARY_METADATA_KEY: True},
            {"type": "compaction", "encrypted_content": "blob_cp"},
            {"role": "user", "content": "Ask"},
        ]
        pruned = prune_pre_checkpoint_items(items)
        assert any(m.get("content") == rendered for m in pruned)

    def test_merged_tail_summary_is_retained_and_classified_merged(self):
        merged = _merged_summary_content("earlier preserved turn text")
        assert ContextCompressor.classify_summary_content(merged) == "merged"

        items = [
            {"role": "assistant", "content": merged, COMPRESSED_SUMMARY_METADATA_KEY: True},
            {"type": "compaction", "encrypted_content": "blob_cp"},
            {"role": "user", "content": "Ask"},
        ]
        pruned = prune_pre_checkpoint_items(items)
        assert any(m.get("content") == merged for m in pruned)


def _checkpoint_message(item_id: str = "rs_cp1", blob: str = "cp_blob_1"):
    """An assistant message carrying a replayable native-compaction checkpoint."""
    return {
        "role": "assistant",
        "content": "",
        "codex_reasoning_items": [
            {"type": "compaction", "encrypted_content": blob, "id": item_id},
        ],
    }


class TestChatMessagesToResponsesInputSummaryCarrierLoss:
    """Adapter-level witnesses for the second blocking review (#90976):
    ``prune_pre_checkpoint_items`` only ever saw whatever ``_is_summary_item``
    could recover from an already-converted Responses ``item`` — but two
    real merge-into-tail carrier shapes lose or shadow the summary content
    during ``_chat_messages_to_responses_input`` itself, *before* pruning
    ever runs:

    * a tool-result carrier becomes a typed ``function_call_output`` (no
      ``content``/``role`` survive the conversion at all), and
    * an assistant carrier with a stale ``codex_message_items`` sidecar
      replays the pre-merge exact message item instead of the rewritten
      (summary-bearing) ``content``.

    These feed real chat messages, shaped exactly the way
    ``ContextCompressor.compress()`` merge-into-tail produces them (same
    ``COMPRESSED_SUMMARY_METADATA_KEY`` stamp, same merge delimiters/end
    marker), through the real ``_chat_messages_to_responses_input`` with a
    replayed checkpoint — not a hand-built Responses item passed straight
    to the pruner.
    """

    @pytest.mark.parametrize("role,kind", [("user", "input_text"), ("assistant", "output_text")])
    @pytest.mark.parametrize("oversized", [False, True])
    @pytest.mark.parametrize("codex", [False, True])
    def test_checkpoint_summary_wire_shape(self, role, kind, oversized, codex):
        from agent.transports.codex import ResponsesApiTransport

        transport = ResponsesApiTransport()
        body = "ACTIVE_TASK" + ("x" * (5 * RETAINED_SUMMARY_TOKEN_BUDGET) if oversized else "")
        text = _standalone_summary_content(body)
        messages = [
            {"role": "user", "content": "OLD_ASK"},
            {"role": role, "content": text, COMPRESSED_SUMMARY_METADATA_KEY: True},
            _checkpoint_message(),
            {"role": "user", "content": "[ASYNC DELEGATION BATCH COMPLETE — deleg_test]"},
        ]
        for tail in ([], [{"role": "user", "content": "NEW_ASK"}]):
            rows = messages + tail
            kwargs = transport.build_kwargs(
                model="gpt-5.5", messages=rows, tools=[], is_codex_backend=codex,
                context_management=[{"type": "compaction", "compact_threshold": 100000}],
            )
            wire = transport.preflight_kwargs(kwargs, sanitize_harmony_tokens=True)
            checkpoint, old, summary, *rest = wire["input"]
            assert wire["context_management"] and checkpoint["type"] == "compaction"
            assert _extract_item_text(old) == "OLD_ASK"
            assert _extract_item_text(rest[-1]) == rows[-1]["content"]
            kept = _extract_item_text(summary)
            assert summary["role"] == role
            assert summary["content"] == ([{"type": kind, "text": kept}] if codex else kept)
            if oversized:
                assert "ACTIVE_TASK" in kept and "chars omitted here" in kept
                assert kept.endswith(_SUMMARY_END_MARKER)
            else:
                assert kept == text

    def test_oversized_source_survives_checkpoint_replay(self):
        from agent.codex_responses_adapter import _chat_messages_to_responses_input

        text = _standalone_summary_content("x" * (5 * RETAINED_SUMMARY_TOKEN_BUDGET))
        messages = [
            {"role": "user", "content": "Old ask"},
            {"role": "assistant", "content": [{"type": "text", "text": text}],
             COMPRESSED_SUMMARY_METADATA_KEY: True},
            _checkpoint_message(),
            {"role": "user", "content": "Background notification"},
        ]
        checkpoint, ask, summary, *_, notice = _chat_messages_to_responses_input(
            messages, native_compaction_eligible=True,
        )
        assert checkpoint["type"] == "compaction"
        assert _extract_item_text(ask) == "Old ask"
        assert _extract_item_text(notice) == "Background notification"
        kept = summary["content"]
        assert classify_summary_content(kept) == "standalone" and "chars omitted here" in kept
        assert _approx_tokens(kept) <= RETAINED_SUMMARY_TOKEN_BUDGET

    def test_tool_result_merge_carrier_summary_survives_the_adapter(self):
        from agent.codex_responses_adapter import _chat_messages_to_responses_input

        merged = _merged_summary_content("preserved tool context")
        messages = [
            {"role": "user", "content": "please do the thing"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "do_thing", "arguments": "{}"},
                }],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": merged,
                COMPRESSED_SUMMARY_METADATA_KEY: True,
            },
            _checkpoint_message(),
            {"role": "user", "content": "next ask after checkpoint"},
        ]

        items = _chat_messages_to_responses_input(
            messages, native_compaction_eligible=True,
        )

        # The summary survives, exactly once, as a plain message item —
        # never as a `function_call_output` (which the pruner cannot see,
        # and which would orphan the dropped `function_call` it used to
        # pair with).
        assert not any(
            isinstance(it, dict) and it.get("type") == "function_call_output"
            for it in items
        )
        matches = [
            it for it in items
            if isinstance(it, dict) and _extract_item_text(it) == merged
        ]
        assert len(matches) == 1
        assert matches[0].get("type") != "function_call_output"

        # And the newest checkpoint still leads the wire.
        assert items[0].get("type") == "compaction"

    def test_assistant_merge_carrier_with_stale_replay_summary_survives(self):
        from agent.codex_responses_adapter import _chat_messages_to_responses_input

        merged = _merged_summary_content("preserved assistant context")
        messages = [
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                # Rewritten by the compressor merge — this is what must
                # reach the wire.
                "content": merged,
                COMPRESSED_SUMMARY_METADATA_KEY: True,
                # Stale sidecar captured BEFORE the merge rewrote the
                # content above. The exact-replay path prefers this over
                # `content` for prefix-cache continuity, which is exactly
                # what shadows the summary (#90976).
                "codex_message_items": [{
                    "type": "message",
                    "role": "assistant",
                    "id": "msg_stale_1",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "stale pre-merge answer"}],
                }],
            },
            _checkpoint_message(),
            {"role": "user", "content": "next ask"},
        ]

        items = _chat_messages_to_responses_input(
            messages, native_compaction_eligible=True,
        )

        assert not any(
            isinstance(it, dict) and _extract_item_text(it) == "stale pre-merge answer"
            for it in items
        )
        matches = [
            it for it in items
            if isinstance(it, dict) and _extract_item_text(it) == merged
        ]
        assert len(matches) == 1
        assert items[0].get("type") == "compaction"


class TestPrunePreCheckpointItemsMalformedInputs:
    def test_handles_none_non_dict_and_empty_items_safely(self):
        assert prune_pre_checkpoint_items(None) is None
        assert prune_pre_checkpoint_items([]) == []

        items = [
            None,
            123,
            "raw_string",
            {"role": "user", "content": "Valid user ask"},
            {"type": "compaction", "encrypted_content": "blob"},
        ]
        pruned = prune_pre_checkpoint_items(items)
        assert len(pruned) == 2
        assert pruned[0]["type"] == "compaction"
        assert pruned[1]["content"] == "Valid user ask"
