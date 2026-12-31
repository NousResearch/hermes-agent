"""Tests for native compaction summary retention during pre-checkpoint pruning (#90975).

``prune_pre_checkpoint_items`` previously dropped every pre-checkpoint item
whose ``role`` was not ``"user"`` — which silently deleted Hermes' own local
compression summaries (``role="assistant"``) from the wire on every native
compaction turn. These tests cover the fix's summary retention path, its
reliance on the canonical ``agent.compaction.context_compressor`` provenance check (not
an ad-hoc heuristic), framing-safe elision, and idempotency.
"""

import pytest

from agent.compaction.context_compressor import (
    COMPRESSED_SUMMARY_METADATA_KEY,
    ContextCompressor,
    SUMMARY_PREFIX,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
)
from agent.compaction.modes.native import (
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
        """Retention walks newest-first, so the summary sits AFTER the ask: it is retained first, and
        a summary that drew on the user budget (~500 tokens against 10) would drop the older ask."""
        summary_content = _standalone_summary_content("x" * 2000)
        items = [
            {"role": "user", "content": "short ask"},
            {"role": "assistant", "content": summary_content, COMPRESSED_SUMMARY_METADATA_KEY: True},
            {"type": "compaction", "encrypted_content": "blob_cp"},
        ]

        pruned = prune_pre_checkpoint_items(
            items, retained_user_token_budget=10, retained_summary_token_budget=10_000
        )

        assert pruned[0]["type"] == "compaction"
        assert [m.get("content") for m in pruned[1:]] == ["short ask", summary_content]


class TestPrunePreCheckpointItemsSummaryBudget:
    @pytest.mark.parametrize("codex", [False, True])
    @pytest.mark.parametrize("role", ["assistant", "user"])
    def test_protected_handoff_reaches_checkpoint_wire_once(self, codex, role):
        from agent.compaction.attempt import SKILL_SAFETY_RULE
        from agent.compaction.skills import (
            _LEAN_USER_MESSAGES_HEADING, _build_recovery_footer, format_user_quotes,
        )
        from agent.transports.codex import ResponsesApiTransport
        from tools.results import ARCHIVE_LIST_HEADING

        snapshot = ("## Historical Task Snapshot\nUser asked: Explain ## Context Recovery, "
                    f"## Skill Safety Rule and {ARCHIVE_LIST_HEADING}")
        constraints = "## Constraints & Preferences\nNever publish."
        correction = "## Errors & Fixes\nCorrection: only verify."
        quotes = format_user_quotes(_LEAN_USER_MESSAGES_HEADING, [
            "> STOP, do not run.\n> ## Completed Actions\n> " + "Ж" * 12000 + " END QUOTE",
        ])
        protected = (quotes + _build_recovery_footer("session_example", 35)
                     + "\n\n" + SKILL_SAFETY_RULE + "\n\n" + ARCHIVE_LIST_HEADING + "\n/example/output")
        body = (snapshot + "\n\n" + constraints + "\n\n## Completed Actions\n" + "history " * 30000
                + "\n\n" + correction + "\n\n## Detailed Session Log (oldest first)\n"
                + "log " * 40000 + protected)
        summary = {"role": role, "content": _standalone_summary_content(body)}
        messages = [
            {"role": "user", "content": "OLD ASK"}, summary, summary,
            {**_checkpoint_message(), "content": "after checkpoint"},
            {"role": "user", "content": "[ASYNC DELEGATION BATCH COMPLETE — deleg_test]"},
            {"role": "user", "content": "NEW ASK"},
        ]
        transport = ResponsesApiTransport()
        kwargs = transport.build_kwargs(
            model="gpt-5.5", messages=messages, tools=[], is_codex_backend=codex,
            context_management=[{"type": "compaction", "compact_threshold": 100000}],
        )
        wire = transport.preflight_kwargs(kwargs, sanitize_harmony_tokens=True)
        checkpoint, old, retained, follower, notice, new = wire["input"]
        assert _extract_item_text(follower) == "after checkpoint"
        assert checkpoint["type"] == "compaction"
        assert [_extract_item_text(row) for row in (old, notice, new)] == [
            messages[i]["content"] for i in (0, -2, -1)
        ]
        kept = _extract_item_text(retained)
        assert retained["role"] == role
        kind = "input_text" if role == "user" else "output_text"
        assert retained["content"] == ([{"type": kind, "text": kept}] if codex else kept)
        assert kept.startswith(SUMMARY_PREFIX) and "chars omitted here" in kept
        assert snapshot in kept and constraints in kept and correction in kept
        assert kept.endswith(protected + "\n\n" + _SUMMARY_END_MARKER)
        assert _approx_tokens(kept) <= RETAINED_SUMMARY_TOKEN_BUDGET

    @pytest.mark.parametrize("codex", [False, True])
    @pytest.mark.parametrize("count", [1243, 1380, 1428])
    @pytest.mark.parametrize("variant", ["current", "historical", "near-miss"])
    def test_only_terminal_archive_list_is_rebounded_on_replay(self, codex, count, variant):
        from agent.compaction.attempt import SKILL_SAFETY_RULE
        from agent.compaction.skills import _LEAN_USER_MESSAGES_HEADING, _build_recovery_footer
        from agent.transports.codex import ResponsesApiTransport
        from tools.results import bounded_archive_list

        paths = [f"~/example/cache/pruned/20260101T010101Z_terminal_{i:06d}_abcdefghijklmnopqrstuvwx012.json"
                 for i in range(count)]
        archive = bounded_archive_list(paths, max_chars=999999)
        footer = _build_recovery_footer("session_example", 35)
        if variant != "current":
            footer = (
                "\n\n## Context Recovery\nThe 35 compacted message(s) remain fully preserved in "
                "session history. If you need any detail this summary does not carry "
                "(exact command output, file contents, error text, earlier reasoning), recover it with: "
                "session_search(query='<keywords>', session_id='session_example') — "
                "do not guess at lost specifics when you can look them up."
            )
            if variant == "near-miss":
                footer = footer.replace("earlier reasoning", "earlier visible messages")
        front = (f"{SUMMARY_PREFIX}\n{_LEAN_USER_MESSAGES_HEADING}\n> NEVER_PUBLISH; ONLY_INSPECT\n> "
                 + "abc " * 7500 + footer)
        tail = f"\n\n{SKILL_SAFETY_RULE}\n\n{_SUMMARY_END_MARKER}\n\nLIVE ASK  \n"
        original = front + archive + tail
        assert _approx_tokens(original) > RETAINED_SUMMARY_TOKEN_BUDGET
        transport = ResponsesApiTransport()
        kwargs = transport.build_kwargs(
            model="gpt-5.5", tools=[], is_codex_backend=codex,
            messages=[{"role": "user", "content": original}, _checkpoint_message(),
                      {"role": "user", "content": "NEW ASK"}],
            context_management=[{"type": "compaction", "compact_threshold": 100000}],
        )
        wire = transport.preflight_kwargs(kwargs, sanitize_harmony_tokens=True)["input"]
        if variant == "near-miss":
            assert len(wire) == 3 and _extract_item_text(wire[-1]) == "NEW ASK"
            return
        checkpoint, retained, _, new = wire
        assert checkpoint["type"] == "compaction" and _extract_item_text(new) == "NEW ASK"
        expected = front + bounded_archive_list(paths) + tail
        assert paths[-1] in expected and "older archived output(s) not listed" in expected
        assert retained["content"] == ([{"type": "input_text", "text": expected}] if codex else expected)
        assert _approx_tokens(expected) <= RETAINED_SUMMARY_TOKEN_BUDGET

        # A quoted, repeated, already bounded or mixed list is not our appendix.
        for invalid in ("\n\n> " + archive.lstrip(), archive + archive, archive + "\n- not a path",
                        archive + "\nNOT_ARCHIVE", bounded_archive_list(paths, max_chars=len(archive) - 1)):
            row = {"role": "user", "content": front + invalid + tail}
            assert prune_pre_checkpoint_items([row, checkpoint]) == [checkpoint]

    @pytest.mark.parametrize("codex", [False, True])
    @pytest.mark.parametrize("count", [220, 780, 1020, 1380])
    def test_elide_prose_before_considering_archive_fallback(self, count, codex):
        from agent.compaction.skills import _build_recovery_footer, _LEAN_RECOVERY_HEADING
        from agent.transports.codex import ResponsesApiTransport
        from tools.results import bounded_archive_list

        paths = [f"/sandbox/profile/cache/pruned/20260101T010101Z_terminal_{i:06d}_abcdefghijklmnopqrstuvwx012345.json"
                 for i in range(count)]
        archive = bounded_archive_list(paths, max_chars=999999)
        recovery = _build_recovery_footer("session_example", 35)
        end = f"\n\n{_SUMMARY_END_MARKER}\n\nLIVE ASK  \n"
        front = f"{SUMMARY_PREFIX}\n## Completed Actions\n" + "status " * 20000
        fake = f"\n\n{_LEAN_RECOVERY_HEADING}\nDocumentation example: session_search("
        cases = [
            recovery + archive,
            recovery + archive.replace(paths[1], "/test/cache/pruned/a.json NEVER_DEPLOY /cache/pruned/b.json"),
            fake + archive,
            recovery + "\n\n> quoted sample" + recovery + archive,
            recovery + archive.replace(paths[1], paths[0]),
            recovery + archive.replace(paths[1], "/other/cache/pruned/other.txt"),
        ]
        for suffix in cases:
            transport = ResponsesApiTransport()
            kwargs = transport.build_kwargs(
                model="gpt-5.5", tools=[], is_codex_backend=codex,
                messages=[{"role": "user", "content": front + suffix + end}, _checkpoint_message(),
                          {"role": "user", "content": "NEW ASK"}],
                context_management=[{"type": "compaction", "compact_threshold": 100000}],
            )
            wire = transport.preflight_kwargs(kwargs, sanitize_harmony_tokens=True)["input"]
            assert wire[0]["type"] == "compaction" and _extract_item_text(wire[-1]) == "NEW ASK"
            if count == 1380 and suffix != recovery + archive:
                assert len(wire) == 3  # cannot fit, and not safe to rewrite
                continue
            assert len(wire) == 4
            kept = wire[1]["content"][0]["text"] if codex else wire[1]["content"]
            expected = recovery + bounded_archive_list(paths) if count == 1380 else suffix
            assert kept.endswith(expected + end)
            assert "chars omitted here" in kept and _approx_tokens(kept) <= RETAINED_SUMMARY_TOKEN_BUDGET

    def test_nested_handoff_exact_fit_and_unsafe_boundaries(self, caplog):
        from session_rules.turns import LEGACY_SUMMARY_PREFIX, _HISTORICAL_SUMMARY_PREFIXES

        checkpoint = {"type": "compaction", "encrypted_content": "blob_cp"}
        prior = _merged_summary_content("earlier " * 2000)
        wrapper = f"{_MERGED_PRIOR_CONTEXT_HEADER}\n{prior}\n\n{_MERGED_SUMMARY_DELIMITER}\n\n"
        tail = "\n\nLIVE ASK  \n"

        def replay(text, budget):
            part = {"type": "input_text", "text": text}
            item = {"role": "user", "content": [part], COMPRESSED_SUMMARY_METADATA_KEY: True}
            result = prune_pre_checkpoint_items([item, checkpoint], retained_summary_token_budget=budget)
            assert part["text"] == text
            return result[1:]

        for prefix in (SUMMARY_PREFIX, *_HISTORICAL_SUMMARY_PREFIXES, LEGACY_SUMMARY_PREFIX):
            short = f"{prefix}\n## Context Recovery\nsession_example\n\n{_SUMMARY_END_MARKER}{tail}"
            budget = _approx_tokens(short)
            [row] = replay(wrapper + short, budget)
            assert row["content"] == [{"type": "input_text", "text": short}]
            assert not replay(wrapper + short, budget - 1)
            long = short.replace("## Context Recovery", "x" * 10000 + "\n\n## Context Recovery")
            [row] = replay(wrapper + long, budget + 200)
            kept = row["content"][0]["text"]
            assert kept.startswith(prefix) and kept.endswith(short[len(prefix):])
            assert _approx_tokens(kept) <= budget + 200
        for marker in (_SUMMARY_END_MARKER, _MERGED_SUMMARY_DELIMITER + "\n" + short):
            assert not replay(wrapper + long + marker, budget + 200)
        assert "handoff" in caplog.text and "LIVE ASK" not in caplog.text

    def test_oversized_summary_is_dropped_whole_not_sliced(self):
        """A summary that cannot fit the remaining budget is dropped
        entirely rather than character-sliced (#90975 blocking review,
        required item 3): slicing can corrupt the handoff prefix / end
        marker that keeps the summary non-active."""
        long_summary = _standalone_summary_content("Summary line " * 500)
        items = [
            {"role": "assistant", "content": long_summary, COMPRESSED_SUMMARY_METADATA_KEY: True},
            {"type": "compaction", "encrypted_content": "blob_cp"},
            {"role": "user", "content": "Ask"},
        ]

        pruned = prune_pre_checkpoint_items(items, retained_summary_token_budget=100)

        assert not any(m.get(COMPRESSED_SUMMARY_METADATA_KEY) for m in pruned)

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
