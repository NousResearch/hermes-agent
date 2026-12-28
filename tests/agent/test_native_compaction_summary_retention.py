"""Tests for native compaction summary retention during pre-checkpoint pruning (#90975).

``prune_pre_checkpoint_items`` previously dropped every pre-checkpoint item
whose ``role`` was not ``"user"`` — which silently deleted Hermes' own local
compression summaries (``role="assistant"``) from the wire on every native
compaction turn. These tests cover the fix's summary retention path, its
reliance on the canonical ``agent.context_compressor`` provenance check (not
an ad-hoc heuristic), whole-or-drop truncation, and idempotency.
"""

from copy import deepcopy

import pytest

from agent.context_compressor import (
    COMPRESSED_SUMMARY_METADATA_KEY,
    ContextCompressor,
    SUMMARY_PREFIX,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
)
from agent.compaction.modes.native import (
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


_NOTICE = {"role": "user", "content": "[ASYNC DELEGATION BATCH COMPLETE — deleg_test]"}
_HISTORY = (
    "## User Messages (verbatim, newest first)\n> 第一\n> ## Completed Actions\n> НЕ ОТПРАВЛЯТЬ"
    "\n\n## Context Recovery\nsession_search(query='x')\narchive://first\narchive://last"
)


def _wire(rows, codex=True, **params):
    from agent.transports.codex import ResponsesApiTransport

    transport = ResponsesApiTransport()
    before = deepcopy(rows)
    kwargs = transport.build_kwargs(
        model="gpt-5.5", messages=rows, tools=params.pop("tools", []), is_codex_backend=codex,
        context_management=params.pop("management", [{"type": "compaction", "compact_threshold": 100000}]),
        **params,
    )
    wire = transport.preflight_kwargs(kwargs, sanitize_harmony_tokens=codex)
    assert rows == before
    return wire["input"]


@pytest.mark.parametrize("role,kind", [("user", "input_text"), ("assistant", "output_text")])
@pytest.mark.parametrize("oversized", [False, True])
@pytest.mark.parametrize("codex", [False, True])
@pytest.mark.parametrize("new", [False, True])
def test_checkpoint_summary_wire_shape(role, kind, oversized, codex, new):
    from agent.compaction.attempt import SKILL_SAFETY_RULE
    from agent.compaction.modes.native import RETAINED_SUMMARY_TOKEN_BUDGET, _approx_tokens

    chronicle = "## Completed Actions\n" + ("中" * 45000 if oversized else "step")
    state = "## Active State\nREADY\n## Key Decisions\nDECISION"
    body = "ACTIVE_TASK\n" + chronicle + "\n" + state + "\n" + _HISTORY + "\n" + SKILL_SAFETY_RULE
    text = _standalone_summary_content(body) + "\nLIVE_TAIL"
    rows = [
        {"role": "user", "content": "OLD_ASK"},
        {"role": role, "content": text, COMPRESSED_SUMMARY_METADATA_KEY: True},
        _checkpoint_message(), _NOTICE,
    ]
    if new:
        rows.append({"role": "user", "content": "NEW_ASK"})
    else:
        rows.extend([
            {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function",
                "function": {"name": "inspect", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "RESULT"},
        ])
    checkpoint, old, summary, *rest = _wire(rows, codex)
    assert checkpoint["type"] == "compaction" and _extract_item_text(old) == "OLD_ASK"
    assert sum(_extract_item_text(i) == _NOTICE["content"] for i in rest) == 1
    if new:
        assert _extract_item_text(rest[-1]) == "NEW_ASK"
    else:
        assert [item["type"] for item in rest[-2:]] == ["function_call", "function_call_output"]
    kept = _extract_item_text(summary)
    assert summary["role"] == role
    assert summary["content"] == ([{"type": kind, "text": kept}] if codex else kept)
    assert kept.startswith(SUMMARY_PREFIX) and kept.endswith(_SUMMARY_END_MARKER + "\nLIVE_TAIL")
    assert kept.count(SKILL_SAFETY_RULE) == 1 and _HISTORY in kept and state in kept
    assert _approx_tokens(kept) <= RETAINED_SUMMARY_TOKEN_BUDGET
    if oversized:
        assert "ACTIVE_TASK" in kept and "chars omitted here" in kept
    else:
        assert kept == text


def _history_rows(body):
    return [
        {"role": "user", "content": "OLD_ASK"},
        {"role": "assistant", "content": _standalone_summary_content("STALE")},
        {"role": "assistant", "content": _standalone_summary_content(body), COMPRESSED_SUMMARY_METADATA_KEY: True},
        _checkpoint_message(),
        {"role": "user", "content": "NEW_ASK"},
    ]


@pytest.mark.parametrize("notice", [_NOTICE, {"role": "user", "content": "NEW_ASK", "display_kind": "internal_notification"}])
def test_notice_cannot_revive_history_but_a_person_can_quote_it(notice):
    rows = _history_rows(_HISTORY)[:-1] + [notice]
    with pytest.raises(ValueError, match="reference-only"):
        _wire(rows)
    rows.append({"role": "user", "content": notice["content"], "display_metadata": {"presentation": "user"}})
    assert _extract_item_text(_wire(rows)[-1]) == notice["content"]


@pytest.mark.parametrize("body", [
    _HISTORY + "中" * 35000 + "NEVER SEND",
    "x" * 160000 + _SUMMARY_END_MARKER + " quoted history",
    "x" * 160000 + _MERGED_SUMMARY_DELIMITER,
])
def test_unrepresentable_newest_handoff_cannot_fall_back_to_stale(body):
    rows = _history_rows(body)
    with pytest.raises(ValueError, match="handoff|prior context"):
        _wire(rows)
    rows[-2]["codex_reasoning_items"][0]["_issuer_model"] = "other-model"
    for management in (None, [{"type": "compaction", "compact_threshold": 100000}]):
        plain = _wire(rows, management=management)
        assert not any(item["type"] == "compaction" for item in plain)
        assert _extract_item_text(plain[-1]) == "NEW_ASK"


def test_checkpoint_on_summary_source_replays_current_handoff_only_once():
    rows = _history_rows("## Completed Actions\n" + "x" * 160000 + "\n" + _HISTORY)
    carrier = rows[2]
    carrier.update(codex_reasoning_items=rows.pop(3)["codex_reasoning_items"], codex_message_items=[{
        "role": "assistant", "type": "message", "_codex_output_index": i,
        "content": [{"type": "output_text", "text": "stale replay " + _SUMMARY_END_MARKER}],
    } for i in (0, 2)])
    carrier["codex_reasoning_items"][0]["_codex_output_index"] = 1
    wire = _wire(rows)
    texts = [_extract_item_text(item) or "" for item in wire]
    assert sum(_HISTORY in text for text in texts) == 1
    assert not any("stale replay" in text for text in texts)
    assert texts[-1] == "NEW_ASK"



def test_wire_space_charges_schema_media_and_output_before_history():
    from agent.model_metadata import estimate_request_tokens_rough

    rows = _history_rows("## Completed Actions\n" + "中" * 35000 + "\n" + _HISTORY)
    tools = [{"type": "function", "function": {"name": "lookup", "description": "中" * 3000}}]
    rows[-1]["content"] = [{"type": "text", "text": "NEW_ASK"},
                           {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    small = _wire(rows, context_length=24000, max_tokens=4096, tools=tools, instructions="中" * 2000)
    assert any(_HISTORY in (_extract_item_text(i) or "") for i in small)
    assert estimate_request_tokens_rough(small, system_prompt="中" * 2000, tools=tools) < 24000 - 4096
    assert small[-1]["content"][-1]["type"] == "input_image"
    with pytest.raises(ValueError, match="budget"):
        _wire(rows, context_length=8192, max_tokens=6000, tools=tools)
    with pytest.raises(ValueError, match="budget"):
        _wire(rows, retained_summary_token_budget=10)



@pytest.mark.parametrize("kind", [None, "input_text", "output_text"])
@pytest.mark.parametrize("char", ["中", "Ж", "x"])
def test_direct_replay_boundaries_keep_history_prior_and_live_suffix(kind, char):
    from agent.compaction.modes.native import _approx_tokens
    from agent.compaction.replay import ReplayBlocked

    tail = "\n\nLIVE REQUEST  \n"
    prior = f"{_MERGED_PRIOR_CONTEXT_HEADER}\nPRIOR\n\n{_MERGED_SUMMARY_DELIMITER}\n\n"
    text = prior + _standalone_summary_content("FIRST LINE\n" + char * 10000 + "\n" + _HISTORY) + tail
    item = {"role": "assistant" if kind == "output_text" else "user", COMPRESSED_SUMMARY_METADATA_KEY: True,
            "content": [{"type": kind, "text": text}] if kind else text}
    items = [item, {"type": "compaction", "encrypted_content": "blob"}]
    for limit in (1300, _approx_tokens(text) - 1, _approx_tokens(text), _approx_tokens(text) + 1):
        result = prune_pre_checkpoint_items(items, retained_summary_token_budget=limit)
        assert len(result) == 2
        content = result[1]["content"]
        if kind:
            assert content[0]["type"] == kind
            content = content[0]["text"]
        assert _approx_tokens(content) <= limit
        assert content.startswith(prior + SUMMARY_PREFIX + "\nFIRST LINE")
        assert content.endswith(_HISTORY + "\n\n" + _SUMMARY_END_MARKER + tail)
        assert (content == text) == (limit >= _approx_tokens(text))
        assert prune_pre_checkpoint_items(result, retained_summary_token_budget=limit) == result
    with pytest.raises(ReplayBlocked):
        prune_pre_checkpoint_items(items, retained_summary_token_budget=100)


def test_preflight_estimator_prices_the_bounded_transport_projection():
    from types import SimpleNamespace
    from agent.codex_responses_adapter import estimate_native_responses_preflight_tokens
    from agent.model_metadata import estimate_request_tokens_rough

    rows = _history_rows("## Detailed Session Log (oldest first)\n" + "中" * 35000 + "\n" + _HISTORY)
    agent = SimpleNamespace(api_mode="codex_responses", provider="openai-codex", model="gpt-5.5",
                            base_url="https://chatgpt.com/backend-api/codex", max_tokens=4500, codex_responses_native_compaction="auto",
                            context_compressor=SimpleNamespace(context_length=24000))
    system = "be brief" * 200
    wire = _wire(rows, context_length=24000, max_tokens=4500, instructions=system)
    estimate = estimate_native_responses_preflight_tokens(agent, rows, system_prompt=system)
    assert estimate == estimate_request_tokens_rough(wire, system_prompt=system)
    agent.context_compressor.context_length = 4096
    with pytest.raises(ValueError, match="budget"):
        estimate_native_responses_preflight_tokens(agent, rows, system_prompt=system)



@pytest.mark.parametrize("after", [False, True])
def test_dropped_tool_history_is_not_an_open_exchange(after):
    from agent.compaction.replay import ReferenceOnly

    rows = _history_rows(_HISTORY)[:-2]
    rows.extend([
        {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function",
            "function": {"name": "inspect", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "RESULT"},
    ])
    rows.insert(1 if after else len(rows), _checkpoint_message())
    if after:
        rows.append({"role": "assistant", "content": "finished"})
    with pytest.raises(ReferenceOnly):
        _wire(rows + [_NOTICE])


def test_fixed_schema_and_escaped_prose_are_priced_on_the_final_wire():
    rows = _history_rows("## Completed Actions\n" + "a\n" * 90000 + "\n" + _HISTORY)
    tools = [{"type": "function", "function": {"name": "lookup", "description": "中" * 20000}}]
    with pytest.raises(ValueError, match="budget"):
        _wire(rows, context_length=24000, tools=tools)
    small = _wire(rows, context_length=24000)
    assert any(_HISTORY in (_extract_item_text(i) or "") for i in small)


def test_repeated_history_on_new_checkpoint_and_user_corrections():
    from agent.compaction.continuity import render_history
    from agent.compaction.replay import ReplayOverflow

    old = render_history([{"role": "user", "content": "old words"}], "first")
    current = render_history([{"role": "user", "content": "Never deploy"}], "second", carriers=[
        {"role": "assistant", "content": _standalone_summary_content(old), COMPRESSED_SUMMARY_METADATA_KEY: True},
    ])
    rows = _history_rows("## Completed Actions\n" + "x" * 150000 + current)
    rows.insert(3, {"role": "user", "content": "NEW CORRECTION " + "x" * 500 + " NO PUSH", "display_kind": "steer"})
    rows.append(_checkpoint_message("cp_2", "new_blob"))
    rows.append({"role": "user", "content": "Check only"})
    wire = _wire(rows)
    assert wire[0]["encrypted_content"] == "new_blob"
    texts = [_extract_item_text(i) or "" for i in wire]
    assert sum(current in t for t in texts) == 1
    assert [t for t in texts if t.strip()][-3:] == [rows[3]["content"], "NEW_ASK", "Check only"]
    with pytest.raises(ReplayOverflow):
        _wire(rows, retained_user_token_budget=100)


@pytest.mark.parametrize("current,kind", [(True, "notice"), (True, "user"), (False, "user")])
def test_agent_request_uses_turn_boundary_before_display_metadata_is_removed(tmp_path, monkeypatch, current, kind):
    from agent.compaction.replay import ReferenceOnly
    from agent.turn_context import build_api_messages
    from tests.agent.test_astra_oauth_native_compaction import _native_codex_agent

    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch)
    agent._current_turn_timestamp = 1
    rows = _history_rows("## Completed Actions\n" + "中" * 35000 + "\n" + _HISTORY)
    rows[-1] = {"role": "user", "content": _NOTICE["content"] if kind == "user" and current else "ordinary words",
                "display_metadata": {"presentation": kind}}
    messages, _ = build_api_messages(agent, rows, current_turn_user_idx=len(rows) - 1 if current else None,
                                     active_system_prompt="Rules", ext_prefetch_cache=None, plugin_user_context=None)
    assert "display_metadata" not in messages[-1]
    if kind == "notice" or not current:
        with pytest.raises(ReferenceOnly):
            agent._build_api_kwargs(messages, tools_for_api=[])
        return
    wire = agent._get_transport().preflight_kwargs(agent._build_api_kwargs(messages, tools_for_api=[]))
    assert wire["input"][0]["type"] == "compaction"
    assert _extract_item_text(wire["input"][-1]) == _NOTICE["content"]
    assert any(_HISTORY in (_extract_item_text(i) or "") for i in wire["input"])
    assert all("display_metadata" not in i and "_replay_source" not in i for i in wire["input"])



def test_no_checkpoint_has_identical_wire_and_no_replay_planning(monkeypatch):
    from agent.compaction.replay import ReplayBudget

    rows = [{"role": "user", "content": "plain question"}]
    expected = _wire(rows, management=None)
    assert expected == [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "plain question"}]}]
    monkeypatch.setattr(ReplayBudget, "for_request", lambda *args: pytest.fail("unexpected replay planning"))
    assert _wire(rows) == expected


def test_checkpoint_user_retention_does_not_require_the_whole_transcript():
    from agent.compaction.replay import ReferenceOnly

    rows = [{"role": "user", "content": "OLD_ASK" + "中" * 70000},
            {"role": "assistant", "content": "completed"},
            {"role": "user", "content": "recent"}, _checkpoint_message()]
    wire = _wire(rows + [{"role": "user", "content": "NEW_ASK"}])
    assert [t for i in wire if (t := _extract_item_text(i))] == ["recent", "NEW_ASK"]
    with pytest.raises(ReferenceOnly):
        _wire(rows[:2] + [_checkpoint_message(), _NOTICE])


def test_both_protected_handoffs_take_precedence_over_a_newer_chronicle():
    rows = _history_rows("## Detailed Session Log (oldest first)\n" + "中" * 35000 + "\n" + _HISTORY)
    original = _HISTORY.replace("第一", "previous")
    rows[1]["content"] = _standalone_summary_content(original)
    items = _wire(rows)
    assert original in _extract_item_text(items[2]) and _HISTORY in _extract_item_text(items[3])


def test_context_meter_can_report_an_unrepresentable_transcript_without_sending_it():
    from agent.codex_responses_adapter import NativeReplayRoute
    from agent.compaction.ui.display import _categories

    rows = _history_rows(_HISTORY + "中" * 35000)
    route = NativeReplayRoute(False, False, True, "codex_backend", "gpt-5.5")
    assert _categories("", "", [], rows, replay=route) == _categories("", "", [], rows, replay=None)
    with pytest.raises(ValueError, match="budget"):
        _wire(rows)


@pytest.mark.parametrize("current", [True, False])
def test_only_current_carrier_can_supply_live_words(tmp_path, monkeypatch, current):
    from agent.compaction.replay import ReferenceOnly
    from agent.turn_context import build_api_messages
    from session_rules.turns import _INFLIGHT_TASK_REPLAY_HEADER
    from tests.agent.test_astra_oauth_native_compaction import _native_codex_agent

    agent = _native_codex_agent("gpt-5.5", tmp_path, monkeypatch)
    agent._current_turn_timestamp = 1
    rows = _history_rows(_HISTORY)[:-1]
    rows[2]["role"] = "user"
    words = "Keep the archive local"
    rows[2]["content"] += "\n\n" + (words if current else _INFLIGHT_TASK_REPLAY_HEADER + "\n" + words)
    if not current:
        rows.append(_NOTICE)
    messages, _ = build_api_messages(agent, rows, current_turn_user_idx=2 if current else len(rows) - 1,
                                     active_system_prompt="Rules", ext_prefetch_cache=None, plugin_user_context=None)
    if not current:
        with pytest.raises(ReferenceOnly):
            agent._build_api_kwargs(messages, tools_for_api=[])
        return
    items = agent._get_transport().preflight_kwargs(agent._build_api_kwargs(messages, tools_for_api=[]))["input"]
    assert sum((_extract_item_text(i) or "").count(words) for i in items) == 1


def test_protected_summary_can_borrow_only_unused_replay_room():
    from agent.compaction.replay import ReplayOverflow
    from agent.model_metadata import estimate_messages_tokens_rough as price, estimate_tokens_rough

    body = _HISTORY + "中" * 49000 + " END PROTECTED"
    rows = _history_rows(body)
    rows.insert(-2, {"role": "user", "content": "中" * 12000})
    assert 48000 < estimate_tokens_rough(body) < 51000
    wire = _wire(rows, context_length=272000)
    assert any(body in (_extract_item_text(i) or "") for i in wire)
    assert any(_extract_item_text(i) == rows[-3]["content"] for i in wire)
    assert price(wire[1:-1]) <= 64000
    for params in ({}, {"context_length": 65536},
                   {"context_length": 272000, "retained_summary_token_budget": 32000}):
        with pytest.raises(ReplayOverflow):
            _wire(rows, **params)
    rows[-3]["content"] *= 2
    with pytest.raises(ReplayOverflow):
        _wire(rows, context_length=272000)
