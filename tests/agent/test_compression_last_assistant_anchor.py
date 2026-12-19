"""Compaction must not deactivate the just-delivered assistant reply (#118900).

Measured cause (Desktop macOS client, Hermes 0.21.4): a reply that had just
finished streaming was folded into the compaction summary by engine-driven
preflight maintenance and its row archived (active=0). The Desktop renders the
active set, so the reply vanished from the surface on next render while its
content stayed on disk.

The built-in compressor keeps the latest visible reply in the tail
(``_ensure_last_assistant_message_in_tail``), but plugin engines (e.g. LCM)
implement their own ``compress()`` without that guard — and nothing enforces
the invariant at the durable commit layer. ``compress_context`` is the one
choke point every engine and every path (threshold preflight, engine
maintenance, manual /compress; in-place and rotation) routes through, so the
guard lives there, next to ``_ensure_compressed_has_user_turn``.
"""

import pytest

from agent.context_compressor import SUMMARY_PREFIX
from agent.conversation_compression_reply_anchor import (
    _ensure_compressed_keeps_last_assistant_reply,
)
from persistence.conversation.messages import ConversationRequest, TranscriptView
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
import itertools

# Trailing whitespace on purpose: a conforming engine may hand the row back stripped.
REPLY = "x" * 200 + " just-delivered verdict report the user is still reading.  "

SUMMARY = "[Recent Summary (d0, node 490)]\n\nEarlier turns summarized."
FOLLOWER = "Thanks, one more question."


def _assert_no_same_role_adjacency(messages):
    """Strict alternation, tool rows included: a tool-call assistant is an assistant row
    too, so never assistant;assistant (or user;user / tool;tool) anywhere in the view."""
    roles = [m.get("role") for m in messages]
    assert not any(a == b for a, b in itertools.pairwise(roles)), f"same-role adjacency in {roles}"


def _count_reply(messages):
    return sum(
        1 for m in messages
        if m.get("role") == "assistant" and (m.get("content") or "").strip() == REPLY.strip()
    )


@pytest.mark.parametrize(
    "kept_shape",
    [
        pytest.param(lambda: REPLY.strip(), id="stripped"),
        pytest.param(lambda: [{"type": "text", "text": REPLY}], id="parts_list"),
    ],
)
def test_normalized_twin_of_reply_counts_as_present(kept_shape):
    """A conforming engine that keeps the reply whitespace-stripped or with parts-list
    content is NOT a dropped reply: exactly one copy stays, and the reinsertion must never
    manufacture assistant;assistant adjacency (strict-alternation invariant)."""
    original = [
        {"role": "user", "content": "Audit the auth module."},
        {"role": "assistant", "content": "Short ack."},
        {"role": "user", "content": "Go deeper, full report."},
        {"role": "assistant", "content": REPLY, "finish_reason": "stop"},
        {"role": "user", "content": FOLLOWER},
    ]
    compressed = [
        {"role": "user", "content": SUMMARY},
        {"role": "assistant", "content": kept_shape()},
        {"role": "user", "content": FOLLOWER},
    ]

    inserted = _ensure_compressed_keeps_last_assistant_reply(original, compressed)

    assert inserted is None
    assert len(compressed) == 3
    assistant_rows = [m for m in compressed if m.get("role") == "assistant"]
    assert len(assistant_rows) == 1
    _assert_no_same_role_adjacency(compressed)


def test_older_assistant_at_slot_absorbs_the_delivered_reply():
    """#144546: the engine kept an older assistant row ("noted") exactly where the delivered reply
    would go. Inserting a peer would create assistant;assistant, so the delivered TEXT is merged
    into that older row instead of being dropped: no row is added, alternation holds, and the
    reply the user just read is still in the context the next turn builds on."""
    original = [
        {"role": "user", "content": "Audit the auth module."},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "ok"},
        {"role": "assistant", "content": REPLY, "finish_reason": "stop"},
        {"role": "user", "content": FOLLOWER},
    ]
    compressed = [
        {"role": "user", "content": SUMMARY},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": FOLLOWER},
    ]

    inserted = _ensure_compressed_keeps_last_assistant_reply(original, compressed)

    assert inserted is None, "the reply must not be inserted as a peer row"
    assert len(compressed) == 3
    _assert_no_same_role_adjacency(compressed)
    merged = compressed[1]["content"]
    assert merged.startswith("noted"), "the older row keeps its own text first"
    assert REPLY.strip() in merged, "the delivered reply text must survive the compaction"
    assert compressed[2]["content"] == FOLLOWER


def test_parts_list_neighbour_keeps_its_shape():
    """An engine that re-rendered the retained row as a parts list must not have it flattened to a
    string: the delivered text joins as one more text part."""
    original = [
        {"role": "user", "content": "Audit the auth module."},
        {"role": "assistant", "content": [{"type": "text", "text": "noted"}]},
        {"role": "user", "content": "ok"},
        {"role": "assistant", "content": REPLY, "finish_reason": "stop"},
        {"role": "user", "content": FOLLOWER},
    ]
    compressed = [
        {"role": "user", "content": SUMMARY},
        {"role": "assistant", "content": [{"type": "text", "text": "noted"}]},
        {"role": "user", "content": FOLLOWER},
    ]

    assert _ensure_compressed_keeps_last_assistant_reply(original, compressed) is None

    merged = compressed[1]["content"]
    assert isinstance(merged, list)
    assert merged[0] == {"type": "text", "text": "noted"}
    assert merged[-1] == {"type": "text", "text": REPLY.strip()}
    _assert_no_same_role_adjacency(compressed)


def test_neighbour_without_visible_text_is_not_rewritten():
    """Reasoning-only rows are out of scope: an assistant neighbour with no visible content has
    nothing to merge into, so the old skip stands and the row is left exactly as the engine built
    it (no content invented, no row added)."""
    original = [
        {"role": "user", "content": "Audit the auth module."},
        {"role": "assistant", "content": "noted"},
        {"role": "assistant", "content": REPLY, "finish_reason": "stop"},
        {"role": "user", "content": FOLLOWER},
    ]
    compressed = [
        {"role": "user", "content": SUMMARY},
        {"role": "assistant", "content": None},
        {"role": "user", "content": FOLLOWER},
    ]

    assert _ensure_compressed_keeps_last_assistant_reply(original, compressed) is None
    assert len(compressed) == 3
    assert compressed[1]["content"] is None
    _assert_no_same_role_adjacency(compressed)


def test_compaction_handoff_neighbour_is_not_rewritten():
    """The assistant row at the slot can be the engine's compaction handoff (its summary standing
    in for the whole folded region). That row is not an older reply, so the delivered text must not
    be folded into it: the handoff identity has to survive verbatim."""
    original = [
        {"role": "user", "content": "persisted question"},
        {"role": "assistant", "content": "persisted answer"},
        {"role": "user", "content": FOLLOWER},
    ]
    handoff = {"role": "assistant", "content": "[CONTEXT COMPACTION] summary"}
    compressed = [handoff]

    assert _ensure_compressed_keeps_last_assistant_reply(original, compressed) is None
    assert compressed == [handoff]
    assert compressed[0]["content"] == "[CONTEXT COMPACTION] summary"


def test_tool_call_neighbour_is_still_skipped():
    """A tool-call assistant is a neighbour the merge must NOT touch: its row owns an atomic call
    group, so the reply is left folded (and logged) rather than merged into the call."""
    original = [
        {"role": "user", "content": "Audit the auth module."},
        {"role": "assistant", "content": REPLY, "finish_reason": "stop"},
        {"role": "user", "content": FOLLOWER},
    ]
    compressed = [
        {"role": "user", "content": SUMMARY},
        *_tool_chain("call_1"),
    ]

    assert _ensure_compressed_keeps_last_assistant_reply(original, compressed) is None
    assert [m.get("role") for m in compressed] == ["user", "assistant", "tool"]
    assert compressed[1]["content"] is None
    _assert_no_same_role_adjacency(compressed)


def _tool_chain(*call_ids):
    """Content-less tool-call assistants + their ``tool`` results, one round per id."""
    rows = []
    for call_id in call_ids:
        calls = [{"id": call_id, "type": "function", "function": {"name": "f", "arguments": "{}"}}]
        rows += [
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "content": "ok", "tool_call_id": call_id},
        ]
    return rows


def _seed(tmp_path, tail_rows, fold, follower):
    """A real store with the persisted history, a stub engine returning ``fold``, and the
    live list ending on the just-typed ``follower`` turn (unpersisted, like production)."""
    import os
    from unittest.mock import MagicMock, patch

    db = storage_handle(tmp_path)
    session_id = "E2E_118900_REPLY"
    seed_session(db, session_id, "cli")
    rows = [
        ("user", "Audit the auth module."),
        ("assistant", "Short ack."),
        ("user", "Go deeper, full report."),
    ]
    for i in range(6):
        rows += [("user", f"bulk q {i} " + "q" * 80), ("assistant", f"bulk a {i} " + "a" * 80)]
    for row in [*rows, *tail_rows, ("assistant", REPLY)]:
        seed_messages(db, session_id, row if isinstance(row, dict) else {"role": row[0], "content": row[1]})
    # Production live dicts carry _row_id + timestamp (session flush stamps both).
    messages = [
        *conversation(db, session_id, ConversationRequest(include_row_ids=True)),
        {"role": "user", "content": follower},
    ]
    assert isinstance(messages[-2].get("_row_id"), int) and messages[-2].get("timestamp") is not None

    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            platform="telegram",
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )
    engine = MagicMock()
    engine.compress.return_value = fold
    engine.compression_count = 1
    engine.last_prompt_tokens = 0
    engine.last_completion_tokens = 0
    engine._last_summary_error = None
    engine._last_compress_aborted = False
    engine._last_summary_auth_failure = False
    engine._last_aux_model_failure_model = None
    engine._last_aux_model_failure_error = None
    agent.context_compressor = engine
    return db, session_id, messages, agent


def _compress(agent, messages):
    from agent.conversation_compression import CompressionCommitFence

    agent._persist_user_message_idx = len(messages) - 1
    out_messages, _ = agent._compress_context(
        messages, "sys", approx_tokens=120_000,
        commit_fence=CompressionCommitFence(),
    )
    return out_messages


class TestEngineDropsReplyEndToEnd:
    """Full ``_compress_context`` with a stub engine that mimics the measured
    LCM fold (long just-delivered reply summarized away, next-turn user row
    kept): the reply row must stay ACTIVE in state.db after commit, while
    genuinely old rows are still archived (compression itself keeps working)."""

    def _compress_and_read(self, db, session_id, agent, messages, tail_role):
        out_messages = _compress(agent, messages)
        live = conversation(db, session_id)
        live_contents = [m.get("content") for m in live]
        # Compression still folds: the superseded early rows are archived, not live.
        assert "Short ack." not in live_contents
        assert "Go deeper, full report." not in live_contents
        # The model-facing list and the durable active set both alternate strictly and
        # neither ends on an assistant row: the trailing turn is the one the loop is about
        # to answer, so the old reply must never read as its answer.
        for view in (out_messages, live):
            _assert_no_same_role_adjacency(view)
            assert view[-1].get("role") == tail_role
        return live, live_contents

    @pytest.mark.parametrize("todo_store", [False, True], ids=["dropped", "dropped_with_todo_store"])
    def test_reply_row_stays_active_after_commit(self, tmp_path, todo_store):
        """LCM-shaped fold: summary + next-turn tail only; the long reply gone. With an
        active todo store the snapshot fold rewrites the trailing user row, so the reply
        must be back in place BEFORE it runs."""
        fold = [{"role": "user", "content": SUMMARY}, {"role": "user", "content": FOLLOWER}]
        db, session_id, messages, agent = _seed(tmp_path, [], fold, FOLLOWER)
        if todo_store:
            agent._todo_store._items = [{"id": "t1", "content": "inspect image", "status": "pending"}]

        live, live_contents = self._compress_and_read(db, session_id, agent, messages, tail_role="user")

        assert _count_reply(live) == 1, "just-delivered reply left the active set after compaction"
        assert any(str(c).startswith(FOLLOWER) for c in live_contents)
        # Display projection (include_compacted): the reply renders once, not as archived
        # original + fresh twin.
        display = conversation(
            db, session_id,
            ConversationRequest(view=TranscriptView.DISPLAY, include_lineage=True, include_row_ids=True),
        )
        assert _count_reply(display) == 1

    @pytest.mark.parametrize(
        ("call_ids", "skip_reason"),
        [
            # Unique ids: the only slot is assistant-adjacent to the first call row.
            pytest.param(("call_1", "call_2"), "strict role alternation", id="unique_ids"),
            # A provider that reuses one id for every call (llama.cpp, see
            # ``_dedupe_tool_call_ids``): the ids cannot locate the slot, so the reply must
            # not be bound to a later round and land mid-chain.
            pytest.param(("call_0", "call_0", "call_0"), "reuse tool-call ids", id="constant_ids"),
            # Bridge ids ``call_id|item_id`` pair on the call half (coalesce_tool_call_id),
            # so distinct item ids behind one call id are still a reused id.
            pytest.param(
                ("call_0|fc_1", "call_0|fc_2", "call_0|fc_3"), "reuse tool-call ids", id="composite_ids",
            ),
        ],
    )
    def test_tool_chain_slot_is_skipped(self, tmp_path, call_ids, skip_reason, caplog):
        """Mid-turn compaction: the engine folded the new user turn into the summary but kept
        the current tool chain (content-less tool-call assistants + tool results). The
        recovery is SKIPPED (logged) rather than committed as assistant;assistant or placed
        inside the chain: strict alternation beats recovery."""
        # Canonical summary prefix so the user-turn anchor can tell the summary from a
        # real turn and restore the dropped user turn behind the reply.
        fold = [{"role": "user", "content": SUMMARY_PREFIX + " earlier turns."}, *_tool_chain(*call_ids)]
        db, session_id, messages, agent = _seed(tmp_path, [], fold, FOLLOWER)
        # The tool rounds already live after the new user turn; the engine keeps them.
        messages += fold[1:]

        with caplog.at_level("WARNING", logger="agent.conversation_compression_reply_anchor"):
            live, _ = self._compress_and_read(db, session_id, agent, messages, tail_role="tool")

        # No legal slot: the reply is not recovered, the chain is untouched, and the skip is
        # logged so the operator can find the reply on disk. (The user-turn anchor's own
        # placement inside the chain is pre-existing and not asserted.)
        assert _count_reply(live) == 0
        assert all(m.get("tool_calls") for m in live if m.get("role") == "assistant")
        assert len([m for m in live if m.get("tool_calls")]) == len(call_ids)
        assert any(
            "not reinserting" in r.getMessage() and skip_reason in r.getMessage() for r in caplog.records
        )

    def test_older_assistant_at_slot_absorbs_the_reply(self, tmp_path):
        """The engine kept an older assistant row ("noted") right where the reply would go, with
        "ok" twins around it. Inserting a peer would create assistant;assistant, so the delivered
        text is merged into that row (#144546): no extra row, alternation intact, and the reply the
        user just read is still in the active set."""
        fold = [
            {"role": "user", "content": SUMMARY},
            {"role": "assistant", "content": "noted"},
            {"role": "user", "content": "ok"},
        ]
        db, session_id, messages, agent = _seed(
            tmp_path, [("user", "ok"), ("assistant", "noted"), ("user", "ok")], fold, "ok",
        )

        out_messages = _compress(agent, messages)

        live = conversation(db, session_id)
        live_contents = [str(m.get("content")) for m in live]
        for view in (out_messages, live):
            _assert_no_same_role_adjacency(view)
            assert view[-1].get("role") == "user"
        # One assistant row, not two: the reply never becomes a peer of "noted".
        assert _count_reply(live) == 0
        # ...but the text the user read survives inside the row that took its slot, before the
        # last "ok" that followed it (chronology holds).
        absorbed = [i for i, content in enumerate(live_contents) if "noted" in content]
        assert len(absorbed) == 1
        assert REPLY.strip() in live_contents[absorbed[0]]
        assert absorbed[0] < live_contents.index("ok", absorbed[0])

    @pytest.mark.parametrize(
        "fold_mode",
        ["kept_later_round", "kept_only_final_text", "dropped_entire_reply"],
    )
    def test_multi_row_reply_keeps_earlier_assistant_text_after_commit(self, tmp_path, fold_mode):
        """#166356: [assistant text A + tool_call][tool][tool round][assistant text B] must not
        silently fold away text A when compaction splits between A and B or drops the reply."""
        lead_text = "Part 1 of the delivered answer before checking the file."
        lead_round = [
            {
                "role": "assistant", "content": lead_text,
                "tool_calls": [{"id": "c_lead", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
            },
            {"role": "tool", "content": "file snippet", "tool_call_id": "c_lead"},
        ]
        mid_round = _tool_chain("c_mid")
        kept_tail = (
            [*mid_round, {"role": "assistant", "content": REPLY}, {"role": "user", "content": FOLLOWER}]
            if fold_mode == "kept_later_round"
            else [{"role": "assistant", "content": REPLY}, {"role": "user", "content": FOLLOWER}]
            if fold_mode == "kept_only_final_text"
            else []
        )
        fold = (
            [{"role": "user", "content": SUMMARY}, *({**m, "_compaction_tail": True} for m in kept_tail)]
            if kept_tail
            else [{"role": "user", "content": SUMMARY}, {"role": "user", "content": FOLLOWER}]
        )

        db, session_id, messages, agent = _seed(
            tmp_path, [("user", "Inspect the file and summarize."), *lead_round, *mid_round], fold, FOLLOWER,
        )
        live, _ = self._compress_and_read(db, session_id, agent, messages, tail_role="user")

        def _count_text(rows, text):
            return sum(1 for m in rows if m.get("role") == "assistant" and (m.get("content") or "").strip() == text.strip())

        assert _count_text(live, lead_text) == 1, "leading text row A left the active set"
        assert _count_reply(live) == 1
        display = conversation(
            db, session_id,
            ConversationRequest(view=TranscriptView.DISPLAY, include_lineage=True, include_row_ids=True),
        )
        assert _count_text(display, lead_text) == 1
        assert _count_reply(display) == 1


def test_multi_row_reply_respects_shrink_budget():
    """When rescuing the whole multi-row reply would prevent compaction from shrinking, fall back
    to keeping the final reply (or skip the oversized prefix) so compaction still makes progress."""
    lead = {
        "role": "assistant", "content": "Part 1 analysis.",
        "tool_calls": [{"id": "c_big", "type": "function", "function": {"name": "dump", "arguments": "{}"}}],
    }
    huge_tool = {"role": "tool", "content": "Z" * 4000, "tool_call_id": "c_big"}
    final = {"role": "assistant", "content": "Part 2 conclusion."}
    original = [
        {"role": "user", "content": "short old q"},
        {"role": "assistant", "content": "short old a"},
        {"role": "user", "content": "inspect"},
        lead, huge_tool, final,
        {"role": "user", "content": FOLLOWER},
    ]
    # Summary is bigger than the old turn, so reinserting huge_tool would exceed rough_in,
    # while reinserting just `final` still shrinks the transcript.
    compressed = [{"role": "user", "content": SUMMARY + " " + "s" * 400}, {"role": "user", "content": FOLLOWER}]
    inserted = _ensure_compressed_keeps_last_assistant_reply(original, compressed)
    assert inserted is not None
    assert [m["content"] for m in compressed if m.get("role") == "assistant"] == ["Part 2 conclusion."]
    _assert_no_same_role_adjacency(compressed)

    # When `final` is already present, an oversized missing prefix must not undo shrinking.
    compressed_with_final = [
        {"role": "user", "content": SUMMARY + " " + "s" * 400},
        {"role": "assistant", "content": "Part 2 conclusion."},
        {"role": "user", "content": FOLLOWER},
    ]
    assert _ensure_compressed_keeps_last_assistant_reply(original, compressed_with_final) is None


def test_merged_summary_tail_reply_counts_as_present(caplog):
    """A reply row carrying ContextCompressor's merged-summary wrapper is still present and must
    not trigger a false strict-alternation warning."""
    from agent.context_compressor import (
        COMPRESSED_SUMMARY_METADATA_KEY,
        _MERGED_PRIOR_CONTEXT_HEADER,
        _MERGED_SUMMARY_DELIMITER,
        _SUMMARY_END_MARKER,
    )

    original = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": REPLY},
        {"role": "user", "content": FOLLOWER},
    ]
    merged_reply = (
        f"{_MERGED_PRIOR_CONTEXT_HEADER}\n{REPLY}\n\n"
        f"{_MERGED_SUMMARY_DELIMITER}\n\n{SUMMARY_PREFIX}\nEarlier turns.\n\n{_SUMMARY_END_MARKER}"
    )
    compressed = [
        {"role": "user", "content": "q0"},
        {"role": "assistant", "content": merged_reply, COMPRESSED_SUMMARY_METADATA_KEY: True},
        {"role": "user", "content": FOLLOWER},
    ]
    with caplog.at_level("WARNING", logger="agent.conversation_compression_reply_anchor"):
        assert _ensure_compressed_keeps_last_assistant_reply(original, compressed) is None
    assert not caplog.records


@pytest.mark.parametrize("reuse_dict", [False, True], ids=["distinct_dicts", "reused_dict"])
def test_older_turn_text_twin_does_not_steal_reply_anchor(reuse_dict):
    """A surviving earlier-turn reply with identical text (e.g. 'Done.') must not count as the
    latest reply or anchor reinsertion of the latest turn's tool work into the older turn."""
    old = {"role": "user", "content": "Old task"}
    done = {"role": "assistant", "content": "Done."}
    lead = {
        "role": "assistant", "content": "Checking current task",
        "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
    }
    result = {"role": "tool", "content": "ok", "tool_call_id": "c"}
    nextq = {"role": "user", "content": "Next question"}
    original = [
        old, done,
        {"role": "user", "content": "omitted " + "x" * 2000}, {"role": "assistant", "content": "omitted"},
        {"role": "user", "content": "Current task"}, lead, result,
        done if reuse_dict else dict(done), nextq,
    ]
    compressed = [old, done, {"role": "user", "content": "summary"}, nextq]

    inserted = _ensure_compressed_keeps_last_assistant_reply(original, compressed)

    assert inserted is not None
    assert [m["content"] for m in compressed] == [
        "Old task", "Done.", "summary", "Checking current task", "ok", "Done.", "Next question",
    ]
    _assert_no_same_role_adjacency(compressed)


def test_responses_api_tool_call_id_variant_pairs_in_reply_slice():
    """Responses API tool calls carrying call_id + id/response_item_id pair with results keyed by
    any variant (e.g. fc_c), consuming one pending call per matching tool result."""
    call = {
        "call_id": "call_c", "id": "fc_c", "response_item_id": "fc_c",
        "type": "function", "function": {"name": "read", "arguments": "{}"},
    }
    lead = {"role": "assistant", "content": "Checking current task", "tool_calls": [call]}
    result = {"role": "tool", "content": "ok", "tool_call_id": "fc_c"}
    done = {"role": "assistant", "content": "Done."}
    nextq = {"role": "user", "content": "Next question"}
    original = [
        {"role": "user", "content": "omitted " + "x" * 2000}, {"role": "assistant", "content": "omitted"},
        {"role": "user", "content": "Current task"}, lead, result, done, nextq,
    ]
    compressed = [{"role": "user", "content": "summary"}, dict(done), nextq]

    inserted = _ensure_compressed_keeps_last_assistant_reply(original, compressed)

    assert inserted is not None
    assert [m["content"] for m in compressed] == [
        "summary", "Checking current task", "ok", "Done.", "Next question",
    ]
    _assert_no_same_role_adjacency(compressed)


def test_no_follower_reply_restored_after_current_prompt_not_older_twin():
    """Idle compaction (no followers): the trailing prompt that preceded the reply is a boundary, so
    an older identical 'Done.' does not count as the reply and the round lands after 'Current'."""
    lead = {
        "role": "assistant", "content": "Checking",
        "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
    }
    original = [
        {"role": "user", "content": "Old"}, {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "omitted " + "x" * 2000}, {"role": "assistant", "content": "omitted"},
        {"role": "user", "content": "Current"}, lead,
        {"role": "tool", "content": "ok", "tool_call_id": "c"}, {"role": "assistant", "content": "Done."},
    ]
    compressed = [{"role": "user", "content": "Old"}, {"role": "assistant", "content": "Done."},
                  {"role": "user", "content": "Current"}]

    assert _ensure_compressed_keeps_last_assistant_reply(original, compressed) is not None
    assert [m["content"] for m in compressed] == ["Old", "Done.", "Current", "Checking", "ok", "Done."]


@pytest.mark.parametrize("opener", ["Old", "Old (edited)", "[Earlier Summary]"])
def test_no_follower_reply_restored_after_plugin_summary_not_older_twin(opener):
    """Idle compaction: a non-canonical plugin summary ending the transcript is a boundary too (even
    when the older prompt was edited or summarized away), so the reply is not spliced into the older turn."""
    lead = {
        "role": "assistant", "content": "Checking",
        "tool_calls": [{"id": "c", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
    }
    original = [
        {"role": "user", "content": "Old"}, {"role": "assistant", "content": "Done."},
        {"role": "user", "content": "x" * 2000}, {"role": "assistant", "content": "omitted"},
        {"role": "user", "content": "Current"}, lead,
        {"role": "tool", "content": "ok", "tool_call_id": "c"}, {"role": "assistant", "content": "Done."},
    ]
    compressed = [{"role": "user", "content": opener}, {"role": "assistant", "content": "Done."},
                  {"role": "user", "content": SUMMARY}]

    assert _ensure_compressed_keeps_last_assistant_reply(original, compressed) is not None
    assert [m["content"] for m in compressed] == [opener, "Done.", SUMMARY, "Checking", "ok", "Done."]


def _diagnostic_row():
    return {
        "role": "assistant",
        "content": "diagnostic only",
        "display_kind": "hidden",
        "message_uid": "diagnostic",
        "display_metadata": {"notification_category": "diagnostic"},
    }


def test_hidden_diagnostic_cannot_displace_a_delivered_reply():
    """A muted diagnostic row with display_kind='hidden' is model context, not a visible reply."""
    old = {"role": "assistant", "content": "older reply", "message_uid": "older"}
    delivered = {"role": "assistant", "content": "user-visible verdict", "message_uid": "delivered"}
    follow = {"role": "user", "content": "continue"}
    original = [
        {"role": "user", "content": "initial ask"},
        old,
        {"role": "user", "content": "detail " * 80},
        delivered,
        {"role": "user", "content": "internal wake", "display_kind": "hidden"},
        _diagnostic_row(),
        follow,
    ]
    folded = [{"role": "user", "content": "summary"}, old, follow]

    assert _ensure_compressed_keeps_last_assistant_reply(original, folded) is None
    assert folded[1]["content"] == "older reply\n\nuser-visible verdict"
    assert folded[1]["_absorbed_message_uids"] == ["delivered"]
    assert old["content"] == "older reply"


@pytest.mark.parametrize(
    "kept",
    [
        pytest.param(_diagnostic_row(), id="hidden_carrier"),
        pytest.param({"role": "assistant", "content": "diagnostic only"}, id="text_only_copy"),
    ],
)
def test_hidden_diagnostic_cannot_own_an_older_reply_slot(kept):
    """A hidden diagnostic neither acts as a merge target nor validates a text-only copy as an older reply."""
    from copy import deepcopy

    follow = {"role": "user", "content": "continue"}
    original = [
        {"role": "user", "content": "internal wake", "display_kind": "hidden"},
        _diagnostic_row(),
        {"role": "user", "content": "detail " * 80},
        {"role": "assistant", "content": "user-visible verdict"},
        follow,
    ]
    if kept.get("display_kind") == "hidden":
        # A known hidden carrier stays protected even if an unrelated visible reply had identical text.
        original[:0] = [
            {"role": "user", "content": "previous ask"},
            {"role": "assistant", "content": "diagnostic only"},
        ]
    folded = [{"role": "user", "content": "summary"}, deepcopy(kept), follow]
    before = deepcopy(folded)

    assert _ensure_compressed_keeps_last_assistant_reply(original, folded) is None
    assert folded == before, "a hidden diagnostic does not own an older delivered-reply slot"
