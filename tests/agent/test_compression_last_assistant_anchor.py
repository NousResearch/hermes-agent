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
from agent.compaction.transcript_anchors import _ensure_compressed_keeps_last_assistant_reply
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
    from agent.compaction.conversation_compression import CompressionCommitFence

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

        with caplog.at_level("WARNING", logger="agent.compaction.transcript_anchors"):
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

    @pytest.mark.parametrize("kept_final", [False, True])
    def test_mid_turn_replay_keeps_archived_tool_round_in_display_only(self, tmp_path, kept_final):
        """#173645: an old round can leave the prompt without disappearing from the chat."""
        from agent.model_metadata import estimate_messages_tokens_rough as cost

        large, dump, small, result = _tool_chain("bulk", "check")
        large["content"] = "Reading the full report."
        dump["content"] = "data " * 24000
        small["content"] = "Checking the totals."
        db, session_id, _, agent = _seed(
            tmp_path, [("user", "Review this report."), large, dump, small, result], [], FOLLOWER,
        )
        seed_messages(db, session_id, {"role": "user", "content": FOLLOWER}, *_tool_chain("current"))
        messages = conversation(db, session_id, ConversationRequest(include_row_ids=True))
        tail = messages[-4:] if kept_final else messages[-3:]
        fold = [{"role": "user", "content": SUMMARY}, *({**m, "_compaction_tail": True} for m in tail)]
        agent.context_compressor.compress.return_value = fold
        before = cost(messages)
        reclaimed = before - cost(fold)

        live, _ = self._compress_and_read(db, session_id, agent, messages, tail_role="tool")
        display = conversation(db, session_id, ConversationRequest(view=TranscriptView.DISPLAY))

        assert before - cost(live) >= reclaimed // 2
        assert [m["tool_call_id"] for m in live if m["role"] == "tool"] == ["check", "current"]
        assert [m.get("content") for m in live[1:5]] == [small["content"], "ok", REPLY.strip(), FOLLOWER]
        assert [m["tool_call_id"] for m in display if m["role"] == "tool"] == ["bulk", "check", "current"]
        assert _count_reply(live) == _count_reply(display) == 1
        assert [m.get("content") for m in display].count(large["content"]) == 1

    @pytest.mark.parametrize("overhead", ["system", "tools", "hud", "none"])
    @pytest.mark.parametrize("mid_turn", [True, False], ids=["mid-turn", "preflight"])
    def test_replay_respects_request_headroom(self, tmp_path, overhead, mid_turn):
        """Half the transcript savings can still put a schema-heavy request over the trigger."""
        from agent.model_metadata import estimate_request_tokens_rough
        from agent.turn_surface_tools import request_tools

        call, report = _tool_chain("previous")
        call["content"], report["content"] = "Reading the report.", "x" * 9000
        db, sid, _, agent = _seed(tmp_path, [("user", "q" * 40000), call, report], [], FOLLOWER)
        current = _tool_chain("current") if mid_turn else []
        seed_messages(db, sid, {"role": "user", "content": FOLLOWER}, *current)
        messages = conversation(db, sid, ConversationRequest(include_row_ids=True))
        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": SUMMARY}, *({**m, "_compaction_tail": True} for m in messages[-len(current) - 1:]),
        ]
        prompt = agent._cached_system_prompt = "p" * 16000 if overhead == "system" else "sys"
        agent.tools = [{"type": "function", "function": {
            "name": "f", "description": "d" * 16000 if overhead == "tools" else "read",
        }}]
        if overhead == "hud":
            # A HUD turn adds a direct definition without changing the session's tool list.
            agent._turn_surface_tools = ({"type": "function", "function": {
                "name": "computer_use", "description": "d" * 16000,
            }},)
        schemas = request_tools(agent, agent.tools)
        agent.context_compressor.threshold_tokens = 5500

        active = ["current"] if mid_turn else []
        out = _compress(agent, messages)
        for rows in (out, conversation(db, sid)):
            assert estimate_request_tokens_rough(rows, system_prompt=prompt, tools=schemas) < 5500
            tools = [m["tool_call_id"] for m in rows if m["role"] == "tool"]
            assert tools == (["previous"] if overhead == "none" else []) + active
            assert _count_reply(rows) == 1
        display = conversation(db, sid, ConversationRequest(view=TranscriptView.DISPLAY))
        assert [m["tool_call_id"] for m in display if m["role"] == "tool"] == ["previous", *active]

    @pytest.mark.parametrize("large", [False, True], ids=["fits", "requires-user-headroom"])
    def test_summary_only_fold_reserves_the_follow_up_before_replay(self, tmp_path, large):
        """A restored request belongs after the previous answer, even when the engine kept neither."""
        from agent.model_metadata import estimate_request_tokens_rough
        from session_rules.turns import SUMMARY_PREFIX

        call, report = _tool_chain("previous")
        call["content"], report["content"] = "Reading the report.", "x" * 9000
        request = FOLLOWER + ("r" * 16000 if large else "")
        db, sid, messages, agent = _seed(tmp_path, [("user", "q" * 40000), call, report], [], request)
        agent.context_compressor.compress.return_value = [{"role": "user", "content": SUMMARY_PREFIX + "Report"}]
        agent.context_compressor.threshold_tokens = 5500
        agent._retain_seeded_system_prompt = True
        agent._cached_system_prompt, agent.tools = "sys", []

        out = _compress(agent, messages)
        for rows in (out, conversation(db, sid)):
            assert estimate_request_tokens_rough(rows, system_prompt=agent._cached_system_prompt, tools=agent.tools) < 5500
            assert rows[-1]["content"] == request
            assert rows[-2]["content"].strip() == REPLY.strip()
            assert [m["tool_call_id"] for m in rows if m["role"] == "tool"] == ([] if large else ["previous"])
        display = conversation(db, sid, ConversationRequest(view=TranscriptView.DISPLAY))
        assert [m["tool_call_id"] for m in display if m["role"] == "tool"] == ["previous"]
        assert _count_reply(display) == 1
        assert [m.get("content") for m in display].count(request) == 1

    @pytest.mark.parametrize("fits", [True, False], ids=["whole-batch", "cut-between-results"])
    def test_mid_turn_budget_replays_parallel_results_together(self, tmp_path, fits):
        call, small, other, bulk = _tool_chain("status", "report")
        call["content"] = "Checking both sources."
        call["tool_calls"].extend(other["tool_calls"])
        if not fits:
            bulk["content"] = "data " * 24000
        # Results arrived out of order. The small result fits by itself in either case.
        db, sid, _, agent = _seed(tmp_path, [("user", "Review both."), call, bulk, small], [], FOLLOWER)
        seed_messages(db, sid, {"role": "user", "content": FOLLOWER}, *_tool_chain("current"))
        messages = conversation(db, sid, ConversationRequest(include_row_ids=True))
        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": SUMMARY}, *({**m, "_compaction_tail": True} for m in messages[-3:]),
        ]

        out = _compress(agent, messages)
        live = conversation(db, sid)
        display = conversation(db, sid, ConversationRequest(view=TranscriptView.DISPLAY))
        for view, keep in ((out, fits), (live, fits), (display, True)):
            calls = [tc["id"] for row in view for tc in row.get("tool_calls") or []]
            results = [row["tool_call_id"] for row in view if row["role"] == "tool"]
            assert calls == (["status", "report", "current"] if keep else ["current"])
            assert results == (["report", "status", "current"] if keep else ["current"])
            assert _count_reply(view) == 1

    def test_older_assistant_at_slot_is_not_displaced(self, tmp_path):
        """The engine kept an older assistant row ("noted") right where the reply would go,
        with "ok" twins around it: reinsertion would either create assistant;assistant or
        put the newest reply before an older one. Invariant beats recovery."""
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
        live_contents = [m.get("content") for m in live]
        for view in (out_messages, live):
            _assert_no_same_role_adjacency(view)
            assert view[-1].get("role") == "user"
        # The reply is not forced in beside "noted", and chronology holds ("noted" still
        # precedes the last "ok" that followed it).
        assert _count_reply(live) == 0
        assert live_contents.index("noted") < len(live_contents) - 1 == live_contents.index("ok")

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


def test_mid_turn_replay_shares_one_budget_across_missing_groups():
    first, earlier, kept, middle, last, later = _tool_chain("first", "kept", "last")
    first["content"], last["content"] = "First check.", "Last check."
    earlier["content"] = later["content"] = "x" * 8000
    middle["content"] = "y" * 20000
    final = {"role": "assistant", "content": REPLY}
    active = [{"role": "user", "content": FOLLOWER}, *_tool_chain("current")]
    original = [
        {"role": "user", "content": "q" * 2000},
        first, earlier, kept, middle, last, later, final, *active,
    ]
    compressed = [{"role": "user", "content": SUMMARY}, kept, middle, *active]

    _ensure_compressed_keeps_last_assistant_reply(original, compressed)

    # Either missing group fits by itself. The retained middle costs nothing to restore.
    assert [m["tool_call_id"] for m in compressed if m["role"] == "tool"] == ["kept", "last", "current"]
    assert _count_reply(compressed) == 1
    _assert_no_same_role_adjacency(compressed)


def test_mid_turn_replay_keeps_a_large_final_answer():
    from types import SimpleNamespace

    from agent.model_metadata import estimate_request_tokens_rough

    call, result = _tool_chain("previous")
    call["content"] = "Checking the report."
    final = {"role": "assistant", "content": "verdict " * 400}
    active = [{"role": "user", "content": FOLLOWER}, *_tool_chain("current")]
    original = [{"role": "user", "content": "x" * 40000}, call, result, final, *active]
    compressed = [{"role": "user", "content": SUMMARY + "s" * 13500}, *active]
    agent = SimpleNamespace(
        context_compressor=SimpleNamespace(threshold_tokens=5500), _cached_system_prompt="p" * 6000, tools=[],
    )
    assert estimate_request_tokens_rough(compressed, system_prompt=agent._cached_system_prompt) < 5500

    _ensure_compressed_keeps_last_assistant_reply(original, compressed, agent=agent)

    # The closing answer alone crosses the trigger. Keep it once, without the earlier tool round.
    assert estimate_request_tokens_rough(compressed, system_prompt=agent._cached_system_prompt) > 5500
    assert compressed[1]["content"] == final["content"]
    assert compressed[2:] == active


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
    with caplog.at_level("WARNING", logger="agent.compaction.transcript_anchors"):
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
