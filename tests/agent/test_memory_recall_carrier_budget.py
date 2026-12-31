"""Recall a request still needs goes into Hermes' own block, so the current row never carries more than one.

A native-compaction Responses request that replays a checkpoint keeps the newest pre-checkpoint user item's head
within a retention budget. When a checkpoint lands mid-turn after a turn start that left a fact out (an older turn
showed it), the request needs that fact again. A second fenced block would repeat the fence and system note, so a
carrier the budget admits whole as one combined block could lose the appended fact. The stamp's block is rewritten as
the one block full injection writes; the user's text and the plugin context keep their bytes.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from agent.memory_context import build_memory_context_block, compose_user_api_content, stamp_recall_origin
from agent.memory_manager import MemoryManager
from agent.quoted_memory_block import relabel_imitated_memory_block
from tests.agent.test_memory_recall_effective_request import CHECKPOINT, _Codex, _user_blocks

A, B = "- channel 36", "- firmware 2.1"
RECALL = A + "\n" + B
PLUGIN = "PLUGIN NOTE: rack 4 telemetry <keep these exact bytes>"
BUDGET_CHARS = 64_000 * 4  # native_compaction.RETAINED_USER_MESSAGE_TOKEN_BUDGET, ASCII at 4 chars per token


def _ask(slack_tokens: int, lead: str = "CURRENT ASK: compare these captures. ") -> str:
    """An ASCII ask whose full-injection carrier (ask + one combined block) leaves ``slack_tokens`` of the budget."""
    return lead + "y" * (BUDGET_CHARS - 4 * slack_tokens - len(lead) - len(compose_user_api_content("", RECALL, "")))


def _midturn_checkpoint(ask: str, *, plugin: str = "") -> tuple[Any, list[dict]]:
    """A genuine A in an answered turn; this turn recalls A+B (A left out, B stamped), then a tool call carries a checkpoint."""
    older = _Codex([], A, "OLDER ASK: router-7 drops on 5 GHz")
    older.responses_input()
    with patch("agent.turn_context._collect_pre_llm_call_context", return_value=plugin), \
            patch.object(MemoryManager, "describe_recall", return_value="recalled 2 memories"):
        turn = _Codex(older.finish("Pinned it."), RECALL, ask)
        first = turn.responses_input()
    turn.ctx.messages += [
        {"role": "assistant", "content": "", "codex_reasoning_items": [CHECKPOINT],
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "noop", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    return turn, first


def _row(turn: Any) -> dict:
    return turn.ctx.messages[turn.ctx.current_turn_user_idx]


@pytest.mark.parametrize("slack", [1, 3])
def test_a_carrier_that_fits_as_one_combined_block_keeps_every_fact_after_a_midturn_checkpoint(slack):
    ask = _ask(slack)
    turn, first = _midturn_checkpoint(ask)
    assert _user_blocks(first)[-1] == [B]  # turn start: the older turn still shows A
    items = turn.responses_input()
    assert items[0]["type"] == "compaction"
    assert _user_blocks(items)[-1] == [RECALL]  # one fence, both facts, in the recall's order
    assert _row(turn)["api_content"] == compose_user_api_content(ask, RECALL, "")  # exactly full injection's bytes
    assert turn.status == ["recalled 2 memories"]  # one indicator, for the first request


def test_a_retry_after_the_merge_sends_the_same_bytes():
    turn, _ = _midturn_checkpoint(_ask(1))
    first = turn.responses_input()
    stamp = _row(turn)["api_content"]
    assert turn.responses_input() == first and _row(turn)["api_content"] == stamp


def test_the_users_text_and_the_plugin_context_keep_their_bytes():
    ask = "Is this old note right?\n" + build_memory_context_block(A) + "\nshort ask"  # a matching quote keeps dedup
    turn, first = _midturn_checkpoint(ask, plugin=PLUGIN)
    assert _user_blocks(first)[-1] == [B]  # the injected B; the user's A goes out marked as quoted
    turn.responses_input()
    stamp = _row(turn)["api_content"]
    assert stamp == compose_user_api_content(ask, RECALL, PLUGIN)
    # the ask as first sent and the plugin context verbatim, contiguous, Hermes' block last (the newest fence)
    assert stamp == relabel_imitated_memory_block(ask) + "\n\n" + PLUGIN + "\n\n" + build_memory_context_block(RECALL)


def test_a_stamp_with_only_plugin_context_keeps_the_block_at_the_budget():
    lead = "CURRENT ASK: compare these captures. "
    ask = lead + "y" * (BUDGET_CHARS - 4 - len(lead) - len(compose_user_api_content("", A, "")))  # one A block fits
    older = _Codex([], A, "OLDER ASK: router-7 drops on 5 GHz")
    older.responses_input()
    with patch("agent.turn_context._collect_pre_llm_call_context", return_value=PLUGIN * 40):
        turn = _Codex(older.finish("Pinned it."), A, ask)
        assert _user_blocks(turn.responses_input())[-1] == []  # every fact left out at turn start
    turn.ctx.messages += [
        {"role": "assistant", "content": "", "codex_reasoning_items": [CHECKPOINT],
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "noop", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    assert _user_blocks(turn.responses_input())[-1] == [A]  # the recall is reserved: the plugin tail is what is cut
    assert _row(turn)["api_content"] == compose_user_api_content(ask, A, PLUGIN * 40)


def _count_restamps(monkeypatch) -> list[str]:
    from agent import turn_context

    calls: list[str] = []
    real = turn_context._restamp_turn_row
    monkeypatch.setattr(turn_context, "_restamp_turn_row", lambda agent, msg, composed, recall="": calls.append(recall) or
                        real(agent, msg, composed, recall))
    return calls


def test_the_row_is_rewritten_only_when_a_fact_is_missing(monkeypatch):
    calls = _count_restamps(monkeypatch)  # a committed row would take one CAS write per rewrite
    turn, _ = _midturn_checkpoint(_ask(1))
    assert calls == []  # the turn start's stamp carries everything the first request needs
    turn.responses_input()
    turn.responses_input()
    assert calls == [RECALL]  # once, after the checkpoint; the retry reuses the stamp


def test_a_selecting_engine_turn_never_rewrites_its_full_stamp(monkeypatch):
    calls = _count_restamps(monkeypatch)
    with patch("agent.context_engine.host.engine_overrides_hook", lambda _engine, hook: hook == "select_context"):
        turn = _Codex([], RECALL, "short ask")
        assert _user_blocks(turn.responses_input())[-1] == [RECALL]  # judge off: the full recall at turn start
        turn.responses_input()
    assert calls == []


def test_without_a_checkpoint_the_older_copy_still_deduplicates():
    older = _Codex([], A, "OLDER ASK: router-7 drops on 5 GHz")
    older.responses_input()
    turn = _Codex(older.finish("Pinned it."), RECALL, _ask(1))
    turn.responses_input()
    assert _user_blocks(turn.responses_input())[-1] == [B]


def _stamped(content: str, recall: str, plugin: str = "") -> dict:
    row = {"role": "user", "content": content, "api_content": compose_user_api_content(content, recall, plugin)}
    stamp_recall_origin(row, recall)
    return row


def test_the_owned_block_is_the_attested_suffix():
    from agent.memory_context import extend_owned_recall

    row = _stamped("ask", B, PLUGIN)
    assert row["api_content"] == "ask\n\n" + PLUGIN + "\n\n" + build_memory_context_block(B)
    assert extend_owned_recall(row, row["api_content"], RECALL, A) == (compose_user_api_content("ask", RECALL, PLUGIN), RECALL)
    # Plugin context only (the turn start left every fact out): appended, which is where composition puts it.
    bare = {"role": "user", "content": "ask", "api_content": "ask\n\n" + PLUGIN}
    assert extend_owned_recall(bare, bare["api_content"], RECALL, RECALL) == (compose_user_api_content("ask", RECALL, PLUGIN), RECALL)
    # A suffix the row's provenance does not attest (a plugin ending with a quoted block, identical bytes included)
    # is never taken for Hermes' own: the recall follows it.
    quoted = {"role": "user", "content": "ask", "api_content": "ask\n\n" + PLUGIN + "\n\n" + build_memory_context_block(B)}
    assert extend_owned_recall(quoted, quoted["api_content"], RECALL, A) == (
        quoted["api_content"] + "\n\n" + build_memory_context_block(A), A)


def test_a_stamped_fact_the_recall_no_longer_carries_is_never_dropped():
    from agent.memory_context import extend_owned_recall

    row = _stamped("ask", "- firmware 2.0")
    out, sent = extend_owned_recall(row, row["api_content"], RECALL, A)
    assert sent == A and out == row["api_content"] + "\n\n" + build_memory_context_block(A)
