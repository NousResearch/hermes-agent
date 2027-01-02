"""Recall is left out only when the request that actually goes out still shows it as the latest word.

Two projections sit between the transcript and the provider: a native-compaction Responses request that
replays a checkpoint keeps only a retention budget of the user rows before it (so a copy there is not proof
the model sees it), and the current ask's own text is on the wire after every prior copy (so a fence the
user quotes there can make an older copy stale, while never counting as recall the model has).
"""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import patch

import pytest

from agent.memory_context import build_memory_context_block
from agent.transports.codex import ResponsesApiTransport
from agent.memory_manager import MemoryManager
from agent.quoted_memory_block import relabel_imitated_memory_block
from tests.agent.test_memory_recall_visibility import (
    _BLOCK, _manager, _ScriptedProvider, _send, _Status,
)
from tests.agent.test_turn_context import _FakeAgent, _build

CH36, CH149 = "- channel 36", "- channel 149"
CHECKPOINT = {"type": "compaction", "encrypted_content": "opaque-checkpoint"}
OVERSIZED = "NEWER ASK: inspect this capture. " + "x" * (64_000 * 4 + 4_000)  # past the 64k retention budget


def _codex(agent: Any, native: bool = True) -> Any:
    agent.api_mode, agent.provider, agent.requested_provider = "codex_responses", "openai-codex", "openai-codex"
    agent.base_url, agent.model = "https://chatgpt.com/backend-api/codex", "gpt-5.6-codex"
    agent.codex_responses_native_compaction, agent.compression_enabled = native, True
    # The fields AIAgent init always sets, at the values the fake had through getattr defaults: no resolved capability
    # gate, no trusted-proxy flag, no configured compact threshold.
    agent.runtime_capabilities, agent.capabilities, agent.codex_responses_compact_threshold = None, {}, None
    agent._codex_reasoning_replay_enabled, agent.compression_checkpoint_required = True, False
    agent.context_compressor.threshold_tokens = 10 ** 9
    agent._emit_startup_warning = lambda *_a, **_k: None
    agent.ephemeral_system_prompt = agent._compression_warning = None
    agent._copy_reasoning_content_for_api = lambda _s, _t: None
    agent._should_sanitize_tool_calls = lambda: False
    return agent


class _Codex:
    """One turn on the native Codex route: the real prologue, build_api_messages and Responses transport."""

    def __init__(self, history, recall, ask, *, native=True):
        self.agent: Any = _codex(_FakeAgent(), native)
        self.agent._memory_manager = _manager(_ScriptedProvider(recall))
        self.status: Any = _Status()
        self.agent._emit_status = self.status
        self.ctx = _build(self.agent, user_message=ask, conversation_history=[dict(m) for m in history])

    def responses_input(self) -> list[dict]:
        from agent.codex_responses_adapter import classify_responses_route
        from agent.compaction.modes.native import native_compaction_context_management
        from agent.turn_context import build_api_messages

        wire, _ = build_api_messages(self.agent, self.ctx.messages, current_turn_user_idx=self.ctx.current_turn_user_idx,
                                     ext_prefetch_cache=self.ctx.ext_prefetch_cache, plugin_user_context="",
                                     active_system_prompt="", recall_state=self.ctx.turn_recall)
        self.ctx.turn_recall.announce_first()
        route = classify_responses_route(self.agent)
        cm = native_compaction_context_management(self.agent, is_codex_backend=True, endpoint=route.endpoint)
        return ResponsesApiTransport().build_kwargs(self.agent.model, wire, base_url=self.agent.base_url, is_codex_backend=True,
                                                    context_management=cm, session_id="s")["input"]

    def finish(self, reply: str, **extra) -> list[dict]:
        return self.ctx.messages + [{"role": "assistant", "content": reply, **extra}]


def _user_blocks(items: list[dict]) -> list[list[str]]:
    texts = ["".join(p.get("text", "") for p in i["content"]) if isinstance(i.get("content"), list) else str(i.get("content"))
             for i in items if i.get("role") == "user"]
    return [_BLOCK.findall(t) for t in texts]


def _history(newer: str, *, checkpoint: bool = True) -> list[dict]:
    """OLDER ASK carries a genuine stamped 36; a newer ask is answered by an assistant carrying a checkpoint."""
    t1 = _Codex([], CH36, "OLDER ASK: router-7 drops on 5 GHz")
    t1.responses_input()
    t2 = _Codex(t1.finish("Pinned 36."), "", newer)
    t2.responses_input()
    return t2.finish("Continuing.", **({"codex_reasoning_items": [CHECKPOINT]} if checkpoint else {}))


def test_a_checkpoint_that_prunes_the_older_copy_gets_the_recall_on_the_converted_input():
    with patch.object(MemoryManager, "describe_recall", return_value="recalled 1 memory"):
        turn = _Codex(_history(OVERSIZED), CH36, "short follow-up: is 36 still right?")
        items = turn.responses_input()
    assert items[0]["type"] == "compaction"
    blocks = _user_blocks(items)
    assert sum(CH36 in b for bs in blocks for b in bs) == 1 and blocks[-1] == [CH36]
    assert turn.status == ["recalled 1 memory"]  # one indicator, for the first request that sends it


def test_without_a_replayed_checkpoint_the_older_copy_still_deduplicates():
    for history, native in ((_history(OVERSIZED, checkpoint=False), True), (_history(OVERSIZED), False)):
        turn = _Codex(history, CH36, "short follow-up: is 36 still right?", native=native)
        blocks = _user_blocks(turn.responses_input())
        assert sum(CH36 in b for bs in blocks for b in bs) == 1 and blocks[-1] == []
        assert turn.status == []


@pytest.mark.parametrize("change", ["route", "midturn_checkpoint"])
def test_a_checkpoint_or_route_change_between_attempts_is_judged_again(change):
    turn = _Codex(_history(OVERSIZED, checkpoint=change == "route"), CH36, "short follow-up?", native=change != "route")
    assert _user_blocks(turn.responses_input())[-1] == []  # the older copy is on this wire
    if change == "route":
        _codex(turn.agent, True)
    else:
        turn.ctx.messages += [
            {"role": "assistant", "content": "", "codex_reasoning_items": [CHECKPOINT],
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "noop", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    blocks = _user_blocks(turn.responses_input())
    assert sum(CH36 in b for bs in blocks for b in bs) == 1 and CH36 in blocks[-1]


def test_the_survivor_check_costs_nothing_off_the_codex_route():
    from agent.memory_context import judged_prefix, recall_survivors

    agent, prior = _FakeAgent(), [{"role": "user", "content": "x"}]
    assert recall_survivors(agent, prior, [{"role": "assistant", "codex_reasoning_items": [CHECKPOINT]}]) is prior
    assert judged_prefix(agent, prior) is prior


QUOTED_149 = "Is this old log still correct?\n" + build_memory_context_block(CH149)


def test_a_fence_quoted_in_the_current_ask_makes_the_older_copy_stale(caplog):
    _, history, _ = _send([], "router-7 drops", CH36)
    with caplog.at_level(logging.INFO):
        sent, transcript, wire = _send(history, QUOTED_149, CH36)
    # the paste goes out marked as quoted and still outdates the older copy: the genuine recall is the last word
    assert wire[-1]["content"].startswith(relabel_imitated_memory_block(QUOTED_149))
    assert _BLOCK.findall(wire[-1]["content"]) == [CH36]
    assert sent.endswith(CH36) and "already_visible" not in caplog.text
    # Reloaded and asked again with nothing quoted: the genuine 36 is now newest and stays out.
    assert _send(transcript, "and now?", CH36)[0] == ""


@pytest.mark.parametrize(("ask", "blocks"), [
    ("Is this old log still correct?\n" + build_memory_context_block(CH36), []),  # the marked quote alone: nothing added
    ("is 36 still right?", []),                                                      # plain ask
])
def test_a_matching_or_absent_quote_keeps_the_genuine_dedup(ask, blocks):
    _, history, _ = _send([], "router-7 drops", CH36)
    sent = _send(history, ask, CH36)[2][-1]["content"]
    assert _BLOCK.findall(sent) == blocks and sent == relabel_imitated_memory_block(ask)


def test_a_quote_in_the_current_ask_never_counts_as_recall_the_model_has():
    quoted_36 = "look:\n" + build_memory_context_block(CH36)
    sent = _send([], quoted_36, CH36)[2][-1]["content"]
    assert _BLOCK.findall(sent) == [CH36]  # the recall, after the marked quote
    assert sent.startswith(relabel_imitated_memory_block(quoted_36) + "\n\n")


def test_the_current_row_view_copies_no_text_and_drops_the_provenance():
    from agent.memory_context import judged_prefix

    prior = [{"role": "user", "content": "q", "api_content": "q\n\n" + build_memory_context_block("x\n" * 2000)}]
    current = {"role": "user", "content": QUOTED_149, "display_metadata": {"recall_origin": ["0" * 32]}}
    rows = judged_prefix(_FakeAgent(), prior, current)
    assert rows[0] is prior[0] and rows[-1]["content"] is current["content"] and "display_metadata" not in rows[-1]
