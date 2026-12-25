"""Plugin context never outranks or crowds out the turn's recall (astra-169946-86844b3b-r5).

A row is composed ``[ask, plugin context, recall]``: Hermes' block comes last, so a fence the plugin returned (an old
quoted note, a stale copy) can only precede it and is never the newest word. When native retention must cut the row
after a mid-turn checkpoint, the transport keeps what the full-injection control ``[ask, recall, plugin]`` would keep
(the ask and the same plugin prefix) and emits the recall block last. The durable row keeps the whole composition.
"""

from __future__ import annotations

import json
import re
from typing import Any
from unittest.mock import patch

import pytest

from agent.memory_context import build_memory_context_block, compose_user_api_content
from agent.memory_manager import MemoryManager
from agent.native_compaction import _approx_tokens, _text_within_budget, prune_pre_checkpoint_items
from tests.agent.test_memory_recall_effective_request import CHECKPOINT, _Codex, _user_blocks
from tests.agent.test_memory_recall_visibility import _BLOCK

A, B, C149 = "- channel 36", "- firmware 2.1", "- channel 149"
NOTE = "PLUGIN NOTE: " + "telemetry " * 300
BUDGET_CHARS = 64_000 * 4


def _ask(recall: str, extra: int = 0, slack_tokens: int = 1) -> str:
    lead = "CURRENT ASK: compare these captures. "
    return lead + "y" * (BUDGET_CHARS - 4 * slack_tokens - len(lead) - len(compose_user_api_content("", recall, "") or "") - extra)


def _turn(history_recall: str, recall: str, ask: str, plugin: str, *, native: bool = True) -> Any:
    history: list = []
    if history_recall:
        older = _Codex([], history_recall, "OLDER ASK: router-7 drops on 5 GHz", native=native)
        older.responses_input()
        history = older.finish("Pinned it.")
    with patch("agent.turn_context._collect_pre_llm_call_context", return_value=plugin), \
            patch.object(MemoryManager, "describe_recall", return_value="recalled"):
        return _Codex(history, recall, ask, native=native)


def _checkpoint(turn: Any) -> None:
    turn.ctx.messages += [
        {"role": "assistant", "content": "", "codex_reasoning_items": [CHECKPOINT],
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "noop", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"}]


def _current_text(items: list[dict]) -> str:
    users = [i for i in items if i.get("role") == "user"]
    c = users[-1]["content"]
    return "".join(p.get("text", "") for p in c) if isinstance(c, list) else c


def _control_kept(ask: str, recall: str, plugin: str) -> str:
    """What the full-injection control [ask, recall, plugin] keeps under the same retention budget."""
    return _text_within_budget(ask + "\n\n" + build_memory_context_block(recall) + "\n\n" + plugin, 64_000, tail=False)


def _expected_reserved(ask: str, recall: str, plugin: str) -> str:
    owned = "\n\n" + build_memory_context_block(recall)
    kept = _control_kept(ask, recall, plugin)
    k = len(kept) - len(ask) - len(owned)  # the separator and plugin prefix the control keeps
    return ask + ("\n\n" + plugin)[:k] + owned


def _row(turn: Any) -> dict:
    return turn.ctx.messages[turn.ctx.current_turn_user_idx]


@pytest.mark.parametrize("slack", [1, 3])
def test_a_quoted_plugin_fence_does_not_cost_the_genuine_recall_after_a_checkpoint(slack):
    plugin = build_memory_context_block(B) + "\n\n" + NOTE
    rec = A + "\n" + B
    ask = _ask(rec, slack_tokens=slack)
    turn = _turn(rec, rec, ask, plugin)
    turn.responses_input()
    _checkpoint(turn)
    sent = _current_text(turn.responses_input())
    assert sent == _expected_reserved(ask, rec, plugin)          # exact ask, the control's plugin prefix, recall last
    assert _BLOCK.findall(sent)[-1] == rec
    assert _row(turn)["api_content"] == compose_user_api_content(ask, rec, plugin)  # the durable row stays whole
    assert _current_text(turn.responses_input()) == sent         # retry: the same bytes


def _wire(turn: Any) -> list[dict]:
    from agent.turn_context import build_api_messages

    wire, _ = build_api_messages(turn.agent, turn.ctx.messages, current_turn_user_idx=turn.ctx.current_turn_user_idx,
                                 ext_prefetch_cache=turn.ctx.ext_prefetch_cache, plugin_user_context="",
                                 active_system_prompt="", recall_state=turn.ctx.turn_recall)
    return wire


@pytest.mark.parametrize("route", ["chat_completions", "codex_responses"])
def test_a_conflicting_plugin_fence_never_stays_the_newest_word(route):
    plugin = "Old note:\n" + build_memory_context_block(C149)
    ask = "router-7 still drops; which channel?"
    turn = _turn(A, A, ask, plugin, native=route == "codex_responses")
    turn.agent.api_mode = route
    texts = []
    for _attempt in range(2):  # the first request and a retry
        text = _current_text(turn.responses_input()) if route == "codex_responses" else \
            [m for m in _wire(turn) if m.get("role") == "user"][-1]["content"]
        texts.append(text)
    assert texts[0] == texts[1]
    assert _BLOCK.findall(texts[0])[-1] == A and plugin in texts[0]  # 36 last; the plugin bytes verbatim, contiguous
    assert _row(turn)["api_content"] == compose_user_api_content(ask, A, plugin)


@pytest.mark.parametrize("history", ["", A])
def test_a_conflicting_fence_before_a_long_note_is_outranked_at_the_retention_boundary(history):
    plugin = build_memory_context_block(C149) + "\n\n" + NOTE
    ask = _ask(A, extra=len("\n\n" + build_memory_context_block(C149)))
    turn = _turn(history, A, ask, plugin)
    turn.responses_input()
    _checkpoint(turn)
    sent = _current_text(turn.responses_input())
    assert sent == _expected_reserved(ask, A, plugin)
    assert _BLOCK.findall(sent) == [C149, A]                     # the plugin's fence kept as the control keeps it, 36 last


def test_a_plugin_fence_cut_midway_is_cut_exactly_where_the_control_cuts_it():
    plugin = "notes:\n" + build_memory_context_block(C149 + "\n" + "- detail " * 400)
    ask = _ask(A, extra=len("\n\n") + plugin.index("- detail") + 30)  # the cut lands inside the fence's lines
    turn = _turn("", A, ask, plugin)
    turn.responses_input()
    _checkpoint(turn)
    sent = _current_text(turn.responses_input())
    assert sent == _expected_reserved(ask, A, plugin)
    # the plugin's fence is left open exactly as the control leaves it; the whole recall block follows it, so the
    # last value the request shows is 36 (a lazy fence match would span both, which is why it is not the oracle here)
    assert "channel 149" in sent and sent.endswith("\n\n" + build_memory_context_block(A))
    assert re.findall(r"- channel (\d+)", sent)[-1] == "36"


def test_two_slots_one_contradicted_by_the_plugin():
    plugin = build_memory_context_block(C149 + "\n" + B) + "\n\n" + NOTE
    rec = A + "\n" + B
    ask = _ask(rec, extra=len("\n\n" + build_memory_context_block(C149 + "\n" + B)))
    turn = _turn(rec, rec, ask, plugin)
    turn.responses_input()
    _checkpoint(turn)
    sent = _current_text(turn.responses_input())
    assert sent == _expected_reserved(ask, rec, plugin) and _BLOCK.findall(sent)[-1] == rec


def test_outside_the_guarantee_the_cut_is_the_controls():
    from agent.native_compaction import _cut_keeping_recall

    ask = "A" * (BUDGET_CHARS + 100)  # the ask alone exceeds the budget: neither layout keeps any recall
    content = compose_user_api_content(ask, A, "PLUGIN")
    owned = len("\n\n" + build_memory_context_block(A))
    assert _cut_keeping_recall(content, 64_000, (len("\n\nPLUGIN"), owned)) == _control_kept(ask, A, "PLUGIN")


def test_the_reserved_cut_costs_what_the_control_costs():
    from agent.native_compaction import _cut_keeping_recall

    plugin = "Plugin \u00e9t\u00e9 note \u4e2d\u6587 " * 500
    ask = "ask \u00fcber " * 30_000
    content = compose_user_api_content(ask, A, plugin)
    tail = (len("\n\n" + plugin), len("\n\n" + build_memory_context_block(A)))
    for budget in (40_000, 47_000, 50_000):
        cut = _cut_keeping_recall(content, budget, tail)
        control = _text_within_budget(ask + "\n\n" + build_memory_context_block(A) + "\n\n" + plugin, budget, tail=False)
        assert sorted(cut) == sorted(control) and _approx_tokens(cut) == _approx_tokens(control) <= budget


@pytest.mark.parametrize("over", [1, 2, 5])
def test_just_over_the_budget_the_cut_drops_exactly_the_controls_plugin_suffix(over):
    """At the edge (the control ``over`` UTF-8 bytes past the budget; retention costs ceil(bytes / 4)) the reserved cut
    keeps exactly as many plugin characters as the control: none more clipped."""
    from agent.native_compaction import _cut_keeping_recall

    owned = "\n\n" + build_memory_context_block(A)
    plugin = "PLUGIN NOTE " * 20
    budget = 300
    ask = "q" * (4 * budget + over - len(owned.encode()) - len("\n\n" + plugin))
    assert ask
    content = compose_user_api_content(ask, A, plugin)
    control = ask + owned + "\n\n" + plugin
    assert len(control.encode()) == 4 * budget + over and _approx_tokens(control) > budget
    kept_control = _text_within_budget(control, budget, tail=False)
    lost = len(control) - len(kept_control)
    assert lost == over  # the existing clip loses exactly the last `over` plugin characters
    expected = ask + ("\n\n" + plugin)[:-lost] + owned
    assert _cut_keeping_recall(content, budget, (len("\n\n" + plugin), len(owned))) == expected


def test_a_tail_that_disagrees_with_the_row_falls_back_to_the_plain_cut():
    from agent.native_compaction import _cut_keeping_recall

    assert _cut_keeping_recall("plain text " * 10, 5, (3, 4)) is None
    item = {"type": "message", "role": "user", "content": "x" * 400_000}
    source = {"role": "user", "content": "x" * 400_000, "_recall_tail": [3, 4]}
    out = prune_pre_checkpoint_items([item, CHECKPOINT], item_sources=[source, None])
    assert out[1]["content"] == _text_within_budget("x" * 400_000, 64_000, tail=False)


def test_no_tail_key_reaches_the_provider():
    from agent.codex_responses_adapter import classify_responses_route
    from agent.native_compaction import native_compaction_context_management
    from agent.transports.codex import ResponsesApiTransport

    plugin = build_memory_context_block(C149) + "\n\n" + NOTE
    turn = _turn(A, A, _ask(A, extra=600), plugin)
    _checkpoint(turn)
    wire = _wire(turn)
    assert [m for m in wire if m.get("role") == "user"][-1].get("_recall_tail")  # the converter's input carries it
    route = classify_responses_route(turn.agent)
    cm = native_compaction_context_management(turn.agent, is_codex_backend=True, endpoint=route.endpoint)
    kwargs = ResponsesApiTransport().build_kwargs(turn.agent.model, wire, base_url=turn.agent.base_url,
                                                  is_codex_backend=True, context_management=cm, session_id="s")
    assert "_recall_tail" not in json.dumps(kwargs)                # the request does not


def test_other_routes_never_carry_the_tail_key():
    plugin = "Old note:\n" + build_memory_context_block(C149)
    turn = _turn(A, A, "which channel?", plugin, native=False)
    turn.agent.api_mode = "chat_completions"
    wire = _wire(turn)
    assert not any("_recall_tail" in m for m in wire)
    assert _user_blocks([{"role": "user", "content": wire[-1]["content"]}])[-1][-1] == A


# --- the saved-memory note (#176405) on the same rows --------------------------------------------------------------------
def _note() -> str:
    from agent.memory_delta import _HEAD

    return _HEAD + '\nChanged in memory: "router-7 firmware 2.1" -> "router-7 firmware 2.2"'


def _noted_turn(recall: str, ask: Any, plugin: str, note: str, *, native: bool = True) -> Any:
    def stage(agent, *_a, **_k):
        agent._memory_note, agent._memory_note_superseded = note, False

    import functools

    from tests.agent import test_memory_recall_effective_request as harness

    build = functools.partial(harness._build, summarize_user_message_for_log=lambda _m: "[turn]")  # list asks log a label
    with patch("agent.turn_context._collect_pre_llm_call_context", return_value=plugin), \
            patch("agent.turn_context.stage_memory_note", side_effect=stage), patch.object(harness, "_build", build), \
            patch.object(MemoryManager, "describe_recall", return_value="recalled"):
        return _Codex([], recall, ask, native=native)


def _current(items: list[dict]) -> Any:
    return [i for i in items if i.get("role") == "user"][-1]["content"]


def _list_control_kept(lead: list[dict], recall: str, plugin: str, note: str, budget: int = 64_000) -> list[dict]:
    """What full injection's parts [ask, recall + plugin, note] keep under the same retention budget."""
    from agent.native_compaction import _truncate_input_text_parts

    parts = [*lead, {"type": "input_text", "text": "\n\n" + build_memory_context_block(recall) + plugin},
             {"type": "input_text", "text": note}]
    return _truncate_input_text_parts(parts, budget, tail=False)


def test_a_list_rows_trailing_memory_note_does_not_cost_its_recall_at_the_retention_boundary():
    note, plugin = _note(), build_memory_context_block(C149) + "\n\n" + NOTE
    owned = "\n\n" + build_memory_context_block(A)
    ask = _ask(A, extra=len(build_memory_context_block(C149)) + 40, slack_tokens=3)
    turn = _noted_turn(A, [{"type": "text", "text": ask}], plugin, note)
    row = _row(turn)
    assert row["api_content"].endswith(note) and isinstance(row["content"], list)  # upstream's sidecar: projection + note
    first = _current(turn.responses_input())
    assert [p["text"] for p in first] == [ask, plugin + owned, note]  # the recall part, then the wire-only note part
    _checkpoint(turn)
    sent = _current(turn.responses_input())
    ctl = _list_control_kept([{"type": "input_text", "text": ask}], A, plugin, note)
    kept = len(ctl[1]["text"]) - len(owned)  # the plugin characters full injection keeps
    assert len(ctl) == 2 and kept < len(plugin)  # the cut lands inside the plugin; the note is lost either way
    assert [p["text"] for p in sent] == [ask, plugin[:kept] + owned]
    assert _BLOCK.findall(sent[-1]["text"])[-1] == A
    assert _current(turn.responses_input()) == sent  # retry: the same parts


def test_a_list_row_with_a_memory_note_sends_its_parts_and_is_never_string_extended():
    note = _note()
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    turn = _noted_turn(A, [image, {"type": "text", "text": "which channel? see screenshot"}], "Old note:\n" +
                       build_memory_context_block(C149), note, native=False)
    stamp = _row(turn)["api_content"]
    wire = _wire(turn)
    content = [m for m in wire if m.get("role") == "user"][-1]["content"]
    assert content[0] == image and content[-1] == {"type": "text", "text": note}  # image bytes kept; the note its own part
    texts = [p.get("text", "") for p in content]
    assert _BLOCK.findall("".join(texts))[-1] == A and _row(turn)["api_content"] == stamp
    from agent.transports.codex import ResponsesApiTransport

    assert [m for m in wire if m.get("role") == "user"][-1]["_recall_tail"][2] == 1  # the recall part, then one wire-only part
    kwargs = ResponsesApiTransport().build_kwargs(turn.agent.model, wire, base_url=turn.agent.base_url, is_codex_backend=True,
                                                  session_id="s")
    assert "_recall_tail" not in json.dumps(kwargs) and "iVBORw0KGgo=" in json.dumps(kwargs)  # no key; the image's bytes


def test_a_superseded_memory_note_leaves_the_row_and_the_recall_stays_reserved():
    from agent.memory_delta import drop_superseded_notes

    note, plugin = _note(), build_memory_context_block(C149) + "\n\n" + NOTE
    ask = _ask(A, extra=len("\n\n" + build_memory_context_block(C149)))
    turn = _noted_turn(A, ask, plugin, note)
    assert _row(turn)["api_content"] == compose_user_api_content(ask, A, plugin + "\n\n" + note)
    turn.responses_input()
    drop_superseded_notes(turn.agent, turn.ctx.messages)
    _checkpoint(turn)
    sent = _current_text(turn.responses_input())
    assert note not in sent and sent == _expected_reserved(ask, A, plugin)


def test_the_reserved_cut_keeps_trailing_wire_only_parts_as_the_control_keeps_them():
    from agent.native_compaction import _cut_keeping_recall, _truncate_input_text_parts

    owned = "\n\n" + build_memory_context_block(A)
    plugin, note = "PLUGIN NOTE " * 20, "N" * 40
    ctx = {"type": "input_text", "text": plugin + owned}
    for budget in (40, 80, 120, 200, 400):
        ask = {"type": "input_text", "text": "q" * 120}
        cut = _cut_keeping_recall([ask, ctx, {"type": "input_text", "text": note}], budget, (len(plugin), len(owned), 1))
        ctl = _truncate_input_text_parts([ask, {"type": "input_text", "text": owned + plugin},
                                          {"type": "input_text", "text": note}], budget, tail=False)
        assert len(cut) == len(ctl) and [len(p["text"]) for p in cut] == [len(p["text"]) for p in ctl]
        if len(ctl) > 1 and ctl[1]["text"].startswith(owned):
            assert cut[1]["text"] == plugin[:len(ctl[1]["text"]) - len(owned)] + owned and cut[2:] == ctl[2:]
