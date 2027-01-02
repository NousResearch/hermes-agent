"""Plugin context never outranks or crowds out the turn's recall (astra-169946-86844b3b-r5).

A row is composed ``[ask, plugin context, recall]``: Hermes' block comes last, so a fence the plugin returned (an old
quoted note, a stale copy) can only precede it and is never the newest word. When native retention must cut the row
after a mid-turn checkpoint, the transport keeps what the full-injection control ``[ask, recall, plugin]`` would keep
(the ask and the same plugin prefix) and emits the recall block last. The durable row keeps the whole composition.

The oracle is main's original full-injection composition, never the reserved cut's own convention: a string row is
``ask + "\n\n" + block + "\n\n" + plugin`` (the separator before the block belongs to the injected suffix), a list row's
context part is ``block + "\n\n" + plugin`` (the separator belongs to the plugin) and the memory note is its own part
(astra-169946-c5d50c7f-r6: native-list-recall-separator-truncation).
"""

from __future__ import annotations

import json
import re
from typing import Any
from unittest.mock import patch

import pytest

from agent.memory_context import build_memory_context_block, compose_user_api_content
from agent.memory_manager import MemoryManager
from agent.compaction.modes.native import _approx_tokens, _text_within_budget, prune_pre_checkpoint_items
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
    ask = "A" * (BUDGET_CHARS + 100)  # the ask alone exceeds the budget: neither layout keeps any recall
    content = compose_user_api_content(ask, A, "PLUGIN")
    assert _reserved_cut(content, 64_000, _tail(ask, content, A)) == _control_kept(ask, A, "PLUGIN")


def test_the_reserved_cut_costs_what_the_control_costs():
    plugin = "Plugin \u00e9t\u00e9 note \u4e2d\u6587 " * 500
    ask = "ask \u00fcber " * 30_000
    content = compose_user_api_content(ask, A, plugin)
    tail = _tail(ask, content, A)
    for budget in (40_000, 47_000, 50_000):
        cut = _reserved_cut(content, budget, tail)
        control = _text_within_budget(ask + "\n\n" + build_memory_context_block(A) + "\n\n" + plugin, budget, tail=False)
        assert sorted(cut) == sorted(control) and _approx_tokens(cut) == _approx_tokens(control) <= budget


@pytest.mark.parametrize("over", [1, 2, 5])
def test_just_over_the_budget_the_cut_drops_exactly_the_controls_plugin_suffix(over):
    """At the edge (the control ``over`` UTF-8 bytes past the budget; retention costs ceil(bytes / 4)) the reserved cut
    keeps exactly as many plugin characters as the control: none more clipped."""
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
    assert _reserved_cut(content, budget, _tail(ask, content, A)) == expected


def test_an_ask_that_quotes_a_block_keeps_its_own_recall_reserved():
    ask = "is this right?\n" + build_memory_context_block(C149) + "\n" + "y" * 400  # goes out marked as quoted
    plugin = "PLUGIN NOTE " * 100
    content = compose_user_api_content(ask, A, plugin)
    spans = _tail(ask, content, A)
    cut = _reserved_cut(content, _approx_tokens(content) - 100, spans)
    assert len(cut) < len(content) and cut.endswith("\n\n" + build_memory_context_block(A))


def test_protection_the_row_does_not_carry_leaves_the_plain_cut():
    from agent.memory_context import RecallSpans, injection_digest, resolve_recall_spans
    from agent.message_metadata import RECALL_SPANS

    other = "PLUGIN\n\n" + build_memory_context_block(A)
    stray = [0, 0, len(other), len(build_memory_context_block(A)), injection_digest(other)]
    assert resolve_recall_spans("plain text " * 10, [stray]) is None
    item = {"type": "message", "role": "user", "content": "x" * 400_000}

    def cut(content: str) -> Any:  # the item's source row carries the stray span (another row's characters)
        return prune_pre_checkpoint_items([{**item, "content": content}, CHECKPOINT],
                                          item_sources=[{"role": "user", "content": content, RECALL_SPANS: RecallSpans((tuple(stray),))}, None])[1]["content"]

    assert cut("x" * 400_000) == _text_within_budget("x" * 400_000, 64_000, tail=False)
    # an imitation: the same shape with a different block (not the one the request attested) is not protected
    fake = "x" * 300_000 + "\n\nPLUGIN\n\n" + build_memory_context_block(B)
    assert cut(fake) == _text_within_budget(fake, 64_000, tail=False)
    # same shape and lengths, one character different ("- channel 37"): only the attested characters are protected
    near = "x" * (BUDGET_CHARS - 100) + "\n\nPLUGIN\n\n" + build_memory_context_block("- channel 37")
    assert len(near) - len(other) == BUDGET_CHARS - 100 + 2 and resolve_recall_spans(near, [stray]) is None
    assert cut(near) == _text_within_budget(near, 64_000, tail=False)


def test_no_protection_reaches_the_provider():
    from agent.codex_responses_adapter import classify_responses_route
    from agent.compaction.modes.native import native_compaction_context_management
    from agent.transports.codex import ResponsesApiTransport

    plugin = build_memory_context_block(C149) + "\n\n" + NOTE
    turn = _turn(A, A, _ask(A, extra=600), plugin)
    _checkpoint(turn)
    wire = _wire(turn)
    from agent.message_metadata import RECALL_SPANS

    owned = [m[RECALL_SPANS] for m in wire if RECALL_SPANS in m]  # the request's own row copies carry it
    assert len(owned) == 1                                         # this turn's row (the older one had no plugin context)
    route = classify_responses_route(turn.agent)
    cm = native_compaction_context_management(turn.agent, is_codex_backend=True, endpoint=route.endpoint)
    kwargs = ResponsesApiTransport().build_kwargs(turn.agent.model, wire, base_url=turn.agent.base_url, is_codex_backend=True,
                                                  context_management=cm, session_id="s")
    assert RECALL_SPANS not in json.dumps(kwargs) and owned[0][0][4] not in json.dumps(kwargs)  # never on the wire
    assert not any(k.startswith("_recall") for k in vars(turn.agent))  # and nothing on the agent


def test_other_routes_never_derive_the_protection():
    plugin = "Old note:\n" + build_memory_context_block(C149)
    turn = _turn(A, A, "which channel?", plugin, native=False)
    turn.agent.api_mode = "chat_completions"
    wire = _wire(turn)
    assert not any(k.startswith("_recall") for m in wire for k in m) and not any(k.startswith("_recall") for k in vars(turn.agent))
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


def _genuine_parts(lead: list[dict], recall: str, plugin: str, note: str) -> list[dict]:
    """main's original full-injection parts of a list row: ``[*lead, block + "\n\n" + plugin, note]`` (no separator before the
    block: in its own part the separator joins the block to the plugin context)."""
    block = build_memory_context_block(recall)
    return [*lead, {"type": "input_text", "text": block + ("\n\n" + plugin if plugin else "")},
            *([{"type": "input_text", "text": note}] if note else [])]


def _list_control_kept(lead: list[dict], recall: str, plugin: str, note: str, budget: int = 64_000) -> list[dict]:
    """What full injection's parts (``_genuine_parts``) keep under the same retention budget."""
    from agent.compaction.modes.native import _truncate_input_text_parts

    return _truncate_input_text_parts(_genuine_parts(lead, recall, plugin, note), budget, tail=False)


def _plugin_kept(plugin: str, text: str) -> int:
    """The longest prefix of ``plugin`` that ``text`` carries contiguously."""
    lo, hi = 0, len(plugin)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if plugin[:mid] in text else (lo, mid - 1)
    return lo


def _same_as_original(sent: list[dict], ctl: list[dict], recall: str, plugin: str) -> None:
    """The reserved cut against main's original composition cut by the same budget: the same parts with the same characters
    (so the same cost), the same plugin prefix, and the whole recall block, last, wherever the original keeps it whole."""
    block = build_memory_context_block(recall)
    assert [sorted(p["text"]) for p in sent] == [sorted(p["text"]) for p in ctl]
    texts = "".join(p["text"] for p in sent)
    assert _plugin_kept(plugin, texts) == _plugin_kept(plugin, "".join(p["text"] for p in ctl))
    if block in "".join(p["text"] for p in ctl):
        ctx = next(p["text"] for p in sent if "<memory-context>" in p["text"])
        assert ctx.endswith(block) and _BLOCK.findall(texts)[-1] == recall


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
    kept = len(ctl[1]["text"]) - len(build_memory_context_block(A))  # the separator and plugin characters kept after the block
    assert len(ctl) == 2 and 2 < kept < len(plugin)  # the cut lands inside the plugin; the note is lost either way
    _same_as_original(sent, ctl, A, plugin)
    assert [p["text"] for p in sent] == [ask, plugin[:kept - 2] + owned]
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

    from agent.message_metadata import RECALL_SPANS

    (span,) = [m for m in wire if m.get("role") == "user"][-1][RECALL_SPANS]  # the recall part, before the wire-only part
    assert span[0] == 1
    kwargs = ResponsesApiTransport().build_kwargs(turn.agent.model, wire, base_url=turn.agent.base_url, is_codex_backend=True,
                                                  session_id="s")
    assert span[4] not in json.dumps(kwargs) and "iVBORw0KGgo=" in json.dumps(kwargs)  # no ownership; the image's bytes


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


def _tail(content: Any, sent: Any, recall: str) -> Any:
    """The recall a request composing ``sent`` for a row of ``content`` owns (``recall_spans``)."""
    from agent.memory_context import recall_spans

    return recall_spans({"role": "user", "content": content}, sent, recall)


def _reserved_cut(content: Any, budget: int, spans: Any) -> Any:
    """What native retention sends for a boundary ``content`` whose source row owns ``spans`` (prune_pre_checkpoint_items)."""
    from agent.message_metadata import RECALL_SPANS

    out = prune_pre_checkpoint_items([{"type": "message", "role": "user", "content": content}, CHECKPOINT], budget,
                                     item_sources=[{"role": "user", "content": content, RECALL_SPANS: spans}, None])
    return out[1]["content"] if len(out) > 1 else ("" if isinstance(content, str) else [])


def test_the_reserved_cut_keeps_trailing_wire_only_parts_as_the_control_keeps_them():
    from agent.memory_context import with_ephemeral_context

    plugin, note = "PLUGIN NOTE " * 20, "N" * 40
    row = [{"type": "text", "text": "q" * 120}]
    composed = with_ephemeral_context(row, A, plugin)
    tail = _tail(composed, [*composed, {"type": "text", "text": note}], A)  # a list row's context part is durable
    ask = {"type": "input_text", "text": "q" * 120}
    parts = [ask, {"type": "input_text", "text": composed[-1]["text"]}, {"type": "input_text", "text": note}]
    for budget in (40, 80, 120, 200, 400):
        cut = _reserved_cut(parts, budget, tail)
        ctl = _list_control_kept([ask], A, plugin, note, budget)
        assert len(cut) == len(ctl) and cut[2:] == ctl[2:]
        _same_as_original(cut, ctl, A, plugin)


# --- the separator byte by byte (astra-169946-c5d50c7f-r6) ------------------------------------------------------------------
ASK_BYTES = 255_760  # one ASCII text part: 63,940 tokens, leaving 60 (240 bytes) of the 64,000-token retention budget
PLAIN_PLUGIN = "Plugin context: router-7 telemetry summary. " + "uptime ok; " * 30


def _recall_of(block_bytes: int, flavour: str) -> str:
    """A one-line recall whose fenced block is ``block_bytes`` UTF-8 bytes (ASCII, 2-byte or 3-byte characters, CJK)."""
    stem = {"ascii": "- channel 1", "utf8-2": "- \u00e9 1", "utf8-3": "- \u2014 1", "cjk": "- \u9891\u9053 1"}[flavour]
    pad = block_bytes - len(build_memory_context_block(stem).encode())
    assert pad >= 0
    return stem + "4" * pad


def _original_input(turn: Any, content: Any) -> list[dict]:
    """The converted Responses input with the current row replaced by ``content`` and no recall tail: main's composition
    through the same transport and the same native retention."""
    from agent.codex_responses_adapter import classify_responses_route
    from agent.compaction.modes.native import native_compaction_context_management
    from agent.transports.codex import ResponsesApiTransport

    wire = _wire(turn)
    [m for m in wire if m.get("role") == "user"][-1]["content"] = content
    cm = native_compaction_context_management(turn.agent, is_codex_backend=True, endpoint=classify_responses_route(turn.agent).endpoint)
    return ResponsesApiTransport().build_kwargs(turn.agent.model, wire, base_url=turn.agent.base_url, is_codex_backend=True,
                                                context_management=cm, session_id="s")["input"]


def _boundary_list_turn(recall: str, plugin: str, note: str) -> tuple[Any, list[dict], list[dict]]:
    """A native turn whose one-part ask leaves 240 bytes, a checkpoint mid-turn; the sent current row and the original's."""
    ask = "CURRENT ASK: compare these captures. "
    ask += "y" * (ASK_BYTES - len(ask))
    turn = _noted_turn(recall, [{"type": "text", "text": ask}], plugin, note)
    turn.responses_input()
    _checkpoint(turn)
    sent = _current(turn.responses_input())
    original = [{"type": "text", "text": ask}, {"type": "text", "text": build_memory_context_block(recall)
                                                + ("\n\n" + plugin if plugin else "")}, *([{"type": "text", "text": note}] if note else [])]
    return turn, sent, _current(_original_input(turn, original))


@pytest.mark.parametrize("note", [False, True])
def test_astra_r6_witness_the_list_rows_recall_stays_whole_where_the_original_keeps_it(note):
    """255,760-byte ASCII ask part, recall "- channel 149" (a 239-byte block), plain plugin, checkpoint, retry: the original
    keeps the block plus one separator byte; the reserved cut must keep the whole block (closing delimiter included)."""
    assert len(build_memory_context_block(C149).encode()) == 239
    turn, sent, ctl = _boundary_list_turn(C149, PLAIN_PLUGIN, _note() if note else "")
    assert [len(p["text"].encode()) for p in ctl] == [ASK_BYTES, 240]
    assert ctl[1]["text"] == build_memory_context_block(C149) + "\n"  # the original: the whole block and half a separator
    _same_as_original(sent, ctl, C149, PLAIN_PLUGIN)
    assert sent[1]["text"] == "\n" + build_memory_context_block(C149)
    assert _current(turn.responses_input()) == sent  # retry: the same parts
    assert "_recall_spans" not in json.dumps(turn.responses_input())


@pytest.mark.parametrize("delta", [-3, -2, -1, 0, 1, 2])
@pytest.mark.parametrize("flavour", ["ascii", "utf8-2", "utf8-3", "cjk"])
@pytest.mark.parametrize("plugin", [PLAIN_PLUGIN, ""], ids=["plugin", "no-plugin"])
def test_the_list_boundary_byte_by_byte_against_the_original(delta, flavour, plugin):
    """Recall sized so its block is the 240 remaining bytes -3..+2 (exact fit, a partial separator, the full separator, one or
    two bytes short), ASCII and multi-byte: the sent row equals the original's cut up to the reserved order."""
    recall = _recall_of(240 + delta, flavour)
    _, sent, ctl = _boundary_list_turn(recall, plugin, "")
    _same_as_original(sent, ctl, recall, plugin)


def test_a_partial_separator_with_a_note_superseded_then_reloaded():
    from agent.memory_delta import drop_superseded_notes

    note = _note()
    turn, sent, ctl = _boundary_list_turn(C149, PLAIN_PLUGIN, note)
    _same_as_original(sent, ctl, C149, PLAIN_PLUGIN)
    drop_superseded_notes(turn.agent, turn.ctx.messages)
    after = _current(turn.responses_input())
    assert note not in json.dumps(after)
    _same_as_original(after, ctl[:2], C149, PLAIN_PLUGIN)
    turn.ctx.messages[:] = json.loads(json.dumps(turn.ctx.messages, default=str))  # the rows as stored: parts, provenance
    assert _current(turn.responses_input()) == after


@pytest.mark.parametrize("plugin", ["PLUGIN NOTE " * 6, ""], ids=["plugin", "no-plugin"])
@pytest.mark.parametrize("layout", ["string", "list"])
def test_the_reserved_cut_sweeps_every_budget_like_the_original(layout, plugin):
    """Every budget from nothing past the ask to the whole row, on both layouts, with the producer's own tail: the same
    characters as the original's cut, the same plugin prefix, the whole block last wherever the original keeps it."""
    from agent.memory_context import with_ephemeral_context
    from agent.compaction.modes.native import _truncate_input_text_parts

    recall = "- channel 36 \u2014 caf\u00e9"
    block = build_memory_context_block(recall)
    ask = "q" * 40
    if layout == "string":
        composed = with_ephemeral_context(ask, recall, plugin)
        tail = _tail(ask, composed, recall)
        original = ask + "\n\n" + block + ("\n\n" + plugin if plugin else "")
    else:
        row = [{"type": "text", "text": ask}]
        composed = with_ephemeral_context(row, recall, plugin)
        tail = _tail(composed, composed, recall)  # the context part is one of the row's own (durable) parts
        composed = [{"type": "input_text", "text": p["text"]} for p in composed]
        original = _genuine_parts([{"type": "input_text", "text": ask}], recall, plugin, "")
    assert bool(tail) == bool(plugin)  # without plugin context the row already reads like the control
    total = _approx_tokens(original) if layout == "string" else sum(_approx_tokens(p["text"]) for p in original)
    for budget in range(1, total + 2):
        cut = _reserved_cut(composed, budget, tail)
        if layout == "string":
            ctl = _text_within_budget(original, budget, tail=False)
            cut, ctl = [{"text": cut}], [{"text": ctl}]
        else:
            ctl = _truncate_input_text_parts(original, budget, tail=False)
        _same_as_original(cut, ctl, recall, plugin)
