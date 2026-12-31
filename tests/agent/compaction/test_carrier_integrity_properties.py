"""Summary carriers and the todo fold keep what the model must still see (zero mocks).

Every case drives the shipped code: the real ``ContextCompressor`` (its one summary-model call answered
through the ``_call_summary_llm`` seam with a fixed text), the real todo store and fold, and the real
Anthropic converter on a signed-thinking route.

- #178090: folding the todo list after a compaction keeps the in-flight requests a row restates in
  ``api_content``.
- #152513: a summary merged into an assistant reply row leaves none of that row's signed thinking, and a
  summary-carrying turn sends none once its tool loop has closed (an open loop must send it back).
  Every Claude request path holds that rule (Anthropic Messages, Bedrock Converse, OpenRouter chat
  completions), and dropping a Codex reply's encrypted reasoning leaves no message id bound to it.
- #123625: back-to-back compaction keeps, or summarizes, the tool round an earlier summary was merged into.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from agent.anthropic_message_convert import convert_messages_to_anthropic
from agent.bedrock_adapter import convert_messages_to_converse
from agent.codex_responses_adapter import _chat_messages_to_responses_input
from agent.compaction.conversation_compression import _fold_todo_snapshot
from agent.compaction.context_compressor import ContextCompressor
from agent.memory_context import build_memory_context_block, drop_visible_recall, stamp_recall_origin
from agent.message_metadata import stamp_typed_ask
from agent.prompt_builder import steer_user_row
from agent.transports.chat_completions import ChatCompletionsTransport
from agent.turn_context import compose_user_api_content
from session_rules.turns import (
    _INFLIGHT_TASK_REPLAY_HEADER,
    _MERGED_PRIOR_CONTEXT_HEADER,
    _MERGED_SUMMARY_DELIMITER,
    _SUMMARY_END_MARKER,
    carry_summary_into_replay_sidecars,
)
from tools.todo_tool import TODO_INJECTION_HEADER, TodoStore

SLOW = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
FAST = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_REASONING_KEYS = ("reasoning", "reasoning_content", "reasoning_details", "codex_reasoning_items")
_ANTHROPIC = {"base_url": "https://api.anthropic.com", "model": "claude-opus-5-5"}
_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=8)
_WORDS = st.lists(_WORD, min_size=1, max_size=6).map(" ".join)


class _Compressor(ContextCompressor):
    """The shipped compressor; its summary-model call returns a fixed text and records the prompt."""

    prompts: list[str]

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        self.prompts.append(json.dumps(messages, default=str))
        return "## Goal\nContinue the task."


def _compress(rows: list[dict[str, Any]], *, first: int = 3, last: int = 20, model: str = "test-model"):
    compressor = _Compressor(model=model, config_context_length=64_000, quiet_mode=True,
                             protect_first_n=first, protect_last_n=last)
    compressor.prompts = []
    return compressor.compress(rows, current_tokens=60_000, force=True), compressor.prompts


class _Agent:
    """The two attributes ``_fold_todo_snapshot`` reads, backed by the real todo store."""

    def __init__(self) -> None:
        self._todo_store = TodoStore()
        self._todo_store.write([{"id": "1", "content": "Run the suite", "status": "in_progress"}])

    def _repair_message_sequence(self, messages: list[dict[str, Any]]) -> None:
        return None


class _Rounds:
    def __init__(self) -> None:
        self.n = 0

    def __call__(self, count: int, *, thinking: bool = False) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for _ in range(count):
            self.n += 1
            cid = f"toolu_{self.n:04d}"
            call = {"id": cid, "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
            row = {"role": "assistant", "content": "Working notes. " * 400, "tool_calls": [call]}
            rows += [{**row, **(_thinking(self.n) if thinking else {})},
                     {"role": "tool", "tool_call_id": cid, "content": "output line\n" * 1200}]
        return rows


def _thinking(tag: Any) -> dict[str, Any]:
    block = {"type": "thinking", "thinking": f"plan {tag}", "signature": f"sig-{tag}"}
    return {"reasoning": f"plan {tag}", "reasoning_content": f"plan {tag}", "reasoning_details": [block]}


def _model_text(row: dict[str, Any]) -> str:
    api = row.get("api_content")
    return api if isinstance(api, str) else str(row.get("content"))


def _user_text_after_summary(rows: list[dict[str, Any]]) -> str:
    """The user text the model reads after the last summary end marker."""
    texts = [(row["role"], _model_text(row)) for row in rows]
    last = max(i for i, (_, text) in enumerate(texts) if _SUMMARY_END_MARKER in text)
    return "\n".join(text.rpartition(_SUMMARY_END_MARKER)[2] for role, text in texts[last:] if role == "user")


# ---- #178090: the todo fold keeps restated requests ------------------------------------------------------


_REQUESTS = ("Fix the login test.", "Do not push.", "Use pytest only.")


def _two_compactions_with_todo_fold(before: int, between: int, late_steer: bool) -> list[dict[str, Any]]:
    rounds, agent = _Rounds(), _Agent()
    rows: list[dict[str, Any]] = [{"role": "system", "content": "You are an agent."},
                                  {"role": "user", "content": _REQUESTS[0]}]
    rows += rounds(before) + [steer_user_row(_REQUESTS[1])] + rounds(before) + [steer_user_row(_REQUESTS[2])]
    rows, _ = _compress(rows)
    _fold_todo_snapshot(agent, rows)
    rows = rows + rounds(between) + ([steer_user_row("Keep the diff small.")] if late_steer else [])
    rows, _ = _compress(rows)
    _fold_todo_snapshot(agent, rows)
    return rows


def test_todo_fold_after_second_compaction_keeps_every_restated_request():
    """The issue's transcript: the second fold dropped the ask and "Do not push."."""
    rows = _two_compactions_with_todo_fold(6, 3, False)
    after = _user_text_after_summary(rows)
    assert all(request in after for request in _REQUESTS), after
    assert after.count(TODO_INJECTION_HEADER) == 1


@SLOW
@given(before=st.sampled_from([4, 6, 8]), between=st.integers(0, 5), late_steer=st.booleans())
def test_todo_fold_keeps_requests_across_back_to_back_compactions(before, between, late_steer):
    rows = _two_compactions_with_todo_fold(before, between, late_steer)
    after = _user_text_after_summary(rows)
    assert all(request in after for request in _REQUESTS), after
    model_view = "\n".join(_model_text(row) for row in rows if row["role"] == "user")
    assert model_view.count(TODO_INJECTION_HEADER) == 1  # the fold refreshes the list, never stacks it


@pytest.mark.parametrize("words, parts", [
    (f"{_REQUESTS[0]}\n<memory-context>\npasted\n</memory-context>", False),
    (f"{_REQUESTS[0]} What does a literal <memory-context> tag do?", True),
    ("", True),  # an image sent without a caption
])
def test_recalled_memory_of_a_restated_ask_is_not_taken_for_user_text(words, parts):
    """A steered turn's ask is restated from what the model read. Hermes' own recall stays in the model-facing text:
    ``content`` counts as text that came in with the message, where a block is marked quoted. Everything else the
    model read (an expanded skill, plugin context) survives a second compaction, which restates from ``content``."""
    recalled, plugin = build_memory_context_block("likes tea"), "PLUGIN-CTX"
    ask: dict[str, Any] = {"role": "user", "content": words}
    if parts:
        ask["content"] = [
            {"type": "text", "text": words}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            {"type": "text", "text": f"{plugin}\n\n{recalled}"}]
        stamp_typed_ask(ask, words)
    else:
        ask["api_content"] = compose_user_api_content(f"{words}\nSKILL-BODY", "likes tea", plugin)
    stamp_recall_origin(ask, "likes tea")
    ask["message_uid"] = "ask"
    rounds = _Rounds()
    rows = [{"role": "system", "content": "sys"}, {"role": "user", "content": "old"},
            {"role": "assistant", "content": "done"}, ask, *rounds(2), steer_user_row(_REQUESTS[1])]
    kept = [plugin, *filter(None, [words.partition("<")[0].strip()]), *([] if parts else ["SKILL-BODY", "pasted"])]

    out, _ = _compress(rows, first=1, last=2)

    def row_of(window: list[dict[str, Any]]) -> dict[str, Any]:
        return next(r for r in window if r.get("message_uid") == "ask")

    row = row_of(out)
    assert "likes tea" not in row["content"]
    assert recalled in row["api_content"] and all(text in row["api_content"] for text in kept)
    # The row says whose recall it carries, so the turn's next request does not add it again.
    assert drop_visible_recall("likes tea", [row]) == drop_visible_recall("likes tea", [ask]) == ""

    again, _ = _compress([*out[:out.index(row) + 1], *rounds(3)], first=1, last=2)
    row = row_of(again)
    sent = row.get("api_content") or compose_user_api_content(row["content"], "likes tea", "")
    sent = sent.rpartition(_SUMMARY_END_MARKER)[2]  # the summary may quote the ask as history
    assert recalled in sent and sent.count("likes tea") == 1
    assert all(sent.count(text) == 1 for text in kept)

    # Steered again and compacted: the ask is still stated once, its recall not in ``content``.
    steered, _ = _compress([*out[:out.index(row_of(out)) + 1], *rounds(3), steer_user_row(_REQUESTS[2]), *rounds(1)],
                           first=1, last=2)
    row = next(r for r in steered if r["role"] == "user" and plugin in _model_text(r))
    assert "likes tea" not in row["content"].rpartition(_SUMMARY_END_MARKER)[2]
    assert all(_model_text(row).rpartition(_SUMMARY_END_MARKER)[2].count(text) == 1 for text in kept)


def _snapshot(task: str) -> str:
    store = TodoStore()
    store.write([{"id": "1", "content": task, "status": "pending"}])
    from agent.compaction._scaffolding import close_todo_snapshot

    return close_todo_snapshot(store.format_for_injection() or "")


@FAST
@given(ask=_WORDS, steers=st.lists(_WORDS, min_size=1, max_size=3), typed=_WORDS,
       old_task=_WORDS, tail=st.booleans())
def test_todo_fold_gives_a_restated_row_the_same_strip_and_fold(ask, steers, typed, old_task, tail):
    """Any row the fold rewrites keeps its restatement; the stale list leaves both texts, the live one joins."""
    restated = _INFLIGHT_TASK_REPLAY_HEADER + "\n" + "\n\n".join([f"ask {ask}.", *(f"steer {s}." for s in steers)])
    row = {"role": "user", "content": f"typed {typed}.\n\n{_snapshot('OLD ' + old_task)}",
           "api_content": f"{restated}\n\ntyped {typed}.\n\n{_snapshot('OLD ' + old_task)}"}
    rows = [{"role": "assistant", "content": "done"}, row]
    if not tail:
        rows.append({"role": "assistant", "content": "later"})
    _fold_todo_snapshot(_Agent(), rows)
    api = row.get("api_content")
    assert isinstance(api, str) and api.startswith(restated)
    assert f"typed {typed}." in api and f"typed {typed}." in row["content"]
    assert "OLD " not in api and "OLD " not in row["content"]
    live = "Run the suite"
    assert (live in api) is tail and (live in row["content"]) is tail
    assert api.count(TODO_INJECTION_HEADER) == row["content"].count(TODO_INJECTION_HEADER) == int(tail)


def test_todo_fold_still_drops_a_stale_api_content():
    """Only a restatement is fresh: any other sidecar the rewrite invalidates stays dropped."""
    row = {"role": "user", "content": f"typed.\n\n{_snapshot('OLD')}", "api_content": f"stale.\n\n{_snapshot('OLD')}"}
    _fold_todo_snapshot(_Agent(), [{"role": "assistant", "content": "done"}, row])
    assert "api_content" not in row


# ---- #152513: a merged summary leaves no signed thinking on an assistant reply ----------------------------


def _reply_carrier_history(before: int, after: int, sidecar: str) -> list[dict[str, Any]]:
    rounds = _Rounds()
    final: dict[str, Any] = {"role": "assistant", "content": "Fixed. " * 50, **_thinking("final")}
    if sidecar == "anthropic":
        final["anthropic_content_blocks"] = [*final["reasoning_details"], {"type": "text", "text": final["content"]}]
    elif sidecar == "bedrock":
        final["bedrock_content_blocks"] = [
            {"reasoningContent": {"reasoningText": {"text": "plan final", "signature": "sig-final"}}},
            {"text": final["content"]},
        ]
    rows: list[dict[str, Any]] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "first ask"},
            {"role": "assistant", "content": "done"}, {"role": "user", "content": "Fix the login test."}]
    rows += rounds(before, thinking=True) + [final, {"role": "user", "content": "Now run the suite."}]
    return rows + rounds(after, thinking=True)


def _carries_summary(row: dict[str, Any]) -> bool:
    return _SUMMARY_END_MARKER in json.dumps(row.get("content"), ensure_ascii=False)


def test_summary_merged_into_assistant_reply_drops_its_signed_thinking():
    out, _ = _compress(_reply_carrier_history(2, 0, "anthropic"), first=4, last=2, model="claude-opus-5-5")
    carrier = next(row for row in out if row["role"] == "assistant" and _carries_summary(row))
    assert not any(key in carrier for key in _REASONING_KEYS)
    assert [b["type"] for b in carrier["anthropic_content_blocks"]] == ["text"]
    wire = convert_messages_to_anthropic(copy.deepcopy(out), **_ANTHROPIC)[1]
    sent = next(m for m in wire if m["role"] == "assistant" and _SUMMARY_END_MARKER in json.dumps(m, ensure_ascii=False))
    assert [b["type"] for b in sent["content"]] == ["text"]
    assert "Continue the task." in sent["content"][0]["text"]


@SLOW
@given(before=st.integers(2, 6), after=st.integers(0, 2), last=st.sampled_from([2, 4, 6, 8]),
       sidecar=st.sampled_from(["none", "anthropic", "bedrock"]))
def test_no_summary_carrying_reply_replays_thinking(before, after, last, sidecar):
    history = _reply_carrier_history(before, after, sidecar)
    out, _ = _compress(history, first=4, last=last, model="claude-opus-5-5")
    assert any(row["role"] == "assistant" and _carries_summary(row) for row in out)
    for row in out:
        if row["role"] == "assistant" and _carries_summary(row) and not row.get("tool_calls"):
            assert not any(key in row for key in _REASONING_KEYS), row
            for blocks in (row.get("anthropic_content_blocks") or [], row.get("bedrock_content_blocks") or []):
                assert all(b.get("type") not in ("thinking", "redacted_thinking") and "reasoningContent" not in b
                           for b in blocks)
    wire = convert_messages_to_anthropic(copy.deepcopy(out), **_ANTHROPIC)[1]
    for message in wire[:_tool_loop_start(wire)]:
        assert not (_SUMMARY_END_MARKER in json.dumps(message, ensure_ascii=False) and _thinking_types(message)), message
    # Rows that carry no summary keep exactly the reasoning they had.
    kept = [row for row in out if row["role"] == "assistant" and not _carries_summary(row)]
    originals = {row["tool_calls"][0]["id"]: row for row in history if row.get("tool_calls")}
    for row in kept:
        if row.get("tool_calls"):
            original = originals[row["tool_calls"][0]["id"]]
            assert row.get("reasoning_details") == original["reasoning_details"]


def _thinking_types(message: dict[str, Any]) -> list[str]:
    content = message.get("content")
    blocks = content if isinstance(content, list) else []
    return [b["type"] for b in blocks if b.get("type") in ("thinking", "redacted_thinking")]


def _tool_loop_start(wire: list[dict[str, Any]]) -> int:
    """Index after the last user turn that is not a tool result: the in-flight loop, whose thinking the API needs."""
    for i in range(len(wire) - 1, -1, -1):
        content = wire[i]["content"]
        if wire[i]["role"] == "user" and not (isinstance(content, list) and any(
                b.get("type") == "tool_result" for b in content)):
            return i + 1
    return 0


def _stored_tool_carrier() -> dict[str, Any]:
    """A summary-carrying tool-call row as an earlier build stored it: signed thinking kept in both sidecars."""
    blocks = [{"type": "thinking", "thinking": "plan", "signature": "sig-stored"},
              {"type": "text", "text": f"{_MERGED_PRIOR_CONTEXT_HEADER}\nnotes\n\n{_MERGED_SUMMARY_DELIMITER}\n\n"
                                       f"## Goal\nEarlier.\n\n{_SUMMARY_END_MARKER}"},
              {"type": "tool_use", "id": "toolu_s", "name": "terminal", "input": {}}]
    return {"role": "assistant", "content": blocks[1]["text"], "_compressed_summary": True,
            "tool_calls": [{"id": "toolu_s", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}],
            "reasoning_details": [blocks[0]], "anthropic_content_blocks": blocks}


def test_stored_summary_carrier_sends_no_thinking_once_its_loop_closed():
    """A session stuck on an already-stored carrier recovers on the next request; an open loop keeps its thinking."""
    loop = [{"role": "user", "content": "ask"}, _stored_tool_carrier(),
            {"role": "tool", "tool_call_id": "toolu_s", "content": "ok"}]
    in_flight = convert_messages_to_anthropic(copy.deepcopy(loop), **_ANTHROPIC)[1]
    assert _thinking_types(in_flight[1]) == ["thinking"]
    closed = loop + [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]
    wire = convert_messages_to_anthropic(copy.deepcopy(closed), **_ANTHROPIC)[1]
    assert _thinking_types(wire[1]) == [] and [b["type"] for b in wire[1]["content"]] == ["text", "tool_use"]
    assert _SUMMARY_END_MARKER in wire[1]["content"][0]["text"]
    plain = copy.deepcopy(closed)
    plain[1] = {**plain[1], "content": "notes", "_compressed_summary": False,
                "anthropic_content_blocks": [b if b["type"] != "text" else {**b, "text": "notes"}
                                             for b in plain[1]["anthropic_content_blocks"]]}
    assert _thinking_types(convert_messages_to_anthropic(plain, **_ANTHROPIC)[1][1]) == ["thinking"]


_BLOCK = st.one_of(
    st.builds(lambda t, s: {"type": "thinking", "thinking": t, "signature": s}, _WORD, _WORD),
    st.builds(lambda d: {"type": "redacted_thinking", "data": d}, _WORD),
    st.builds(lambda t: {"type": "text", "text": t}, _WORDS),
)


@FAST
@given(role=st.sampled_from(["assistant", "user"]), tool_calls=st.booleans(),
       blocks=st.lists(_BLOCK, max_size=6), prefix=_WORDS, suffix=_WORDS)
def test_carrying_summary_text_drops_reasoning_only_from_assistant_replies(role, tool_calls, blocks, prefix, suffix):
    row: dict[str, Any] = {"role": role, "content": "body", **_thinking("x"), "anthropic_content_blocks": list(blocks),
                           "codex_reasoning_items": [{"type": "reasoning", "encrypted_content": "e"}]}
    if tool_calls:
        row["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]
    before = copy.deepcopy(row)
    carry_summary_into_replay_sidecars(row, prefix=prefix, suffix=suffix)
    thinking = [b for b in row["anthropic_content_blocks"] if b["type"] != "text"]
    if role == "assistant" and not tool_calls:
        assert not any(key in row for key in _REASONING_KEYS) and not thinking
    else:
        assert all(row.get(key) == before[key] for key in _REASONING_KEYS)
        assert thinking == [b for b in before["anthropic_content_blocks"] if b["type"] != "text"]
    assert row["content"] == "body"  # only the replay sidecars change; the caller owns content
    texts = "".join(b["text"] for b in row["anthropic_content_blocks"] if b["type"] == "text")
    assert texts.startswith(prefix) and texts.endswith(suffix)


def test_carrying_summary_text_keeps_reasoning_fields_on_other_roles():
    for row in ({"role": "user", **_thinking(1)}, {"role": "tool", **_thinking(2)}):
        before = dict(row)
        carry_summary_into_replay_sidecars(row, suffix="summary")
        assert row == before


# ---- #152513 follow-up: every Claude path, and Codex ids bound to dropped reasoning ----------------------


_SUMMARY_TEXT = f"{_MERGED_PRIOR_CONTEXT_HEADER}\nnotes\n\n{_MERGED_SUMMARY_DELIMITER}\n\n## Goal\nEarlier.\n\n{_SUMMARY_END_MARKER}"
_CONVERSE_CLAUDE = "anthropic.claude-opus-5-5"
_OPENROUTER = {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1"}


def _stored_carrier(tool_call: bool, summary: bool = True) -> dict[str, Any]:
    """An assistant row as some build stored it: signed thinking in every carrier, with or without a summary."""
    text = _SUMMARY_TEXT if summary else "notes"
    thinking: dict[str, Any] = {"type": "thinking", "thinking": "plan", "signature": "sig-stored"}
    blocks: list[dict[str, Any]] = [thinking, {"type": "text", "text": text}]
    row: dict[str, Any] = {"role": "assistant", "content": text, "reasoning_details": [thinking],
                           "reasoning_content": "plan", "anthropic_content_blocks": blocks}
    if summary:
        row["_compressed_summary"] = True
    if tool_call:
        row["tool_calls"] = [{"id": "toolu_s", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]
        blocks.append({"type": "tool_use", "id": "toolu_s", "name": "terminal", "input": {}})
    return row


def _carrier_thinking_per_path(history: list[dict[str, Any]], at: int) -> dict[str, bool]:
    """Whether the assistant row at *at* sends thinking on each Claude request path."""
    stored = copy.deepcopy(history)
    anthropic = convert_messages_to_anthropic(copy.deepcopy(history), **_ANTHROPIC)[1]
    sent = next(m for m in anthropic if m["role"] == "assistant")  # the carrier is the first assistant turn
    converse = convert_messages_to_converse(copy.deepcopy(history), model=_CONVERSE_CLAUDE)[1]
    converse_row = next(m for m in converse if m["role"] == "assistant")
    chat = ChatCompletionsTransport().convert_messages(history, model="anthropic/claude-opus-5-5", **_OPENROUTER)
    assert history == stored  # every path works on copies; stored history keeps its carriers
    return {"anthropic": bool(_thinking_types(sent)),
            "bedrock": any("reasoningContent" in b for b in converse_row["content"]),
            "openrouter": bool(chat[at].get("reasoning_details"))}


def test_stored_reply_carrier_followed_by_the_next_user_turn_sends_no_thinking():
    """The latest assistant turn normally keeps its thinking; a summary carrier does not, on any Claude path."""
    history = [{"role": "user", "content": "ask"}, _stored_carrier(tool_call=False), {"role": "user", "content": "next"}]
    assert _carrier_thinking_per_path(history, 1) == {"anthropic": False, "bedrock": False, "openrouter": False}


@FAST
@given(tool_call=st.booleans(), summary=st.booleans(), closed=st.booleans(), later_reply=st.booleans(),
       steer=st.booleans())
def test_only_closed_summary_carriers_lose_thinking_on_every_claude_path(tool_call, summary, closed, later_reply, steer):
    history: list[dict[str, Any]] = [{"role": "user", "content": "ask"}, _stored_carrier(tool_call, summary)]
    if tool_call:
        history.append({"role": "tool", "tool_call_id": "toolu_s", "content": "ok"})
        if steer:  # a steer joins the tool result on the wire: the loop stays open
            history.append({"role": "user", "content": "also check the logs"})
    if closed:
        history += [{"role": "assistant", "content": "done"}] if later_reply else []
        history.append({"role": "user", "content": "next"})
    # A user row straight after a tool result joins it on the wire and continues that loop; a later reply closes it.
    loop_closed = closed and (later_reply or not tool_call)
    expected = not summary or not loop_closed
    assert _carrier_thinking_per_path(history, 1) == {"anthropic": expected, "bedrock": expected, "openrouter": expected}


def test_non_claude_chat_routes_keep_a_summary_carriers_reasoning():
    """Only Claude reads the pairing as extraction; other models' replay rules are untouched."""
    history = [{"role": "user", "content": "ask"}, _stored_carrier(tool_call=False), {"role": "user", "content": "next"}]
    chat = ChatCompletionsTransport().convert_messages(history, model="deepseek/deepseek-v4", **_OPENROUTER)
    assert chat[1].get("reasoning_details") == history[1]["reasoning_details"]


def _codex_reply(phases: list[str], encrypted: bool) -> dict[str, Any]:
    items = [{"type": "message", "role": "assistant", "id": f"msg_{i}", "phase": phase,
              "content": [{"type": "output_text", "text": f"part {i}"}]} for i, phase in enumerate(phases)]
    row: dict[str, Any] = {"role": "assistant", "content": " ".join(f"part {i}" for i in range(len(phases))),
                           "codex_message_items": items}
    if encrypted:
        row["codex_reasoning_items"] = [{"type": "reasoning", "id": "rs_1", "encrypted_content": "enc", "summary": []}]
    return row


@FAST
@given(commentary=st.integers(0, 3), encrypted=st.booleans())
def test_merged_codex_reply_sends_no_message_id_bound_to_dropped_reasoning(commentary, encrypted):
    row = _codex_reply(["commentary"] * commentary + ["final_answer"], encrypted)
    original = copy.deepcopy(row["codex_message_items"])
    row["content"] = f"{_MERGED_PRIOR_CONTEXT_HEADER}\n{row['content']}\n\n{_MERGED_SUMMARY_DELIMITER}\n\nS\n\n{_SUMMARY_END_MARKER}"
    row["_compressed_summary"] = True
    shared = row["codex_message_items"]
    carry_summary_into_replay_sidecars(row, prefix=f"{_MERGED_PRIOR_CONTEXT_HEADER}\n",
                                       suffix=f"\n\n{_MERGED_SUMMARY_DELIMITER}\n\nS\n\n{_SUMMARY_END_MARKER}")
    assert shared == original  # shared history is copied, never edited
    wire = _chat_messages_to_responses_input([{"role": "user", "content": "ask"}, row, {"role": "user", "content": "next"}])
    sent = [item for item in wire if item.get("type") == "message" and item.get("role") == "assistant"]
    assert [item.get("phase") for item in sent] == [item["phase"] for item in original]
    assert _SUMMARY_END_MARKER in json.dumps(sent, ensure_ascii=False)
    ids = [item.get("id") for item in sent]
    if encrypted:  # every id was bound to the reasoning the merge dropped
        assert not any(ids) and not any(item.get("type") == "reasoning" for item in wire)
    else:  # reasoning-free: the unchanged middle items keep the ids that name their bytes
        assert ids[1:-1] == [item["id"] for item in original[1:-1]]


# ---- #123625: back-to-back compaction keeps the carrier's tool round ------------------------------------


def _carrier_history(before: int, after: int) -> list[dict[str, Any]]:
    def call(cid: str) -> dict[str, Any]:
        return {"id": cid, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}

    rows: list[dict[str, Any]] = [{"role": "system", "content": "sys"},
                                  {"role": "user", "content": "Fix the login test."}]
    for i in range(before):
        rows += [{"role": "assistant", "content": "notes " * 300, "tool_calls": [call(f"call_b{i}")]},
                 {"role": "tool", "tool_call_id": f"call_b{i}", "content": f"RESULT_call_b{i} " + "x\n" * 900}]
    rows += [{"role": "assistant", "tool_calls": [call("call_10")], "_compressed_summary": True,
              "content": f"{_MERGED_PRIOR_CONTEXT_HEADER}\n\n\n{_MERGED_SUMMARY_DELIMITER}\n\n## Goal\nEarlier work."
                         f"\n\n{_SUMMARY_END_MARKER}"},
             {"role": "tool", "tool_call_id": "call_10", "content": "RESULT_call_10 " + "y\n" * 900}]
    for i in range(after):
        rows += [{"role": "assistant", "content": "more " * 300, "tool_calls": [call(f"call_{20 + i}")]},
                 {"role": "tool", "tool_call_id": f"call_{20 + i}", "content": f"RESULT_call_{20 + i} " + "z\n" * 900}]
    return rows


def _call_ids(rows: list[dict[str, Any]]) -> set[str]:
    return {tc["id"] for row in rows for tc in row.get("tool_calls") or []}


@SLOW
@given(before=st.integers(0, 3), after=st.integers(1, 6), last=st.sampled_from([2, 4, 6, 8, 12, 20]))
def test_every_tool_round_is_kept_or_summarized_after_back_to_back_compaction(before, after, last):
    history = _carrier_history(before, after)
    out, prompts = _compress(history, first=2, last=last)
    kept_results = {row["tool_call_id"] for row in out if row.get("role") == "tool"}
    kept_calls = _call_ids(out)
    assert kept_results <= kept_calls  # no orphaned result
    summarized = "\n".join(prompts)
    for cid in _call_ids(history):  # the round's result reaches the model: kept with its call, or summarized
        assert (cid in kept_calls and cid in kept_results) or f"RESULT_{cid}" in summarized, cid


def test_reused_carrier_round_reaches_the_tail_or_the_summary():
    """The issue's shape: the carrier sits at the window edge on a second compaction."""
    out, prompts = _compress(_carrier_history(1, 1), first=2, last=2)
    in_tail = any(row.get("tool_call_id") == "call_10" for row in out) and "call_10" in _call_ids(out)
    assert in_tail or "RESULT_call_10" in "\n".join(prompts)
