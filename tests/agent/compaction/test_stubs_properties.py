"""Generator-based property tests for ``agent.compaction.stubs`` (no mocks, no patching).

Hypothesis builds random multi-turn tool-call transcripts — small and large outputs, byte-identical
re-reads, ``skill_view`` loads, rows that already carry a stub from an earlier pass — and runs them
through the real prune passes. The invariants below must hold for every transcript:

- shortening never grows a tool result past its original length;
- an already-stubbed row is left byte-identical, and a second pass changes nothing (idempotence);
- message count, roles, ``tool_call_id`` fields and assistant ``tool_calls`` survive exactly;
- ``[SKILL_PRUNED: ...]`` markers name the pruned skill and round-trip through the extractor.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.compaction.stubs import (
    ELISION_MARKER_MAX_LEN,
    SKILL_PRUNED_MARKER_PREFIX,
    _PRUNED_TOOL_PLACEHOLDER,
    _PRUNE_MIN_CHARS,
    _extract_pruned_skill_names,
    _is_summary_stub,
    _skill_pruned_marker,
    _summarize_tool_result,
    elide,
    elide_middle,
    excerpt_running_turn,
    fallback_tool_action,
)
from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.context_compressor import _summarize_tool_result as _cc_summarize_tool_result

_SETTINGS = settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])

_SKILL_NAMES = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-_", min_size=1, max_size=24)
_WORDS = st.text(alphabet="abcdefghij klmnop\nqrstuvwxyz0123456789{}[]\"':,.-", min_size=0, max_size=60)


def _body(size: int, seed: str) -> str:
    """Deterministic text of exactly ``size`` chars (line breaks included) built from ``seed``."""
    unit = (seed or "x") + "\n"
    return (unit * (size // len(unit) + 1))[:size]


def _terminal(draw, idx: int, size: int, seed: str) -> tuple[dict, str]:
    args = {"command": draw(_WORDS) or "ls"}
    return args, json.dumps({"output": _body(size, seed), "exit_code": draw(st.sampled_from([0, 1, 2]))})


def _read_file(draw, idx: int, size: int, seed: str) -> tuple[dict, str]:
    return {"path": f"/tmp/f{idx}.txt", "offset": 1}, _body(size, seed)


def _search_files(draw, idx: int, size: int, seed: str) -> tuple[dict, str]:
    return {"pattern": seed[:20] or "x", "path": "."}, json.dumps(
        {"total_count": size, "matches": [_body(min(size, 80), seed)]})


def _skill_view(draw, idx: int, size: int, seed: str) -> tuple[dict, str]:
    name = draw(_SKILL_NAMES)
    return {"name": name}, json.dumps({"success": True, "name": name, "content": _body(size, seed)})


def _web_extract(draw, idx: int, size: int, seed: str) -> tuple[dict, str]:
    return {"urls": [f"https://example.com/{idx}"]}, _body(size, seed)


def _write_file(draw, idx: int, size: int, seed: str) -> tuple[dict, str]:
    return {"path": f"/tmp/w{idx}.txt", "content": _body(min(size, 300), seed)}, json.dumps({"bytes_written": size})


# How an earlier pass may already have replaced an output.
_STUBBERS = {
    "placeholder": lambda name, args, size, seed: _PRUNED_TOOL_PLACEHOLDER,
    "summary": lambda name, args, size, seed: _summarize_tool_result(
        name, json.dumps(args), json.dumps({"success": True, "content": _body(max(size, 300), seed)})),
    "elided": lambda name, args, size, seed: elide(_body(max(size, 400), seed), 300),
}

_BUILDERS = {
    "terminal": _terminal, "read_file": _read_file, "search_files": _search_files,
    "skill_view": _skill_view, "web_extract": _web_extract, "write_file": _write_file,
}


@st.composite
def _tool_call(draw, idx: int, prior: list[tuple[str, str, str]]) -> tuple[str, str, str]:
    """One ``(tool_name, arguments_json, result_content)`` triple."""
    kind = draw(st.sampled_from([*_BUILDERS, "reread", "stubbed"]))
    size = draw(st.one_of(st.integers(0, 150), st.integers(150, 600), st.integers(600, 6000)))
    seed = draw(_WORDS)
    if kind == "reread" and prior:
        # A byte-identical repeat of an earlier call: the dedup pass's input.
        return draw(st.sampled_from(prior))
    if kind in _BUILDERS:
        args, content = _BUILDERS[kind](draw, idx, size, seed)
        return kind, json.dumps(args), content
    name = draw(st.sampled_from(["terminal", "read_file", "skill_view"]))
    args = {"name": draw(_SKILL_NAMES)} if name == "skill_view" else {"path": f"/tmp/s{idx}"}
    content = _STUBBERS[draw(st.sampled_from(sorted(_STUBBERS)))](name, args, size, seed)
    return name, json.dumps(args), content


@st.composite
def transcripts(draw) -> list[dict[str, Any]]:
    """A user-led multi-turn transcript in which every tool result answers one call of its assistant step."""
    messages: list[dict[str, Any]] = [{"role": "user", "content": "start the task"}]
    prior: list[tuple[str, str, str]] = []
    call_no = 0
    for turn in range(draw(st.integers(1, 5))):
        if turn:
            messages.append({"role": "user", "content": f"next step {turn}"})
        for _ in range(draw(st.integers(1, 3))):
            calls = []
            for _ in range(draw(st.integers(1, 3))):
                calls.append((f"call_{call_no}", draw(_tool_call(call_no, prior))))
                call_no += 1
            messages.append({
                "role": "assistant", "content": "",
                "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}
                    for cid, (name, args, _) in calls
                ],
            })
            for cid, (name, args, content) in calls:
                messages.append({"role": "tool", "tool_call_id": cid, "content": content})
                prior.append((name, args, content))
        messages.append({"role": "assistant", "content": f"done with turn {turn}"})
    return messages


def _compressor() -> ContextCompressor:
    # A configured context length: construction never probes a provider.
    return ContextCompressor(
        model="test/model", quiet_mode=True, protect_first_n=1, protect_last_n=2, config_context_length=100_000,
    )


def _prune(messages: list[dict[str, Any]], tail: int, tail_tokens: int | None) -> list[dict[str, Any]]:
    result, _count = _compressor()._prune_old_tool_results(
        messages, protect_tail_count=tail, protect_tail_tokens=tail_tokens,
    )
    return result


def _call_names(messages: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
    return {
        tc["id"]: (tc["function"]["name"], tc["function"]["arguments"])
        for m in messages if m.get("role") == "assistant" for tc in m.get("tool_calls") or ()
    }


def _assert_shape_preserved(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> None:
    assert len(after) == len(before)
    for old, new in zip(before, after):
        assert new["role"] == old["role"]
        assert new.get("tool_call_id") == old.get("tool_call_id")
        # Tool-call arguments are canonical execution records: byte-exact, ids included.
        assert new.get("tool_calls") == old.get("tool_calls")
        if old["role"] != "tool":
            assert new.get("content") == old.get("content")


_TAIL = st.integers(0, 6)
_TAIL_TOKENS = st.one_of(st.none(), st.integers(50, 4000))


@given(messages=transcripts(), tail=_TAIL, tail_tokens=_TAIL_TOKENS)
@_SETTINGS
def test_prune_never_grows_a_result_and_keeps_pairing(messages, tail, tail_tokens):
    snapshot = copy.deepcopy(messages)
    result = _prune(messages, tail, tail_tokens)
    assert messages == snapshot  # the input transcript is never mutated
    _assert_shape_preserved(messages, result)
    for old, new in zip(messages, result):
        if old["role"] == "tool":
            assert len(new["content"]) <= len(old["content"]), (old["content"][:120], new["content"][:200])


@given(messages=transcripts(), tail=_TAIL, tail_tokens=_TAIL_TOKENS)
@_SETTINGS
def test_already_stubbed_rows_are_untouched_and_pruning_is_idempotent(messages, tail, tail_tokens):
    first = _prune(messages, tail, tail_tokens)
    for old, new in zip(messages, first):
        content = old.get("content")
        if old["role"] == "tool" and (content == _PRUNED_TOOL_PLACEHOLDER or _is_summary_stub(content)):
            assert new["content"] == content  # never double-stubbed
    second = _prune(first, tail, tail_tokens)
    _assert_shape_preserved(first, second)
    assert [m.get("content") for m in second] == [m.get("content") for m in first]


@given(messages=transcripts(), tail=_TAIL, tail_tokens=_TAIL_TOKENS)
@_SETTINGS
def test_pruned_skill_views_carry_a_round_tripping_marker(messages, tail, tail_tokens):
    calls = _call_names(messages)
    result = _prune(messages, tail, tail_tokens)
    for old, new in zip(messages, result):
        if old["role"] != "tool" or new["content"] == old["content"]:
            continue
        name, args = calls[old["tool_call_id"]]
        if name != "skill_view" or not new["content"].startswith("[skill_view] "):
            continue
        skill = json.loads(args)["name"]
        assert _extract_pruned_skill_names(new["content"]) == [skill]
        # Re-summarizing the stub keeps the marker: a later pass must not drop the reload hint.
        again = _summarize_tool_result(name, args, new["content"])
        assert _extract_pruned_skill_names(again) == [skill]


@given(messages=transcripts())
@_SETTINGS
def test_excerpt_running_turn_shrinks_in_place_and_keeps_pairing(messages):
    rows = copy.deepcopy(messages)
    excerpt_running_turn(rows, _compressor())
    _assert_shape_preserved(messages, rows)
    for old, new in zip(messages, rows):
        if old["role"] == "tool":
            assert len(new["content"]) <= len(old["content"])


@given(messages=transcripts())
@_SETTINGS
def test_fallback_action_of_a_stubbed_row_is_its_own_summary(messages):
    calls = _call_names(messages)
    result = _prune(messages, 0, None)
    for row in result:
        if row["role"] != "tool":
            continue
        name, args = calls[row["tool_call_id"]]
        line = fallback_tool_action(name, args, row, row["content"])
        assert isinstance(line, str) and line
        if _is_summary_stub(row["content"]):
            # A row the prune already shortened keeps its own summary, never a re-summary of the stub.
            assert line.startswith(row["content"].split(" ", 1)[0])
            assert " ".join(row["content"].split()[:2]) in line


@given(names=st.lists(_SKILL_NAMES, min_size=1, max_size=6), filler=_WORDS)
@_SETTINGS
def test_skill_pruned_markers_round_trip(names, filler):
    text = filler.join(_skill_pruned_marker(name) for name in names)
    assert _extract_pruned_skill_names(text) == list(dict.fromkeys(names))
    assert all(_skill_pruned_marker(n).startswith(SKILL_PRUNED_MARKER_PREFIX) for n in names)


@given(text=st.text(max_size=3000), limit=st.integers(ELISION_MARKER_MAX_LEN, 2500))
@_SETTINGS
def test_elide_caps_length_and_is_idempotent(text, limit):
    out = elide(text, limit)
    assert len(out) <= limit
    assert elide(out, limit) == out
    if len(text) <= limit:
        assert out == text
    else:
        assert len(out) < len(text)


@given(text=st.text(max_size=3000), head=st.integers(0, 800), tail=st.integers(0, 800))
@_SETTINGS
def test_elide_middle_keeps_both_ends(text, head, tail):
    out = elide_middle(text, head, tail)
    if len(text) <= head + tail:
        assert out == text
    else:
        assert out.startswith(text[:head]) and out.endswith(text[len(text) - tail:])


@given(
    tool_name=st.sampled_from(["terminal", "read_file", "skill_view", "web_extract", "search_files", "mystery"]),
    content=st.text(min_size=_PRUNE_MIN_CHARS + 1, max_size=2000),
)
@_SETTINGS
def test_context_compressor_reexports_the_same_summarizer(tool_name, content):
    assert _cc_summarize_tool_result is _summarize_tool_result
    assert _cc_summarize_tool_result(tool_name, "{}", content) == _summarize_tool_result(tool_name, "{}", content)
