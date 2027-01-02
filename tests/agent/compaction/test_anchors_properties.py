"""Hypothesis property tests for ``agent.compaction.anchors`` (no mocks).

Each property runs the real anchor code on generated transcripts and checks an invariant a caller
relies on: the anchor index scanners agree with the regexes they shortcut, a usage anchor prices
exactly its own prefix and fails closed on any rewrite of it, the user-turn and reply anchors keep
role alternation and are idempotent, and the context-pin label agrees with its predicate.
"""

from __future__ import annotations

import copy
import itertools
import pickle
import re
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.compaction import context_accounting
from agent.compaction.anchors import (
    _ANCHOR_PATTERNS,
    _LEAN_ANCHOR_BUDGET_CHARS,
    _LEAN_ANCHOR_HEADING,
    _SCANNERS,
    anchor_index_entries,
    build_anchor_index,
)
from agent.compaction.context_accounting import (
    UsageAnchor,
    _serialize,
    anchored_context_tokens,
    anchored_reading,
    capture_usage_anchor,
    context_pin_suffix,
    context_window_marker,
    context_window_suffix,
    is_context_pinned,
    message_fingerprint,
    release_discarded_reply,
    repriced_usage_anchor,
    unpriced_delta,
)
from agent.compaction.transcript_anchors import (
    _ensure_compressed_has_user_turn,
    _ensure_compressed_keeps_last_assistant_reply,
    _is_real_user_message,
    _is_valid_reply_slice,
    _reply_insertion_index,
    _reused_tool_call_ids,
    _stamp_scoped_twins,
    _tool_call_ids,
    conversation_history_after_compression,
)

_PROPS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_WORDS = st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=1, max_size=24).map(str.strip).filter(bool)


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


@st.composite
def _turns(draw: st.DrawFn, *, min_turns: int = 1, max_turns: int = 5) -> list[dict[str, Any]]:
    """Strictly alternating user / assistant turns; some assistant turns run a closed tool group first."""
    rows: list[dict[str, Any]] = []
    call = 0
    for _ in range(draw(st.integers(min_turns, max_turns))):
        rows.append({"role": "user", "content": draw(_WORDS)})
        for _ in range(draw(st.integers(0, 2))):
            ids = [f"call_{call + i}" for i in range(draw(st.integers(1, 2)))]
            call += len(ids)
            rows.append({"role": "assistant", "content": None,
                         "tool_calls": [{"id": i, "type": "function", "function": {"name": "t", "arguments": "{}"}}
                                        for i in ids]})
            rows.extend({"role": "tool", "tool_call_id": i, "content": draw(_WORDS)} for i in ids)
        rows.append({"role": "assistant", "content": draw(_WORDS)})
    return rows


_ANCHOR_TEXT = st.lists(
    st.one_of(
        _WORDS,
        st.from_regex(r"#\d{3,6}", fullmatch=True),
        st.from_regex(r"[0-9a-f]{9,12}", fullmatch=True),
        st.from_regex(r"(fix|feat|docs|chore)/[a-z0-9._-]{3,12}", fullmatch=True),
        st.from_regex(r"[a-z]{1,6}(/[a-z_]{1,6}){1,3}\.(py|ts|md|json)", fullmatch=True),
        st.from_regex(r"[A-Z][a-z]{1,8}Error: [a-z ]{0,20}", fullmatch=True),
        st.sampled_from(["Traceback", "ENOSPC", "SIGKILL", "xValueError", "Errors", "a/b/c", "/x.py", "./.py"]),
        st.from_regex(r"@[a-z0-9-]{3,10}", fullmatch=True),
        st.from_regex(r"https?://[a-z.]{10,20}", fullmatch=True),
    ),
    max_size=30,
).map(lambda parts: " ".join(parts))


# ---------------------------------------------------------------------------
# Anchor index
# ---------------------------------------------------------------------------


@_PROPS
@given(text=st.one_of(_ANCHOR_TEXT, st.text(max_size=200)))
def test_index_scanners_find_exactly_the_regex_matches(text: str) -> None:
    """Every shortcut scanner yields the same matches as the pattern's own ``finditer``."""
    for pattern, scan in _SCANNERS.items():
        assert [(m.start(), m.group(0)) for m in scan(text)] == [(m.start(), m.group(0)) for m in pattern.finditer(text)]


@_PROPS
@given(text=_ANCHOR_TEXT)
def test_index_lists_only_identifiers_present_and_stays_in_budget(text: str) -> None:
    index = build_anchor_index(text)
    if not index:
        return
    assert _LEAN_ANCHOR_HEADING in index
    body = index.split(_LEAN_ANCHOR_HEADING + "\n", 1)[1].rsplit("\n(Exact identifiers", 1)[0]
    assert len(body.replace("\n", "")) <= _LEAN_ANCHOR_BUDGET_CHARS
    labels = {label for label, _, _ in _ANCHOR_PATTERNS}
    for line in body.splitlines():
        assert line.split(": ", 1)[0] in labels | {"error"}  # each error value has a line of its own
    entries = anchor_index_entries(index)
    assert entries and all(e.label in labels and e.value in text for e in entries)


def test_index_of_empty_text_is_empty() -> None:
    assert build_anchor_index("") == ""
    assert build_anchor_index("plain words only") == ""


# ---------------------------------------------------------------------------
# Usage anchor
# ---------------------------------------------------------------------------


@_PROPS
@given(history=_turns(), extra=_turns(max_turns=3), prompt=st.integers(1, 200_000), completion=st.integers(0, 5_000))
def test_usage_anchor_prices_its_prefix_exactly_and_grows_with_appends(
    history: list, extra: list, prompt: int, completion: int,
) -> None:
    anchor = capture_usage_anchor(prompt, completion, history)
    assert anchor is not None
    assert anchored_context_tokens(history, anchor) == prompt + completion
    assert anchored_reading(history, anchor) == (prompt + completion, "provider_usage")
    previous = prompt + completion
    grown = list(history)
    for row in extra:
        grown.append(row)
        total = anchored_context_tokens(grown, anchor)
        assert total is not None and total >= previous
        previous = total
    reading = anchored_reading(grown, anchor)
    assert reading is not None and reading[0] == previous
    assert reading[1] == ("provider_usage_plus_estimate" if unpriced_delta(grown, anchor) else "provider_usage")


@_PROPS
@given(history=_turns(), data=st.data())
def test_usage_anchor_fails_closed_on_any_rewrite_of_its_prefix(history: list, data: st.DataObject) -> None:
    anchor = capture_usage_anchor(1_000, 10, history)
    assert anchor is not None
    rewritten = copy.deepcopy(history)
    row = rewritten[data.draw(st.integers(0, len(rewritten) - 1))]
    row["content"] = (row.get("content") or "") + data.draw(_WORDS)
    assert anchored_context_tokens(rewritten, anchor) is None
    assert anchored_reading(rewritten, anchor) is None
    # Display metadata is not part of the priced identity.
    stamped = copy.deepcopy(history)
    for i, message in enumerate(stamped):
        message["timestamp"] = 1_700_000_000 + i
        message["_row_id"] = i
    assert anchored_context_tokens(stamped, anchor) == 1_010


@_PROPS
@given(message=st.fixed_dictionaries({"role": st.sampled_from(["user", "assistant", "tool"]), "content": _WORDS}),
       noise=st.dictionaries(st.sampled_from(["timestamp", "_row_id", "display_kind"]), st.integers()))
def test_fingerprint_ignores_metadata_and_key_order(message: dict, noise: dict) -> None:
    reordered = dict(reversed(list({**message, **noise}.items())))
    assert message_fingerprint(message) == message_fingerprint(reordered)
    assert message_fingerprint({**message, "content": message["content"] + "!"}) != message_fingerprint(message)


@_PROPS
@given(history=_turns(), prompt=st.integers(1, 100_000), completion=st.integers(0, 5_000))
def test_serialize_is_idempotent_and_never_carries_the_transcript(history: list, prompt: int, completion: int) -> None:
    anchor = capture_usage_anchor(prompt, completion, history)
    assert isinstance(anchor, UsageAnchor)
    once = _serialize(anchor)
    assert once is not None and type(once) is dict
    assert _serialize(once) == once
    assert type(copy.copy(anchor)) is dict and type(pickle.loads(pickle.dumps(anchor))) is dict  # noqa: S301
    assert anchored_context_tokens(history, once) == prompt + completion


@_PROPS
@given(history=_turns(), prompt=st.integers(1, 100_000))
def test_reprice_of_an_unchanged_transcript_keeps_the_count(history: list, prompt: int) -> None:
    anchor = capture_usage_anchor(prompt, 7, history)
    repriced = repriced_usage_anchor(anchor, history, copy.deepcopy(history))
    assert repriced is not None
    assert repriced["prompt_tokens"] == prompt
    assert anchored_context_tokens(history, repriced) == prompt + 7
    assert repriced_usage_anchor(anchor, history, history[:-1]) is None  # row count changed


@_PROPS
@given(history=_turns(), reply=_WORDS)
def test_released_reply_turns_the_anchor_prompt_only(history: list, reply: str) -> None:
    anchor = capture_usage_anchor(5_000, 300, history)
    assert anchor is not None
    agent = SimpleNamespace(_usage_anchor=anchor, _current_response_anchor=anchor, _persist_disabled=True,
                            _turn_base_usage_anchor=None, _media_digests=None)
    release_discarded_reply(agent, history)
    released = agent._usage_anchor
    assert released["prompt_only"] is True and released["completion_tokens"] == 0
    grown = [*history, {"role": "assistant", "content": reply}]
    assert unpriced_delta(grown, released) == grown[len(history):]  # the next reply is not skipped
    assert unpriced_delta(grown, anchor) == []  # the original anchor owned its reply


# ---------------------------------------------------------------------------
# User-turn anchor and scoped-twin stamping
# ---------------------------------------------------------------------------


def _adjacent_user_pairs(messages: list) -> int:
    return sum(1 for a, b in itertools.pairwise(messages) if a.get("role") == b.get("role") == "user")


@_PROPS
@given(original=_turns(min_turns=2), data=st.data())
def test_user_turn_anchor_restores_intent_without_new_user_pairs(original: list, data: st.DataObject) -> None:
    summary = {"role": "assistant", "content": "summary of " + data.draw(_WORDS)}
    tail_start = data.draw(st.integers(1, len(original)))
    head = [{"role": "system", "content": "rules"}] if data.draw(st.booleans()) else []
    compressed = [*head, summary, *(r for r in copy.deepcopy(original[tail_start:]) if r.get("role") != "user")]
    before_pairs = _adjacent_user_pairs(compressed)
    outcome = _ensure_compressed_has_user_turn(original, compressed)
    assert outcome in ("inserted", "merged", "already_present")
    if outcome == "inserted":
        # The anchor sits right before the first assistant row not already answering a user turn (the summary).
        at = next(i for i, m in enumerate(compressed) if m.get("role") == "user")
        assert at == len(head) and compressed[at + 1] is summary
    assert any(_is_real_user_message(m) for m in compressed)
    assert _adjacent_user_pairs(compressed) <= before_pairs
    last_user = next(m for m in reversed(original) if m.get("role") == "user")
    assert any(m.get("content") == last_user["content"] for m in compressed if m.get("role") == "user")
    snapshot = copy.deepcopy(compressed)
    assert _ensure_compressed_has_user_turn(original, compressed) == "already_present"
    assert compressed == snapshot


@_PROPS
@given(targets=st.lists(st.fixed_dictionaries({"role": st.sampled_from(["user", "assistant"]),
                                                "content": st.sampled_from(["a", "b"]),
                                                "timestamp": st.sampled_from([None, 1, 2])}), max_size=8),
       source=st.fixed_dictionaries({"role": st.sampled_from(["user", "assistant"]), "content": st.sampled_from(["a", "b"]),
                                     "timestamp": st.sampled_from([None, 1, 2])}))
def test_scoped_twin_stamping_only_stamps_twins_and_never_unstamps(targets: list, source: dict) -> None:
    """A second plain pass may widen to content twins once the exact twin is stamped (by design); counting an
    already-stamped exact twin as a hit (``exact_counts_stamped``) makes the pass idempotent."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER

    counting = copy.deepcopy(targets)
    _stamp_scoped_twins(targets, source)
    once = copy.deepcopy(targets)
    _stamp_scoped_twins(targets, source)
    assert all(t.get(_DB_PERSISTED_MARKER) for t, o in zip(targets, once) if o.get(_DB_PERSISTED_MARKER))
    for target in targets:
        if target.get(_DB_PERSISTED_MARKER):
            assert (target["role"], target["content"]) == (source["role"], source["content"])
    _stamp_scoped_twins(counting, source, exact_counts_stamped=True)
    stable = copy.deepcopy(counting)
    _stamp_scoped_twins(counting, source, exact_counts_stamped=True)
    assert counting == stable


@given(recorded=st.booleans(), attempt=st.sampled_from([True, False, None]), legacy=st.booleans())
def test_flush_baseline_follows_the_attempt_record(recorded: bool, attempt: Any, legacy: bool) -> None:
    messages, previous = [{"role": "user", "content": "x"}], [{"role": "user", "content": "old"}]
    agent = SimpleNamespace(_last_compression_attempt_recorded=recorded, _last_compression_attempt_in_place=attempt,
                            _last_compaction_in_place=legacy)
    result = conversation_history_after_compression(agent, messages, previous)
    if recorded:
        expected = {True: messages, False: None, None: previous}[attempt]
    else:
        expected = messages if legacy else None
    assert result == expected
    assert result is not messages  # never the live list itself


# ---------------------------------------------------------------------------
# Reply anchor
# ---------------------------------------------------------------------------


@_PROPS
@given(rows=_turns(min_turns=1, max_turns=3), data=st.data())
def test_reply_slice_validity_tracks_closed_tool_groups(rows: list, data: st.DataObject) -> None:
    reply = rows[1:]  # drop the first user row: one assistant-led reply chain of closed tool groups
    reply = reply[:next((i for i, r in enumerate(reply) if r["role"] == "user"), len(reply))]
    assert _is_valid_reply_slice(reply)
    tools = [i for i, r in enumerate(reply) if r["role"] == "tool"]
    if tools:
        assert not _is_valid_reply_slice(reply[:tools[-1]])  # ends with a tool call still open
        dropped = data.draw(st.sampled_from(tools))
        assert not _is_valid_reply_slice(reply[:dropped] + reply[dropped + 1:])
        assert not _is_valid_reply_slice(reply[dropped:])  # starts on a tool row
    assert not _is_valid_reply_slice([])


@_PROPS
@given(original=_turns(min_turns=2), data=st.data())
def test_reply_insertion_index_stays_in_range(original: list, data: st.DataObject) -> None:
    compressed = copy.deepcopy(data.draw(st.lists(st.sampled_from(original), max_size=8)))
    followers = original[data.draw(st.integers(0, len(original))):]
    min_pos = data.draw(st.integers(0, len(compressed)))
    index = _reply_insertion_index(followers, compressed, reused_ids=_reused_tool_call_ids(original), min_pos=min_pos)
    assert index is None or min_pos <= index <= len(compressed) or index == len(compressed) - 1
    assert _reply_insertion_index([], compressed, min_pos=min_pos) == len(compressed)


@_PROPS
@given(rows=_turns(max_turns=4), dup=st.integers(0, 3))
def test_reused_tool_call_ids_are_exactly_the_shared_ones(rows: list, dup: int) -> None:
    calls = [r for r in rows if r.get("tool_calls")]
    if calls and dup:
        rows = [*rows, {"role": "assistant", "content": None, "tool_calls": copy.deepcopy(calls[0]["tool_calls"])}]
    counts: dict[str, int] = {}
    for row in rows:
        if row.get("role") == "assistant":
            for call_id in _tool_call_ids(row):
                counts[call_id] = counts.get(call_id, 0) + 1
    assert _reused_tool_call_ids(rows) == frozenset(k for k, v in counts.items() if v > 1)


@_PROPS
@given(original=_turns(min_turns=2), data=st.data())
def test_kept_reply_is_idempotent_and_keeps_alternation(original: list, data: st.DataObject) -> None:
    last_user = max(i for i, r in enumerate(original) if r["role"] == "user")
    compressed = [{"role": "user", "content": "summary " + data.draw(_WORDS)}, *copy.deepcopy(original[last_user:])]
    drop = data.draw(st.sampled_from([i for i, r in enumerate(compressed) if r["role"] == "assistant"]))
    del compressed[drop]
    _ensure_compressed_keeps_last_assistant_reply(original, compressed)
    roles = [m["role"] for m in compressed]
    assert not any(a == b == "assistant" for a, b in itertools.pairwise(roles))
    snapshot = copy.deepcopy(compressed)
    assert _ensure_compressed_keeps_last_assistant_reply(original, compressed) is None
    assert compressed == snapshot
    full = copy.deepcopy(original)
    assert _ensure_compressed_keeps_last_assistant_reply(original, full) is None  # nothing missing, nothing added


# ---------------------------------------------------------------------------
# Context pin
# ---------------------------------------------------------------------------


_WINDOWS = st.one_of(st.integers(-5, 2_000_000), st.booleans(), st.none(), st.text(max_size=3))


@_PROPS
@given(shown=_WINDOWS, pin=_WINDOWS)
def test_pin_label_agrees_with_the_pin_predicate(shown: Any, pin: Any) -> None:
    pinned = is_context_pinned(shown, pin)
    assert pinned == (type(pin) is int and pin > 0 and shown == pin)
    assert context_pin_suffix(shown, pin) == (" (pinned)" if pinned else "")
    marker = context_window_marker(shown, pin, model="no-such-model-for-tests")
    assert marker in ("", "pinned", "fallback")
    if pinned:
        assert marker == "pinned"
    assert context_window_suffix(shown, pin, model="no-such-model-for-tests") == {
        "": "", "pinned": " (pinned)", "fallback": " (fallback)"}[marker]


def test_pin_disagreement_warns_once_per_model_and_pin() -> None:
    from agent.model_metadata import DEFAULT_CONTEXT_LENGTHS

    model, advertised = next((m, n) for m, n in DEFAULT_CONTEXT_LENGTHS.items() if isinstance(n, int) and n > 1_000)
    context_accounting._warned_pins.discard((model, advertised + 1))
    assert context_accounting.warn_once_on_pin_disagreement(model, "", advertised + 1) is True
    assert context_accounting.warn_once_on_pin_disagreement(model, "", advertised + 1) is False
    assert context_accounting.warn_once_on_pin_disagreement(model, "", advertised) is False  # agreeing pin never warns
    assert context_accounting.warn_once_on_pin_disagreement(model, "", True) is False  # a bool is not a pin


# ---------------------------------------------------------------------------
# Rolling update: a process that loaded the old modules keeps one copy of their state
# ---------------------------------------------------------------------------


def test_new_module_reuses_state_from_old_module_paths() -> None:
    probe = textwrap.dedent("""
        import sys, types
        old_pin = types.ModuleType("agent.compaction.context_pin")
        old_pin._warned_pins = {("m", 1)}
        old_usage = types.ModuleType("agent.compaction.usage_anchor")
        class UsageAnchor(dict):
            __slots__ = ("priced",)
            def __init__(self, anchor, priced=None):
                super().__init__(anchor)
                self.priced = priced
        old_usage.UsageAnchor = UsageAnchor
        sys.modules.update({old_pin.__name__: old_pin, old_usage.__name__: old_usage})
        import agent.compaction.context_accounting as new
        assert new._warned_pins is old_pin._warned_pins
        assert new.UsageAnchor is UsageAnchor
        assert isinstance(new.capture_usage_anchor(5, 0, [{"role": "user", "content": "x"}]), UsageAnchor)
        print("ok")
    """)
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"

