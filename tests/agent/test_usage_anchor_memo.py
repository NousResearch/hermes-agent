"""Anchor-local memoization preserves the full priced-prefix identity contract."""

import json
import random
from copy import deepcopy
from datetime import datetime
from operator import delitem, setitem
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent import usage_anchor as ua


def _messages(count=400):
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"row {i}"}
            for i in range(count)]


def _counter(monkeypatch):
    counter = Mock(wraps=ua.message_fingerprint)
    monkeypatch.setattr(ua, "message_fingerprint", counter)
    return counter


def _full_match(messages, anchor):
    """The base algorithm, deliberately taking the uncached prefix path."""
    count = int(anchor["base_count"])
    if count <= 0 or len(messages) < count:
        return False
    last = messages[count - 1]
    return (isinstance(last, dict)
            and last.get("role") == anchor["base_last_role"]
            and ua.message_fingerprint(last) == anchor["base_last_fp"]
            and ua._priced_prefix_fingerprint(messages, count) == anchor["base_prefix_fp"])


def test_unchanged_transcript_never_rehashes_rows(monkeypatch):
    """Red on base: ten checks hash 4,010 rows."""
    messages = _messages()
    anchor = ua.capture_usage_anchor(10_000, 100, messages)
    counter = _counter(monkeypatch)
    for _ in range(10):
        assert ua.anchored_context_tokens(messages, anchor) == 10_100
    assert counter.call_count == 0


def test_cli_redraw_never_rehashes_rows(monkeypatch):
    """Exercise the classic CLI snapshot; red on base."""
    from cli import HermesCLI

    messages = _messages()
    anchor = ua.capture_usage_anchor(10_000, 100, messages)
    cli = HermesCLI.__new__(HermesCLI)
    cli.model = "test-model"
    cli.session_start = datetime.now()
    cli.agent = SimpleNamespace(
        _session_messages=messages, _turn_base_usage_anchor=anchor,
        context_compressor=SimpleNamespace(last_prompt_tokens=1, context_length=100_000),
    )
    counter = _counter(monkeypatch)
    for _ in range(10):
        assert cli._get_status_bar_snapshot()["context_tokens"] == 10_100
    assert counter.call_count == 0


def test_stale_last_row_fails_on_one_hash(monkeypatch):
    """A changed last priced row is rejected before the prefix walk, as on base."""
    plain = ua._serialize(ua.capture_usage_anchor(10_000, 100, _messages()))
    db = SimpleNamespace(get_session_model_config_value=lambda *args: plain)
    fresh = _messages()
    fresh[-1]["content"] = "edited"
    counter = _counter(monkeypatch)
    assert ua.persisted_anchor_tokens(db, "test-session", fresh) is None
    assert counter.call_count == 1


def test_same_length_earlier_rewrite_is_stale():
    messages = _messages(4)
    anchor = ua.capture_usage_anchor(100, 10, messages)
    messages[0]["content"] = "ROW 0"
    assert not _full_match(messages, anchor)
    assert ua.anchored_context_tokens(messages, anchor) is None


def test_equal_replacement_row_is_rehashed(monkeypatch):
    messages = _messages(4)
    anchor = ua.capture_usage_anchor(100, 10, messages)
    messages[0] = dict(messages[0])
    counter = _counter(monkeypatch)
    assert ua.anchored_context_tokens(messages, anchor) == 110
    assert any(call.args[0] is messages[0] for call in counter.call_args_list)
    counter.reset_mock()
    assert ua.anchored_context_tokens(messages, anchor) == 110
    assert counter.call_count == 0  # Red on base; a successful match refreshes the memo.


@pytest.mark.parametrize("row", [1, 3])
def test_in_place_tool_call_mutation_is_stale(row):
    messages = _messages(4)
    messages[row]["tool_calls"] = [{"id": "call", "function": {"arguments": "{}"}}]
    anchor = ua.capture_usage_anchor(100, 10, messages)
    messages[row]["tool_calls"][0]["function"]["arguments"] = '{"changed":true}'
    assert not _full_match(messages, anchor)
    assert ua.anchored_context_tokens(messages, anchor) is None


def test_tool_calls_rows_never_rehashed_when_unchanged(monkeypatch):
    """Unchanged tool_calls rows (including nested dicts/leaves) hit the memo with 0 hashes."""
    messages = [{"role": "user", "content": "start"}]
    for i in range(100):
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": f"call_{i}",
                "type": "function",
                "index": i,
                "function": {"name": "read_file", "arguments": f'{{"path":"f{i}.py"}}'},
                "extra_content": {"google": {"thought_signature": f"sig-{i}"}},
            }],
        })
        messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": "x" * 2000})
    anchor = ua.capture_usage_anchor(50_000, 200, messages)
    counter = _counter(monkeypatch)
    for _ in range(5):
        assert ua.anchored_context_tokens(messages, anchor) == 50_200
        assert ua.anchored_reading(messages, anchor) == (50_200, "provider_usage")
    assert counter.call_count == 0


@pytest.mark.parametrize("mutate", [
    pytest.param(lambda tcs: setitem(tcs[0]["function"], "arguments", '{"x":2}'), id="nested-arg-value"),
    pytest.param(lambda tcs: setitem(tcs[0]["function"], "extra", "1"), id="nested-dict-add-key"),
    pytest.param(lambda tcs: (delitem(tcs[0], "id"), setitem(tcs[0], "other", "call_1")), id="same-len-key-swap"),
    pytest.param(lambda tcs: setitem(tcs[0], "index", True), id="int-to-bool-same-eq"),
    pytest.param(lambda tcs: tcs.append({"id": "call_2"}), id="list-append"),
    pytest.param(lambda tcs: tcs.pop(), id="list-pop"),
    pytest.param(lambda tcs: setitem(tcs, 0, {**tcs[0], "id": "replaced"}), id="list-replace-dict"),
    pytest.param(lambda tcs: setitem(tcs[0]["extra_content"]["google"], "thought_signature", "new"), id="deep-leaf"),
])
def test_tool_calls_in_place_mutations_invalidate(mutate):
    messages = _messages(4)
    messages[1]["tool_calls"] = [{
        "id": "call_1",
        "type": "function",
        "index": 1,
        "function": {"name": "bash", "arguments": '{"x":1}'},
        "extra_content": {"google": {"thought_signature": "sig"}},
    }]
    anchor = ua.capture_usage_anchor(100, 10, messages)
    assert ua._anchor_matches(messages, anchor)
    mutate(messages[1]["tool_calls"])
    assert not _full_match(messages, anchor)
    assert ua.anchored_context_tokens(messages, anchor) is None


def test_tool_calls_unmemoizable_shapes_fall_back_to_rehash(monkeypatch):
    """Deep nesting, non-string dict keys, or non-plain objects fall back safely to hashing."""
    deep: dict = {"leaf": "ok"}
    for _ in range(8):
        deep = {"next": deep}
    for bad_tc in ([deep], [{1: "non-str-key"}], [{"obj": object()}]):
        messages = _messages(4)
        messages[1]["tool_calls"] = bad_tc
        anchor = ua.capture_usage_anchor(100, 10, messages)
        counter = _counter(monkeypatch)
        assert ua.anchored_context_tokens(messages, anchor) == 110
        assert any(call.args[0] is messages[1] for call in counter.call_args_list)


def test_anchored_reading_preserves_anchor_memo(monkeypatch):
    messages = _messages(20)
    anchor = ua.capture_usage_anchor(10_000, 100, messages)
    counter = _counter(monkeypatch)
    assert ua.anchored_reading(messages, anchor) == (10_100, "provider_usage")
    messages.append({"role": "user", "content": "follow up"})
    reading = ua.anchored_reading(messages, anchor)
    assert reading is not None
    assert reading[1] == "provider_usage_plus_estimate"
    assert reading[0] > 10_100
    assert counter.call_count == 0
    # Validation still rejects malformed anchors via _serialize.
    bad = ua._Anchor({**anchor, "prompt_tokens": 0})
    assert ua.anchored_reading(messages, bad) is None


def test_context_breakdown_hits_anchor_memo(monkeypatch):
    """agent/context_breakdown.py calls anchored_reading(); live anchors must not re-hash."""
    from agent import context_breakdown as cb

    messages = _messages(20)
    anchor = ua.capture_usage_anchor(10_000, 100, messages)
    agent = SimpleNamespace(
        _turn_base_usage_anchor=anchor,
        _usage_anchor=anchor,
        tools=[],
        model="test-model",
        context_compressor=SimpleNamespace(context_length=100_000, last_prompt_tokens=1),
    )
    monkeypatch.setattr("agent.system_prompt.build_system_prompt_parts", lambda _a: {"stable": "", "volatile": "", "context": ""})
    monkeypatch.setattr("agent.prompt_cache_clock.cache_window_payload", lambda _a: None)
    counter = _counter(monkeypatch)
    payload = cb.compute_session_context_breakdown(agent, messages)
    assert payload["context_used"] == 10_100
    assert payload["context_source"] == "provider_usage"
    assert counter.call_count == 0


def test_capture_seeded_from_prior_is_linear_across_tool_rounds(monkeypatch):
    """Seeding capture_usage_anchor from the prior anchor hashes each row once, not O(N^2)."""
    messages = [{"role": "user", "content": "solve task"}]
    counter = _counter(monkeypatch)
    anchor = None
    for r in range(1, 26):
        if anchor is not None:
            assert ua.anchored_context_tokens(messages, anchor) is not None
            assert ua.anchored_reading(messages, anchor) is not None
        anchor = ua.capture_usage_anchor(1_000 + r * 100, 50, messages, prior=anchor)
        assert anchor is not None
        messages.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"call_{r}", "type": "function", "function": {"name": "bash", "arguments": f'{{"i":{r}}}'}}],
        })
        messages.append({"role": "tool", "tool_call_id": f"call_{r}", "content": f"out {r}"})
    # Captured through round 25 (1 user + 24 * 2 tool rows = 49 priced rows); each hashed exactly once.
    assert counter.call_count == 49
    # Verify byte-identical anchor fields compared with an unseeded capture.
    unseeded = ua.capture_usage_anchor(1_000 + 25 * 100, 50, messages[:49])
    assert dict(anchor) == dict(unseeded)


def test_capture_seeded_from_prior_detects_in_place_edits_and_truncation():
    messages = _messages(6)
    messages[1]["tool_calls"] = [{"id": "c1", "function": {"name": "bash", "arguments": "{}"}}]
    prior = ua.capture_usage_anchor(1_000, 10, messages)
    messages[0]["content"] = "rewritten"
    messages[1]["tool_calls"][0]["function"]["arguments"] = '{"edited":true}'
    messages.append({"role": "user", "content": "appended"})
    assert dict(ua.capture_usage_anchor(2_000, 20, messages, prior=prior)) == dict(
        ua.capture_usage_anchor(2_000, 20, messages)
    )
    # Truncation (e.g. rewind/compaction) with a longer prior must also match unseeded capture.
    shorter = messages[:3]
    assert dict(ua.capture_usage_anchor(500, 5, shorter, prior=prior)) == dict(
        ua.capture_usage_anchor(500, 5, shorter)
    )


def test_multimodal_content_is_always_rehashed(monkeypatch):
    messages = _messages(4)
    messages[0]["content"] = [{"type": "text", "text": "image caption"}]
    anchor = ua.capture_usage_anchor(100, 10, messages)
    counter = _counter(monkeypatch)
    for _ in range(2):
        counter.reset_mock()
        assert ua.anchored_context_tokens(messages, anchor) == 110
        assert any(call.args[0] is messages[0] for call in counter.call_args_list)
    messages[0]["content"][0]["text"] = "rewritten caption"
    assert ua.anchored_context_tokens(messages, anchor) is None


def test_persisted_round_trip_warms_memo(monkeypatch):
    """Restoration validates once, then checks avoid hashing; red on base."""
    messages = _messages(4)
    anchor = ua.capture_usage_anchor(100, 10, messages)
    plain = ua._serialize(anchor)
    assert type(plain) is dict
    assert set(plain) == {"prompt_tokens", "completion_tokens", "base_count",
                          "base_last_role", "base_last_fp", "base_prefix_fp"}
    assert plain == anchor
    assert json.dumps(anchor) == json.dumps(plain)
    db = SimpleNamespace(get_session_model_config_value=lambda *args: plain)
    agent = SimpleNamespace(session_id="test-session", _session_db=db)
    counter = _counter(monkeypatch)
    ua.restore_usage_anchor(agent, deepcopy(messages))
    assert counter.call_count > 0
    restored_messages = _messages(4)
    assert ua.anchored_context_tokens(restored_messages, agent._usage_anchor) == 110
    counter.reset_mock()
    assert ua.anchored_context_tokens(restored_messages, agent._usage_anchor) == 110
    assert counter.call_count == 0


def test_persisted_tokens_use_memo_capable_anchor(monkeypatch):
    messages = _messages(4)
    plain = ua._serialize(ua.capture_usage_anchor(100, 10, messages))
    db = SimpleNamespace(get_session_model_config_value=lambda *args: plain)
    original = ua.anchored_context_tokens
    seen = []

    def observe(messages, anchor):
        seen.append(anchor)
        return original(messages, anchor)

    monkeypatch.setattr(ua, "anchored_context_tokens", observe)
    assert ua.persisted_anchor_tokens(db, "test-session", messages) == 110
    counter = _counter(monkeypatch)
    assert original(messages, seen[0]) == 110
    assert counter.call_count == 0  # Red on base.


@pytest.mark.parametrize("field", ["base_count", "base_last_role", "base_last_fp", "base_prefix_fp"])
def test_public_anchor_edits_still_match_base(field):
    messages = _messages(4)
    anchor = ua.capture_usage_anchor(100, 10, messages)
    anchor[field] = 3 if field == "base_count" else "changed"
    assert ua._anchor_matches(messages, anchor) == _full_match(messages, anchor)


@pytest.mark.parametrize("seed", range(5))
def test_randomized_edit_scripts_match_full_hash(seed):
    rng = random.Random(seed)
    messages = _messages(8)
    messages[1]["tool_calls"] = [{"id": "call", "function": {"arguments": "{}"}}]
    anchor = ua.capture_usage_anchor(100, 10, messages)
    for _ in range(40):
        if len(messages) < 3:
            messages = _messages(8)
            messages[1]["tool_calls"] = [{"id": "call", "function": {"arguments": "{}"}}]
            anchor = ua.capture_usage_anchor(100, 10, messages, prior=anchor)
        op = rng.choice(("append", "edit", "replace", "mutate", "mutate_nested", "truncate", "recapture"))
        index = rng.randrange(len(messages))
        if op == "recapture":
            seeded = ua.capture_usage_anchor(100, 10, messages, prior=anchor)
            assert dict(seeded) == dict(ua.capture_usage_anchor(100, 10, messages))
            anchor = seeded
            continue
        edits = {
            "append": lambda: messages.append({"role": "user", "content": "next"}),
            "edit": lambda: setitem(messages[index], "content", f"edit {rng.randrange(100)}"),
            "replace": lambda: setitem(messages, index, deepcopy(messages[index])),
            "mutate": lambda: messages[1].setdefault("tool_calls", []).append({"id": f"call-{index}"}),
            "mutate_nested": lambda: (
                setitem(messages[1]["tool_calls"][0].setdefault("function", {}), "arguments", f'{{"n":{rng.randrange(100)}}}')
                if messages[1].get("tool_calls") else None
            ),
            "truncate": lambda: delitem(messages, slice(index, None)),
        }
        edits[op]()
        expected = _full_match(messages, anchor)
        assert ua._anchor_matches(messages, anchor) == expected
        assert ua._anchor_matches(messages, dict(anchor)) == expected
