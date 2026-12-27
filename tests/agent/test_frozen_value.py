"""A digest reused by value must be the digest a fresh computation gives, whatever was edited in place."""
import copy
import hashlib
import json
import random
from types import SimpleNamespace

import pytest

from agent.compaction import context_accounting as usage_anchor
from agent.frozen_value import freeze, freeze_or_unique
from agent.compaction.context_accounting import (
    UsageAnchor,
    anchored_context_tokens,
    capture_usage_anchor,
    message_fingerprint,
)

VALUES = [None, True, False, 1, 0, 1.0, 0.0, -0.0, "1", "", "None", [], {}, [1], [True], [1.0], {"a": 1}, {"a": True},
          {"a": None}, ["a", 1], {"a": [1]}, [["a"], 1], [["a", 1]], {"b": 1, "a": 2}, {"a": 2, "b": 1}, {1: "x"}, {"1": "x"}]


def transcript(n=12):
    out = [{"role": "system", "content": "s" * 50}]
    for i in range(n):
        out.append({"role": "user", "content": [{"type": "text", "text": f"look {i}"},
                                                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 90}}]})
        out.append({"role": "assistant", "content": f"ok {i}", "timestamp": 1.5,
                    "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "t", "arguments": '{"n": 1}'}}]})
        out.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}", "n": i})
    return out


def in_place_edits(messages):
    """In-place edits at every depth, scalar look-alikes included."""
    user, assistant, tool = messages[1], messages[2], messages[3]
    yield lambda: user["content"][0].__setitem__("text", "changed")
    yield lambda: user["content"][1]["image_url"].__setitem__("url", "data:image/png;base64,B")
    yield lambda: user["content"].append({"type": "text", "text": "more"})
    yield lambda: assistant["tool_calls"][0]["function"].__setitem__("arguments", '{"n": 2}')
    for look_alike in (1, True, 1.0, 0.0, -0.0):
        yield lambda value=look_alike: assistant["tool_calls"][0].__setitem__("index", value)
    yield lambda: tool.__setitem__("content", "")
    yield lambda: tool.__setitem__("content", None)
    yield lambda: tool.__setitem__("role", "user")
    yield lambda: messages[0].__setitem__("api_content", "wire")
    yield lambda: messages[0].__setitem__("api_content", object)  # not JSON: digested through ``default=str``


def _fresh_prefix_digest(messages):
    raw = json.dumps([(m.get("role"), message_fingerprint(m)) for m in messages], separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def test_values_freeze_equal_only_when_they_serialize_and_print_the_same():
    for a in VALUES:
        for b in VALUES:
            assert (freeze(a) == freeze(b)) == (repr(a) == repr(b)), (a, b)
            assert (freeze([a, {"k": a}]) == freeze([b, {"k": b}])) == (repr(a) == repr(b)), (a, b)


def test_a_value_that_is_not_plain_json_never_compares_equal():
    class Text(str):
        pass

    loop: list = []
    loop.append(loop)
    for value in ((1, 2), {"a": (1,)}, Text("x"), b"x", object(), [SimpleNamespace(a=1)], loop):
        assert freeze_or_unique(value) != freeze_or_unique(value)
        assert (freeze_or_unique(value),) != (freeze_or_unique(value),)


def test_anchor_digests_equal_a_fresh_computation_after_every_edit():
    messages = transcript()
    anchor = capture_usage_anchor(1000, 5, messages)
    assert anchored_context_tokens(messages, anchor) == 1005
    for edit in in_place_edits(messages):
        edit()
        assert anchored_context_tokens(messages, anchor) is None  # the priced transcript is gone
        anchor = capture_usage_anchor(1000, 5, messages, previous=anchor)
        assert anchor["base_prefix_fp"] == _fresh_prefix_digest(messages)
        assert anchor["base_last_fp"] == message_fingerprint(messages[-1])
        assert anchored_context_tokens(messages, anchor) == 1005
        assert anchored_context_tokens(copy.deepcopy(messages), anchor) == 1005


def test_capture_digests_only_the_messages_added_since_the_previous_anchor(monkeypatch):
    messages = transcript()
    first = capture_usage_anchor(1000, 5, messages)
    digested = []
    monkeypatch.setattr(usage_anchor, "message_fingerprint", lambda msg: digested.append(msg) or message_fingerprint(msg))
    messages += transcript(1)[1:]
    second = capture_usage_anchor(1100, 5, messages, previous=first)
    assert digested == messages[-3:]
    assert second["base_prefix_fp"] == _fresh_prefix_digest(messages)


def test_the_transcript_never_travels_with_an_anchor():
    anchor = capture_usage_anchor(1000, 5, transcript())
    assert isinstance(anchor, UsageAnchor) and anchor.priced is not None
    rebuild, args = anchor.__reduce_ex__(5)  # what a pickle carries
    for clone in (copy.copy(anchor), copy.deepcopy(anchor), rebuild(*args)):
        assert type(clone) is dict and clone == anchor
    assert json.dumps(anchor) == json.dumps(dict(anchor))
    assert repr(anchor) == repr(dict(anchor))
    assert type(usage_anchor._serialize(anchor)) is dict


@pytest.mark.parametrize("seed", range(5))
def test_random_edits_never_keep_a_stale_anchor(seed):
    rng = random.Random(seed)
    messages = transcript(4)
    anchor = capture_usage_anchor(10, 1, messages)
    for _ in range(60):
        target = rng.choice(messages)
        rng.choice([
            lambda: target.__setitem__("content", rng.choice(VALUES)),
            lambda: target.__setitem__("tool_calls", copy.deepcopy(rng.choice(VALUES))),
            lambda: messages.append({"role": "user", "content": copy.deepcopy(rng.choice(VALUES))}),
            lambda: messages.pop(rng.randrange(len(messages))) if len(messages) > 3 else None,
            lambda: rng.shuffle(messages),
        ])()
        base = anchor["base_count"]
        still_priced = len(messages) >= base and _fresh_prefix_digest(messages[:base]) == anchor["base_prefix_fp"]
        assert (anchored_context_tokens(messages, anchor) is not None) == still_priced
        anchor = capture_usage_anchor(10, 1, messages, previous=anchor)
        assert anchor["base_prefix_fp"] == _fresh_prefix_digest(messages)
