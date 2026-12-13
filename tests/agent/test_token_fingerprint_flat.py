"""Property checks for the flat message fingerprint and the per-walk unpriced-field scope."""
import random

import pytest

from agent import model_metadata as mm


def _reference_fp(value, pins):
    """The previous nested fingerprint (the exactness oracle)."""
    if value is None or value is True or value is False:
        return value
    t = type(value)
    if t is str:
        pins.append(value)
        return ("s", id(value))
    if t is int or t is float:
        return ("n", t.__name__, value)
    if t is dict:
        return ("d", tuple((_reference_fp(k, pins), _reference_fp(v, pins)) for k, v in value.items()))
    if t is list or t is tuple:
        return ("l" if t is list else "t", tuple(_reference_fp(v, pins) for v in value))
    raise ValueError


_POOL = ["", "a", "role", "content", "tool", "d", "i", "f", "l", "t", "x" * 100]


def _rand(rng, depth=0):
    r = rng.random()
    if depth > 3 or r < 0.45:
        return rng.choice([*_POOL, None, True, False, 0, 1, -1, 1.0, 0.0, 2**70, 1.5])
    if r < 0.75:
        return {rng.choice(_POOL): _rand(rng, depth + 1) for _ in range(rng.randint(0, 4))}
    seq = [_rand(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return seq if rng.random() < 0.7 else tuple(seq)


def test_miss_pins_original_even_if_content_changes_after_estimation(monkeypatch):
    original = "x" * 2048
    row = {"role": "user", "content": [original]}
    key = mm._msg_fingerprint(row)
    count = mm._count_image_tokens

    def replace_after_count(msg, cost):
        result = count(msg, cost)
        msg["content"][0] = "replacement"
        return result

    monkeypatch.setattr(mm, "_count_image_tokens", replace_after_count)
    mm._estimate_message_tokens_cached(row, 1)
    entry = mm.lookup_message_tokens(key)
    assert entry is not None and any(pin is original for pin in entry[0])


def test_flat_key_equality_matches_reference_and_pins_match():
    rng = random.Random(7)
    values = [_rand(rng) for _ in range(3000)]
    flat, ref = [], []
    for v in values:
        actual = mm.MemoPins()
        flat.append(mm._msg_fingerprint(v, actual))
        pins = []
        ref.append(_reference_fp(v, pins))
        assert actual == pins  # same strings, same order
    by_flat, by_ref = {}, {}
    for i, (f, r) in enumerate(zip(flat, ref)):
        by_flat.setdefault(f, set()).add(i)
        by_ref.setdefault(r, set()).add(i)
    # Same equivalence classes: equal flat keys <=> equal reference keys.
    assert sorted(map(sorted, by_flat.values())) == sorted(map(sorted, by_ref.values()))


@pytest.mark.parametrize("a,b", [
    (True, 1), (False, 0), (1, 1.0), (0, 0.0), ([1], (1,)), ({"a": 1}, ["a", 1]),
    ([[], []], [[[]]]), ({"a": {}}, {"a": []}), (["i", 1], [1]),
])
def test_distinct_shapes_never_share_a_key(a, b):
    assert mm._msg_fingerprint(a) != mm._msg_fingerprint(b)


def test_unfingerprintable_values_still_raise():
    class S(str):
        pass
    for bad in (S("x"), {"a": S("x")}, {1, 2}, b"x"):
        with pytest.raises(ValueError):
            mm._msg_fingerprint(bad)


def test_unpriced_fields_resolved_once_per_walk_and_scope_released(monkeypatch):
    calls = []
    real = mm.unpriced_replay_fields
    monkeypatch.setattr(mm, "unpriced_replay_fields", lambda: calls.append(1) or real())
    mm._MSG_TOKENS_CACHE.clear()
    msgs = [{"role": "user", "content": f"m{i} " * 10} for i in range(50)]
    first = mm.estimate_messages_tokens_rough(msgs)
    assert len(calls) == 1
    assert mm.scoped_fields(lambda: frozenset({"fresh"})) == frozenset({"fresh"})
    mm._MSG_TOKENS_CACHE.clear()
    calls.clear()
    assert sum(mm.estimate_messages_tokens_rough([m]) for m in msgs) == first
    assert len(calls) == 50  # one per walk, never stale across walks
    calls.clear()
    assert mm.estimate_messages_tokens_rough(msgs) == first  # all hits: no resolution at all
    assert calls == []
