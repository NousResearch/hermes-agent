"""The message-token memo never returns a price the uncached estimator would not.

Two invariants: equal memo keys mean equal prices (no collision between values that compare equal but
print differently), and the unpriced provider fields a row is priced under are the ones registered when
that row is estimated, not ones frozen earlier in the walk.
"""
from unittest.mock import patch

from hypothesis import example, given, settings
from hypothesis import strategies as st

from agent import model_metadata as mm
from providers.base import ProviderProfile

# Shared string objects, so two drawn values reuse the same ids exactly like a replayed history does.
_POOL = ("", "a", "role", "content", "d", "i", "f", "l", "t", "-0", "x" * 100)
_LEAVES = st.none() | st.booleans() | st.integers() | st.floats() | st.sampled_from(_POOL)
_VALUES = st.recursive(_LEAVES, lambda inner: st.lists(inner, max_size=4)
                       | st.dictionaries(st.sampled_from(_POOL), inner, max_size=4), max_leaves=16)


def _row(args, depth):
    for _ in range(depth):  # the old nested key gave up (uncached) past ~300 levels; the flat key does not
        args = [args]
    return {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "run", "arguments": args}}]}


@settings(max_examples=300, deadline=None)
@given(_VALUES, _VALUES, st.sampled_from((0, 3)))
@example([0.0] * 20, [-0.0] * 20, 0)
@example([0.0] * 20, [-0.0] * 20, 600)
@example([1], [1.0], 0)
@example([True], [1], 0)
@example({"a": 0}, {"a": False}, 0)
def test_warm_estimate_matches_uncached(first, second, depth):
    mm._MSG_TOKENS_CACHE.clear()
    mm.estimate_messages_tokens_rough([_row(first, depth)])
    warm = mm.estimate_messages_tokens_rough([_row(second, depth)])
    mm._MSG_TOKENS_CACHE.clear()
    assert warm == mm.estimate_messages_tokens_rough([_row(second, depth)])


def test_carrier_registered_mid_walk_is_unpriced_for_the_rows_after_it():
    acme = ProviderProfile(name="acme-cloud", base_url="https://api.acme.test/v1", message_carrier_text="acme_sig")
    plain = ProviderProfile(name="plain-key", base_url="https://api.plain.test/v1")
    seen: list = []

    def registry_now():  # the provider refresh lands right after the first row is priced
        seen.append(1)
        return [plain] if len(seen) == 1 else [acme, plain]

    rows = [{"role": "user", "content": "hi " * 3}, {"role": "assistant", "content": "ok", "acme_sig": "S" * 4000}]
    mm._MSG_TOKENS_CACHE.clear()
    with patch("providers.list_providers", side_effect=registry_now):
        walks = [mm.estimate_messages_tokens_rough(rows) for _ in range(2)]
        mm._MSG_TOKENS_CACHE.clear()
        assert walks == [mm.estimate_messages_tokens_rough(rows)] * 2
