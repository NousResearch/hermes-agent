"""A memo hit returns what a cold estimate of the same message would: values that compare equal but print
differently (0.0 / -0.0, 0 / 0.0 / False) never share an entry."""

from hypothesis import example, given, strategies as st

import agent.model_metadata as mm

_SCALARS = st.one_of(st.booleans(), st.integers(-3, 3), st.floats(allow_nan=False, width=64), st.none())


def _row(value) -> dict:
    return {"role": "tool", "content": "x", "tool_call_id": "c1", "extra": value}


def _cold(row: dict) -> int:
    return (mm._estimate_message_tokens_without_images(row) + mm._count_image_tokens(row, 1)
            + mm.codex_reasoning_replay_tokens(row))


@given(first=_SCALARS, second=_SCALARS)
@example(first=0.0, second=-0.0)
@example(first=-0.0, second=0.0)
@example(first=0, second=False)
@example(first=0.0, second=0)
def test_a_warm_estimate_always_matches_a_cold_one(first, second):
    mm._MSG_TOKENS_CACHE.clear()
    mm.estimate_messages_tokens_rough([_row(first)])
    assert mm.estimate_messages_tokens_rough([_row(second)]) == _cold(_row(second))
