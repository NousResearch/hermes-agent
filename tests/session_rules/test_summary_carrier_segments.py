"""One summary-carrier parser serves the transcript projections and replay expiry."""

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from agent.context_compressor import SUMMARY_PREFIX, ContextCompressor
from agent.replay_cleanup import canonicalize_replay_history
from session_rules.turns import (
    _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER, join_summary_segments,
    retryable_user_text, split_user_originated_turn, summary_carrier_segments,
)

IMAGE = {"type": "image_url", "image_url": {"url": "x"}}
QUOTED_END = f"why does my transcript say '{_SUMMARY_END_MARKER}' and then cut off?"
QUOTED_DELIMITER = f"what does {_MERGED_SUMMARY_DELIMITER} mean in my export?"


def _fold(row: dict, summary: str, user_leading: bool) -> dict:
    compressor = object.__new__(ContextCompressor)
    compressor._summary_has_user_turn = True
    compressor._merge_summary_into_tail_row(row, summary, "user", user_leading)
    return row


def _text(content) -> str:
    return content if isinstance(content, str) else "".join(p.get("text", "") for p in content if isinstance(p, dict))


@pytest.mark.parametrize("live", [
    "the vpn config is in vault/net-7", [{"type": "text", "text": "the vpn config is in vault/net-7"}, IMAGE],
    QUOTED_END, [{"type": "text", "text": QUOTED_END}, IMAGE], QUOTED_DELIMITER,
])
@pytest.mark.parametrize("nested", [False, True])
def test_user_leading_carrier_splits_and_expires_at_the_compressor_boundary(live, nested):
    """A summary folded onto an older user-leading carrier keeps that carrier's marker inside the newer
    handoff, while a marker the user quoted stays in the ask: the transcript (and /retry) get the whole
    ask, the handoff view holds both summaries, and replay expiry redacts exactly that handoff."""
    s1 = f"{SUMMARY_PREFIX}\n- The user replied \"Confirm Forced Restart\".\n- Bucket s3://older-1."
    s2 = f"{SUMMARY_PREFIX}\n- Bucket s3://newer-2."
    row = _fold({"role": "user", "content": live}, s1, True)
    if nested:
        row = _fold(row, s2, True)
    handoff, live_view = split_user_originated_turn(row)
    assert live_view is not None and live_view["content"] == live
    if isinstance(live, str):
        assert retryable_user_text(live_view["content"]) == live
    assert _text(handoff["content"]).endswith(_SUMMARY_END_MARKER) and "s3://older-1" in _text(handoff["content"])
    assert "vault/net-7" not in _text(handoff["content"]) and "transcript say" not in _text(handoff["content"])
    assert not any(p == IMAGE for p in handoff["content"])
    assert ("s3://newer-2" in _text(handoff["content"])) is nested

    expired, = canonicalize_replay_history([{**row, "timestamp": 100}], now=1000)
    redacted_handoff, redacted_live = split_user_originated_turn(expired)
    assert "Confirm Forced Restart" not in _text(redacted_handoff["content"])
    assert "expired high-risk confirmation" in _text(redacted_handoff["content"])
    assert redacted_live["content"] == live


# Everything a user may type, markers included; never a summary prefix (a pasted handoff IS a handoff).
_TYPED = st.lists(st.sampled_from(["ask ", "s3://x ", _SUMMARY_END_MARKER, _MERGED_SUMMARY_DELIMITER,
                                   _MERGED_PRIOR_CONTEXT_HEADER, "\n\n", " "]), max_size=5).map("".join)
_ASK = st.builds(lambda head, tail: f"ask {head}{tail}", _TYPED, _TYPED)


@st.composite
def _live_content(draw) -> object:
    if draw(st.booleans()):
        return draw(_ASK)
    parts = [{"type": "text", "text": draw(_ASK)}]
    for _ in range(draw(st.integers(0, 2))):
        parts.insert(draw(st.integers(0, len(parts))), IMAGE if draw(st.booleans()) else {"type": "text", "text": draw(_TYPED)})
    return parts


@given(live=_live_content(), folds=st.integers(1, 3))
@example(live=QUOTED_END, folds=1)
@example(live=[{"type": "text", "text": ""}, {"type": "text", "text": "ask "}], folds=1)
@example(live=[{"type": "text", "text": f"ask {_SUMMARY_END_MARKER}\n\nrest"}, IMAGE], folds=2)
@example(live=f"ask {_MERGED_SUMMARY_DELIMITER} {_SUMMARY_END_MARKER}", folds=3)
def test_user_leading_folds_keep_the_typed_ask_whole(live, folds):
    """Whatever the user typed, markers included, survives any number of user-leading folds as the live
    view, and the handoff view holds every summary and none of the ask."""
    row = {"role": "user", "content": live}
    for n in range(folds):
        row = _fold(row, f"{SUMMARY_PREFIX}\n- fold-{n}", True)
    handoff, live_view = split_user_originated_turn(row)
    # Projection removes empty text parts, never whitespace, images or quoted markers.
    expected = [part for part in live if part.get("text") != ""] if isinstance(live, list) else live
    assert live_view is not None and live_view["content"] == expected
    assert all(f"fold-{n}" in _text(handoff["content"]) for n in range(folds))
    assert _text(handoff["content"]).count(_SUMMARY_END_MARKER) == folds


_PIECES = st.sampled_from(["ask ", "s3://x ", _SUMMARY_END_MARKER, _MERGED_SUMMARY_DELIMITER,
                           _MERGED_PRIOR_CONTEXT_HEADER, SUMMARY_PREFIX, "\n\n", ""])
_PART = st.one_of(st.just(IMAGE), st.builds(lambda t: {"type": "text", "text": t}, st.lists(_PIECES, max_size=4).map("".join)))


@given(parts=st.lists(_PART, min_size=1, max_size=4), as_string=st.booleans())
@example(parts=[{"type": "text", "text": f"{SUMMARY_PREFIX}\n\n{_SUMMARY_END_MARKER}\n\nask {_SUMMARY_END_MARKER}"}], as_string=True)
def test_segments_are_lossless_ordered_and_close_at_the_first_non_nesting_end_marker(parts, as_string):
    content = _text(parts) if as_string else parts
    segments = summary_carrier_segments(content)
    assert join_summary_segments(content, segments) == content
    assert [s[0] for s in segments] == sorted(s[0] for s in segments)
    kinds = [s[1] for s in segments]
    assert kinds.count("end") <= 1 and kinds.count("delimiter") <= 1
    if "end" in kinds:
        handoff = "".join(s[2] or "" for s in segments if s[1] == "handoff")
        # Every end marker kept inside the handoff opens a nested one.
        for chunk in handoff.split(_SUMMARY_END_MARKER)[1:]:
            assert chunk.lstrip().startswith((SUMMARY_PREFIX, _MERGED_SUMMARY_DELIMITER))
