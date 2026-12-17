"""A carrier folded more than once, by either fold kind in any order, still splits into the typed ask and
the handoff: merged onto user-leading, merged onto merged, and user-leading onto merged included."""

from hypothesis import example, given
from hypothesis import strategies as st

from agent.context_compressor import SUMMARY_PREFIX, ContextCompressor
from agent.replay_cleanup import canonicalize_replay_history
from session_rules.turns import (
    _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER, retryable_user_text,
    split_user_originated_turn, summary_carrier_segments,
)

IMAGE = {"type": "image_url", "image_url": {"url": "x"}}
_TYPED = st.lists(st.sampled_from(["typed-ask ", "s3://x ", _SUMMARY_END_MARKER, _MERGED_SUMMARY_DELIMITER,
                                   _MERGED_PRIOR_CONTEXT_HEADER, "\n\n", " "]), max_size=5).map("".join)
# Everything a user may type, markers included; never a summary prefix (a pasted handoff IS a handoff).
_ASK = st.one_of(st.builds(lambda tail: f"typed-ask {tail}", _TYPED), st.builds(lambda tail: f"{_MERGED_PRIOR_CONTEXT_HEADER}\ntyped-ask {tail}", _TYPED))
_LIVE = st.one_of(_ASK, st.builds(lambda text, image: [{"type": "text", "text": text}, *([IMAGE] if image else [])], _ASK, st.booleans()))


def _fold(row: dict, n: int, user_leading: bool) -> dict:
    compressor = object.__new__(ContextCompressor)
    compressor._summary_has_user_turn = True
    summary = f"{SUMMARY_PREFIX}\n- fold-{n}: the user replied \"Confirm Forced Restart\"."
    compressor._merge_summary_into_tail_row(row, summary, "user", user_leading)
    return row


def _text(content) -> str:
    return content if isinstance(content, str) else "".join(p.get("text", "") for p in content if isinstance(p, dict))


@given(live=_LIVE, folds=st.lists(st.booleans(), min_size=1, max_size=4))
@example(live="fix the login bug in auth.py", folds=[True, False])  # merged onto user-leading
@example(live="fix the login bug in auth.py", folds=[False, False])  # merged onto merged
@example(live="fix the login bug in auth.py", folds=[False, True])  # user-leading onto merged
@example(live=f"why does my log show {_SUMMARY_END_MARKER} there?", folds=[False, True, False])
@example(live=f"{_MERGED_PRIOR_CONTEXT_HEADER}\nwhy {_MERGED_SUMMARY_DELIMITER}?", folds=[False, False])
def test_any_fold_sequence_keeps_the_typed_ask_and_every_summary_apart(live, folds):
    """Transcript and /retry get the whole ask (quoted markers and the header kept); the handoff holds every
    summary and none of the ask; replay expiry redacts every summary's quoted confirmation and leaves the ask."""
    row = {"role": "user", "content": live}
    for n, user_leading in enumerate(folds):
        row = _fold(row, n, user_leading)
    merged = not all(folds)
    expected = live.strip() if isinstance(live, str) and merged else live
    handoff, live_view = split_user_originated_turn(row)
    assert live_view is not None and live_view["content"] == expected
    if isinstance(live, str):
        assert retryable_user_text(live_view["content"]) == expected
    shown = _text(handoff["content"])
    assert all(f"fold-{n}" in shown for n in range(len(folds))) and "typed-ask " not in shown
    assert _MERGED_PRIOR_CONTEXT_HEADER not in shown and shown.endswith(_SUMMARY_END_MARKER)
    kinds = [kind for _, kind, _ in summary_carrier_segments(row["content"])]
    assert kinds.count("end") == 1 and kinds.count("delimiter") == int(merged)

    expired, = canonicalize_replay_history([{**row, "timestamp": 100}], now=1000)
    redacted_handoff, redacted_live = split_user_originated_turn(expired)
    assert "Confirm Forced Restart" not in _text(expired["content"])
    assert _text(redacted_handoff["content"]).count("expired high-risk confirmation") == len(folds)
    assert redacted_live is not None and redacted_live["content"] == expected
