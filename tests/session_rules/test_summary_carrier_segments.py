"""One summary-carrier parser serves the transcript projections and replay expiry."""

import random

import pytest

from agent.context_compressor import SUMMARY_PREFIX, ContextCompressor
from agent.replay_cleanup import canonicalize_replay_history
from session_rules.turns import (
    _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER, join_summary_segments,
    split_user_originated_turn, summary_carrier_segments,
)

IMAGE = {"type": "image_url", "image_url": {"url": "x"}}


def _fold(row: dict, summary: str, user_leading: bool) -> dict:
    compressor = object.__new__(ContextCompressor)
    compressor._summary_has_user_turn = True
    compressor._merge_summary_into_tail_row(row, summary, "user", user_leading)
    return row


def _text(content) -> str:
    return content if isinstance(content, str) else "".join(p.get("text", "") for p in content if isinstance(p, dict))


@pytest.mark.parametrize("live", ["the vpn config is in vault/net-7", [{"type": "text", "text": "the vpn config is in vault/net-7"}, IMAGE]])
@pytest.mark.parametrize("nested", [False, True])
def test_user_leading_carrier_splits_and_expires_at_the_last_end_marker(live, nested):
    """A summary folded onto an older user-leading carrier keeps that carrier's marker inside the newer
    handoff. The transcript shows only the live ask, the handoff view holds both summaries, and replay
    expiry redacts exactly that handoff."""
    s1 = f"{SUMMARY_PREFIX}\n- The user replied \"Confirm Forced Restart\".\n- Bucket s3://older-1."
    s2 = f"{SUMMARY_PREFIX}\n- Bucket s3://newer-2."
    row = _fold({"role": "user", "content": live}, s1, True)
    if nested:
        row = _fold(row, s2, True)
    handoff, live_view = split_user_originated_turn(row)
    assert live_view is not None and live_view["content"] == live
    assert _text(handoff["content"]).endswith(_SUMMARY_END_MARKER) and "s3://older-1" in _text(handoff["content"])
    assert "vault/net-7" not in _text(handoff["content"]) and not any(p == IMAGE for p in handoff["content"])
    assert ("s3://newer-2" in _text(handoff["content"])) is nested

    expired, = canonicalize_replay_history([{**row, "timestamp": 100}], now=1000)
    redacted_handoff, redacted_live = split_user_originated_turn(expired)
    assert "Confirm Forced Restart" not in _text(redacted_handoff["content"])
    assert "expired high-risk confirmation" in _text(redacted_handoff["content"])
    assert redacted_live["content"] == live


def test_segments_are_lossless_and_bound_the_handoff_by_first_delimiter_and_last_end_marker():
    rng = random.Random(171031)
    pieces = ["ask ", "s3://x ", _SUMMARY_END_MARKER, _MERGED_SUMMARY_DELIMITER, _MERGED_PRIOR_CONTEXT_HEADER, "\n\n", ""]
    for _ in range(2000):
        parts = [IMAGE if rng.random() < 0.2 else {"type": "text", "text": "".join(rng.choices(pieces, k=rng.randint(0, 4)))}
                 for _ in range(rng.randint(1, 4))]
        content = parts if rng.random() < 0.7 else _text(parts)
        segments = summary_carrier_segments(content)
        assert join_summary_segments(content, segments) == content
        assert [s[0] for s in segments] == sorted(s[0] for s in segments)
        kinds = [s[1] for s in segments]
        flat = _text(content) if isinstance(content, str) else "".join(_text([p]) for p in content)
        if "delimiter" in kinds:
            prior = "".join(s[2] or "" for s in segments if s[1] == "prior")
            assert prior == flat.partition(_MERGED_SUMMARY_DELIMITER)[0]
        if "end" in kinds:
            after = "".join(s[2] or "" for s in segments if s[1] == "after")
            assert _SUMMARY_END_MARKER not in after and flat.endswith(_SUMMARY_END_MARKER + after)
