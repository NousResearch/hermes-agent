"""A configured trigger far below the window must leave compaction room under that trigger.

``compression.threshold_tokens: 12000`` on a 64K window: the lean 10K tail floor used to keep ~10K of verbatim
tail, so head + summary + tail stayed over the 12K trigger and every follow-up pass reclaimed nothing.
"""

from unittest.mock import patch

import pytest

import agent.compaction.context_compressor as cc
from agent.compaction.context_compressor import ContextCompressor, _estimate_msg_budget_tokens


def _make(ctx: int, threshold_tokens: int | None) -> ContextCompressor:
    with patch.object(cc, "get_model_context_length", return_value=ctx):
        comp = ContextCompressor(
            model="test/model", threshold_percent=0.50, protect_first_n=1, protect_last_n=2,
            quiet_mode=True, threshold_tokens_cap=threshold_tokens,
        )
        _ = comp.context_length  # resolve while the window mock is active
        return comp


def _chatty_transcript(turns: int) -> list[dict]:
    """Short user prompts, long assistant replies: the shape where a few rows fill the whole tail."""
    msgs: list[dict] = [{"role": "system", "content": "sys"}]
    for i in range(turns):
        msgs.append({"role": "user", "content": f"HISTORY_{i} " + "preserve these facts " * 100})
        msgs.append({"role": "assistant", "content": f"ACK_{i} " + "historical detail " * 700})
    msgs.append({"role": "user", "content": "next " + "preserve these facts " * 100})
    return msgs


def test_retained_tail_leaves_half_the_configured_trigger_free():
    comp = _make(64_000, threshold_tokens=12_000)
    assert comp.threshold_tokens == 12_000
    msgs = _chatty_transcript(4)
    start, end = comp._compress_window(msgs)
    tail_tokens = sum(_estimate_msg_budget_tokens(m) for m in msgs[end:])
    assert end > start
    assert tail_tokens <= comp.threshold_tokens // 2 + _estimate_msg_budget_tokens(msgs[-2]), (start, end, tail_tokens)


@pytest.mark.parametrize("ctx, threshold", [(400_000, 12_000), (1_000_000, 12_000), (1_000_000, 30_000)])
def test_large_window_retained_tail_stays_well_under_the_configured_trigger(ctx, threshold):
    """The 2.5%-of-window recency term (25K at 1M) must not outgrow a configured trigger either: the kept tail stays
    within half the trigger plus the soft ceiling's whole-row overrun (1.5x), not at or past the trigger."""
    comp = _make(ctx, threshold_tokens=threshold)
    assert comp.threshold_tokens == threshold
    msgs = _chatty_transcript(16)
    start, end = comp._compress_window(msgs)
    tail_tokens = sum(_estimate_msg_budget_tokens(m) for m in msgs[end:])
    assert end > start
    assert tail_tokens <= threshold * 3 // 4, (start, end, tail_tokens)


@pytest.mark.parametrize("threshold", [12_000, 16_000, 24_000])
def test_optional_rows_do_not_spend_the_reserved_half(threshold):
    comp = _make(128_000, threshold)
    msgs = [{"role": role, "content": "detail " * 40}
            for _ in range(220) for role in ("user", "assistant")]
    _, end = comp._compress_window(msgs)
    kept = sum(_estimate_msg_budget_tokens(m) for m in msgs[end:])
    assert comp.tail_token_budget - 300 <= kept <= threshold // 2


def test_required_reply_can_exceed_the_reserved_half():
    comp = _make(128_000, 12_000)
    msgs = _chatty_transcript(10)
    msgs[-2]["content"] = "last reply " * 6000
    assert _estimate_msg_budget_tokens(msgs[-2]) > comp.threshold_tokens // 2
    start, end = comp._compress_window(msgs)
    assert start < end <= len(msgs) - 2


def test_roomy_trigger_still_allows_whole_rows_past_nominal_budget():
    comp = _make(128_000, None)
    msgs = _chatty_transcript(16)
    _, end = comp._compress_window(msgs)
    kept = sum(_estimate_msg_budget_tokens(m) for m in msgs[end:])
    assert comp.tail_token_budget < kept <= comp._tail_soft_ceiling(comp.tail_token_budget)


def test_bridge_keeps_the_user_message_its_reply_answers_in_the_tail():
    """The bridge retains an older assistant row in the tail; the user message that row answers must
    travel with it, or the summarizer sees that message with no reply and invents an outcome (#180149).

    Shape: history turns answered with ``[SILENT]``, then a latest user message with a visible reply.
    The cut lands on the latest user message, the bridge keeps the older ``[SILENT]`` row in the tail,
    and the cut must pull back to the user message that row answers."""
    with patch.object(cc, "get_model_context_length", return_value=64_000):
        comp = ContextCompressor(
            model="test/model", threshold_percent=0.50, protect_first_n=0, protect_last_n=1,
            quiet_mode=True, threshold_tokens_cap=1000,
        )
        _ = comp.context_length  # resolve while the window mock is active
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(2):
        msgs.append({"role": "user", "content": f"HISTORY_{i} " + "preserve these facts " * 100})
        msgs.append({"role": "assistant", "content": "[SILENT]"})
    msgs.append({"role": "user", "content": "LATEST " + "preserve these facts " * 100})
    msgs.append({"role": "assistant", "content": "visible answer " + "historical detail " * 500})
    start, end = comp._compress_window(msgs)
    # The bridge row (index 4, the second [SILENT]) and the user message it answers (index 3) both stay
    # in the tail: the cut pulls back to 3, not to the bridge row at 4.
    assert end == 3, f"expected the cut to pull back to the user message at 3, got {end}"
