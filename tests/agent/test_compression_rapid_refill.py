"""Summaries that barely clear the threshold and refill within a few calls must stop repeating.

A compaction landing just under the threshold passes the anti-thrash verdict, so the
ineffective breaker resets every time and the session pays for a new summary every couple
of calls. Three such marginal, immediate refills pause elective compaction with ONE
warning; provider-proven overflow recovery still runs, and a refill driven by one large
new input (an attachment) never trips the guard.
"""
from agent.context_compressor import ContextCompressor
from agent.status_output import StatusOutputMixin

THRESHOLD = 10_000


def _compressor() -> ContextCompressor:
    cc = ContextCompressor(
        model="test-model", threshold_percent=0.75, protect_first_n=5, protect_last_n=20,
        quiet_mode=True, config_context_length=40960, provider="test",
    )
    cc.threshold_tokens = THRESHOLD
    return cc


def _cycle(cc: ContextCompressor, *, cleared_at: int, calls: int, due_at: int) -> tuple[bool, str | None]:
    """One completed compaction, its real post-compaction reading, ``calls`` more responses, then the next check."""
    cc.record_completed_compaction()
    cc.update_from_response({"prompt_tokens": cleared_at})
    for i in range(calls):
        cc.update_from_response({"prompt_tokens": cleared_at + 100 * (i + 1)})
    return cc.should_compress_info(due_at)


class _Host(StatusOutputMixin):
    def __init__(self, cc: ContextCompressor) -> None:
        self.context_compressor, self.warnings = cc, []

    def _emit_warning(self, message: str) -> None:
        self.warnings.append(message)

    def _touch_activity(self, *_a, **_k) -> None:
        pass


def test_repeated_marginal_refills_pause_elective_compaction_and_warn_once():
    cc = _compressor()
    host = _Host(cc)
    verdicts = [_cycle(cc, cleared_at=9_600, calls=1, due_at=10_050) for _ in range(3)]

    assert verdicts[:2] == [(True, None), (True, None)]
    assert verdicts[2] == (False, "rapid_refill")
    for _ in range(3):  # every later blocked turn re-reports; the user hears it once
        host._warn_context_overflow_blocked(cc.should_compress_info(10_200)[1] or "", 10_200, THRESHOLD)
    assert len(host.warnings) == 1 and "/compress <topic>" in host.warnings[0]
    assert "9,600" in host.warnings[0]
    # Hard overflow recovery (bypass_cooldown -> ignore_cooldown) and the gate's reason both stay open.
    assert cc._automatic_compression_blocked(ignore_cooldown=True) is False
    assert cc._compression_block_reason(ignore_cooldown=True) is None
    # A compaction that buys real headroom re-enables automatic summaries.
    assert _cycle(cc, cleared_at=5_000, calls=1, due_at=10_050) == (True, None)


def test_one_large_new_attachment_does_not_trip_the_guard():
    cc = _compressor()
    _cycle(cc, cleared_at=9_600, calls=1, due_at=10_050)
    _cycle(cc, cleared_at=9_600, calls=1, due_at=10_050)
    # Third refill comes from a single 4K-token attachment on top of the cleared prompt.
    assert _cycle(cc, cleared_at=9_600, calls=0, due_at=13_600) == (True, None)
    assert cc._compression_block_reason() is None
