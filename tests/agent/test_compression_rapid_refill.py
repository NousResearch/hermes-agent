"""Summaries that barely clear the threshold and refill within a few calls must stop repeating.

A compaction landing just under the threshold passes the anti-thrash verdict, so the
ineffective breaker resets every time and the session pays for a new summary every couple
of calls. Three such marginal, immediate refills pause elective compaction with ONE
warning; provider-proven overflow recovery still runs, and a refill driven by one large
new input (an attachment) never trips the guard.
"""
from agent.compaction.turn_compaction_guard import TurnCompactionGuard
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


def test_update_model_resets_rapid_refill_pause():
    cc = _compressor()
    for _ in range(3):
        _cycle(cc, cleared_at=9_600, calls=1, due_at=10_050)
    assert cc.should_compress_info(10_200) == (False, "rapid_refill")
    cc.update_model("bigger-model", 200_000, provider="test")
    assert cc._refill_watch.tripped is False
    assert cc.should_compress_info(cc.threshold_tokens + 100) == (True, None)


def test_provider_overflow_preflight_bypasses_rapid_refill_pause():
    from types import SimpleNamespace
    from agent.turn_preflight import PreflightGateVerdict, run_preflight_compression

    cc = _compressor()
    for _ in range(3):
        _cycle(cc, cleared_at=9_600, calls=1, due_at=10_050)
    assert cc.should_compress_info(10_200) == (False, "rapid_refill")

    calls = []

    def _fake_compress(msgs, sys_msg, **kw):
        calls.append(kw)
        return ([{"role": "user", "content": "summary"}], sys_msg)

    agent = SimpleNamespace(
        compression_enabled=True, model="test-model", context_compressor=cc,
        _compress_context=_fake_compress, _emit_status=lambda _m: None,
        _interrupt_requested=False, _last_compression_skipped_due_to_lock=False,
        _last_compression_blocked_transiently=False, _last_compression_timed_out=False,
        _persist_session=lambda *_a, **_k: None, iteration_budget=SimpleNamespace(refund=lambda: None),
    )
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    verdict = PreflightGateVerdict(
        action="", pending_moa_prepared_request=None, messages=msgs, active_system_prompt="sys",
        conversation_history=list(msgs), api_call_count=1, compression_attempts=1,
        final_response=None, failed=False, _turn_exit_reason=None,
        _compression_timeout_exhausted=False, _preflight_compression_blocked=False,
        _provider_overflow_recovery_pending=True, _last_preflight_pressure=None,
    )
    out = run_preflight_compression(
        agent, verdict, compressor=cc, request_pressure_tokens=10_500,
        provider_overflow_preflight=True, defer_preflight=lambda _t: False,
        moa_prepared_request=None, system_message="sys", user_message="a",
        max_compression_attempts=3, effective_task_id="t1",
        turn_compaction_guard=TurnCompactionGuard(),
    )
    assert out.action == "continue"
    assert len(calls) == 1 and calls[0].get("bypass_cooldown") is True


def test_response_first_large_input_stays_neutral_and_preserves_strikes():
    cc = _compressor()
    _cycle(cc, cleared_at=9_600, calls=1, due_at=10_050)
    _cycle(cc, cleared_at=9_600, calls=1, due_at=10_050)
    # Provider reports the 4K jump before should_compress_info runs: must stay neutral (not trip, not reset).
    cc.record_completed_compaction()
    cc.update_from_response({"prompt_tokens": 9_600})
    cc.update_from_response({"prompt_tokens": 13_600})
    assert cc.should_compress_info(13_600) == (True, None)
    # Next marginal refill is the 3rd real strike -> trips.
    assert _cycle(cc, cleared_at=9_600, calls=1, due_at=10_050) == (False, "rapid_refill")


def test_rapid_refill_warning_is_hidden_outside_dm():
    from gateway.run_status_filter import hidden_outside_dm

    cc = _compressor()
    host = _Host(cc)
    for _ in range(3):
        _cycle(cc, cleared_at=9_600, calls=1, due_at=10_050)
    host._warn_context_overflow_blocked("rapid_refill", 10_200, THRESHOLD)
    assert len(host.warnings) == 1
    assert hidden_outside_dm("group", host.warnings[0]) is True
    assert hidden_outside_dm("dm", host.warnings[0]) is False


def test_note_not_cleared_resets_untripped_strike_streak():
    """Two marginal refills, an ineffective compaction (note_not_cleared), then one marginal refill
    are NOT three consecutive marginal refills and must not trip the rapid-refill pause."""
    cc = _compressor()
    for _ in range(2):
        _cycle(cc, cleared_at=9_600, calls=1, due_at=10_050)
    assert cc._refill_watch.strikes == 2
    cc._refill_watch.note_not_cleared()
    assert cc._refill_watch.strikes == 0
    _cycle(cc, cleared_at=9_600, calls=1, due_at=10_050)
    assert cc._refill_watch.tripped is False
    assert cc._refill_watch.strikes == 1


def test_prepared_compaction_blocked_while_rapid_refill_tripped():
    """Prepare-ahead must not launch background summaries while rapid_refill pause is active, and
    resumes once genuine headroom clears the watch."""
    from types import SimpleNamespace
    from agent.prepared_compaction import PreparedCompaction

    cc = _compressor()
    for _ in range(3):
        _cycle(cc, cleared_at=9_600, calls=1, due_at=10_050)
    assert cc._refill_watch.tripped is True

    agent = SimpleNamespace(compression_enabled=True, _persist_disabled=False, api_mode="chat_completions", platform="cli")
    prep = PreparedCompaction()
    cc.last_prompt_tokens = 9_600
    assert prep._blocked(agent, cc, "cli") is True

    # Genuine headroom recovery clears the watch and unblocks prepare-ahead.
    cc._refill_watch.note_cleared(4_000, THRESHOLD)
    assert cc._refill_watch.tripped is False
    assert prep._blocked(agent, cc, "cli") is False


def _override_compressor(cls):
    cc = cls(
        model="test-model", threshold_percent=0.75, protect_first_n=5, protect_last_n=20,
        quiet_mode=True, config_context_length=40960, provider="test",
    )
    cc.threshold_tokens = THRESHOLD
    return cc


class _LegacyInfoOverride(ContextCompressor):
    """A context-engine plugin built before ``ignore_cooldown`` existed."""

    def should_compress_info(self, prompt_tokens=None):
        return True, None


class _CurrentInfoOverride(ContextCompressor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen = []

    def should_compress_info(self, prompt_tokens=None, *, ignore_cooldown=False):
        self.seen.append(ignore_cooldown)
        return True, None


def test_should_compress_does_not_pass_ignore_cooldown_to_a_legacy_override():
    cc = _override_compressor(_LegacyInfoOverride)
    # The public wrapper accepts ignore_cooldown, so the forced-overflow preflight calls it
    # with the keyword; a legacy override must get the plain call, not a TypeError.
    assert cc.should_compress(999_999, ignore_cooldown=True) is True
    assert cc.should_compress(999_999) is True


def test_should_compress_forwards_ignore_cooldown_to_an_override_that_accepts_it():
    cc = _override_compressor(_CurrentInfoOverride)
    assert cc.should_compress(999_999, ignore_cooldown=True) is True
    assert cc.should_compress(999_999) is True
    assert cc.seen == [True, False]


class _KwargsInfoOverride(ContextCompressor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen = {}

    def should_compress_info(self, prompt_tokens=None, **kwargs):
        self.seen.update(kwargs)
        return True, None


def test_should_compress_passes_ignore_cooldown_to_an_override_with_kwargs():
    cc = _override_compressor(_KwargsInfoOverride)
    assert cc.should_compress(999_999, ignore_cooldown=True) is True
    assert cc.seen == {"ignore_cooldown": True}
