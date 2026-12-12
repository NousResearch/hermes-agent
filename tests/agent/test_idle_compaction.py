"""Tests for the opt-in idle-triggered compaction policy.

Covers ``agent.turn_context._should_idle_compact`` — the pure predicate that
decides whether a session resuming after an idle gap should compact up front.
The predicate is intentionally side-effect-free so the policy can be verified
without constructing a live agent or DB.
"""

from agent.turn_context import _should_idle_compact


def _decide(**overrides):
    """Call the predicate with sensible defaults (idle + large context => fire)."""
    kwargs = dict(
        enabled=True,
        idle_after_seconds=1800,
        idle_gap_seconds=3600.0,
        tokens=100_000,
        floor_tokens=40_000,
        cooldown_active=False,
    )
    kwargs.update(overrides)
    return _should_idle_compact(**kwargs)


class TestShouldIdleCompact:

    def test_disabled_when_idle_after_zero(self):
        # 0 is the documented "off" value — must never fire regardless of gap.
        assert _decide(idle_after_seconds=0, idle_gap_seconds=10_000.0) is False


    def test_disabled_when_compression_off(self):
        assert _decide(enabled=False) is False




    def test_fires_just_above_floor(self):
        assert _decide(tokens=40_001, floor_tokens=40_000) is True


class TestPostCompactionFloor:
    """The floor also honours what the previous pass actually produced (#97239).

    ``floor_tokens`` is the theoretical target (threshold × target_ratio); a
    real pass lands well above it because the system prompt, the tool schemas
    and the protected head/tail are incompressible. Without this, an already
    compacted session re-summarises itself on every idle resume forever.
    """

    def test_unrecorded_last_compaction_keeps_original_floor(self):
        # 0 = nothing compacted yet (or state reset) — original semantics.
        assert _decide(tokens=40_001, floor_tokens=40_000,
                       last_compaction_tokens=0) is True

    def test_skips_when_transcript_has_not_grown_since_last_compaction(self):
        # Previous pass produced 44,000; the transcript is still ~that size.
        assert _decide(tokens=44_100, floor_tokens=40_000,
                       last_compaction_tokens=44_000) is False

    def test_fires_once_a_full_floor_of_new_content_accumulated(self):
        assert _decide(tokens=84_001, floor_tokens=40_000,
                       last_compaction_tokens=44_000) is True

    def test_does_not_fire_at_exactly_the_raised_floor(self):
        assert _decide(tokens=84_000, floor_tokens=40_000,
                       last_compaction_tokens=44_000) is False

    def test_reported_session_stops_recompacting_itself(self):
        """Exact numbers from issue #97239.

        The 17:01 pass reduced 64,105 -> 44,579 tokens; the 17:36 resume
        re-fired on that same transcript because 44,579 > the 25,502
        theoretical floor, blocking the prompt for another 256 s.
        """
        common = dict(idle_after_seconds=1, idle_gap_seconds=747.0,
                      floor_tokens=25_502)
        # Before the fix the second resume fired: 44,579 > 25,502.
        assert _decide(tokens=44_579, last_compaction_tokens=0, **common) is True
        # With the previous pass's real output known, it sits the round out.
        assert _decide(tokens=44_579, last_compaction_tokens=44_579,
                       **common) is False

    def test_an_effective_pass_still_raises_the_floor(self):
        # 100K -> 10K is a good pass; another one is worth it only once about
        # a floor's worth of new content has landed on top of the 10K.
        assert _decide(tokens=30_000, floor_tokens=25_000,
                       last_compaction_tokens=10_000) is False
        assert _decide(tokens=35_001, floor_tokens=25_000,
                       last_compaction_tokens=10_000) is True

    def test_other_gates_still_win_over_the_raised_floor(self):
        # Growth alone must not defeat the cooldown / opt-out gates.
        assert _decide(tokens=200_000, floor_tokens=40_000,
                       last_compaction_tokens=44_000,
                       cooldown_active=True) is False
        assert _decide(tokens=200_000, floor_tokens=40_000,
                       last_compaction_tokens=44_000,
                       idle_after_seconds=0) is False
        assert _decide(tokens=200_000, floor_tokens=40_000,
                       last_compaction_tokens=44_000,
                       idle_gap_seconds=0.5) is False


class TestIdleAdmissionOnPluginEngines:
    """``idle_compaction_admission`` must tolerate engines without ``summary_target_ratio``.

    The ratio is a ``ContextCompressor`` detail, used only to derive the theoretical
    floor. A plugin context engine exposes ``threshold_tokens`` but not the ratio; an
    unguarded read raised ``AttributeError`` inside turn-start compaction, so every
    resume after the idle threshold died before the model was ever called.
    """

    class _Engine:
        threshold_tokens = 100_000

    class _EngineWithRatio(_Engine):
        summary_target_ratio = 0.2

    @staticmethod
    def _agent(compressor):
        from types import SimpleNamespace
        return SimpleNamespace(
            context_compressor=compressor,
            compression_enabled=True,
            compression_idle_compact_after_seconds=1800,
            session_id="test-session",
        )

    @staticmethod
    def _admit(monkeypatch, compressor):
        import agent.turn_context as tc
        from agent.turn_context_compaction import idle_compaction_admission
        monkeypatch.setattr(tc, "_preflight_request_tokens", lambda *a, **k: 120_000)
        messages = [{"role": "user", "content": "hi"}]
        return idle_compaction_admission(
            TestIdleAdmissionOnPluginEngines._agent(compressor), messages, "", 3600.0,
        )

    def test_engine_without_ratio_admits_with_no_floor(self, monkeypatch):
        # Before the guard this raised AttributeError and aborted the turn.
        admission = self._admit(monkeypatch, self._Engine())
        assert admission is not None
        assert admission.floor_tokens == 0
        assert admission.tokens == 120_000

    def test_native_ratio_still_derives_the_floor(self, monkeypatch):
        admission = self._admit(monkeypatch, self._EngineWithRatio())
        assert admission is not None
        assert admission.floor_tokens == 20_000

    def test_non_numeric_ratio_is_treated_as_no_floor(self, monkeypatch):
        engine = self._Engine()
        engine.summary_target_ratio = None
        admission = self._admit(monkeypatch, engine)
        assert admission is not None
        assert admission.floor_tokens == 0

