"""Anti-thrash recovery: the tripped guard must not be permanent (#14694).

When two consecutive compactions each fail to clear the threshold, the
anti-thrashing breaker blocks automatic compaction. Before this fix the block
was permanent for the life of the session: nothing ever decremented
``_ineffective_compression_count``
while blocked, so a session whose middle region was briefly too small to
compact never auto-compacted again — it grew unbounded until the provider's
hard context limit, and only ``/new`` or ``/reset`` recovered it.

The recovery contract pinned here:

* After ``_ANTI_THRASH_RECOVERY_SECONDS`` of continuous block, the gate
  grants exactly ONE token-fenced probation probe. Durable counters stay
  tripped to fence siblings; only the winning compressor mirrors one strike.
* An ineffective probe re-trips the guard on the very next verdict, and the
  next recovery waits a FULL fresh window (no immediate re-probe loop).
* An effective probe (or any fitting real-usage reading) fully clears the
  count through the existing ``update_from_response`` path.
* The recovery clock is armed lazily on the first blocked evaluation and
  persisted on the session row as a wall-clock deadline (#100185): a fresh
  compressor that loads a durable tripped counter (#69872) with NO stored
  deadline starts a full window blocked — a restart must never disarm or
  shorten the guard (#54923) — while one that loads an armed deadline
  resumes that window instead of restarting it, so gateway agent rebuilds
  cannot block a session forever.
* The protection itself is preserved: inside the window the gate stays
  blocked exactly as before.
"""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction import conversation_compression
from agent.compaction.conversation_compression import compress_context
from agent.compaction.persistence.locks import CompressionCommitFence, run_compress_context_with_progress_timeout
from agent.compaction.turn.admission import EngineAdmission, overflow_latch_admission
from persistence_assembly import open_persistence, profile_scope
from tests.agent.test_compression_supersession_split import _build_agent
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def test_upstream_deadline_and_fenced_probe_share_one_state(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "cross-reader", "cli")
    db.lineage.set_compression_breaker_state(
        "cross-reader", ineffective_count=2, fallback_streak=0, recovery_at=1900.0,
    )
    assert db.lineage.compression_recovery_deadline("cross-reader") == 1900.0
    db.lineage.set_compression_recovery_deadline("cross-reader", 2400.0)
    assert db.lineage.get_compression_breaker_state("cross-reader")["recovery_at"] == 2400.0
    assert not db.lineage.claim_compression_recovery_probe(
        "cross-reader", now=2399.0, recovery_seconds=900.0,
    )["claimed"]
    claim = db.lineage.claim_compression_recovery_probe(
        "cross-reader", now=2401.0, recovery_seconds=900.0,
    )
    assert claim["claimed"]
    assert db.lineage.compression_recovery_deadline("cross-reader") == 0.0
    assert db.lineage.release_compression_recovery_probe(
        "cross-reader", probe_token=claim["probe_token"], now=2402.0,
    )
    assert db.lineage.compression_recovery_deadline("cross-reader") == 2402.0


def test_pre_column_recovery_state_migrates_without_rearming(tmp_path):
    db = storage_handle(tmp_path)
    seed_session(db, "legacy-recovery", "cli")
    db.lineage.set_compression_ineffective_count("legacy-recovery", 2)
    db.sessions.patch_model_config(
        "legacy-recovery", {"_compression_anti_thrash_recovery_at": 1900},
    )
    assert db.lineage.compression_recovery_deadline("legacy-recovery") == 1900.0
    claim = db.lineage.claim_compression_recovery_probe(
        "legacy-recovery", now=1901.0, recovery_seconds=900.0,
    )
    assert claim["claimed"]
    assert db.lineage.compression_recovery_deadline("legacy-recovery") == 0.0
    assert db.sessions.get_model_config_value(
        "legacy-recovery", "_compression_anti_thrash_recovery_at",
    ) is None
    assert not db.lineage.claim_compression_recovery_probe(
        "legacy-recovery", now=1902.0, recovery_seconds=900.0,
    )["claimed"]


def _compressor(threshold_tokens: int = 10_000) -> ContextCompressor:
    cc = ContextCompressor(
        model="test-model",
        threshold_percent=0.75,
        protect_first_n=3,
        protect_last_n=20,
        quiet_mode=True,
        config_context_length=40960,
        provider="test",
    )
    cc.threshold_tokens = threshold_tokens
    return cc


def _trip(cc: ContextCompressor) -> None:
    """Arm the breaker exactly as two ineffective real-usage verdicts do."""
    cc._record_ineffective_compression_verdict(2)


class TestRecoveryWindow:

    def test_recovery_window_is_fifteen_minutes(self):
        assert _compressor()._ANTI_THRASH_RECOVERY_SECONDS == 900.0

    def test_effective_probe_clears_the_guard_completely(self):
        cc = _compressor()
        base = 1000.0
        with patch("agent.compaction.context_compressor.time.time", return_value=base):
            _trip(cc)
            # The recovery interval begins when the guard first blocks, not
            # when an earlier ineffective-compression verdict is recorded.
            assert cc._anti_thrash_recovery_deadline == 0.0
            assert cc.should_compress(cc.threshold_tokens + 1) is False
        assert cc._anti_thrash_recovery_deadline == base + cc._ANTI_THRASH_RECOVERY_SECONDS
        with patch(
            "agent.compaction.context_compressor.time.time",
            return_value=base + cc._ANTI_THRASH_RECOVERY_SECONDS + 1,
        ):
            assert cc.should_compress(cc.threshold_tokens + 1) is True
            cc._verify_compaction_cleared_threshold = True
            cc.update_from_response({"prompt_tokens": cc.threshold_tokens - 500})
        assert cc._ineffective_compression_count == 0
        assert cc._anti_thrash_recovery_deadline == 0.0

    def test_fallback_boundaries_wait_for_real_effectiveness_verdict(self):
        cc = _compressor()
        for prompt_tokens in (4_000, 5_000):
            cc.record_completed_compaction(used_fallback=True)
            cc.update_from_response({"prompt_tokens": prompt_tokens})
            assert cc.should_compress(cc.threshold_tokens + 1) is True
        assert cc._fallback_compression_streak == 2
        assert cc._ineffective_compression_count == 0

        for _ in range(2):
            cc.record_completed_compaction(used_fallback=True)
            cc.update_from_response({"prompt_tokens": cc.threshold_tokens + 1})
        assert cc.should_compress(cc.threshold_tokens + 1) is False
        assert cc._ineffective_compression_count == 2


class TestRestartSemantics:
    def test_restart_with_durable_tripped_counter_waits_a_full_window(self, tmp_path):
        """#69872 x #14694: a restart must not disarm OR shorten the guard."""
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "cli")
        db.lineage.set_compression_ineffective_count("sess-1", 2)

        cc = _compressor()
        cc.bind_session_state(session_db=db, session_id="sess-1", persistence=db)
        assert cc._ineffective_compression_count == 2
        # No stored deadline yet -> the clock comes up disarmed.
        assert cc._anti_thrash_recovery_deadline == 0.0
        base = 5000.0
        with patch("agent.compaction.context_compressor.time.time", return_value=base):
            assert cc.should_compress(cc.threshold_tokens + 1) is False
        with patch(
            "agent.compaction.context_compressor.time.time",
            return_value=base + cc._ANTI_THRASH_RECOVERY_SECONDS + 1,
        ):
            assert cc.should_compress(cc.threshold_tokens + 1) is True
        assert cc._owns_anti_thrash_probe is True
        assert cc._ineffective_compression_count == 1
        # Counters remain tripped durably while the single winner owns the
        # probe; only its in-process mirror falls to one strike.
        state = db.lineage.get_compression_breaker_state("sess-1")
        assert state["ineffective_count"] == 2
        assert state["probe_token"]
        sibling = _compressor()
        sibling.bind_session_state(session_db=db, session_id="sess-1", persistence=db)
        with patch(
            "agent.compaction.context_compressor.time.time",
            return_value=base + cc._ANTI_THRASH_RECOVERY_SECONDS + 1,
        ):
            assert sibling.should_compress(sibling.threshold_tokens + 1) is False
        assert sibling._owns_anti_thrash_probe is False

    def test_session_reset_disarms_the_recovery_clock_durably(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "cli")
        cc = _compressor()
        cc.bind_session_state(session_db=db, session_id="sess-1", persistence=db)
        base = 1000.0
        with patch("agent.compaction.context_compressor.time.time", return_value=base):
            _trip(cc)
            assert cc.should_compress(cc.threshold_tokens + 1) is False
            cc.record_completed_compaction(used_fallback=True)
            cc.record_completed_compaction(used_fallback=True)
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 901.0):
            assert cc.should_compress(cc.threshold_tokens + 1) is True
        assert cc._anti_thrash_probe_until > 0.0
        assert cc._anti_thrash_probe_token
        cc.on_session_reset()
        assert cc._anti_thrash_recovery_deadline == 0.0
        assert cc._ineffective_compression_count == 0
        assert db.lineage.compression_ineffective_count("sess-1") == 0
        state = db.lineage.get_compression_breaker_state("sess-1")
        assert state["fallback_streak"] == 0
        assert state["recovery_at"] == 0.0
        assert state["probe_until"] == 0.0
        assert state["probe_token"] == ""


class TestDurableDeadline:
    """#100185: the gateway rebuilds the compressor on every cache eviction."""

    def _bound(self, db, session_id="sess-1"):
        cc = _compressor()
        cc.bind_session_state(session_db=db, session_id=session_id, persistence=db)
        return cc

    def test_fresh_compressors_resume_the_same_window(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "telegram")
        db.lineage.set_compression_ineffective_count("sess-1", 2)
        base = 5000.0
        first = self._bound(db)
        with patch("agent.compaction.context_compressor.time.time", return_value=base):
            assert first.should_compress(first.threshold_tokens + 1) is False
        # Deadline is durable, as a wall-clock epoch.
        assert db.lineage.get_compression_breaker_state("sess-1")["recovery_at"] == (
            base + first._ANTI_THRASH_RECOVERY_SECONDS
        )
        # Fresh compressor (gateway rebuilt the agent) well past the window:
        # before the fix it re-armed a new window and stayed blocked forever.
        second = self._bound(db)
        assert second._anti_thrash_recovery_deadline == (
            base + first._ANTI_THRASH_RECOVERY_SECONDS
        )
        with patch(
            "agent.compaction.context_compressor.time.time",
            return_value=base + first._ANTI_THRASH_RECOVERY_SECONDS + 1,
        ):
            assert second.should_compress(second.threshold_tokens + 1) is True
        assert second._owns_anti_thrash_probe is True
        assert second._ineffective_compression_count == 1
        state = db.lineage.get_compression_breaker_state("sess-1")
        assert state["ineffective_count"] == 2
        assert state["probe_until"] > 0.0
        sibling = self._bound(db)
        with patch(
            "agent.compaction.context_compressor.time.time",
            return_value=base + first._ANTI_THRASH_RECOVERY_SECONDS + 2,
        ):
            assert sibling.should_compress(sibling.threshold_tokens + 1) is False
        assert sibling._owns_anti_thrash_probe is False
        assert db.lineage.compression_recovery_deadline("sess-1") == 0.0

    def test_fresh_compressor_inside_window_stays_blocked(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "telegram")
        db.lineage.set_compression_ineffective_count("sess-1", 2)
        base = 5000.0
        first = self._bound(db)
        with patch("agent.compaction.context_compressor.time.time", return_value=base):
            assert first.should_compress(first.threshold_tokens + 1) is False
        second = self._bound(db)
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 10):
            assert second.should_compress(second.threshold_tokens + 1) is False
        assert db.lineage.compression_ineffective_count("sess-1") == 2

    def test_replaced_probe_token_revokes_owner(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "telegram")
        db.lineage.set_compression_ineffective_count("sess-1", 2)
        cc = self._bound(db)
        now = 5000.0
        with patch("agent.compaction.context_compressor.time.time", return_value=now):
            assert cc.should_compress(cc.threshold_tokens + 1) is False
        with patch(
            "agent.compaction.context_compressor.time.time",
            return_value=now + cc._ANTI_THRASH_RECOVERY_SECONDS + 1,
        ):
            assert cc.should_compress(cc.threshold_tokens + 1) is True
        owned_token = cc._anti_thrash_probe_token
        assert owned_token and cc._owns_anti_thrash_probe

        state = db.lineage.get_compression_breaker_state("sess-1")
        assert db.lineage.set_compression_breaker_state(
            "sess-1",
            ineffective_count=state["ineffective_count"],
            fallback_streak=state["fallback_streak"],
            recovery_at=state["recovery_at"],
            probe_until=state["probe_until"],
            probe_token="replacement-token",
        )
        with patch(
            "agent.compaction.context_compressor.time.time",
            return_value=now + cc._ANTI_THRASH_RECOVERY_SECONDS + 2,
        ):
            assert cc._automatic_compression_blocked_locally() is True
        assert cc._owns_anti_thrash_probe is False
        assert cc._anti_thrash_probe_token == "replacement-token"

    def test_expired_probe_token_revokes_owner(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "telegram")
        db.lineage.set_compression_ineffective_count("sess-1", 2)
        cc = self._bound(db)
        now = 5000.0
        with patch("agent.compaction.context_compressor.time.time", return_value=now):
            assert cc.should_compress(cc.threshold_tokens + 1) is False
        with patch(
            "agent.compaction.context_compressor.time.time",
            return_value=now + cc._ANTI_THRASH_RECOVERY_SECONDS + 1,
        ):
            assert cc.should_compress(cc.threshold_tokens + 1) is True
        owned_token = cc._anti_thrash_probe_token
        assert owned_token and cc._owns_anti_thrash_probe

        state = db.lineage.get_compression_breaker_state("sess-1")
        assert db.lineage.set_compression_breaker_state(
            "sess-1",
            ineffective_count=state["ineffective_count"],
            fallback_streak=state["fallback_streak"],
            recovery_at=state["recovery_at"],
            probe_until=now + cc._ANTI_THRASH_RECOVERY_SECONDS,
            probe_token=owned_token,
        )
        with patch(
            "agent.compaction.context_compressor.time.time",
            return_value=now + cc._ANTI_THRASH_RECOVERY_SECONDS + 1,
        ):
            assert cc._automatic_compression_blocked_locally() is True
        assert cc._owns_anti_thrash_probe is False

    def test_precommit_cancellation_releases_probe_claim(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "telegram")
        db.lineage.set_compression_ineffective_count("sess-1", 2)
        cc = self._bound(db)
        now = 5000.0
        with patch("agent.compaction.context_compressor.time.time", return_value=now):
            assert cc.should_compress(cc.threshold_tokens + 1) is False
        with patch(
            "agent.compaction.context_compressor.time.time",
            return_value=now + cc._ANTI_THRASH_RECOVERY_SECONDS + 1,
        ):
            assert cc.should_compress(cc.threshold_tokens + 1) is True
        token = cc._anti_thrash_probe_token
        assert token and cc._owns_anti_thrash_probe

        fence = CompressionCommitFence()
        assert fence.register_cancelled_recovery_probe_release(cc.release_anti_thrash_recovery_probe) is False
        assert fence.cancel_before_commit()
        fence.release_cancelled_recovery_probe()

        state = db.lineage.get_compression_breaker_state("sess-1")
        assert state["probe_token"] == ""
        assert state["probe_until"] == 0.0
        assert state["recovery_at"] > 0.0
        assert cc._owns_anti_thrash_probe is False

    def test_commit_keeps_probe_claim(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "telegram")
        db.lineage.set_compression_ineffective_count("sess-1", 2)
        cc = self._bound(db)
        now = 5000.0
        with patch("agent.compaction.context_compressor.time.time", return_value=now):
            assert cc.should_compress(cc.threshold_tokens + 1) is False
        with patch(
            "agent.compaction.context_compressor.time.time",
            return_value=now + cc._ANTI_THRASH_RECOVERY_SECONDS + 1,
        ):
            assert cc.should_compress(cc.threshold_tokens + 1) is True
        token = cc._anti_thrash_probe_token
        assert token and cc._owns_anti_thrash_probe

        fence = CompressionCommitFence()
        assert fence.register_cancelled_recovery_probe_release(cc.release_anti_thrash_recovery_probe) is False
        assert fence.begin_commit()
        fence.release_cancelled_compression_lock()

        state = db.lineage.get_compression_breaker_state("sess-1")
        assert state["probe_token"] == token
        assert state["probe_until"] > now + cc._ANTI_THRASH_RECOVERY_SECONDS
        assert cc._owns_anti_thrash_probe is True
        fence.finish_commit()

    def test_backward_clock_jump_is_bounded_to_one_window(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "telegram")
        window = ContextCompressor._ANTI_THRASH_RECOVERY_SECONDS
        db.lineage.set_compression_breaker_state(
            "sess-1", ineffective_count=2, fallback_streak=0, recovery_at=1_000_000.0,
        )
        cc = self._bound(db)
        # Wall clock now far BEFORE the stored deadline (clock stepped back).
        with patch("agent.compaction.context_compressor.time.time", return_value=100.0):
            assert cc.should_compress(cc.threshold_tokens + 1) is False
        assert db.lineage.get_compression_breaker_state("sess-1")["recovery_at"] == 100.0 + window
        with patch("agent.compaction.context_compressor.time.time", return_value=100.0 + window + 1):
            assert cc.should_compress(cc.threshold_tokens + 1) is True

    def test_clearing_the_guard_disarms_the_durable_deadline(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "telegram")
        db.lineage.set_compression_ineffective_count("sess-1", 2)
        cc = self._bound(db)
        with patch("agent.compaction.context_compressor.time.time", return_value=5000.0):
            assert cc.should_compress(cc.threshold_tokens + 1) is False
        assert db.lineage.get_compression_breaker_state("sess-1")["recovery_at"] > 0.0
        cc._record_ineffective_compression_verdict(0)
        with patch("agent.compaction.context_compressor.time.time", return_value=5001.0):
            assert cc.should_compress(cc.threshold_tokens + 1) is True
        assert db.lineage.get_compression_breaker_state("sess-1")["recovery_at"] == 0.0


class TestAtomicRecoveryProbe:
    def test_fresh_agents_claim_exactly_one_probe(self, tmp_path):
        setup = storage_handle(tmp_path)
        seed_session(setup, "sess-1", "telegram")
        owner = _compressor()
        owner.bind_session_state(setup, "sess-1", persistence=setup)
        base = 10_000.0
        with patch("agent.compaction.context_compressor.time.time", return_value=base):
            _trip(owner)
            assert owner.should_compress(owner.threshold_tokens + 1) is False

        barrier = Barrier(2)

        def attempt() -> bool:
            db = open_persistence(profile_scope(home=tmp_path))
            try:
                compressor = _compressor()
                compressor.bind_session_state(db, "sess-1", persistence=db)
                barrier.wait(timeout=10)
                return compressor.should_compress(compressor.threshold_tokens + 1)
            finally:
                db.close()

        with patch("agent.compaction.context_compressor.time.time", return_value=base + 901.0), ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: attempt(), range(2)))

        assert sorted(results) == [False, True]
        state = setup.lineage.get_compression_breaker_state("sess-1")
        assert state["ineffective_count"] == 2
        assert state["probe_until"] == base + 1801.0
        assert state["probe_token"]

    def test_abandoned_probe_can_be_reclaimed_after_one_full_window(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "cli")
        base = 20_000.0
        first = _compressor()
        first.bind_session_state(session_db=db, session_id="sess-1", persistence=db)
        with patch("agent.compaction.context_compressor.time.time", return_value=base):
            _trip(first)
            assert first.should_compress(first.threshold_tokens + 1) is False
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 901.0):
            assert first.should_compress(first.threshold_tokens + 1) is True

        replacement = _compressor()
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 1802.0):
            replacement.bind_session_state(session_db=db, session_id="sess-1", persistence=db)
            assert replacement.should_compress(replacement.threshold_tokens + 1) is True

    def test_reclaimed_probe_fences_the_stale_owner(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "cli")
        base = 40_000.0
        old_owner = _compressor()
        old_owner.bind_session_state(session_db=db, session_id="sess-1", persistence=db)
        with patch("agent.compaction.context_compressor.time.time", return_value=base):
            _trip(old_owner)
            assert old_owner.should_compress(old_owner.threshold_tokens + 1) is False
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 901.0):
            assert old_owner.should_compress(old_owner.threshold_tokens + 1) is True
        old_token = old_owner._anti_thrash_probe_token

        new_owner = _compressor()
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 1802.0):
            new_owner.bind_session_state(session_db=db, session_id="sess-1", persistence=db)
            assert new_owner.should_compress(new_owner.threshold_tokens + 1) is True
        assert new_owner._anti_thrash_probe_token != old_token

        with patch("agent.compaction.context_compressor.time.time", return_value=base + 1803.0):
            assert old_owner.should_compress(old_owner.threshold_tokens + 1) is False
            assert new_owner.should_compress(new_owner.threshold_tokens + 1) is True

    def test_stale_release_cannot_clear_replacement_probe(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "telegram")
        old = _compressor()
        old.bind_session_state(db, "sess-1", persistence=db)
        base = 20_000.0
        with patch("agent.compaction.context_compressor.time.time", return_value=base):
            _trip(old)
            assert old.should_compress(old.threshold_tokens + 1) is False
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 901.0):
            assert old.should_compress(old.threshold_tokens + 1)
        stale_token = old._anti_thrash_probe_token

        replacement = _compressor()
        replacement.bind_session_state(db, "sess-1", persistence=db)
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 1802.0):
            assert replacement.should_compress(replacement.threshold_tokens + 1)
        replacement_token = replacement._anti_thrash_probe_token

        # A late provider verdict is as stale as a late cancellation.
        old.update_from_response({"prompt_tokens": 100})
        assert not db.lineage.release_compression_recovery_probe("sess-1", probe_token=stale_token, now=base + 1803.0)
        state = db.lineage.get_compression_breaker_state("sess-1")
        assert state["probe_token"] == replacement_token
        assert state["probe_until"] == base + 2702.0

    def test_overflow_can_probe_early_but_cannot_take_an_active_claim(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "cli")
        owner, sibling = _compressor(), _compressor()
        owner.bind_session_state(db, "sess-1", persistence=db)
        with patch("agent.compaction.context_compressor.time.time", return_value=1000.0):
            _trip(owner)
            assert not owner.should_compress(100_000)
            sibling.bind_session_state(db, "sess-1", persistence=db)
            assert owner.should_compress(100_000, ignore_cooldown=True)
            assert sibling.should_compress_info(100_000, ignore_cooldown=True) == (False, "recovery_probe:900")
            owner.record_completed_compaction()
            assert not sibling.should_compress(100_000)
        with patch("agent.compaction.context_compressor.time.time", return_value=1010.0):
            owner.update_from_response({"prompt_tokens": 100_000})
            assert not sibling.should_compress(100_000)
            state = db.lineage.get_compression_breaker_state("sess-1")
            assert state["probe_token"] == ""
            assert state["recovery_at"] == 1010.0 + owner._ANTI_THRASH_RECOVERY_SECONDS

    def test_forward_clock_jump_grants_one_bounded_probe(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "cli")
        owner = _compressor()
        owner.bind_session_state(session_db=db, session_id="sess-1", persistence=db)
        with patch("agent.compaction.context_compressor.time.time", return_value=1_000.0):
            _trip(owner)
            assert owner.should_compress(owner.threshold_tokens + 1) is False
        with patch("agent.compaction.context_compressor.time.time", return_value=20_000.0):
            assert owner.should_compress(owner.threshold_tokens + 1) is True

    def test_rotation_carries_the_original_recovery_deadline(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "parent", "cli")
        seed_session(db, "child", "cli", parent_session_id="parent")
        owner = _compressor()
        owner.bind_session_state(session_db=db, session_id="parent", persistence=db)
        with patch("agent.compaction.context_compressor.time.time", return_value=7_000.0):
            _trip(owner)
            assert owner.should_compress(owner.threshold_tokens + 1) is False
        parent_deadline = owner._anti_thrash_recovery_deadline
        assert parent_deadline == 7_900.0

        owner.on_session_start(
            "child", boundary_reason="compression", old_session_id="parent", session_db=db, persistence=db,
        )

        assert owner._anti_thrash_recovery_deadline == parent_deadline
        assert db.lineage.get_compression_breaker_state("child")["recovery_at"] == parent_deadline

    def test_rotation_copies_claim_but_only_winner_keeps_local_ownership(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "parent", "telegram")
        seed_session(db, "child", "telegram", parent_session_id="parent")
        owner = _compressor()
        owner.bind_session_state(db, "parent", persistence=db)
        base = 40_000.0
        with patch("agent.compaction.context_compressor.time.time", return_value=base):
            _trip(owner)
            assert owner.should_compress(owner.threshold_tokens + 1) is False
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 901.0):
            assert owner.should_compress(owner.threshold_tokens + 1)
            owner.on_session_start(
                "child", boundary_reason="compression", old_session_id="parent", session_db=db, persistence=db,
            )

        state = db.lineage.get_compression_breaker_state("child")
        assert state["ineffective_count"] == 2
        assert state["probe_token"] == owner._anti_thrash_probe_token
        assert owner._owns_anti_thrash_probe
        sibling = _compressor()
        sibling.bind_session_state(db, "child", persistence=db)
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 902.0):
            assert not sibling.should_compress(sibling.threshold_tokens + 1)

    def test_committed_fence_keeps_the_probe_claim(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "cli")
        owner = _compressor()
        owner.bind_session_state(session_db=db, session_id="sess-1", persistence=db)
        base = 70_000.0
        with patch("agent.compaction.context_compressor.time.time", return_value=base):
            _trip(owner)
            assert owner.should_compress(owner.threshold_tokens + 1) is False
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 901.0):
            assert owner.should_compress(owner.threshold_tokens + 1) is True
        fence = CompressionCommitFence()
        fence.register_cancelled_recovery_probe_release(owner.release_anti_thrash_recovery_probe)
        assert fence.begin_commit() is True
        fence.release_cancelled_compression_lock()
        assert db.lineage.get_compression_breaker_state("sess-1")["probe_token"]
        fence.finish_commit()

    def test_cancelled_fence_releases_matching_probe_for_immediate_reclaim(self, tmp_path):
        db = storage_handle(tmp_path)
        seed_session(db, "sess-1", "telegram")
        owner = _compressor()
        owner.bind_session_state(db, "sess-1", persistence=db)
        base = 30_000.0
        with patch("agent.compaction.context_compressor.time.time", return_value=base):
            _trip(owner)
            assert owner.should_compress(owner.threshold_tokens + 1) is False
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 901.0):
            assert owner.should_compress(owner.threshold_tokens + 1)
            fence = CompressionCommitFence()
            fence.register_cancelled_recovery_probe_release(owner.release_anti_thrash_recovery_probe)
            assert fence.try_cancel_before_commit() is True
            fence.release_cancelled_compression_lock()

        state = db.lineage.get_compression_breaker_state("sess-1")
        assert state["probe_until"] == 0.0
        assert state["probe_token"] == ""
        assert state["recovery_at"] == base + 901.0

        successor = _compressor()
        successor.bind_session_state(db, "sess-1", persistence=db)
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 902.0):
            assert successor.should_compress(successor.threshold_tokens + 1)

    def test_reclaimed_probe_discards_a_late_summary(self, tmp_path):
        db, agent = _build_agent(tmp_path, "late")
        db.lineage.set_compression_breaker_state("late", ineffective_count=2, fallback_streak=0, recovery_at=1000.0)
        compressor = agent.context_compressor
        compressor.bind_session_state(db, "late", persistence=db)
        compressor.protect_first_n = 3
        compressor.protect_last_n = 5
        compressor._proactive_prune_rearm_tokens = 4321
        before_summary = compressor._previous_summary
        sibling = _compressor()
        messages = [{"role": "user", "content": f"turn {i} with durable detail " * 50} for i in range(40)]
        with patch("agent.compaction.context_compressor.time.time", return_value=1001.0):
            def held_summary(*_args, **_kwargs):
                assert compressor._owns_anti_thrash_probe
                assert db.lineage.release_compression_recovery_probe(
                    "late", probe_token=compressor._anti_thrash_probe_token, now=1001.0,
                )
                sibling.bind_session_state(db, "late", persistence=db)
                assert sibling.should_compress(sibling.threshold_tokens + 1)
                return "summary"

            compressor._generate_summary = held_summary
            returned, _ = compress_context(agent, messages, "sys", approx_tokens=500_000)
            assert sibling._owns_anti_thrash_probe
            assert len(returned) == 40
            assert compressor.compression_count == 0
            assert compressor._previous_summary == before_summary
            assert compressor._proactive_prune_rearm_tokens == 4321
            assert not compressor._last_compression_made_progress
            assert db.lineage.get_compression_breaker_state("late")["probe_token"] == sibling._anti_thrash_probe_token

    def test_compress_context_publishes_probe_release_before_provider_work(self, tmp_path):
        db, agent = _build_agent(tmp_path, "probe-cancel")
        base = 35_000.0
        db.lineage.set_compression_breaker_state(
            "probe-cancel", ineffective_count=2, fallback_streak=0, recovery_at=base,
        )
        agent.context_compressor.bind_session_state(db, "probe-cancel", persistence=db)
        agent.context_compressor.protect_first_n = 3
        agent.context_compressor.protect_last_n = 5
        agent.context_compressor._proactive_prune_rearm_tokens = 4321
        before_summary = agent.context_compressor._previous_summary
        entered, resume = Event(), Event()

        def held_summary(*_args, **_kwargs):
            entered.set()
            assert resume.wait(3.0)
            return "summary"

        agent.context_compressor._generate_summary = held_summary
        fence = CompressionCommitFence()
        messages = [
            {"role": "user", "content": f"historical turn {index} with durable detail " * 50}
            for index in range(40)
        ]
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 901.0), ThreadPoolExecutor(max_workers=1) as pool:
            admission = EngineAdmission(agent.context_compressor, 500_000, overflow=False)
            assert admission() == (True, None)
            assert db.lineage.get_compression_breaker_state("probe-cancel")["probe_token"] == ""
            future = pool.submit(compress_context, agent, messages, "sys", approx_tokens=500_000, commit_fence=fence)
            assert entered.wait(3.0)
            assert fence._cancelled_probe_release is not None
            assert fence.try_cancel_before_commit() is True
            fence.release_cancelled_compression_lock()
            state = db.lineage.get_compression_breaker_state("probe-cancel")
            assert state["probe_until"] == 0.0
            assert state["probe_token"] == ""
            resume.set()
            returned, _ = future.result(timeout=5.0)
        assert returned == messages
        assert agent.context_compressor.compression_count == 0
        assert agent.context_compressor._previous_summary == before_summary
        assert agent.context_compressor._proactive_prune_rearm_tokens == 4321
        fresh = _compressor()
        with patch("agent.compaction.context_compressor.time.time", return_value=base + 902.0):
            fresh.bind_session_state(db, "probe-cancel", persistence=db)
            assert fresh.should_compress(fresh.threshold_tokens + 1) is True

    def test_cancelled_attempt_cannot_release_a_replacement_probe(self, tmp_path):
        sid = "probe-replaced"
        db, agent = _build_agent(tmp_path, sid)
        db.lineage.set_compression_breaker_state(sid, ineffective_count=2, fallback_streak=0, recovery_at=1000.0)
        agent.context_compressor.bind_session_state(db, sid, persistence=db)
        messages = [{"role": "user", "content": "history"}]
        old_entered, old_resume = Event(), Event()
        new_entered, new_resume = Event(), Event()
        old_fence = CompressionCommitFence()

        def old_snapshot():
            old_entered.set()
            assert old_resume.wait(5.0)
            return True

        def new_snapshot():
            new_entered.set()
            assert new_resume.wait(5.0)
            return False

        with patch("agent.compaction.context_compressor.time.time", return_value=1001.0), ThreadPoolExecutor(max_workers=2) as pool:
            old = pool.submit(compress_context, agent, list(messages), "sys", approx_tokens=500_000,
                              commit_fence=old_fence, snapshot_is_current=old_snapshot)
            try:
                assert old_entered.wait(5.0)
                old_token = db.lineage.get_compression_breaker_state(sid)["probe_token"]
                assert old_token
                owner = db.coordination.get_compression_lock_holder(session_id=sid)
                assert owner
                contender, _ = compress_context(agent, list(messages), "sys", approx_tokens=500_000)
                assert contender == messages
                assert agent._compression_skipped_due_to_lock == owner
                assert db.lineage.get_compression_breaker_state(sid)["probe_token"] == old_token
                assert old_fence.try_cancel_before_commit() is True
                old_fence.release_cancelled_compression_lock()
                new = pool.submit(compress_context, agent, list(messages), "sys", approx_tokens=500_000,
                                  snapshot_is_current=new_snapshot)
                assert new_entered.wait(5.0)
                replacement = db.lineage.get_compression_breaker_state(sid)["probe_token"]
                assert replacement and replacement != old_token
                old_resume.set()
                assert old.result(timeout=5.0)[0] == messages
                assert db.lineage.get_compression_breaker_state(sid)["probe_token"] == replacement
            finally:
                old_resume.set()
                new_resume.set()
            assert new.result(timeout=5.0)[0] == messages
        assert db.lineage.get_compression_breaker_state(sid)["probe_token"] == ""

    @pytest.mark.parametrize("abort", ["lock_contention", "unread_rows", "already_cancelled"])
    def test_early_abort_allows_immediate_probe_reclaim(self, tmp_path, abort):
        sid = "probe-contended"
        db, agent = _build_agent(tmp_path, sid)
        db.lineage.set_compression_breaker_state(sid, ineffective_count=2, fallback_streak=0, recovery_at=1000.0)
        agent.context_compressor.bind_session_state(db, sid, persistence=db)
        messages = [{"role": "user", "content": "history"}]
        fence = None
        with patch("agent.compaction.context_compressor.time.time", return_value=1001.0):
            if abort == "lock_contention":
                assert db.coordination.try_acquire_compression_lock(session_id=sid, holder="rival", ttl_seconds=300.0)
            elif abort == "unread_rows":
                compressor = agent.context_compressor
                assert compressor.should_compress(compressor.threshold_tokens + 1)
                agent._compaction_put_off = True
            else:
                compressor = agent.context_compressor
                assert EngineAdmission(compressor, compressor.threshold_tokens + 1, overflow=False)() == (True, None)
                fence = CompressionCommitFence()
                assert fence.try_cancel_before_commit() is True
            returned, _ = compress_context(agent, messages, "sys", approx_tokens=500_000, commit_fence=fence)
            assert returned == messages
            if abort == "lock_contention":
                assert agent._compression_skipped_due_to_lock == "rival"
                assert db.coordination.get_compression_lock_holder(session_id=sid) == "rival"
                db.coordination.release_compression_lock(session_id=sid, holder="rival")
            elif abort == "already_cancelled":
                assert db.lineage.get_compression_breaker_state(sid)["recovery_at"] == 1000.0

            fresh = _compressor()
            fresh.bind_session_state(db, sid, persistence=db)
            assert fresh.should_compress(fresh.threshold_tokens + 1)

    def test_already_cancelled_fence_releases_claimed_probe(self, tmp_path):
        sid = "preclaimed-cancelled"
        db, agent = _build_agent(tmp_path, sid)
        db.lineage.set_compression_breaker_state(sid, ineffective_count=2, fallback_streak=0, recovery_at=1000.0)
        compressor = agent.context_compressor
        compressor.bind_session_state(db, sid, persistence=db)
        messages = [{"role": "user", "content": "history"}]

        with patch("agent.compaction.context_compressor.time.time", return_value=1001.0) as clock:
            assert compressor.should_compress(compressor.threshold_tokens + 1)
            assert db.lineage.get_compression_breaker_state(sid)["probe_token"]
            fence = CompressionCommitFence()
            assert fence.try_cancel_before_commit() is True
            returned, _ = compress_context(agent, messages, "sys", approx_tokens=500_000, commit_fence=fence)
            assert returned == messages

            clock.return_value = 1002.0
            fresh = _compressor()
            fresh.bind_session_state(db, sid, persistence=db)
            assert fresh.should_compress_info(fresh.threshold_tokens + 1) == (True, None)

    def test_transient_probe_validation_failure_releases_claimed_probe(self, tmp_path):
        sid = "probe-validation-failed"
        db, agent = _build_agent(tmp_path, sid)
        db.lineage.set_compression_breaker_state(sid, ineffective_count=2, fallback_streak=0, recovery_at=1000.0)
        compressor = agent.context_compressor
        compressor.bind_session_state(db, sid, persistence=db)
        messages = [{"role": "user", "content": "history"}]
        lineage_type = type(db.lineage)
        validate = lineage_type.validate_compression_recovery_probe
        failed_under_lease = False

        def fail_once_under_lease(lineage, session_id, **kwargs):
            nonlocal failed_under_lease
            if not failed_under_lease and db.coordination.get_compression_lock_holder(session_id=session_id):
                failed_under_lease = True
                raise OSError("transient probe validation failure")
            return validate(lineage, session_id, **kwargs)

        with patch("agent.compaction.context_compressor.time.time", return_value=1001.0) as clock:
            assert compressor.should_compress(compressor.threshold_tokens + 1)
            assert db.lineage.get_compression_breaker_state(sid)["probe_token"]
            with patch.object(lineage_type, "validate_compression_recovery_probe", fail_once_under_lease):
                returned, _ = compress_context(agent, messages, "sys", approx_tokens=500_000)
            assert failed_under_lease
            assert returned == messages
            assert db.coordination.get_compression_lock_holder(session_id=sid) is None

            clock.return_value = 1002.0
            fresh = _compressor()
            fresh.bind_session_state(db, sid, persistence=db)
            assert fresh.should_compress_info(fresh.threshold_tokens + 1) == (True, None)

    @pytest.mark.parametrize("overflow", [False, True])
    def test_pool_saturation_leaves_probe_available(self, tmp_path, overflow):
        sid = "probe-saturated"
        db, agent = _build_agent(tmp_path, sid)
        db.lineage.set_compression_breaker_state(sid, ineffective_count=2, fallback_streak=0, recovery_at=1000.0)
        compressor = agent.context_compressor
        compressor.bind_session_state(db, sid, persistence=db)
        messages = [{"role": "user", "content": "history"}]
        admission = (overflow_latch_admission(compressor) if overflow
                     else EngineAdmission(compressor, compressor.threshold_tokens + 1, overflow=False))

        def forbidden_worker(_fence):
            pytest.fail("saturated pool ran a refused worker")

        with (patch("agent.compaction.context_compressor.time.time", return_value=1001.0),
              patch.object(conversation_compression, "_try_admit_compression_job", return_value=False)):
            assert admission() == (True, None)
            returned, _ = run_compress_context_with_progress_timeout(
                worker=forbidden_worker, messages=messages, system_prompt_fallback="sys",
                idle_timeout_seconds=10.0, total_ceiling_seconds=10.0, on_timeout=lambda *_: None,
            )
            assert returned is messages
            fresh = _compressor()
            fresh.bind_session_state(db, sid, persistence=db)
            assert fresh.should_compress(fresh.threshold_tokens + 1)


def test_recovery_owner_survives_guard_refresh_and_loses_a_replaced_claim(tmp_path):
    from agent.compaction.conversation_compression import _refresh_persisted_compression_guards

    db = storage_handle(tmp_path)
    seed_session(db, "refresh-fixture", "cli")
    owner = _compressor()
    owner.bind_session_state(db, "refresh-fixture", persistence=db)
    with patch("agent.compaction.context_compressor.time.time", return_value=1_000.0):
        _trip(owner)
        assert owner.should_compress(owner.threshold_tokens + 1) is False
    with patch("agent.compaction.context_compressor.time.time", return_value=1_901.0):
        assert owner.should_compress(owner.threshold_tokens + 1)
        sibling = _compressor()
        sibling.bind_session_state(db, "refresh-fixture", persistence=db)
        for include_cooldown in (True, False):
            _refresh_persisted_compression_guards(owner, include_cooldown=include_cooldown)
            assert not owner._automatic_compression_blocked()
            assert not sibling.should_compress(sibling.threshold_tokens + 1)

        state = db.lineage.get_compression_breaker_state("refresh-fixture")
        state["probe_token"] = "replacement-owner"
        db.lineage.set_compression_breaker_state("refresh-fixture", **state)
        _refresh_persisted_compression_guards(owner)
        assert owner._automatic_compression_blocked()
