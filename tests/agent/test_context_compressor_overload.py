"""Sustained summary-provider overload: the abort budget, its escalation and its resets."""

import pytest

from agent.compaction.context_compressor import ContextCompressor
from tests.fakes.fake_llm_provider import Error, Text
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle


class TestSustainedOverloadEscalation:
    """#123167: a sustained summary-provider overload must not guarantee a session wipe.

    One overload aborts so a retry can still win (#115906). But when every attempt keeps
    aborting, the transcript only grows until the session exits compression_exhausted and
    the gateway auto-resets — total loss, deferred. After 3 consecutive overload aborts the
    overload stops being terminal and compress() commits the deterministic fallback instead
    (the same bounded degrade the repeated-stall ladder takes, #112420).
    """

    def _err(self):
        return Error(
            503,
            "Our servers are currently overloaded. Please try again later.",
        )

    def _compressor(self, fake_llm, **kwargs):
        c = ContextCompressor(
            model="test",
            config_context_length=100_000,
            provider="custom",
            base_url=fake_llm.base_url,
            api_key="sk-fake-test",
            quiet_mode=True,
            protect_first_n=2,
            protect_last_n=2,
            **kwargs,
        )
        c.summary_model = "test/auxiliary"
        return c

    @pytest.mark.parametrize("access_error", [False, True], ids=["overload", "403_overloaded"])
    def test_first_overloads_still_abort_then_third_commits_fallback(self, access_error, fake_llm):
        c = self._compressor(fake_llm, abort_on_summary_failure=False)
        # A stale terminal flag from one earlier network failure (only a success clears it) must
        # not pin the long-lived compressor in abort mode: the latest failure class decides.
        c._last_summary_network_failure = True
        msgs = self._msgs(12)
        err = Error(403, "Error code: 403 - provider overloaded") if access_error else self._err()
        fake_llm.set_aux_responder(lambda _req: err)

        first = c.compress(msgs, current_tokens=999999, force=True)
        second = c.compress(msgs, current_tokens=999999, force=True)
        # First two: preserve the transcript unchanged (#115906 semantics).
        assert first == msgs and second == msgs
        assert c._last_compress_aborted is True
        third = c.compress(msgs, current_tokens=999999, force=True)

        if access_error:
            # An auth/quota error that also says "overloaded" never escalates (#29559).
            assert third == msgs
            assert c._last_compress_aborted is True
            assert c._last_compression_telemetry["failure_class"] == "summary_auth_failure"
            # ...and never bumps the overload budget, so the next real 503 keeps its grace (#115906).
            assert c._consecutive_overload_aborts == 0
            return
        # Third: sustained overload escalates — bounded fallback beats a deferred total wipe.
        assert third != msgs
        assert c._last_compress_aborted is False
        assert c._last_summary_fallback_used is True
        assert c._last_summary_dropped_count > 0
        assert c._last_compression_telemetry["failure_class"] == "summary_overload_degraded"

    def test_a_healthy_summary_restarts_the_overload_budget(self, fake_llm):
        """A summary that lands resets the strikes even when its compaction is later refused, so one
        isolated overload afterwards aborts instead of escalating to the destructive fallback."""
        c = self._compressor(fake_llm, abort_on_summary_failure=False)
        msgs = self._msgs(12)
        fake_llm.set_aux_responder(lambda _req: self._err())
        for _ in range(2):
            assert c.compress(msgs, current_tokens=999999, force=True) == msgs
        assert c._consecutive_overload_aborts == 2

        fake_llm.set_aux_responder(None)
        fake_llm.push_aux(Text("Healthy summary."))
        assert c._generate_summary(msgs[1:6], bypass_cooldown=True)
        assert c._consecutive_overload_aborts == 0

    def test_overload_budget_survives_a_fresh_compressor_bound_to_the_same_session(
        self, tmp_path, fake_llm
    ):
        """Review P1: the N=3 budget must be session-scoped, not object-local.

        The gateway binds a fresh compressor to the existing session on every turn /
        cache eviction, and restart/resume constructs one too. Each of those used to
        restart the budget at zero, so a sustained outage never escalated (#123167;
        same contract as the durable fallback streak, #100185).
        """
        db = storage_handle(tmp_path)
        session_id = "OVERLOAD_FRESH_BIND"
        seed_session(db, session_id, "telegram")
        msgs = self._msgs(12)
        fake_llm.set_aux_responder(lambda _req: self._err())

        first = self._compressor(fake_llm, abort_on_summary_failure=False)
        first.bind_session_state(db, session_id, persistence=db)
        for _ in range(2):  # exactly two aborts — one below the escalation threshold
            assert first.compress(msgs, current_tokens=999999, force=True) == msgs
        assert first._consecutive_overload_aborts == 2
        assert db.lineage.compression_overload_streak(session_id) == 2

        # Fresh agent, same session (eviction / restart / API-server request construction).
        second = self._compressor(fake_llm, abort_on_summary_failure=False)
        second.bind_session_state(db, session_id, persistence=db)
        assert second._consecutive_overload_aborts == 2  # inherited, not restarted
        third = second.compress(msgs, current_tokens=999999, force=True)
        # Third consecutive abort IN THE SESSION escalates even though this object saw one.
        # A fresh object's first overload burns the aux→main one-shot retry, which labels the
        # attempt aux_model_fallback first; the escalated commit must still say what happened.
        assert third != msgs
        assert second._last_summary_fallback_used is True
        assert second._last_summary_overload_degraded is True
        assert second._last_compression_telemetry["failure_class"] == "summary_overload_degraded"
        # The committed degraded fallback settles the budget so recovery gets a fresh run
        # (the boundary caller records the completed compaction, as compress_context does).
        second.record_completed_compaction(used_fallback=True)
        assert db.lineage.compression_overload_streak(session_id) == 0

    def _msgs(self, n=10):
        return [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"}
            for i in range(n)
        ]


class TestServerErrorSummaryAbort:
    """#166401: HTTP 5xx server failures on all summary routes abort preserving history."""

    def _compressor(self, fake_llm):
        c = ContextCompressor(
            model="test/main", provider="custom", base_url=fake_llm.base_url, api_key="sk-fake-test",
            quiet_mode=True, protect_first_n=0, protect_last_n=2, abort_on_summary_failure=False,
            config_context_length=100_000,
        )
        c.summary_model = "test/auxiliary"
        return c

    def _msgs(self, n=12):
        return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(n)]

    def test_http_500_all_routes_aborts_and_preserves_messages(self, fake_llm):
        c, msgs = self._compressor(fake_llm), self._msgs()
        err = Error(500, "Internal Server Error")
        fake_llm.push_aux(err, err)

        result = c.compress(msgs, current_tokens=999999, force=True)
        assert [r["model"] for r in fake_llm.aux_requests()] == ["test/auxiliary", "test/main"]
        assert result == msgs
        assert c._last_summary_server_failure is True and c._last_compress_aborted is True
        assert c._last_summary_fallback_used is False and c._last_summary_dropped_count == 0
        assert (c._last_compression_telemetry or {})["failure_class"] == "summary_server_failure"

        # Cooldown re-entry must keep aborting without issuing another call or dropping history.
        assert c.compress(msgs, current_tokens=999999) == msgs
        assert c._last_compress_aborted is True and c._last_summary_fallback_used is False
        assert len(fake_llm.aux_requests()) == 2

    def test_http_500_on_aux_falls_back_to_main_and_commits(self, fake_llm):
        c, msgs = self._compressor(fake_llm), self._msgs()
        fake_llm.push_aux(Error(500, "Internal Server Error"), Text("main summary"))

        result = c.compress(msgs, current_tokens=999999, force=True)
        assert [r["model"] for r in fake_llm.aux_requests()] == ["test/auxiliary", "test/main"]
        assert result != msgs
        assert c._last_compress_aborted is False and c._last_summary_server_failure is False
        assert c._last_summary_fallback_used is False

    def test_http_500_flag_clears_when_fresh_attempt_hits_502_timeout(self, fake_llm):
        c, msgs = self._compressor(fake_llm), self._msgs()
        err500 = Error(500, "Internal Server Error")
        fake_llm.push_aux(err500, err500, Error(502, "Bad gateway"))

        assert c.compress(msgs, current_tokens=999999, force=True) == msgs
        assert c._last_summary_server_failure is True and c._last_compress_aborted is True

        result = c.compress(msgs, current_tokens=999999, force=True)
        assert result != msgs
        assert c._last_summary_server_failure is False and c._last_compress_aborted is False
        assert c._last_summary_fallback_used is True

    @pytest.mark.parametrize("case", ["fresh", "after_empty_content_abort", "adopted_parent"])
    def test_hard_overflow_defers_instead_of_exhausting_on_summary_server_failure(self, fake_llm, case):
        from types import SimpleNamespace

        from agent.turn_overflow import _Recovery, _recover_context_length
        from agent.turn_retry_state import TurnRetryState

        c, msgs = self._compressor(fake_llm), self._msgs()
        err500 = Error(500, "Internal Server Error")
        if case == "after_empty_content_abort":  # an earlier empty-content abort must not mask this attempt's 500
            fake_llm.push_aux(Text(""), Text(""))
            assert c.compress(msgs, current_tokens=999999, force=True) == msgs
            assert c._last_summary_empty_content_failure is True
        fake_llm.push_aux(err500, err500)

        def _fake_compress_context(m, sys_msg, **kw):
            agent._compression_attempt_id = "overflow-attempt"
            c._compression_telemetry_seed = {"attempt_id": "overflow-attempt"}
            out = c.compress(m, current_tokens=kw.get("approx_tokens"), bypass_cooldown=kw.get("bypass_cooldown", False))
            assert out == m  # aborted; rotation may still hand back a grown durable parent it adopted
            return (adopted if case == "adopted_parent" else m), sys_msg

        adopted, persisted = [*msgs, {"role": "user", "content": "concurrent turn"}], []

        agent = SimpleNamespace(
            model="test/main", provider="custom", base_url=fake_llm.base_url, api_key="sk-fake-test",
            api_mode="chat_completions", tools=None, max_tokens=None, session_id="s-500", log_prefix="",
            context_compressor=c, _compress_context=_fake_compress_context,
            _buffer_vprint=lambda *a, **k: None, _buffer_diagnostic_status=lambda *a, **k: None,
            _flush_status_buffer=lambda: None, _vprint=lambda *a, **k: None, _persist_session=lambda *a: persisted.append(a),
            _interrupt_requested=False, _compression_skipped_due_to_lock=None, _compression_blocked_transient=None,
            _session_db=None,  # an AIAgent's store handle: none here, so the overflow prune has nowhere to archive
        )
        st = _Recovery(
            agent=agent, api_messages=msgs, system_message="sys", active_system_prompt="sys",
            effective_task_id="t", api_call_count=1, max_compression_attempts=3,
            messages=msgs, conversation_history=msgs, approx_tokens=150_000, compression_attempts=0,
        )
        verdict = _recover_context_length(st, TurnRetryState(), "prompt is too long: 150000 tokens")
        telemetry = c._last_compression_telemetry or {}
        assert (telemetry.get("attempt_id"), telemetry.get("failure_class")) == ("overflow-attempt", "summary_server_failure")
        kept = adopted if case == "adopted_parent" else msgs
        assert verdict.action == "return" and verdict.messages is kept and verdict.compression_attempts == 0
        assert persisted == [(kept, kept)]  # adopted rows are already durable: flushed as history, not re-written
        assert verdict.result is not None and verdict.result["compression_deferred"] is True
        assert not verdict.result.get("compression_exhausted") and verdict.result["failed"] is False
        assert "temporarily paused" in verdict.result["final_response"]  # reason="transient_block"
