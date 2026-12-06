"""Kanban dispatcher workers back off and retry Sonnet on a 429 instead of falling to the rig
(t_d198fcea / t_9ece9a1a): a worker's own exponential schedule
(``agent/kanban_rate_limit_backoff.py``) rides out the rate limit on the primary, and even when
that schedule is fully exhausted the turn still never switches onto ``fallback_providers`` --
it fails cleanly so the Kanban dispatcher's own rate-limit cooldown/requeue accounting takes
over. Attended (non-worker) callers are unaffected and keep today's eager-fallback behaviour.

Drives the production entry points directly (``route_classified_error`` / ``compute_error_backoff``
/ ``settle_unrecovered_error``) against a real ``AIAgent`` with one fallback entry standing in for
the rig-backed ``fallback_providers`` entry, same harness as ``test_provider_reset_cooldown.py``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_retry_state import TurnRetryState
from run_agent import AIAgent


def _agent_with_one_fallback():
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key", provider="openrouter", base_url="https://openrouter.ai/api/v1",
            model="claude-sonnet-5-5", quiet_mode=True, skip_context_files=True, skip_memory=True,
            fallback_model=[{"provider": "local", "model": "Local-Qwen3.8-27B-Abliterated"}],
        )
    agent.client = None
    return agent


def _fallback_client():
    client = SimpleNamespace(base_url="http://127.0.0.1:8080/v1", api_key="local-key")
    client.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda *a, **k: None))
    return client


def _sonnet_429() -> Exception:
    err = Exception("Error code: 429 - {'error': {'type': 'rate_limit_error', 'message': 'rate limited'}}")
    err.status_code = 429
    return err


def _classified_rate_limit(err):
    return classify_api_error(err, provider="openrouter", model="claude-sonnet-5-5")


def _route(agent, classified, api_error, *, retry_count, max_retries=3):
    from agent.turn_recovery import route_classified_error
    return route_classified_error(
        agent, api_error, classified, TurnRetryState(), error_msg="rate limited",
        error_context={}, recovered_with_pool=False, base_url=agent.base_url, model=agent.model,
        messages=[], api_messages=[], system_message=None, active_system_prompt=None,
        conversation_history=[], retry_count=retry_count, max_retries=max_retries,
        compression_attempts=0, max_compression_attempts=3, api_call_count=retry_count,
        effective_task_id=None,
    )


class TestKanbanWorkerBacksOffInsteadOfRig:
    @pytest.fixture(autouse=True)
    def _fallback_client_patch(self):
        with patch("agent.auxiliary_client.resolve_provider_client",
                   return_value=(_fallback_client(), "Local-Qwen3.8-27B-Abliterated")):
            yield

    @pytest.mark.real_retry_backoff  # asserts the actual jittered wait, not tests/agent/conftest's 0.0 fast-path
    def test_kanban_worker_429_stays_on_sonnet_with_its_own_backoff_schedule(self, monkeypatch):
        """First 429 inside a worker's retry budget: stays on the primary (no fallback call,
        model unchanged) and the NEXT wait follows the kanban schedule (~30s, not the generic
        2s-base jittered backoff), ready to succeed on Sonnet once the limit clears."""
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_9ece9a1a")
        agent = _agent_with_one_fallback()
        err = _sonnet_429()
        classified = _classified_rate_limit(err)

        verdict = _route(agent, classified, err, retry_count=1, max_retries=3)

        assert verdict.action == "fallthrough"
        assert verdict.is_kanban_worker_rate_limited is True
        assert agent.model == "claude-sonnet-5-5"  # never switched to the rig fallback
        assert agent._fallback_activated is False
        # The ceiling was raised to fit the worker's longer schedule -- plain 3 would starve it.
        assert verdict.max_retries > 3

        from agent.turn_recovery import compute_error_backoff
        agent._client_log_context = lambda: ""
        agent._buffer_diagnostic_status = lambda *a, **k: None
        agent._emit_diagnostic_status = lambda *a, **k: None
        agent._emit_diagnostic_wait = lambda *a, **k: None
        wait = compute_error_backoff(
            agent, err, retry_count=1, max_retries=verdict.max_retries, is_rate_limited=True,
            is_zai_coding_overload=False, base_url=agent.base_url, model=agent.model,
            is_kanban_worker_rate_limited=True,
        )
        assert 30.0 <= wait <= 36.0  # 30s base + up to 20% jitter, not the generic 2-60s range

    def test_attended_caller_keeps_eager_fallback_unaffected(self, monkeypatch):
        """Guard rail: with no HERMES_KANBAN_TASK the same 429 still switches onto
        fallback_providers immediately, same as main today."""
        monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
        agent = _agent_with_one_fallback()
        err = _sonnet_429()
        classified = _classified_rate_limit(err)
        agent._buffer_diagnostic_status = lambda *a, **k: None

        verdict = _route(agent, classified, err, retry_count=1, max_retries=3)

        assert verdict.action == "break"
        assert verdict.is_kanban_worker_rate_limited is False
        assert agent.model == "Local-Qwen3.8-27B-Abliterated"
        assert agent._fallback_activated is True

    def test_kanban_worker_ceiling_exhausted_fails_cleanly_without_ever_calling_the_rig(self, monkeypatch):
        """Every retry inside the worker's raised ceiling stays on Sonnet; once the ceiling is
        spent the turn ends in a clean terminal failure -- fallback_providers (the rig) is never
        touched, not even as a last resort. The dispatcher's own cooldown/requeue picks it up
        from there."""
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_9ece9a1a")
        agent = _agent_with_one_fallback()
        err = _sonnet_429()
        classified = _classified_rate_limit(err)

        # Discover the raised ceiling the same way the production path does.
        ceiling_verdict = _route(agent, classified, err, retry_count=1, max_retries=3)
        ceiling = ceiling_verdict.max_retries
        assert ceiling > 3

        # Exhaust every attempt: at every retry count up to and including the ceiling, the
        # worker is still told to fall through (stay on Sonnet), never to break into fallback.
        for attempt in range(1, ceiling + 1):
            verdict = _route(agent, classified, err, retry_count=attempt, max_retries=ceiling)
            assert verdict.action == "fallthrough"
            assert agent.model == "claude-sonnet-5-5"
            assert agent._fallback_activated is False

        # At/after the ceiling, settle_unrecovered_error's own max-retries branch must also
        # decline the rig: _try_activate_fallback is the ONLY door to fallback_providers, and
        # switch_deferred_by_reset (agent/fallback_cooldown.py) keeps it closed for a worker
        # regardless of retry_count.
        assert agent._try_activate_fallback(reason=FailoverReason.rate_limit, reset_at=None) is False
        assert agent.model == "claude-sonnet-5-5"
        assert agent._fallback_activated is False


def _quiet(agent):
    agent._client_log_context = lambda: ""
    agent._buffer_diagnostic_status = lambda *a, **k: None
    agent._emit_diagnostic_status = lambda *a, **k: None
    agent._emit_diagnostic_wait = lambda *a, **k: None


class TestWorkerTreatmentIsPlainRateLimitOnly:
    """Spec: only FailoverReason.rate_limit gets the worker backoff/no-fallback treatment."""

    @pytest.mark.parametrize("reason", [FailoverReason.upstream_rate_limit, FailoverReason.billing])
    def test_worker_keeps_pre_existing_fallback_behaviour(self, monkeypatch, reason):
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_9ece9a1a")
        agent = _agent_with_one_fallback()
        from agent.fallback_cooldown import switch_deferred_by_reset
        with patch("hermes_cli.config.load_config", return_value={"fallback": {"min_switch_reset_seconds": 0}}):
            assert switch_deferred_by_reset(agent, reason, None) is False
        with (
            patch("agent.auxiliary_client.resolve_provider_client",
                  return_value=(_fallback_client(), "Local-Qwen3.8-27B-Abliterated")),
            patch("hermes_cli.config.load_config", return_value={"fallback": {"min_switch_reset_seconds": 0}}),
        ):
            assert agent._try_activate_fallback(reason=reason, reset_at=None) is True

    @pytest.mark.parametrize("reason", [FailoverReason.upstream_rate_limit, FailoverReason.billing])
    def test_worker_route_does_not_get_worker_flag_or_raised_ceiling(self, monkeypatch, reason):
        monkeypatch.setenv("HERMES_KANBAN_TASK", "t_9ece9a1a")
        agent = _agent_with_one_fallback()
        err = _sonnet_429()
        classified = classify_api_error(err, provider="openrouter", model="claude-sonnet-5-5")
        classified.reason = reason
        with (
            patch("agent.auxiliary_client.resolve_provider_client",
                  return_value=(_fallback_client(), "Local-Qwen3.8-27B-Abliterated")),
            patch("hermes_cli.config.load_config", return_value={"fallback": {"min_switch_reset_seconds": 0}}),
        ):
            agent._buffer_diagnostic_status = lambda *a, **k: None
            verdict = _route(agent, classified, err, retry_count=1, max_retries=3)
        assert verdict.is_kanban_worker_rate_limited is False
        assert verdict.max_retries <= 3


@pytest.mark.real_retry_backoff
def test_worker_retry_after_30_still_follows_schedule_and_fits_ceiling(monkeypatch):
    from agent.kanban_rate_limit_backoff import kanban_rate_limit_retry_ceiling, kanban_rate_limit_wait_seconds
    from agent.turn_recovery import compute_error_backoff
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_9ece9a1a")
    agent = _agent_with_one_fallback()
    _quiet(agent)
    err = _sonnet_429()
    err.response = SimpleNamespace(headers={"retry-after": "30"}, status_code=429)
    ceiling = kanban_rate_limit_retry_ceiling()
    waits = [
        compute_error_backoff(
            agent, err, retry_count=a, max_retries=ceiling, is_rate_limited=True,
            is_zai_coding_overload=False, base_url=agent.base_url, model=agent.model,
            is_kanban_worker_rate_limited=True,
        )
        for a in range(1, ceiling + 1)
    ]
    sched = [kanban_rate_limit_wait_seconds(a) for a in range(1, ceiling + 1)]
    assert all(w >= s for w, s in zip(waits, sched))
    # Deterministic schedule total is 1650s; the schedule adds up to +20% jitter. Before the fix
    # Retry-After: 30 collapsed every wait to 30s (total 240s).
    assert sum(sched) <= sum(waits) <= sum(sched) * 1.2 + 1
