"""Durable timer departures must preserve primary retries and same-entry recovery.

Regression coverage for the independent execution review, using inert SDK I/O
and the real gateway/agent loop. No pool implementation or account state is used.
"""
import json

import pytest

from tests.gateway.test_durable_primary_cooldown_witness import BACKUP, RESET

pytest_plugins = ["tests.gateway.test_durable_primary_cooldown_witness"]


def _no_hold(runner, agent):
    owner = agent._route_cooldowns
    assert owner.holds.remaining(owner.primary) == 0
    raw = runner.persistence.state_meta.get("fallback:cooldowns:v1")
    assert raw is None or json.loads(raw)["entries"] == {}
    assert not getattr(agent, "_rate_limited_until", 0)


@pytest.mark.parametrize("fallback_on", [False, True])
def test_successful_same_entry_recovery_sends_retry_without_hold(harness, monkeypatch, fallback_on):
    from run_agent import AIAgent

    h = harness
    runner, _, turn = h.owner()
    if not fallback_on:
        runner._refresh_fallback_model = list
    rotations = []

    def recover(self, *, status_code=None, has_retried_429=False, **kwargs):
        if status_code == 429 and not rotations:
            rotations.append(status_code)
            h.primary_ok[0] = True
            return True, True
        return False, has_retried_429

    monkeypatch.setattr(AIAgent, "_recover_with_credential_pool", recover)
    agent, _ = h.resolve(turn)
    _, routes = h.run(agent)
    assert rotations == [429]
    assert routes == ["primary-model", "primary-model"]
    _no_hold(runner, agent)
    _, routes = h.run(agent, message="continue")
    assert routes == ["primary-model"]


def test_fallback_off_keeps_ordinary_429_backoff_and_retry(harness, monkeypatch):
    from hermes_cli.config import atomic_config_write, get_config_path, load_config
    from run_agent import AIAgent

    h = harness
    h.reset[0] = None
    h.error_message[0] = "Too many requests; please try again"
    cfg = load_config()
    cfg["api_max_retries"] = 2
    atomic_config_write(get_config_path(), cfg)
    runner, _, turn = h.owner()
    runner._refresh_fallback_model = list
    backoffs = []

    def no_rotation(self, *, has_retried_429=False, **kwargs):
        h.primary_ok[0] = True  # transient limit recovers, without any recovery verdict
        return False, has_retried_429

    def backoff(*args, **kwargs):
        backoffs.append(args[1])

    monkeypatch.setattr(AIAgent, "_recover_with_credential_pool", no_rotation)
    monkeypatch.setattr("agent.turn_api_error.interruptible_backoff_sleep", backoff)
    agent, _ = h.resolve(turn)
    _, routes = h.run(agent)
    assert routes == ["primary-model", "primary-model"]
    assert len(backoffs) == 1 and backoffs[0] > 0
    _no_hold(runner, agent)


@pytest.mark.parametrize("distinct_backup", [False, True])
@pytest.mark.parametrize("held_primary", [False, True])
def test_ambiguity_only_refuses_affected_entries(harness, distinct_backup, held_primary):
    h = harness
    runner, _, turn = h.owner()
    twin = {**BACKUP, "base_url": "http://inert2.invalid/v1"}
    chain = [BACKUP, twin]
    if distinct_backup:
        chain.append({**BACKUP, "model": "distinct-backup"})
    runner._refresh_fallback_model = lambda: chain
    agent, _ = h.resolve(turn)
    owner = agent._route_cooldowns
    h.primary_ok[0] = True
    if held_primary:
        owner.holds.record(owner.primary, RESET)
    result = agent.run_conversation("hello")  # must return, not raise at admission
    routes = [p["model"] for p in h.calls]
    if not held_primary:
        assert not result.get("failed") and routes == ["primary-model"]
    elif distinct_backup:
        assert not result.get("failed") and routes == ["distinct-backup"]
    else:
        assert result.get("failed") and routes == []
        assert "All permitted" in result["final_response"]
    assert "backup-model" not in routes


@pytest.mark.parametrize("fallback_on", [False, True])
def test_corrupt_store_returns_verdict_even_if_fallback_disabled(harness, fallback_on):
    h = harness
    runner, _, turn = h.owner()
    if not fallback_on:
        runner._refresh_fallback_model = list
    h.primary_ok[0] = True
    agent, _ = h.resolve(turn)
    runner.persistence.state_meta.set("fallback:cooldowns:v1", "bad-json")
    result = agent.run_conversation("hello")
    assert result.get("failed") and h.calls == []
    assert "Cooldown state unavailable" in result["final_response"]


def test_declined_same_entry_recovery_retains_hold_on_exhausted_chain(harness, monkeypatch):
    h = harness
    _runner, _, turn = h.owner()
    agent, _ = h.resolve(turn)
    monkeypatch.setattr("agent.route_binding.bind_route_entry", lambda *a, **k: None)
    result = agent.run_conversation("hello")
    assert result.get("failed")
    assert [p["model"] for p in h.calls] == ["primary-model"]
    assert agent._route_cooldowns.holds.remaining(agent._route_cooldowns.primary) == 3600
