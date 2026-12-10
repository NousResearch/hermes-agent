"""Printed reset commands address runtime labels, and corruption has an exit.

Only inert pool collaborators are used; route resolution, persistence, the real
reset handler and gateway sends use their normal implementations.
"""
import json
import shlex
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.fallback.holds import EntryHolds, RouteCooldowns
from persistence_assembly import open_persistence, profile_scope
from tests.gateway.test_durable_primary_cooldown_witness import EPOCH, RESET

pytest_plugins = ["tests.gateway.test_durable_primary_cooldown_witness"]


def inert_pool(monkeypatch):
    pool = Mock()
    pool.reset_statuses.return_value = 0
    monkeypatch.setattr("hermes_cli.auth_commands.load_pool", lambda provider: pool)
    return pool


@pytest.mark.parametrize("legacy", [False, True])
def test_printed_custom_reset_clears_actual_labels_and_reports_count(harness, monkeypatch, capsys, legacy):
    from hermes_cli.auth_commands import auth_reset_command
    from hermes_cli.config import atomic_config_write, get_config_path, load_config
    from hermes_cli.runtime_provider import resolve_runtime_provider

    entry = {"name": "My Proxy", "base_url": "http://inert.invalid/v1",
             "api_key": "fixture-only", "model": "proxy-model", "default_model": "proxy-model"}
    config = load_config()
    config["model"].update({"provider": "my-proxy", "default": "proxy-model"})
    config.update({"custom_providers": [entry]} if legacy else {"providers": {"my-proxy": entry}})
    atomic_config_write(get_config_path(), config)
    runtime = resolve_runtime_provider(requested="my-proxy")
    runner, _, _ = harness.owner()
    owner = RouteCooldowns(runner.persistence, {**runtime, "model": "proxy-model"})
    owner.holds.record(owner.primary, RESET)
    sibling = owner.candidate({"provider": owner.provider, "name": "second", "model": "second"}, 0)
    owner.holds.record(sibling, RESET)
    other = RouteCooldowns(runner.persistence, {"provider": "unrelated", "model": "other"})
    other.holds.record(other.primary, RESET)
    agent = SimpleNamespace(_fallback_chain=[], _cooldown_entry_id=None)
    text = owner.explanation(agent, RESET)
    typed = shlex.split(text.split("Clear now: ", 1)[1])[-1]
    inert_pool(monkeypatch)
    auth_reset_command(SimpleNamespace(provider=typed, target=None))
    assert f"Cleared durable route holds for {typed} in this profile: 2" in capsys.readouterr().out
    assert owner.holds.remaining(owner.primary) == owner.holds.remaining(sibling) == 0
    assert other.holds.remaining(other.primary) == 3600
    auth_reset_command(SimpleNamespace(provider=typed, target=None))
    assert f"Cleared durable route holds for {typed} in this profile: 0" in capsys.readouterr().out


@pytest.mark.parametrize("raw", ["bad-json", "null", '{"version":2,"entries":[],"providers":{},"clears":{}}',
                                 '{"version":99,"entries":{}}'])
def test_corrupt_refusal_names_real_reset_and_next_turn_reaches_primary(harness, monkeypatch, capsys, raw):
    from hermes_cli.auth_commands import auth_reset_command
    from agent.fallback.state import read_state

    h = harness
    runner, _, turn = h.owner()
    runner._refresh_fallback_model = list
    agent, _ = h.resolve(turn)
    owner = agent._route_cooldowns
    owner.holds.record(owner.primary, RESET)  # populate a real cached monotonic hold first
    runner.persistence.state_meta.set("fallback:cooldowns:v1", raw)
    h.primary_ok[0] = True
    refused = agent.run_conversation("hello")
    assert refused.get("failed") and h.calls == []
    assert "hermes auth reset custom" in refused["final_response"]
    inert_pool(monkeypatch)
    auth_reset_command(SimpleNamespace(provider="custom", target=None))
    output = capsys.readouterr().out
    assert "Recovered unreadable durable route timer state" in output and "count unavailable" in output
    entries, providers, clears = read_state(runner.persistence.state_meta.get("fallback:cooldowns:v1"))
    assert entries == providers == {} and "" in clears
    assert owner.holds.remaining(owner.primary) == 0
    _, routes = h.run(agent, message="after explicit reset")
    assert routes == ["primary-model"]


def test_corrupt_recovery_invalidates_all_cached_holds_but_not_other_profiles(harness, monkeypatch, tmp_path):
    from hermes_cli.auth_commands import auth_reset_command

    runner, _, turn = harness.owner()
    agent, _ = harness.resolve(turn)
    owner = agent._route_cooldowns
    other = RouteCooldowns(runner.persistence, {"provider": "other", "model": "other"})
    isolated = open_persistence(profile_scope(home=tmp_path / "other-profile"))
    try:
        separate = RouteCooldowns(isolated, {"provider": "custom", "model": "primary-model"})
        for route in (owner, other, separate):
            route.holds.record(route.primary, RESET)
        runner.persistence.state_meta.set("fallback:cooldowns:v1", "bad-json")
        inert_pool(monkeypatch)
        auth_reset_command(SimpleNamespace(provider="custom", target=None))
        assert owner.holds.remaining(owner.primary) == other.holds.remaining(other.primary) == 0
        assert separate.holds.remaining(separate.primary) == 3600
    finally:
        isolated.close()


def test_corrupt_recovery_cas_retries_without_overwriting_concurrent_valid_state(harness):
    runner, _, _ = harness.owner()
    repo = runner.persistence.state_meta
    repo.set("fallback:cooldowns:v1", "bad-json")
    other = RouteCooldowns(runner.persistence, {"provider": "other", "model": "other"})
    raced = []

    def replace(key, expected, value):
        if not raced:
            raced.append(True)
            valid = {"version": 2, "entries": {other.primary: EPOCH + 7200},
                     "providers": {other.primary: "other"}, "clears": {"": 42}}
            assert repo.replace(key, expected, json.dumps(valid))
        return repo.replace(key, expected, value)

    reset = EntryHolds(SimpleNamespace(get=repo.get, replace=replace))
    assert reset.clear_provider("custom") == 0
    assert raced == [True]
    assert other.holds.remaining(other.primary) == 7200
    assert json.loads(repo.get("fallback:cooldowns:v1"))["clears"][""] == 42
