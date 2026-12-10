"""The real operator reset handler clears profile-owned route timers only.

Pool operations are inert public seams; no account or credential implementation
is exercised. Gateway admission and profile persistence are real.
"""
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent.fallback.holds import RouteCooldowns
from persistence_assembly import open_persistence, profile_scope
from tests.gateway.test_durable_primary_cooldown_witness import EPOCH, RESET

pytest_plugins = ["tests.gateway.test_durable_primary_cooldown_witness"]


@pytest.mark.parametrize("reset_at", [RESET, None])
def test_real_reset_handler_clears_held_primary_and_next_turn_sends(harness, monkeypatch, tmp_path, capsys, reset_at):
    from hermes_cli.auth_commands import auth_reset_command
    from hermes_cli.config import atomic_config_write, get_config_path, load_config
    import hermes_time

    cfg = load_config()
    cfg["timezone"] = "Asia/Bangkok"
    atomic_config_write(get_config_path(), cfg)
    hermes_time.reset_cache()
    h = harness
    runner, _, turn = h.owner()
    agent, _ = h.resolve(turn)
    owner = agent._route_cooldowns
    owner.holds.record(owner.primary, reset_at)
    sibling = owner.candidate({"provider": "custom", "name": "second", "model": "sibling"}, 0)
    owner.holds.record(sibling, RESET)
    other = RouteCooldowns(runner.persistence, {"provider": "openrouter", "model": "other"})
    other.holds.record(other.primary, RESET)
    other_store = open_persistence(profile_scope(home=tmp_path / "other-profile"))
    try:
        other_profile = RouteCooldowns(other_store, {"provider": "custom", "model": "primary-model"})
        other_profile.holds.record(other_profile.primary, RESET)
        runner._apply_fallback_chain_to_agent(agent, None)
        h.primary_ok[0] = True
        refused = agent.run_conversation("hello")
        assert refused.get("failed") and h.calls == []
        text = refused["final_response"]
        assert "no fallback configured" in text
        assert "hermes auth reset custom" in text

        until = RESET if reset_at else EPOCH + 300
        from hermes_time import get_timezone
        local = datetime.fromtimestamp(until, tz=get_timezone())
        assert local.strftime("%Y-%m-%d") in text
        assert local.strftime("%H:%M:%S") in text
        assert "(+0700)" in text
        assert str(int(until)) not in text
        fake_pool = Mock()
        fake_pool.reset_statuses.return_value = 2
        monkeypatch.setattr("hermes_cli.auth_commands.load_pool", lambda provider: fake_pool)
        # Supported handler/arguments, under conftest's isolated HERMES_HOME.
        auth_reset_command(SimpleNamespace(provider="custom", target=None))
        fake_pool.reset_statuses.assert_called_once_with()
        fake_pool.reset_status.assert_not_called()
        assert "Cleared durable route holds for custom" in capsys.readouterr().out
        assert owner.holds.remaining(owner.primary) == 0  # cached monotonic hold revoked too
        assert owner.holds.remaining(sibling) == 0
        assert other.holds.remaining(other.primary) == 3600
        assert other_profile.holds.remaining(other_profile.primary) == 3600
        _, routes = h.run(agent, message="try after explicit operator reset")
        assert routes == ["primary-model"]
    finally:
        other_store.close()


def test_reset_handler_removes_durable_provider_entry(harness, monkeypatch):
    from hermes_cli.auth_commands import auth_reset_command

    h = harness
    _runner, _, turn = h.owner()
    agent, _ = h.resolve(turn)
    owner = agent._route_cooldowns
    owner.holds.record(owner.primary, RESET)
    fake_pool = Mock()
    fake_pool.reset_statuses.return_value = 0
    monkeypatch.setattr("hermes_cli.auth_commands.load_pool", lambda provider: fake_pool)
    auth_reset_command(SimpleNamespace(provider="custom", target=None))
    assert owner.holds.remaining(owner.primary) == 0


def test_reset_handler_with_real_empty_profile_pool(harness):
    from hermes_cli.auth_commands import auth_reset_command

    runner, _, _turn = harness.owner()
    owner = RouteCooldowns(runner.persistence, {"provider": "openrouter", "model": "model"})
    owner.holds.record(owner.primary, RESET)
    # No load_pool/normalization stubs: clean runner env + isolated empty profile.
    auth_reset_command(SimpleNamespace(provider="openrouter", target=None))
    assert owner.holds.remaining(owner.primary) == 0


def test_targeted_credential_reset_does_not_clear_entry_level_hold(harness, monkeypatch):
    from hermes_cli.auth_commands import auth_reset_command

    h = harness
    _runner, _, turn = h.owner()
    agent, _ = h.resolve(turn)
    owner = agent._route_cooldowns
    owner.holds.record(owner.primary, RESET)
    fake_pool = Mock()
    row = SimpleNamespace(id="fixture", label="fixture")
    fake_pool.resolve_target.return_value = (1, row, None)
    fake_pool.reset_status.return_value = row
    monkeypatch.setattr("hermes_cli.auth_commands.load_pool", lambda provider: fake_pool)
    auth_reset_command(SimpleNamespace(provider="custom", target="1"))
    fake_pool.reset_status.assert_called_once_with("fixture")
    fake_pool.reset_statuses.assert_not_called()
    assert owner.holds.remaining(owner.primary) == 3600
