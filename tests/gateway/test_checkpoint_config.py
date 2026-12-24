"""Runtime coverage for gateway filesystem-checkpoint configuration."""
from types import SimpleNamespace

import pytest


def test_gateway_checkpoint_config_reaches_real_agent(tmp_path, monkeypatch):
    """Raw gateway YAML must configure the real agent checkpoint manager."""
    from gateway import run as gateway_run
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    (tmp_path / "config.yaml").write_text(
        """checkpoints:
  enabled: true
  max_snapshots: 11
  max_total_size_mb: 345
  max_file_size_mb: 6
  trust_stat_cache: true
""",
        encoding="utf-8",
    )

    config = gateway_run._load_gateway_config()
    agent = AIAgent(
        model="anthropic/claude-sonnet-4",
        api_key="test",
        base_url="https://openrouter.ai/api/v1",
        provider="openrouter",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=[],
        **gateway_run._checkpoint_agent_kwargs(config),
    )
    try:
        manager = agent._checkpoint_mgr
        assert manager.enabled is True
        assert manager.max_snapshots == 11
        assert manager.max_total_size_mb == 345
        assert manager.max_file_size_mb == 6
        assert manager.trust_stat_cache is True
    finally:
        agent.close()


def test_gateway_checkpoint_stat_cache_is_off_unless_configured():
    """The fast path can miss same-size, mtime-preserving rewrites, so it is opt-in."""
    from gateway import run as gateway_run

    for config in ({"checkpoints": {"enabled": True}}, {"checkpoints": True}, {}):
        assert gateway_run._checkpoint_agent_kwargs(config)["checkpoint_trust_stat_cache"] is False


_STAT_CACHE_VALUES = [(True, True), ("true", True), (False, False), ("false", False), ("off", False),
                      ("nonsense", False), (None, False)]


@pytest.mark.parametrize("value,expected", _STAT_CACHE_VALUES)
def test_quoted_stat_cache_values_mean_what_they_say(monkeypatch, value, expected):
    """``trust_stat_cache: "false"`` is a non-empty string; it must not turn the fast path on."""
    import cli
    from agent.checkpoints.manager import CheckpointManager
    from gateway import run as gateway_run
    from hermes_cli.cli_init_mixin import CLIInitMixin

    section = {"enabled": True, "trust_stat_cache": value}
    assert gateway_run._checkpoint_agent_kwargs(
        {"checkpoints": section})["checkpoint_trust_stat_cache"] is expected
    assert CheckpointManager(enabled=True, trust_stat_cache=value).trust_stat_cache is expected
    monkeypatch.setattr(cli, "CLI_CONFIG", {"checkpoints": section})
    chat = SimpleNamespace()
    CLIInitMixin._init_checkpoints_and_rules(chat, False, False, False)
    assert chat.checkpoint_trust_stat_cache is expected
