"""A platform token written in config.yaml must beat the ambient token env var.

Regression for #160556. One secret store feeding several profiles exports the shared
variable (``TELEGRAM_BOT_TOKEN``) process-wide, so it names whichever profile was loaded
first — usually the main one. A profile that pins its own bot must keep it, whether it
writes the token literally or as a ``${VAR}`` placeholder; a profile that pins nothing must
still be enabled by the env var, which is the only reason the env row exists.
"""
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.config_env import _apply_env_overrides


def _telegram_token(config: GatewayConfig) -> str | None:
    return config.platforms[Platform.TELEGRAM].token


def test_literal_config_token_wins_over_env(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "111:main-bot")
    config = GatewayConfig(platforms={
        Platform.TELEGRAM: PlatformConfig(enabled=True, token="222:fitness-bot"),
    })
    _apply_env_overrides(config)
    assert _telegram_token(config) == "222:fitness-bot"


def test_env_ref_config_token_is_expanded_and_wins_over_env(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "111:main-bot")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN_FITNESS", "222:fitness-bot")
    config = GatewayConfig(platforms={
        Platform.TELEGRAM: PlatformConfig(enabled=True, token="${TELEGRAM_BOT_TOKEN_FITNESS}"),
    })
    _apply_env_overrides(config)
    assert _telegram_token(config) == "222:fitness-bot"


def test_unset_env_ref_stays_literal_and_does_not_borrow_ambient_token(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "111:main-bot")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN_FITNESS", raising=False)
    config = GatewayConfig(platforms={
        Platform.TELEGRAM: PlatformConfig(enabled=True, token="${TELEGRAM_BOT_TOKEN_FITNESS}"),
    })
    _apply_env_overrides(config)
    assert _telegram_token(config) == "${TELEGRAM_BOT_TOKEN_FITNESS}"


def test_env_token_used_when_config_has_none(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "111:main-bot")
    config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)})
    _apply_env_overrides(config)
    assert _telegram_token(config) == "111:main-bot"
