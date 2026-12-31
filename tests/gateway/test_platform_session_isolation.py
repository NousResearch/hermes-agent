"""``platforms.<name>.extra`` decides who shares a session, for the key and everything that mirrors it."""

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig, load_gateway_config
from gateway.session import SessionSource, SessionStore, build_session_context, session_isolation


def _member(name: str, platform: Platform = Platform.WHATSAPP) -> SessionSource:
    return SessionSource(platform=platform, chat_id="120363000000000000@g.us", chat_type="group",
                         user_id=f"{name}@lid", user_name=name)


@pytest.fixture
def config() -> GatewayConfig:
    """Private per member everywhere, except WhatsApp."""
    return GatewayConfig(group_sessions_per_user=True, platforms={
        Platform.WHATSAPP: PlatformConfig(enabled=True, extra={"group_sessions_per_user": False}),
        Platform.TELEGRAM: PlatformConfig(enabled=True)})


def test_only_the_overriding_platform_shares_its_group_session(config, tmp_path):
    store = SessionStore(tmp_path, config)
    keys = {p: {store._generate_session_key(_member(n, p)) for n in ("alice", "bob")}
            for p in (Platform.WHATSAPP, Platform.TELEGRAM)}
    assert len(keys[Platform.WHATSAPP]) == 1
    assert len(keys[Platform.TELEGRAM]) == 2


def test_prompt_context_agrees_with_the_key(config):
    assert build_session_context(_member("alice"), config).shared_multi_user_session is True
    assert build_session_context(_member("alice", Platform.TELEGRAM), config).shared_multi_user_session is False


def test_a_platform_can_isolate_threads_the_gateway_shares():
    config = GatewayConfig(platforms={
        Platform.SLACK: PlatformConfig(enabled=True, extra={"thread_sessions_per_user": True})})
    assert session_isolation(config, Platform.SLACK)["thread_sessions_per_user"] is True
    assert session_isolation(config, Platform.DISCORD)["thread_sessions_per_user"] is False


@pytest.mark.parametrize("yaml", [
    "whatsapp:\n  enabled: true\n  extra:\n    group_sessions_per_user: false\n",
    "platforms:\n  whatsapp:\n    enabled: true\n    extra:\n      group_sessions_per_user: false\n",
])
def test_the_setting_loads_from_config_yaml(yaml, tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text(yaml, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert session_isolation(load_gateway_config(), Platform.WHATSAPP)["group_sessions_per_user"] is False
