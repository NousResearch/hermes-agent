"""Regression tests for DEAD-only credential pools (#134398)."""

from types import SimpleNamespace


class _FakePool:
    def __init__(self, entries, peek_entry=None, available=False):
        self._entries = entries
        self._peek = peek_entry
        self._available = available

    def has_credentials(self):
        return bool(self._entries)

    def has_available(self):
        return self._available

    def peek(self):
        return self._peek

    def entries(self):
        return list(self._entries)

    candidates = entries


def test_dead_only_pool_is_unconfigured_across_status_autodetect_and_picker(monkeypatch):
    """#134398: status, OpenRouter auto-detect, and picker all skip DEAD-only pools while keeping EXHAUSTED eligible."""
    from agent.credential_pool import STATUS_DEAD, STATUS_EXHAUSTED, STATUS_OK
    from hermes_cli.auth import _openrouter_auto_detected, get_api_key_provider_status
    from hermes_cli.model_switch_providers import _credential_pool_is_usable

    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("hermes_cli.config.get_env_value_prefer_dotenv", lambda _k: "")

    def _entry(tok: str, status: str) -> SimpleNamespace:
        return SimpleNamespace(
            access_token=tok, runtime_api_key="", last_status=status,
            expires_at=None, last_error_reason="", auth_type="api_key", refresh_token="",
        )

    dead = _entry("sk-ant-oat01-dead-token", STATUS_DEAD)
    exhausted = _entry("sk-ant-oat01-exhausted-token", STATUS_EXHAUSTED)
    healthy = _entry("sk-ant-oat01-live-token", STATUS_OK)

    # DEAD-only pool: unconfigured everywhere.
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda _p: _FakePool([dead], peek_entry=None, available=False))
    assert get_api_key_provider_status("anthropic")["logged_in"] is False
    assert _openrouter_auto_detected(lambda _k: "") is False
    assert _credential_pool_is_usable("openrouter", for_picker=True) is False
    assert _credential_pool_is_usable("openrouter", for_picker=False) is False

    # DEAD + healthy pool: configured everywhere.
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda _p: _FakePool([dead, healthy], peek_entry=healthy, available=True))
    assert get_api_key_provider_status("anthropic")["logged_in"] is True
    assert _openrouter_auto_detected(lambda _k: "") is True
    assert _credential_pool_is_usable("openrouter", for_picker=True) is True
    assert _credential_pool_is_usable("openrouter", for_picker=False) is True

    # EXHAUSTED-only pool: stays eligible for status, auto-detect, and picker (#40961); unavailable for non-picker.
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda _p: _FakePool([exhausted], peek_entry=None, available=False))
    assert get_api_key_provider_status("anthropic")["logged_in"] is True
    assert _openrouter_auto_detected(lambda _k: "") is True
    assert _credential_pool_is_usable("openrouter", for_picker=True) is True
    assert _credential_pool_is_usable("openrouter", for_picker=False) is False
