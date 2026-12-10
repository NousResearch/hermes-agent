"""Behaviour contract for ``resolve_provider_secret_chain`` and the Gemini Live key precedence.

A provider with several env aliases must answer from the first alias that resolves in the
profile's env/.env BEFORE the credential pool is consulted, honor per-alias suppression, and
never borrow the launch profile's ``os.environ`` under multiplex.
"""

from types import SimpleNamespace

import pytest

from speech.voice.gemini_live import GEMINI_LIVE_KEY_ENV_VARS, resolve_gemini_live_api_key
from tools.tool_backend_helpers import resolve_provider_secret, resolve_provider_secret_chain

POOL_KEY = "pool-gemini-key"


@pytest.fixture(autouse=True)
def _no_ambient_gemini_keys(monkeypatch):
    for name in GEMINI_LIVE_KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def gemini_pool(monkeypatch):
    """A credential pool that answers for provider ``gemini`` (and nothing else)."""
    pool = SimpleNamespace(
        has_credentials=lambda: True,
        peek=lambda: SimpleNamespace(id="row-1", runtime_api_key=POOL_KEY),
    )
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda key: pool if key == "gemini" else None)


def _write_dotenv(monkeypatch, **values):
    """Put values in the profile ``.env`` only: ``save_env_value`` also publishes to
    ``os.environ``, which is rolled back at teardown and cleared here so the file is the sole source."""
    from hermes_cli.config import save_env_value

    for name, value in values.items():
        monkeypatch.setenv(name, "")
        save_env_value(name, value)
        monkeypatch.delenv(name, raising=False)


def test_no_alias_and_no_pool_resolves_empty():
    assert resolve_gemini_live_api_key() == ""


def test_empty_alias_chain_resolves_empty(monkeypatch):
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda key: None)
    assert resolve_provider_secret_chain((), "gemini") == ""


def test_only_google_api_key_resolves(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-google")
    assert resolve_gemini_live_api_key() == "AIza-google"


def test_gemini_api_key_beats_google_api_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-google")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-gemini")
    assert resolve_gemini_live_api_key() == "AIza-gemini"


def test_gemini_live_api_key_beats_every_other_alias(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-google")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-gemini")
    monkeypatch.setenv("GEMINI_LIVE_API_KEY", "AIza-live")
    assert resolve_gemini_live_api_key() == "AIza-live"


def test_alias_order_holds_across_environ_and_dotenv(monkeypatch):
    _write_dotenv(monkeypatch, GEMINI_API_KEY="AIza-from-dotenv")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-google")
    assert resolve_gemini_live_api_key() == "AIza-from-dotenv"


def test_dotenv_alias_resolves_without_environ(monkeypatch):
    _write_dotenv(monkeypatch, GOOGLE_API_KEY="AIza-dotenv-google")
    assert resolve_gemini_live_api_key() == "AIza-dotenv-google"


def test_pool_answers_only_when_no_env_alias_does(monkeypatch, gemini_pool):
    assert resolve_gemini_live_api_key() == POOL_KEY
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-google")
    assert resolve_gemini_live_api_key() == "AIza-google"


def test_pooled_credential_does_not_shadow_a_later_alias(monkeypatch, gemini_pool):
    """Chaining ``resolve_provider_secret`` per alias would answer GEMINI_API_KEY from the pool
    before GOOGLE_API_KEY was read."""
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-google")
    assert resolve_provider_secret_chain(("GEMINI_API_KEY", "GOOGLE_API_KEY"), "gemini") == "AIza-google"


def test_suppressed_alias_is_skipped_and_the_next_answers(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "AIza-google")
    monkeypatch.setattr(
        "hermes_cli.auth.is_source_suppressed",
        lambda provider, source: (provider, source) == ("gemini", "env:GEMINI_API_KEY"),
    )
    assert resolve_gemini_live_api_key() == "AIza-google"


def test_suppression_is_per_provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-gemini")
    monkeypatch.setattr(
        "hermes_cli.auth.is_source_suppressed",
        lambda provider, source: (provider, source) == ("gemini", "env:GEMINI_API_KEY"),
    )
    assert resolve_provider_secret_chain(("GEMINI_API_KEY",), "gemini") == ""
    assert resolve_provider_secret_chain(("GEMINI_API_KEY",), "other-provider") == "AIza-gemini"


def test_multiplexed_scope_without_gemini_keys_never_borrows_foreign_environ(monkeypatch, gemini_pool):
    from agent import secret_scope as ss

    monkeypatch.setenv("GEMINI_API_KEY", "AIza-foreign-profile")
    monkeypatch.setattr("agent.credential_pool._load_auth_store", lambda: {})
    ss.set_multiplex_active(True)
    token = ss.set_secret_scope({"UNRELATED_TOKEN": "x"})
    try:
        assert resolve_gemini_live_api_key() == ""
    finally:
        ss.reset_secret_scope(token)


def test_multiplexed_scope_answers_from_its_own_mapping(monkeypatch):
    from agent import secret_scope as ss

    monkeypatch.setenv("GEMINI_API_KEY", "AIza-foreign-profile")
    ss.set_multiplex_active(True)
    token = ss.set_secret_scope({"GOOGLE_API_KEY": "AIza-own-profile"})
    try:
        assert resolve_gemini_live_api_key() == "AIza-own-profile"
    finally:
        ss.reset_secret_scope(token)


def test_multiplexed_without_a_bound_scope_resolves_empty(monkeypatch, gemini_pool):
    from agent import secret_scope as ss

    monkeypatch.setenv("GEMINI_API_KEY", "AIza-foreign-profile")
    ss.set_multiplex_active(True)
    assert resolve_gemini_live_api_key() == ""


def test_single_var_resolution_prefers_env_over_pool(monkeypatch, gemini_pool):
    assert resolve_provider_secret("GEMINI_API_KEY", "gemini") == POOL_KEY
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-gemini")
    assert resolve_provider_secret("GEMINI_API_KEY", "gemini") == "AIza-gemini"
    assert resolve_provider_secret("GEMINI_API_KEY", "gemini", config_value="  cfg-key ") == "cfg-key"
