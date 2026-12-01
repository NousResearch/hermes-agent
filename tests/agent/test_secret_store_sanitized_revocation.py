"""A revoked store credential leaves ``os.environ`` even when the loader sanitized it.

The launch load strips non-ASCII from credential values it publishes (a zero-width space pasted
from a web page). The store publication recorded the value before that, so after the store revoked
the key, the next load saw an environment value that no longer matched the record and left the
revoked credential loaded.
"""

import os

import pytest

import hermes_secret_routing as routing
from tests.conformance.secrets.reference_view import MemoryViewProvider


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    for name in ("SANITIZED_API_KEY", "PLAIN_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    yield provider, home
    routing.reset_for_tests()


def _serve(provider, home, env):
    provider._remote(home)["env"] = dict(env)
    provider._remote(home)["version"] += 1
    provider.refresh(home)
    from hermes_cli.env_loader import load_hermes_dotenv
    load_hermes_dotenv(hermes_home=home, load_external_secrets=False)


def test_a_revoked_credential_the_loader_sanitized_is_unloaded(store):
    provider, home = store
    _serve(provider, home, {"SANITIZED_API_KEY": "sk-live\u200b", "PLAIN_API_KEY": "sk-plain"})
    assert os.environ["SANITIZED_API_KEY"] == "sk-live"
    assert os.environ["PLAIN_API_KEY"] == "sk-plain"
    _serve(provider, home, {})
    assert "PLAIN_API_KEY" not in os.environ
    assert "SANITIZED_API_KEY" not in os.environ
