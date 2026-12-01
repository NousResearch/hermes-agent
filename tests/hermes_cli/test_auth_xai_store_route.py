"""``has_xai_credentials`` reads the profile's ``auth.json`` through the selected secret store.

Main moved the xAI probe from ``tools/xai_http.py`` into ``hermes_cli/auth_xai.py`` while the store
routing was in review; the routed read moves with it, so a store that keeps the xAI sign-in off disk
still answers the probe, and a stale local file the store no longer serves does not.
"""

import json

import pytest

import hermes_secret_routing as routing
from tests.conformance.secrets.reference_view import MemoryViewProvider

XAI = {"providers": {"xai-oauth": {"tokens": {"access_token": "store-held"}}}}


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    yield provider, home
    routing.reset_for_tests()


def _probe(home):
    from agent import secret_scope
    from hermes_cli.auth_xai import has_xai_credentials
    with secret_scope.set_secret_scope({}, profile_home=home):
        return has_xai_credentials()


def test_a_store_held_xai_sign_in_answers_the_probe(store):
    provider, home = store
    provider.write_view(home, auth=XAI["providers"])
    assert not (home / "auth.json").exists()
    assert _probe(home) is True


def test_a_local_file_the_store_does_not_serve_is_not_a_sign_in(store):
    _provider, home = store
    (home / "auth.json").write_text(json.dumps(XAI), encoding="utf-8")
    assert _probe(home) is False
