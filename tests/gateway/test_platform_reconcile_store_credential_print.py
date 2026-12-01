"""Platform reconcile notices a platform credential that arrives in a secret store.

The gateway re-runs its plugin recovery for a profile only when that profile's credential layer
changed (``_credential_print``). It digested the local ``.env`` bytes, which a store that keeps
secrets off disk never changes, so a platform configured through the store never got its catalog
plugin installed until a restart.
"""

from pathlib import Path

import pytest

import hermes_secret_routing as routing
from tests.conformance.secrets.reference_view import MemoryViewProvider


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    yield provider, home
    routing.reset_for_tests()


def test_a_store_held_credential_change_changes_the_credential_print(store):
    provider, home = store
    from gateway.run_platform_reconcile import _credential_print
    before = _credential_print(home)
    provider.write_view(home, env_set={"TELEGRAM_BOT_TOKEN": "arrived-in-the-store"})
    assert _credential_print(home) != before


def test_the_local_store_still_digests_the_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_SECRET_STORE", raising=False)
    routing.reset_for_tests()
    from gateway.run_platform_reconcile import _credential_print
    (tmp_path / ".env").write_text("TELEGRAM_BOT_TOKEN=one\n", encoding="utf-8")
    first = _credential_print(tmp_path)
    (tmp_path / ".env").write_text("TELEGRAM_BOT_TOKEN=two\n", encoding="utf-8")
    assert _credential_print(tmp_path) not in ("", first)
