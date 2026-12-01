"""The store selector stays in the profile's local ``.env`` under any store.

``HERMES_SECRET_STORE`` is read before any store exists, so it is a bootstrap name for every store,
whether or not the store lists it in ``bootstrap_env_names()`` (the reference store does not).
Writing it into the store left the file selecting the old store at the next start, and a routed read
of the profile ``.env`` dropped it.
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
    (home / ".env").write_text("HERMES_SECRET_STORE=memview\n", encoding="utf-8")
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    yield provider, home
    routing.reset_for_tests()


def test_saving_the_selector_writes_the_local_file_and_not_the_store(store):
    provider, home = store
    from hermes_cli.config import save_env_value
    save_env_value("HERMES_SECRET_STORE", "local")
    assert provider.writes == []
    assert "HERMES_SECRET_STORE=local" in (home / ".env").read_text(encoding="utf-8")


def test_a_routed_read_of_the_profile_env_keeps_the_selector(store):
    _provider, home = store
    assert routing.read_profile_env(home / ".env").get("HERMES_SECRET_STORE") == "memview"


def test_a_selector_entry_in_the_store_is_never_read(store):
    """A store entry named like the selector must not reach the profile view (or, through it,
    os.environ), where it would switch the store for the writes that follow."""
    provider, home = store
    provider.seed_external(home, {"HERMES_SECRET_STORE": "local"})
    provider.refresh(home)
    assert routing.read_profile_env(home / ".env").get("HERMES_SECRET_STORE") == "memview"


def test_a_selector_entry_in_another_letter_case_is_never_read(store):
    """Windows env names ignore case: published, ``hermes_secret_store`` would set the selector."""
    provider, home = store
    provider.seed_external(home, {"hermes_secret_store": "local"})
    provider.refresh(home)
    assert "hermes_secret_store" not in routing.read_profile_env(home / ".env")
