"""Removing a secret reaches the store even when this process's view has not seen it yet.

The store's view is a polled snapshot. A removal judged only against it skipped the store write
for a name another writer had set since the last poll, so ``remove_env_value`` left that secret
in the store.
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
    monkeypatch.delenv("ADDED_ELSEWHERE_API_KEY", raising=False)
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    provider.refresh(home)  # this process's snapshot, taken before the other writer
    yield provider, home
    routing.reset_for_tests()


def test_a_removal_deletes_a_name_set_since_the_last_poll(store):
    provider, home = store
    provider.seed_external(home, {"ADDED_ELSEWHERE_API_KEY": "set-by-another-writer"})
    from hermes_cli.config import remove_env_value
    remove_env_value("ADDED_ELSEWHERE_API_KEY")
    assert "ADDED_ELSEWHERE_API_KEY" not in provider.remote[provider._key(home)]["env"]
