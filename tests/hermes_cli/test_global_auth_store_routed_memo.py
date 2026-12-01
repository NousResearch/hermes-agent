"""The global auth fallback memo under a store that keeps secrets off disk.

The root's auth.json then holds only the store's bootstrap records, which the routed load merges
into the store's view. A change to those local records must reach the next read even when the
store's own view did not move.
"""

from __future__ import annotations

import json
import os

import pytest

import hermes_cli.auth as auth_mod
import hermes_secret_routing as routing
from tests.conformance.secrets.reference_view import MemoryViewProvider


@pytest.fixture
def routed_root(tmp_path, monkeypatch):
    root = tmp_path / "global-hermes"
    root.mkdir()
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    routing.reset_for_tests()
    provider = MemoryViewProvider()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    provider._remote(root)["auth"] = {"openrouter": {"api_key": "store-held"}}
    provider.refresh(root)
    monkeypatch.setattr(auth_mod, "_global_auth_file_path", lambda: root / "auth.json")
    monkeypatch.setattr(auth_mod, "_global_auth_store_cache", None, raising=False)
    yield root
    routing.reset_for_tests()


def _write_bootstrap(root, token, mtime):
    path = root / "auth.json"
    path.write_text(json.dumps({"version": 1, "providers": {"nous": {"access_token": token}}}), encoding="utf-8")
    os.utime(path, (mtime, mtime))


def test_a_rotated_local_bootstrap_record_reaches_the_next_read(routed_root):
    _write_bootstrap(routed_root, "bootstrap-old", 1_800_000_000)
    assert auth_mod._load_global_auth_store()["providers"]["nous"]["access_token"] == "bootstrap-old"
    _write_bootstrap(routed_root, "bootstrap-new", 1_900_000_000)
    store = auth_mod._load_global_auth_store()
    assert store["providers"]["nous"]["access_token"] == "bootstrap-new"
    assert store["providers"]["openrouter"] == {"api_key": "store-held"}


def test_a_removed_local_bootstrap_file_reaches_the_next_read(routed_root):
    _write_bootstrap(routed_root, "bootstrap-old", 1_800_000_000)
    assert "nous" in auth_mod._load_global_auth_store()["providers"]
    (routed_root / "auth.json").unlink()
    assert "nous" not in auth_mod._load_global_auth_store()["providers"]
