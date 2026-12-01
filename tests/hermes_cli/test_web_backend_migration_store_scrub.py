"""The backend-migration routes scrub ``HERMES_DASHBOARD_*`` values from what they return, including a
profile's values that a selected secret store holds off disk (the local file then has none of them)."""

from pathlib import Path

import pytest

import hermes_secret_routing as routing
from tests.conformance.secrets.reference_view import MemoryViewProvider

KEY = "HERMES_DASHBOARD_BASIC_AUTH_PASSWORD"
#: A per-process credential a parent injects: it stays in the local file under any store.
LOCAL_KEY = "HERMES_DASHBOARD_SESSION_TOKEN"


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv(KEY, raising=False)
    monkeypatch.delenv(LOCAL_KEY, raising=False)
    routing.reset_for_tests()
    yield root
    routing.reset_for_tests()


def test_a_store_held_secret_of_another_profile_is_scrubbed(root, monkeypatch):
    provider = MemoryViewProvider()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    from hermes_cli.web_routers.backend_migration import _scrub, _secret_values
    target = root / "profiles" / "ops"
    target.mkdir(parents=True)
    provider.seed_external(target, {KEY: "store-scrub-marker"})
    (target / ".env").write_text(f"{LOCAL_KEY}=local-scrub-marker\n", encoding="utf-8")
    out = _scrub({"log_tail": "error store-scrub-marker local-scrub-marker"}, _secret_values(target))["log_tail"]
    assert "store-scrub-marker" not in out and "local-scrub-marker" not in out


def test_the_local_file_is_still_scrubbed(root):
    """Control: the local store reads the profile's file as main does."""
    from hermes_cli.web_routers.backend_migration import _scrub, _secret_values
    target = root / "profiles" / "ops"
    target.mkdir(parents=True)
    (target / ".env").write_text(f"{KEY}=file-scrub-marker\n", encoding="utf-8")
    out = _scrub({"log_tail": "error file-scrub-marker"}, _secret_values(target))["log_tail"]
    assert "file-scrub-marker" not in out


def test_a_legacy_file_value_is_scrubbed_under_a_store(root, monkeypatch):
    """A log written before the profile switched stores can hold the file's old value: scrub both."""
    provider = MemoryViewProvider()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    from hermes_cli.web_routers.backend_migration import _scrub, _secret_values
    target = root / "profiles" / "ops"
    target.mkdir(parents=True)
    provider.seed_external(target, {KEY: "store-scrub-marker"})
    (target / ".env").write_text(f"{KEY}=legacy-file-scrub-marker\n", encoding="utf-8")
    out = _scrub({"log_tail": "error legacy-file-scrub-marker store-scrub-marker"}, _secret_values(target))["log_tail"]
    assert "legacy-file-scrub-marker" not in out and "store-scrub-marker" not in out


def test_an_unreadable_file_still_scrubs_the_store_value(root, monkeypatch):
    """A legacy .env that is not UTF-8 must not stop the store's value being collected."""
    provider = MemoryViewProvider()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    from hermes_cli.web_routers.backend_migration import _scrub, _secret_values
    target = root / "profiles" / "ops"
    target.mkdir(parents=True)
    provider.seed_external(target, {KEY: "store-scrub-marker"})
    (target / ".env").write_bytes(b"\xff\xfeNOT_UTF8=\xff\n")
    out = _scrub({"log_tail": "error store-scrub-marker"}, _secret_values(target))["log_tail"]
    assert "store-scrub-marker" not in out
