"""A live scope installed before its profile was marked to run elsewhere stops reading the store.

``store_serves_home`` is the one decision every store read of a home asks, and building a scope asks it.
A scope already installed kept refreshing from the store after a plugin marked the profile, and served
the store's cached values while the snapshot version had not moved. Once marked, it composes as a fresh
build of that home does (secret sources and managed values; main reads its file as empty), on reads and on the in-place
refresh a cron fire makes, and never asks the store.
"""

from pathlib import Path

import pytest

import hermes_secret_routing as routing
from tests.conformance.secrets.reference_view import MemoryViewProvider


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    home = root / "profiles" / "ops"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    provider.write_view(home, env_set={"STORE_HELD_API_KEY": "from-store"})
    yield provider, root, home
    routing.reset_for_tests()


def test_an_installed_scope_reads_no_store_once_its_home_is_marked(store, monkeypatch):
    provider, root, home = store
    from agent.secret_scope import build_profile_secret_scope
    scope = build_profile_secret_scope(home)
    assert scope.get("STORE_HELD_API_KEY") == "from-store"
    from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere
    mark_profile_run_elsewhere("ops", "sandbox-plugin", root=root)

    def _asked(*_a, **_kw):
        raise AssertionError("the store was asked about a home it no longer serves")

    monkeypatch.setattr(provider, "current_snapshot", _asked)
    from hermes_cli import env_loader
    monkeypatch.setattr(env_loader, "get_secret_source_values", lambda _home: {"SOURCE_HELD_API_KEY": "from-a-source"})
    assert scope.get("STORE_HELD_API_KEY") is None
    assert scope.get("SOURCE_HELD_API_KEY") == "from-a-source"  # what a fresh build of the marked home keeps
    assert dict(scope.copy()) == dict(build_profile_secret_scope(home))


def test_refreshing_an_installed_scope_asks_no_store_once_its_home_is_marked(store, monkeypatch):
    provider, root, home = store
    from agent import secret_scope
    scope = secret_scope.build_profile_secret_scope(home)
    from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere
    mark_profile_run_elsewhere("ops", "sandbox-plugin", root=root)

    def _asked(*_a, **_kw):
        raise AssertionError("the store was asked about a home it no longer serves")

    monkeypatch.setattr(provider, "current_snapshot", _asked)
    with secret_scope.set_secret_scope(scope, profile_home=home):
        assert secret_scope.refresh_installed_secret_scope(home)
        assert secret_scope.get_secret("STORE_HELD_API_KEY") is None


def test_a_scope_rebuilds_when_the_mark_clears_with_the_store_unchanged(store):
    """The backend that ran the home may rotate a local bootstrap credential; the store's version stays."""
    _provider, root, home = store
    (home / ".env").write_text("VIEW_STORE_TOKEN=before-the-mark\n", encoding="utf-8")
    from agent.secret_scope import build_profile_secret_scope
    scope = build_profile_secret_scope(home)
    assert scope.get("VIEW_STORE_TOKEN") == "before-the-mark"
    from hermes_cli.profiles_run_elsewhere import clear_profile_run_elsewhere, mark_profile_run_elsewhere
    mark_profile_run_elsewhere("ops", "sandbox-plugin", root=root)
    assert scope.get("VIEW_STORE_TOKEN") is None
    (home / ".env").write_text("VIEW_STORE_TOKEN=rotated-while-elsewhere\n", encoding="utf-8")
    clear_profile_run_elsewhere("ops", "sandbox-plugin", root=root)
    assert scope.get("VIEW_STORE_TOKEN") == "rotated-while-elsewhere"
    assert scope.get("STORE_HELD_API_KEY") == "from-store"
