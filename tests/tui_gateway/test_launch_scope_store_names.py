"""The launch scope never serves a store's value from the launch env once the store stopped serving it.

The launch scope drops from the frozen (or live) launch env every name the store ever published
(``routing.published_env_names``: Ben's policy, a store-published name is never a frozen-env
fallback). The names were marked when the load recorded, after its writes, and the scope read them
before copying the env, so a scope built in between served a value the store had already revoked, and
a live scope kept it after the record. The loader now marks a name before it writes the store's value
and the scope copies the env before reading the names.
"""

import os
import threading

import pytest

from agent import secret_scope
from hermes_cli import env_loader
from hermes_secret_port import routing
from tests.conformance.secrets.reference_view import MemoryViewProvider
from tui_gateway import launch_profile_policy

KEY = "ROTATED_API_KEY"


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    managed_dir = tmp_path / "managed"
    managed_dir.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    monkeypatch.setenv(KEY, "unset-by-the-fixture")
    monkeypatch.delenv(KEY)
    from hermes_cli import managed_scope
    monkeypatch.setattr(managed_scope, "get_managed_dir", lambda: managed_dir)
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    yield provider, home, managed_dir
    secret_scope.set_multiplex_active(False)
    routing.reset_for_tests()


def _serve(provider, home, env):
    provider._remote(home)["env"] = dict(env)
    provider._remote(home)["version"] += 1
    provider.refresh(home)


def _direct_load(home):
    env_loader._load_dotenv_with_fallback(home / ".env", override=True)


def _managed_load(managed_dir):
    env_loader._load_dotenv_with_fallback(managed_dir / ".env", override=True, managed=True)


def test_a_launch_scope_built_before_the_stores_load_recorded_never_serves_its_revoked_value(store, monkeypatch):
    provider, home, _managed_dir = store
    _serve(provider, home, {KEY: "v1"})
    sanitize = env_loader._sanitize_loaded_credentials
    holder, wrote, release = [None], threading.Event(), threading.Event()

    def held_before_the_record():
        if threading.current_thread() is holder[0] and not wrote.is_set():
            wrote.set()
            assert release.wait(10)
        sanitize()

    monkeypatch.setattr(env_loader, "_sanitize_loaded_credentials", held_before_the_record)
    holder[0] = threading.Thread(target=lambda: _direct_load(home), daemon=True)
    holder[0].start()
    try:
        assert wrote.wait(10)
        secret_scope.set_multiplex_active(True)
        launch_profile_policy.capture_launch_env()
        _serve(provider, home, {})
        scope = launch_profile_policy.launch_secret_scope(home)
        in_the_window = scope.get(KEY)
    finally:
        release.set()
        holder[0].join(10)
    assert not holder[0].is_alive()
    assert (in_the_window, scope.get(KEY)) == (None, None)


def test_a_shell_value_frozen_before_the_store_published_the_name_is_dropped_once_the_store_revokes_it(
        store, monkeypatch):
    """Compatibility control for the accepted policy (a store-published name is never a frozen-env
    fallback), here where a managed load overtook the store's write before its record."""
    provider, home, managed_dir = store
    monkeypatch.setenv(KEY, "from-the-shell")
    secret_scope.set_multiplex_active(True)
    launch_profile_policy.capture_launch_env()
    _serve(provider, home, {KEY: "from-the-store"})
    sanitize = env_loader._sanitize_loaded_credentials
    overtaken = []

    def managed_overtakes_then_sanitize():
        if not overtaken:
            overtaken.append(True)
            (managed_dir / ".env").write_text(f"{KEY}=from-the-managed-layer\n", encoding="utf-8")
            _managed_load(managed_dir)
        sanitize()

    monkeypatch.setattr(env_loader, "_sanitize_loaded_credentials", managed_overtakes_then_sanitize)
    _direct_load(home)
    monkeypatch.setattr(env_loader, "_sanitize_loaded_credentials", sanitize)
    (managed_dir / ".env").write_text("", encoding="utf-8")
    _managed_load(managed_dir)
    _serve(provider, home, {})
    _direct_load(home)
    assert KEY not in launch_profile_policy._build_launch_secret_scope(home)


def test_a_store_write_landing_while_the_launch_scope_is_built_is_never_served_after_revocation(store, monkeypatch):
    """The store publishes and then revokes a name while the scope is between its two reads of
    process state (the launch env and the store's names)."""
    provider, home, _managed_dir = store
    names = routing.published_env_names

    def store_writes_then_revokes_meanwhile(home_arg):
        seen = names(home_arg)
        _serve(provider, home, {KEY: "v1"})
        _direct_load(home)
        _serve(provider, home, {})
        return seen

    monkeypatch.setattr(routing, "published_env_names", store_writes_then_revokes_meanwhile)
    assert KEY not in launch_profile_policy._build_launch_secret_scope(home)
    assert os.environ.get(KEY) == "v1"  # the store's mirror, until its next reload retires it


def test_a_store_value_is_never_in_the_environment_before_its_name_is_the_stores(store, monkeypatch):
    """A reader that copies the environment and then reads the store's names (the launch scope)
    relies on this: a store value visible in ``os.environ`` is already a published name."""
    provider, home, _managed_dir = store
    _serve(provider, home, {KEY: "v1"})
    mark = routing.mark_store_published
    visible_at_mark = []

    def observing_mark(home_key, name):
        visible_at_mark.append(os.environ.get(name) == "v1")
        mark(home_key, name)

    monkeypatch.setattr(routing, "mark_store_published", observing_mark)
    _direct_load(home)
    assert visible_at_mark == [False]
    assert KEY in routing.published_env_names(home)
