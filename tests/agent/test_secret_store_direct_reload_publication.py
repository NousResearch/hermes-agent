"""Every routed profile ``.env`` load records what it published, whoever made it.

``hermes send`` reloads the profile ``.env`` with the direct dotenv loader. Under a store that keeps
secrets off disk that load put the store's values in ``os.environ`` without recording them as the
store's mirror, so after the store revoked one, ``get_secret``'s process-env fallthrough served it.
The loader now records its routed load itself: the store's names it wrote, ordered by when it wrote
them and tagged with the store it read, so an older load or another store's versions never replace
a newer record.
"""

import os
import threading

import pytest

from hermes_secret_port import routing
from agent import secret_scope
from tests.conformance.secrets.reference_view import MemoryViewProvider

KEY = "ROTATED_API_KEY"
OTHER = "LATER_API_KEY"


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    for name in (KEY, OTHER, "PROJECT_ONLY_API_KEY", "VIEW_STORE_TOKEN"):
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


def _launch_load(home, **kwargs):
    from hermes_cli.env_loader import load_hermes_dotenv
    load_hermes_dotenv(hermes_home=home, load_external_secrets=False, **kwargs)


def _direct_load(home):
    from hermes_cli.env_loader import _load_dotenv_with_fallback
    _load_dotenv_with_fallback(home / ".env", override=True)


def test_a_value_hermes_send_published_is_revoked_like_any_other(store):
    provider, home = store
    _serve(provider, home, {KEY: "v1"})
    _launch_load(home)
    _serve(provider, home, {KEY: "v2"})
    from hermes_cli import send_cmd
    send_cmd._load_hermes_env()
    assert os.environ[KEY] == "v2"
    with secret_scope.set_secret_scope(secret_scope.build_profile_secret_scope(home), profile_home=home):
        _serve(provider, home, {})
        assert secret_scope.get_secret(KEY) is None


def test_a_direct_reload_retires_the_mirror_of_a_revoked_key(store):
    provider, home = store
    _serve(provider, home, {KEY: "v1"})
    _launch_load(home)
    _serve(provider, home, {})
    _direct_load(home)
    assert KEY not in os.environ


def test_a_newly_selected_store_publishes_whatever_its_versions(store, monkeypatch):
    """Snapshot versions are per store: an incoming store's lower version is not an older snapshot."""
    provider, home = store
    for _ in range(20):
        provider.refresh(home)
    _serve(provider, home, {KEY: "outgoing"})
    _launch_load(home)
    incoming = MemoryViewProvider()
    monkeypatch.setitem(routing._PROVIDERS, "memview2", incoming)
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview2")
    _serve(incoming, home, {OTHER: "incoming"})
    _launch_load(home)
    assert os.environ.get(OTHER) == "incoming"
    assert KEY not in os.environ  # the outgoing store's mirror is retired


def test_an_older_load_never_replaces_a_newer_record_even_from_another_store(store, monkeypatch):
    """Two loads of one home, the older one's record arriving last, both writing the same value from
    different stores: the record stays the newer load's, so that store's stale snapshot is refused."""
    provider, home = store
    _serve(provider, home, {KEY: "same", OTHER: "from-the-older-load"})
    incoming = MemoryViewProvider()
    monkeypatch.setitem(routing._PROVIDERS, "memview2", incoming)
    _serve(incoming, home, {KEY: "same", OTHER: "older"})
    stale = incoming.current_snapshot(home)
    _serve(incoming, home, {KEY: "same", OTHER: "newer"})
    from hermes_cli import env_loader
    sanitize = env_loader._sanitize_loaded_credentials
    wrote, release = threading.Event(), threading.Event()

    def held_sanitize():
        if threading.current_thread() is older:
            wrote.set()
            assert release.wait(10)
        sanitize()

    monkeypatch.setattr(env_loader, "_sanitize_loaded_credentials", held_sanitize)
    errors = []

    def older_load():
        try:
            _direct_load(home)
        except BaseException as exc:  # reported below
            errors.append(exc)

    older = threading.Thread(target=older_load, daemon=True)
    older.start()
    try:
        assert wrote.wait(10)
        monkeypatch.setenv("HERMES_SECRET_STORE", "memview2")
        _direct_load(home)
    finally:
        release.set()
        older.join(10)
    assert not errors and not older.is_alive()
    assert os.environ[OTHER] == "newer"
    routing.publish(stale, home=home, loader=lambda: _direct_load(home))
    assert os.environ[OTHER] == "newer"


def test_a_value_replaced_before_its_load_records_is_not_the_stores(store, monkeypatch):
    provider, home = store
    _serve(provider, home, {KEY: "from-the-store"})
    from hermes_cli import env_loader
    sanitize = env_loader._sanitize_loaded_credentials

    def replaced_then_sanitize():
        os.environ[KEY] = "set-by-another-writer"
        sanitize()

    monkeypatch.setattr(env_loader, "_sanitize_loaded_credentials", replaced_then_sanitize)
    _direct_load(home)
    assert routing.published_env_value(home, KEY) is None
    monkeypatch.setattr(env_loader, "_sanitize_loaded_credentials", sanitize)
    _serve(provider, home, {})
    _direct_load(home)
    assert os.environ.get(KEY) == "set-by-another-writer"


def test_project_and_bootstrap_values_are_never_store_publications(store, tmp_path):
    provider, home = store
    _serve(provider, home, {KEY: "from-the-store"})
    (home / ".env").write_text("VIEW_STORE_TOKEN=bootstrap-local\n", encoding="utf-8")
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".env").write_text("PROJECT_ONLY_API_KEY=from-the-project\n", encoding="utf-8")
    _launch_load(home, project_env=checkout / ".env")
    assert os.environ["PROJECT_ONLY_API_KEY"] == "from-the-project"
    assert routing.published_env_names(home) == {KEY}
    with secret_scope.set_secret_scope({}, profile_home=home):
        assert secret_scope.get_secret("PROJECT_ONLY_API_KEY") == "from-the-project"


def test_a_publication_older_than_the_stores_last_still_returns_a_list(store):
    """``load_hermes_dotenv``'s callers iterate what it returns (``run_agent``'s loaded-file log), and a
    snapshot older than the store's last publication is skipped."""
    provider, home = store
    _serve(provider, home, {KEY: "older"})
    older = provider.current_snapshot(home)
    _serve(provider, home, {KEY: "newer"})
    routing.publish(provider.current_snapshot(home), home=home, loader=lambda: _direct_load(home))
    assert routing.publish(older, home=home, loader=lambda: _direct_load(home)) == []
    assert os.environ.get(KEY) == "newer"
