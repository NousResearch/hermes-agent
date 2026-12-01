"""A key the store revoked does not come back through ``get_secret``'s process-env fallthrough.

In a single-profile process a scope miss falls through to ``os.environ``, so credentials injected by
the launch environment (systemd, ``op run``) still resolve. The launch load also mirrors the store's
values there. A live scope drops a revoked key at once; the fallthrough then served the stale mirror
until the next reload. A name the store published is the store's: the launch scope already refuses
it from the frozen env (``published_env_names``), and so does the fallthrough.
"""

import os

import pytest

import hermes_secret_routing as routing
from agent import secret_scope
from tests.conformance.secrets.reference_view import MemoryViewProvider


@pytest.fixture
def store(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    for name in ("ROTATED_API_KEY", "LAUNCH_ONLY_API_KEY"):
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


def test_a_revoked_store_key_is_not_served_from_the_process_env(store, monkeypatch):
    provider, home = store
    _serve(provider, home, {"ROTATED_API_KEY": "v1"})
    from hermes_cli.env_loader import load_hermes_dotenv
    load_hermes_dotenv(hermes_home=home, load_external_secrets=False)
    monkeypatch.setenv("LAUNCH_ONLY_API_KEY", "from-systemd")
    with secret_scope.set_secret_scope(secret_scope.build_profile_secret_scope(home), profile_home=home):
        assert secret_scope.get_secret("ROTATED_API_KEY") == "v1"
        _serve(provider, home, {})
        assert secret_scope.get_secret("ROTATED_API_KEY") is None
        assert secret_scope.get_secret("LAUNCH_ONLY_API_KEY") == "from-systemd"  # env-only still resolves


def test_a_project_value_under_a_revoked_name_falls_through_after_the_reload(store, tmp_path, monkeypatch):
    """The reload that drops the store's mirror makes the name another layer's, even with the same bytes."""
    provider, home = store
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".env").write_text("ROTATED_API_KEY=v1\n", encoding="utf-8")
    _serve(provider, home, {"ROTATED_API_KEY": "v1"})
    from hermes_cli.env_loader import load_hermes_dotenv
    load_hermes_dotenv(hermes_home=home, project_env=checkout / ".env", load_external_secrets=False)
    _serve(provider, home, {})
    load_hermes_dotenv(hermes_home=home, project_env=checkout / ".env", load_external_secrets=False)
    assert os.environ["ROTATED_API_KEY"] == "v1"  # the project .env's, as main loads it
    with secret_scope.set_secret_scope(secret_scope.build_profile_secret_scope(home), profile_home=home):
        assert secret_scope.get_secret("ROTATED_API_KEY") == "v1"


def test_a_scope_miss_never_waits_on_a_publication_in_progress(store, monkeypatch):
    """Publication holds its lock across the loader (which takes the config lock); a secret read made
    under the config lock must not wait on it."""
    import threading
    provider, home = store
    _serve(provider, home, {"ROTATED_API_KEY": "v1"})
    monkeypatch.setenv("LAUNCH_ONLY_API_KEY", "from-systemd")
    held, release = threading.Event(), threading.Event()

    def publishing():
        with routing._PUBLISH_LOCK:
            held.set()
            release.wait(10)

    publisher = threading.Thread(target=publishing, daemon=True)
    publisher.start()
    held.wait(5)
    result = []
    try:
        reader = threading.Thread(target=lambda: result.append(_read_missing(home)), daemon=True)
        reader.start()
        reader.join(5)
        assert not reader.is_alive(), "a scope miss waited on the publication lock"
    finally:
        release.set()
        publisher.join(5)
    assert result == ["from-systemd"]


def _read_missing(home):
    with secret_scope.set_secret_scope({}, profile_home=home):
        return secret_scope.get_secret("LAUNCH_ONLY_API_KEY")

