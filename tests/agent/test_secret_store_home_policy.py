"""A selected secret store stands in for the profile ``.env`` layer only where main reads that layer.

A home a plugin runs elsewhere (``hermes_cli.profiles_run_elsewhere``) has no ``.env`` layer on this host
on main: nothing loads, reads or scopes it. The store is not booted, read or published for it either, so
a store outage cannot stop a host command for such a home and its scope stays empty.
"""

from pathlib import Path

import pytest

from hermes_secret_port import routing
from tests.conformance.secrets.reference_view import MemoryViewProvider


@pytest.fixture
def store(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    yield provider, root
    routing.reset_for_tests()


def _marked(root, name="ops"):
    from hermes_cli.profiles_run_elsewhere import mark_profile_run_elsewhere
    home = root / "profiles" / name
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    (home / ".env").write_text("MARKED_KEY=from-file\n", encoding="utf-8")
    mark_profile_run_elsewhere(name, "sandbox-plugin", root=root)
    return home


def _down(*_a, **_kw):
    raise AssertionError("the store was asked about a home it does not serve")


def test_a_marked_home_scope_reads_no_store_view(store, monkeypatch):
    provider, root = store
    home = _marked(root)
    provider.seed_external(home, {"MARKED_KEY": "from-store"})
    for name in ("current_snapshot", "boot", "env_view", "view_version"):
        monkeypatch.setattr(provider, name, _down)
    from agent.secret_scope import build_profile_secret_scope
    from hermes_secret_port.routing import read_profile_env
    assert dict(build_profile_secret_scope(home)) == {}
    assert read_profile_env(home / ".env") == {}


def test_a_marked_home_load_boots_and_publishes_no_store(store, monkeypatch):
    provider, root = store
    home = _marked(root)
    provider.seed_external(home, {"MARKED_KEY": "from-store"})
    monkeypatch.delenv("MARKED_KEY", raising=False)
    for name in ("current_snapshot", "boot"):
        monkeypatch.setattr(provider, name, _down)
    from hermes_cli.env_loader import load_hermes_dotenv
    load_hermes_dotenv(hermes_home=home, load_external_secrets=False)
    import os
    assert "MARKED_KEY" not in os.environ
    assert routing.published_env_names(home) == set()


def test_an_unmarked_sibling_is_still_the_stores(store):
    """Control: the same layout without the marker reads the store's view."""
    provider, root = store
    home = root / "profiles" / "ops"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    provider.seed_external(home, {"MARKED_KEY": "from-store"})
    from agent.secret_scope import build_profile_secret_scope
    assert build_profile_secret_scope(home).get("MARKED_KEY") == "from-store"


def test_a_write_for_a_marked_home_still_reaches_the_store(store):
    """Main's writers still write a marked home's layer; with a store that layer is the store's."""
    provider, root = store
    home = _marked(root)
    from hermes_cli.config import save_env_value
    from hermes_constants import set_hermes_home_override, reset_hermes_home_override
    token = set_hermes_home_override(home)
    try:
        save_env_value("WRITTEN_KEY", "saved-marker")
    finally:
        reset_hermes_home_override(token)
    assert provider.env_view(home).get("WRITTEN_KEY") == "saved-marker"
    assert "saved-marker" not in (home / ".env").read_text(encoding="utf-8")


def _stamps(home):
    """The free-tier inventory stamp and the model-catalog credential fingerprint, taken for *home*."""
    from hermes_cli import free_tier_bootstrap
    from hermes_cli.models import _credential_fingerprint
    from hermes_constants import set_hermes_home_override, reset_hermes_home_override
    token = set_hermes_home_override(home)
    try:
        return free_tier_bootstrap._config_stamp(), _credential_fingerprint("openrouter")
    finally:
        reset_hermes_home_override(token)


def test_cache_stamps_of_a_marked_home_ask_the_store_nothing(store, monkeypatch):
    """The free-tier and model-cache stamps read the store's version only for a home it serves."""
    provider, root = store
    home = _marked(root)
    monkeypatch.setattr(provider, "view_version", _down)
    monkeypatch.setattr(provider, "boot", _down)
    _stamps(home)


def test_cache_stamps_of_an_unmarked_home_follow_the_store_version(store):
    """Control: an unmarked home's stamps change when the store's view does."""
    provider, root = store
    home = root / "profiles" / "ops"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    before = _stamps(home)
    provider.write_view(home, env_set={"STAMP_KEY": "v1"})
    after = _stamps(home)
    assert before[0] != after[0]
    assert before[1] != after[1]


def test_a_marked_home_auth_json_is_its_file(store, monkeypatch):
    """Main reads and writes a marked home's auth.json: so do the auth routes, without the store."""
    import json
    provider, root = store
    home = _marked(root)
    auth_file = home / "auth.json"
    auth_file.write_text(json.dumps({"version": 1, "providers": {"openai-codex": {"token": "from-file"}}}),
                         encoding="utf-8")
    for name in ("current_snapshot", "boot", "auth_view", "view_version", "write_view"):
        monkeypatch.setattr(provider, name, _down)
    from hermes_cli import auth
    store_ = auth._load_auth_store(auth_file)
    assert store_["providers"]["openai-codex"] == {"token": "from-file"}
    store_["providers"]["openai-codex"] = {"token": "saved"}
    auth._save_auth_store(store_, target_path=auth_file)
    assert json.loads(auth_file.read_text(encoding="utf-8"))["providers"]["openai-codex"] == {"token": "saved"}
    assert routing.auth_view_version(auth_file) is None
    assert routing.read_auth_json(auth_file)["providers"]["openai-codex"] == {"token": "saved"}
    with auth._auth_store_lock(target_path=auth_file):
        pass


def test_an_unmarked_home_auth_json_is_the_stores(store):
    """Control: without the marker the same auth routes read the store's records."""
    provider, root = store
    home = root / "profiles" / "ops"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    provider.write_view(home, auth={"openai-codex": {"token": "from-store"}})
    from hermes_cli import auth
    assert auth._load_auth_store(home / "auth.json")["providers"]["openai-codex"] == {"token": "from-store"}
    assert routing.auth_view_version(home / "auth.json") is not None
