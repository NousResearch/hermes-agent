"""An ``auth.json`` update saves where its load read, or not at all.

Under a store that keeps secrets off disk, a profile a plugin runs elsewhere keeps its ``auth.json`` on
the file, and every other profile's records are the store's. A load-modify-save that the marker changes
in between must not switch sides: saving the store's records into the local file would put the store's
credentials on disk, and saving the file's records through the store would overwrite or delete the
store's. Such a save is refused with nothing written. A selector change never moves it: the process
keeps the store it started with until it restarts.
"""

import json
from pathlib import Path

import pytest

from hermes_secret_port import routing
from tests.conformance.secrets.reference_view import MemoryViewProvider


@pytest.fixture
def profile(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    home = root / "profiles" / "ops"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    provider.write_view(home, auth={"openrouter": {"api_key": "store-held"}, "anthropic": {"api_key": "store-only"}})
    provider.writes.clear()
    yield provider, root, home
    routing.reset_for_tests()


def _mark(root, marked):
    from hermes_cli import profiles_run_elsewhere as elsewhere
    (elsewhere.mark_profile_run_elsewhere if marked else elsewhere.clear_profile_run_elsewhere)(
        "ops", "sandbox-plugin", root=root)


def _on_disk(home):
    return (home / "auth.json").read_text(encoding="utf-8") if (home / "auth.json").exists() else ""


def _store_auth(provider, home):
    return provider.remote[provider._key(home)]["auth"]


def _started():
    """The process started: its dotenv load published the deployment, so its store is fixed now."""
    from hermes_cli.env_loader import load_hermes_dotenv
    load_hermes_dotenv(load_external_secrets=False)


def test_a_store_load_marked_mid_update_is_refused(profile):
    provider, root, home = profile
    from hermes_cli import auth
    loaded = auth._load_auth_store(home / "auth.json")
    assert loaded["providers"]["openrouter"] == {"api_key": "store-held"}
    _mark(root, True)
    loaded["providers"]["openrouter"] = {"api_key": "store-rotated"}
    with pytest.raises(routing.AuthRouteChanged):
        auth._save_auth_store(loaded, target_path=home / "auth.json")
    assert "store-" not in _on_disk(home)
    assert provider.writes == []


def test_a_file_load_cleared_mid_update_is_refused(profile):
    provider, root, home = profile
    _mark(root, True)
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {"openrouter": {"api_key": "file-held"}}}),
                                    encoding="utf-8")
    from hermes_cli import auth
    loaded = auth._load_auth_store(home / "auth.json")
    assert loaded["providers"]["openrouter"] == {"api_key": "file-held"}
    _mark(root, False)
    loaded["providers"]["openrouter"] = {"api_key": "file-rotated"}
    with pytest.raises(routing.AuthRouteChanged):
        auth._save_auth_store(loaded, target_path=home / "auth.json")
    assert provider.writes == []
    assert "file-rotated" not in _on_disk(home)


def test_a_store_load_saved_after_the_selector_went_local_saves_through_the_store(profile, monkeypatch):
    provider, _root, home = profile
    from hermes_cli import auth
    _started()
    loaded = auth._load_auth_store(home / "auth.json")
    monkeypatch.delenv("HERMES_SECRET_STORE")  # applies at the next start
    loaded["providers"]["openrouter"] = {"api_key": "store-rotated"}
    auth._save_auth_store(loaded, target_path=home / "auth.json")
    assert _store_auth(provider, home)["openrouter"] == {"api_key": "store-rotated"}
    assert "store-" not in _on_disk(home)


def test_an_outer_store_image_stays_off_disk_after_a_nested_file_update(profile):
    """A nested load-save on the same thread, after a mark, must not change where the outer image goes."""
    _provider, root, home = profile
    from hermes_cli import auth
    outer = auth._load_auth_store(home / "auth.json")
    _mark(root, True)
    inner = auth._load_auth_store(home / "auth.json")
    inner.setdefault("providers", {})["nous"] = {"api_key": "file-side"}
    auth._save_auth_store(inner, target_path=home / "auth.json")
    outer["providers"]["openrouter"] = {"api_key": "store-rotated"}
    with pytest.raises(routing.AuthRouteChanged):
        auth._save_auth_store(outer, target_path=home / "auth.json")
    assert "store-" not in _on_disk(home)
    assert json.loads(_on_disk(home))["providers"]["nous"] == {"api_key": "file-side"}


def test_an_unchanged_route_saves_through_the_store_against_its_own_load(profile):
    """Two images of one home on one thread: each save diffs against its own load."""
    provider, _root, home = profile
    from hermes_cli import auth
    first = auth._load_auth_store(home / "auth.json")
    second = auth._load_auth_store(home / "auth.json")
    second["providers"].pop("anthropic")
    auth._save_auth_store(second, target_path=home / "auth.json")
    first["providers"]["openrouter"] = {"api_key": "store-rotated"}
    auth._save_auth_store(first, target_path=home / "auth.json")
    assert _store_auth(provider, home)["openrouter"] == {"api_key": "store-rotated"}
    assert "anthropic" not in _store_auth(provider, home)
    assert "store-" not in _on_disk(home)


@pytest.fixture
def local_profile(tmp_path, monkeypatch):
    """The local store selected; a store is registered (and holds records) but not yet selected."""
    root = tmp_path / ".hermes"
    home = root / "profiles" / "ops"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("HERMES_SECRET_STORE", raising=False)
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    provider.write_view(home, auth={"anthropic": {"api_key": "store-only"}})
    provider.writes.clear()
    (home / "auth.json").write_text(
        json.dumps({"version": 1, "providers": {"openrouter": {"api_key": "file-held"}}}), encoding="utf-8")
    yield provider, home
    routing.reset_for_tests()


def test_a_store_selected_after_a_local_load_leaves_its_save_on_the_file(local_profile, monkeypatch):
    """A reload publishes HERMES_SECRET_STORE mid-update: the file's image is never diffed against the
    store's view (which deletes the store's own records and writes the file's into it); the process
    keeps the local store until it restarts, so the save writes the file."""
    provider, home = local_profile
    from hermes_cli import auth
    _started()
    loaded = auth._load_auth_store(home / "auth.json")
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    loaded["providers"]["openrouter"] = {"api_key": "file-rotated"}
    auth._save_auth_store(loaded, target_path=home / "auth.json")
    assert _store_auth(provider, home) == {"anthropic": {"api_key": "store-only"}}
    assert provider.writes == []
    assert json.loads(_on_disk(home))["providers"]["openrouter"] == {"api_key": "file-rotated"}


def test_a_local_load_saved_under_the_local_store_still_writes_the_file(local_profile):
    provider, home = local_profile
    from hermes_cli import auth
    loaded = auth._load_auth_store(home / "auth.json")
    loaded["providers"]["openrouter"] = {"api_key": "file-rotated"}
    auth._save_auth_store(loaded, target_path=home / "auth.json")
    assert json.loads(_on_disk(home))["providers"]["openrouter"] == {"api_key": "file-rotated"}
    assert provider.writes == []


def test_a_constructed_store_saves_through_the_selected_store(local_profile, monkeypatch):
    """A restore or merge builds its own dict (no load behind it): it takes the current route."""
    provider, home = local_profile
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    from hermes_cli import auth
    auth._save_auth_store({"version": 1, "providers": {"openrouter": {"api_key": "restored"}}},
                          target_path=home / "auth.json")
    assert _store_auth(provider, home)["openrouter"] == {"api_key": "restored"}


def test_a_loaded_image_copies_pickles_and_serializes_like_the_store(local_profile):
    import copy
    import pickle
    _provider, home = local_profile
    from hermes_cli import auth
    loaded = auth._load_auth_store(home / "auth.json")
    for clone in (copy.copy(loaded), copy.deepcopy(loaded), pickle.loads(pickle.dumps(loaded))):
        assert clone == loaded and clone.loaded_from == loaded.loaded_from
    assert json.loads(json.dumps(loaded)) == dict(loaded)
