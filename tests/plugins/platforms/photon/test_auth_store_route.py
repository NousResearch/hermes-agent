"""Photon's auth.json writer saves where its image was read.

Photon writes ``auth.json`` itself under the local store and hands the image to ``_save_auth_store``
under any other. A selector change mid-process never moves that save (the process keeps the store it
started with until it restarts): a store image never lands on disk, and a local image is never diffed
against a store's view.
"""

import pytest

from hermes_secret_port import routing
from tests.conformance.secrets.reference_view import MemoryViewProvider


def _started(home):
    """The process started: its dotenv load published the deployment, so its store is fixed now."""
    from hermes_cli.env_loader import load_hermes_dotenv
    load_hermes_dotenv(hermes_home=home, load_external_secrets=False)


def test_a_store_image_saved_after_the_selector_went_local_stays_off_disk(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    provider.write_view(home, auth={"photon": {"access_token": "store-held-photon"}})
    try:
        from plugins.platforms.photon import auth as photon_auth
        _started(home)
        data = photon_auth._load_auth()
        assert data["providers"]["photon"] == {"access_token": "store-held-photon"}
        monkeypatch.delenv("HERMES_SECRET_STORE")  # applies at the next start
        data["providers"]["photon"] = {"access_token": "store-rotated-photon"}
        photon_auth._save_auth(data)
        assert provider.remote[provider._key(home)]["auth"]["photon"] == {"access_token": "store-rotated-photon"}
        on_disk = (home / "auth.json").read_text(encoding="utf-8") if (home / "auth.json").exists() else ""
        assert "store-" not in on_disk
    finally:
        routing.reset_for_tests()


@pytest.mark.parametrize("file_exists", [True, False], ids=["existing-file", "absent-file"])
def test_a_store_selected_after_a_local_load_leaves_photons_save_on_the_file(tmp_path, monkeypatch, file_exists):
    """Photon writes the file itself under the local store. An image it loaded there (or the empty one
    for an absent file), saved after a reload published a store's selector, is never diffed against the
    store's view (that deletes every record the store holds and Photon's image does not): the process
    keeps the local store until it restarts, so the save writes the file."""
    import json
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_SECRET_STORE", raising=False)
    provider = MemoryViewProvider()
    routing.reset_for_tests()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    provider.write_view(home, auth={"anthropic": {"api_key": "store-only"}})
    if file_exists:
        (home / "auth.json").write_text(json.dumps({"providers": {}}), encoding="utf-8")
    try:
        from plugins.platforms.photon import auth as photon_auth
        _started(home)
        data = photon_auth._load_auth()
        monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
        data.setdefault("providers", {})["photon"] = {"access_token": "local-begun-photon"}
        photon_auth._save_auth(data)
        assert provider.remote[provider._key(home)]["auth"] == {"anthropic": {"api_key": "store-only"}}
        saved = json.loads((home / "auth.json").read_text(encoding="utf-8"))
        assert saved["providers"]["photon"] == {"access_token": "local-begun-photon"}
    finally:
        routing.reset_for_tests()


UNUSABLE = {"malformed": "{not json", "non-object": "[1, 2]"}


@pytest.fixture
def local_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_SECRET_STORE", raising=False)
    for name in ("PHOTON_PROJECT_ID", "PHOTON_PROJECT_SECRET", "PHOTON_DASHBOARD_PROJECT_ID"):
        monkeypatch.delenv(name, raising=False)
    routing.reset_for_tests()
    yield home
    routing.reset_for_tests()


@pytest.mark.parametrize("content", UNUSABLE.values(), ids=UNUSABLE.keys())
def test_a_status_read_of_an_unusable_file_reads_as_no_sign_in(local_home, content):
    from plugins.platforms.photon import auth as photon_auth
    (local_home / "auth.json").write_text(content, encoding="utf-8")
    assert photon_auth.load_photon_token() is None
    assert photon_auth.load_dashboard_project_id() is None
    assert photon_auth.load_user_numbers() == (None, None)


def test_a_first_sign_in_creates_the_file_under_the_local_store(local_home):
    import json
    from plugins.platforms.photon import auth as photon_auth
    photon_auth.store_photon_token("first-photon")
    on_disk = json.loads((local_home / "auth.json").read_text(encoding="utf-8"))
    assert on_disk["credential_pool"]["photon"][0]["access_token"] == "first-photon"
    assert photon_auth.load_photon_token() == "first-photon"


@pytest.mark.parametrize("content", UNUSABLE.values(), ids=UNUSABLE.keys())
def test_a_sign_in_never_replaces_an_unusable_file(local_home, content):
    from plugins.platforms.photon import auth as photon_auth
    (local_home / "auth.json").write_text(content, encoding="utf-8")
    refused = None
    try:
        photon_auth.store_photon_token("would-replace-the-file")
    except ValueError as exc:  # the refusal under test
        refused = exc
    assert (local_home / "auth.json").read_text(encoding="utf-8") == content
    assert refused is not None


@pytest.mark.parametrize("content", UNUSABLE.values(), ids=UNUSABLE.keys())
def test_an_unusable_local_file_then_a_store_selection_leaves_the_store_whole(local_home, monkeypatch, content):
    """The local file cannot be read; a reload selects a store before the save. The empty image must
    not be diffed against the store's view, which deletes every record the store holds."""
    from plugins.platforms.photon import auth as photon_auth
    provider = MemoryViewProvider()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    provider.write_view(local_home, auth={"anthropic": {"api_key": "store-only"}})
    (local_home / "auth.json").write_text(content, encoding="utf-8")
    loaded = routing.auth_json_for_update

    def load_then_select_the_store(path):
        try:
            return loaded(path)
        finally:
            monkeypatch.setenv("HERMES_SECRET_STORE", "memview")

    monkeypatch.setattr(routing, "auth_json_for_update", load_then_select_the_store)
    refused = None
    try:
        photon_auth.store_photon_token("would-wipe-the-store")
    except ValueError as exc:  # the refusal under test
        refused = exc
    assert provider.remote[provider._key(local_home)]["auth"] == {"anthropic": {"api_key": "store-only"}}
    assert (local_home / "auth.json").read_text(encoding="utf-8") == content
    assert refused is not None


@pytest.mark.parametrize("content", UNUSABLE.values(), ids=UNUSABLE.keys())
def test_clearing_the_token_from_an_unusable_file_refuses_and_leaves_it(local_home, content):
    from plugins.platforms.photon import auth as photon_auth
    (local_home / "auth.json").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        photon_auth.clear_photon_token()
    assert (local_home / "auth.json").read_text(encoding="utf-8") == content


@pytest.fixture
def store_home(local_home, monkeypatch):
    provider = MemoryViewProvider()
    monkeypatch.setitem(routing._PROVIDERS, "memview", provider)
    monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
    return local_home, provider


@pytest.mark.parametrize("content", UNUSABLE.values(), ids=UNUSABLE.keys())
def test_a_sign_in_under_a_selected_store_never_replaces_an_unusable_file(store_home, content):
    """Under a store the file keeps the bootstrap records; the auth loader's tolerant read turned an
    unusable file into an empty store, which the sign-in's save wrote back over the file."""
    from plugins.platforms.photon import auth as photon_auth
    home, provider = store_home
    provider.write_view(home, auth={"anthropic": {"api_key": "store-only"}})
    (home / "auth.json").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        photon_auth.store_photon_token("would-replace-the-file")
    assert (home / "auth.json").read_text(encoding="utf-8") == content
    assert provider.remote[provider._key(home)]["auth"] == {"anthropic": {"api_key": "store-only"}}


@pytest.mark.parametrize("content", UNUSABLE.values(), ids=UNUSABLE.keys())
def test_a_status_read_under_a_selected_store_reads_the_store_past_an_unusable_file(store_home, content):
    from plugins.platforms.photon import auth as photon_auth
    home, _provider = store_home
    photon_auth.store_photon_token("from-the-store")
    (home / "auth.json").write_text(content, encoding="utf-8")
    assert photon_auth.load_photon_token() == "from-the-store"
