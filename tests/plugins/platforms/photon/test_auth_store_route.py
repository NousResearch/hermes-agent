"""Photon's auth.json writer keeps a store-loaded image off disk after the store selection goes local.

Photon writes ``auth.json`` itself under the local store and hands the image to ``_save_auth_store``
under any other. An image it loaded from a store, saved after the selection changed to local, went to
its own file writer and put the store's records on disk; it is now refused, nothing written.
"""

import pytest

import hermes_secret_routing as routing
from tests.conformance.secrets.reference_view import MemoryViewProvider


def test_a_store_image_saved_after_the_selection_went_local_is_refused(tmp_path, monkeypatch):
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
        data = photon_auth._load_auth()
        assert data["providers"]["photon"] == {"access_token": "store-held-photon"}
        monkeypatch.delenv("HERMES_SECRET_STORE")
        routing.reset_for_tests()
        data["providers"]["photon"] = {"access_token": "store-rotated-photon"}
        with pytest.raises(routing.AuthRouteChanged):
            photon_auth._save_auth(data)
        on_disk = (home / "auth.json").read_text(encoding="utf-8") if (home / "auth.json").exists() else ""
        assert "store-" not in on_disk
    finally:
        routing.reset_for_tests()


@pytest.mark.parametrize("file_exists", [True, False], ids=["existing-file", "absent-file"])
def test_a_local_image_saved_after_a_store_was_selected_is_refused(tmp_path, monkeypatch, file_exists):
    """Photon writes the file itself under the local store. An image it loaded there (or the empty one
    for an absent file), saved after a reload selected a store, must not be diffed against the store's
    view: that deletes every record the store holds and Photon's image does not."""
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
        data = photon_auth._load_auth()
        monkeypatch.setenv("HERMES_SECRET_STORE", "memview")
        data.setdefault("providers", {})["photon"] = {"access_token": "local-begun-photon"}
        refused = None
        try:
            photon_auth._save_auth(data)
        except Exception as exc:  # the refusal under test
            refused = exc
        assert provider.remote[provider._key(home)]["auth"] == {"anthropic": {"api_key": "store-only"}}
        assert isinstance(refused, routing.AuthRouteChanged)
    finally:
        routing.reset_for_tests()
