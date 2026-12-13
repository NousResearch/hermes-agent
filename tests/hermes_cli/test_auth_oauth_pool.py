"""Behavior of the profile-owned OAuth store available to provider plugins."""

import time

from agent.credential_pool import PooledCredential
from hermes_cli import auth
from hermes_cli.auth_oauth_pool import ProfileOAuthStore


def _sign_in(store, label):
    return store.add(label=label, access_token=f"bearer-{label}", refresh_token=f"refresh-{label}",
                     expires_at_ms=int((time.time() + 600) * 1000))


def test_detach_revokes_the_current_grant_without_touching_other_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    store = ProfileOAuthStore("fixture", "manual:device", "https://provider.test/v1")
    other = ProfileOAuthStore("fixture", "manual:browser", store.base_url)
    pat = PooledCredential(provider="fixture", id="pat", label="API key", auth_type="api_key",
                           priority=0, source="manual", access_token="prior-key")
    auth.write_credential_pool("fixture", [pat.to_dict()])
    row = _sign_in(store, "account")
    _sign_in(other, "different-flow")
    assert store.bearer_row_id("bearer-account", store.base_url) == row.id

    with auth._auth_store_lock():
        data = auth._load_auth_store()
        rows = data["credential_pool"]["fixture"]
        next(item for item in rows if item["id"] == row.id)["refresh_token"] = "rotated-refresh"
        auth._save_auth_store(data)

    assert store.detach(target="account") == ("rotated-refresh",)
    assert store.bearer_row_id("bearer-account", store.base_url) is None
    assert {item["access_token"] for item in auth.read_credential_pool("fixture")} == {
        "prior-key", "bearer-different-flow",
    }


def test_separate_profiles_keep_independent_grants(tmp_path, monkeypatch):
    root = tmp_path / "root"
    monkeypatch.setenv("HERMES_HOME", str(root))
    store = ProfileOAuthStore("fixture", "manual:device", "https://provider.test/v1")
    row = _sign_in(store, "root")
    root_auth = root / "auth.json"

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profile"))
    monkeypatch.setattr(auth, "_global_auth_file_path", lambda: root_auth)
    assert store.bearer_row_id("bearer-root", store.base_url) is None
    assert store.detach() == ()
    _sign_in(store, "profile")
    assert {item["access_token"] for item in auth.read_credential_pool("fixture")} == {"bearer-profile"}
    assert store.detach() == ("refresh-profile",)

    monkeypatch.setenv("HERMES_HOME", str(root))
    assert store.bearer_row_id("bearer-root", store.base_url) == row.id
