"""Behavior of the profile-owned OAuth store available to provider plugins."""

import multiprocessing
import time
from queue import Empty

import pytest

import providers
from agent.credential_pool import PooledCredential, load_pool
from hermes_cli import auth
from hermes_cli.auth_constants import AuthError
from hermes_cli.auth_oauth_pool import ProfileOAuthStore, UnspentRefreshToken
from hermes_cli.auth_plugin_providers import PLUGIN_MIRRORED_PROVIDERS
from hermes_cli.runtime_provider import resolve_runtime_provider
from providers.base import ProviderProfile


STRICT = ProfileOAuthStore("test-mixed-oauth", "manual:fixture", "https://provider.test/v1")
PAT_URL = "https://provider.test/api"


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


def _register_strict(hook):
    providers.register_provider(ProviderProfile(
        name=STRICT.provider, base_url=PAT_URL, oauth_base_url=STRICT.base_url, env_vars=("TEST_MIXED_OAUTH_API_KEY",),
        single_use_refresh_token=True, strict_refresh_fence=True, refresh_credential=hook,
    ))


def _rotated(_entry=None):
    return {"access_token": "rotated-bearer", "refresh_token": "rotated-refresh",
            "expires_at_ms": int((time.time() + 600) * 1000)}


@pytest.fixture
def strict_profile(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(auth, "_global_auth_file_path", lambda: None)
    yield
    providers._REGISTRY.pop(STRICT.provider, None)
    providers._PROVIDER_LIST_CACHE = None
    auth.PROVIDER_REGISTRY.pop(STRICT.provider, None)
    PLUGIN_MIRRORED_PROVIDERS.discard(STRICT.provider)


def test_unspent_refresh_respects_delay_without_disrupting_the_pat(strict_profile, monkeypatch):
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    posts = []
    pat = PooledCredential(provider=STRICT.provider, id="pat", label="API key", auth_type="api_key",
                           priority=0, source="manual", access_token="prior-key")

    def refresh(entry):
        posts.append(entry.refresh_token)
        with pytest.raises(AuthError, match="unavailable"):
            STRICT.bearer_row_id(entry.access_token, STRICT.base_url)
        if len(posts) == 1:
            raise UnspentRefreshToken(45)
        return _rotated()

    _register_strict(refresh)
    auth.write_credential_pool(STRICT.provider, [pat.to_dict()])
    entry = STRICT.add(label="account", access_token="bearer", refresh_token="refresh",
                       expires_at_ms=int((now + 10) * 1000))
    assert resolve_runtime_provider(requested=STRICT.provider)["api_key"] == "prior-key"

    def rotate():
        return load_pool(STRICT.provider).try_refresh_matching(credential_id=entry.id)

    assert rotate() is None
    assert STRICT.bearer_row_id("bearer", STRICT.base_url) == entry.id
    now += 44
    assert rotate() is None
    with pytest.raises(AuthError, match="unavailable"):
        STRICT.bearer_row_id("bearer", STRICT.base_url)
    now += 1
    assert rotate().access_token == "rotated-bearer"
    assert posts == ["refresh", "refresh"]
    assert resolve_runtime_provider(requested=STRICT.provider)["api_key"] == "prior-key"
    assert resolve_runtime_provider(requested=STRICT.provider, explicit_base_url=STRICT.base_url)["api_key"] == "rotated-bearer"


@pytest.mark.parametrize("failure", ["lost-response", "invalid-reply", "final-write"])
def test_uncertain_refresh_cannot_spend_the_same_grant_again(strict_profile, monkeypatch, failure):
    posts = []
    save = auth._save_auth_store

    def refresh(entry):
        posts.append(entry.refresh_token)
        if failure == "lost-response":
            raise TimeoutError("fixture lost the reply")
        return {} if failure == "invalid-reply" else _rotated()

    def save_unless_rotated(data, **options):
        rows = data["credential_pool"][STRICT.provider]
        if failure == "final-write" and any(row["access_token"] == "rotated-bearer" for row in rows):
            raise OSError("fixture final write failure")
        return save(data, **options)

    _register_strict(refresh)
    entry = _sign_in(STRICT, "account")
    monkeypatch.setattr(auth, "_save_auth_store", save_unless_rotated)
    for _ in range(2):
        assert load_pool(STRICT.provider).try_refresh_matching(credential_id=entry.id) is None
    assert posts == ["refresh-account"]
    assert STRICT.bearer_row_id("bearer-account", STRICT.base_url) is None
    assert STRICT.detach() == (("rotated-refresh" if failure == "final-write" else "refresh-account"),)


def _refresh_worker(entry_id, ready, start, posts, results):
    def refresh(entry):
        posts.put(entry.refresh_token)
        return _rotated()

    _register_strict(refresh)
    pool = load_pool(STRICT.provider)
    ready.put(True)
    if start.wait(8):
        entry = pool.try_refresh_matching(credential_id=entry_id, api_key_hint="bearer-account")
        results.put(entry.access_token if entry else None)


def test_two_processes_use_one_refresh_generation(strict_profile):
    _register_strict(_rotated)
    entry = _sign_in(STRICT, "account")
    ctx = multiprocessing.get_context("spawn")
    ready, posts, results, start = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Event()
    workers = [ctx.Process(target=_refresh_worker, args=(entry.id, ready, start, posts, results)) for _ in range(2)]
    try:
        for worker in workers:
            worker.start()
        assert ready.get(timeout=10) and ready.get(timeout=10)
        start.set()
        assert [results.get(timeout=10) for _ in workers] == ["rotated-bearer", "rotated-bearer"]
        for worker in workers:
            worker.join(timeout=3)
            assert worker.exitcode == 0
        assert posts.get(timeout=3) == "refresh-account"
        with pytest.raises(Empty):
            posts.get_nowait()
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(timeout=3)
