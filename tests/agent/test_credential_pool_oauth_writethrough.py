"""Regression tests for credential-pool OAuth refresh write-through to root.

Companion to ``tests/hermes_cli/test_xai_oauth_writethrough.py``. That file
covers the *non-pool* xAI refresh path (``_save_xai_oauth_tokens``). These
cover the **credential-pool** refresh path
(``CredentialPool._sync_device_code_entry_to_auth_store``): when a profile
that has no own ``providers.<id>`` block refreshes — via the pool — a rotating
OAuth grant it resolved from the global-root fallback, the rotated chain must
be written back to the global root too. Otherwise root keeps a revoked refresh
token and every other profile reading root's stale grant dies with
``refresh_token_reused`` / ``invalid_grant`` once its access token expires
(issue #48415, the Codex/xAI analog of #43589).

The tests drive the real ``_sync_device_code_entry_to_auth_store`` against
real on-disk auth stores (profile + root under ``tmp_path``) rather than
mocking the save boundary, so they exercise the actual atomic write path.
"""

from dataclasses import replace
import json
import threading
import time

import pytest

from agent.credential_pool import pool as CP
from agent.credential_pool import (
    AUTH_TYPE_OAUTH,
    CredentialPool,
    PooledCredential,
    load_pool,
)
from hermes_cli import auth as A


def _write_store(path, store):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store), encoding="utf-8")


def _read_store(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _entry(provider: str, *, id: str, access_token: str, refresh_token: str):
    return PooledCredential(
        provider=provider,
        id=id,
        label="cred",
        auth_type=AUTH_TYPE_OAUTH,
        priority=0,
        source="device_code",
        access_token=access_token,
        refresh_token=refresh_token,
    )


@pytest.fixture
def profile_and_root(tmp_path, monkeypatch):
    """Wire a profile auth store + a distinct global-root auth store on disk.

    The pytest seat belt in ``_write_through_provider_state_to_global_root``
    only refuses the *real* user's ``$HOME/.hermes/auth.json``; a tmp_path
    root is allowed, so point HOME away from the tmp root to keep the guard
    from tripping on these fixtures.
    """
    profile_path = tmp_path / "profiles" / "work" / "auth.json"
    root_path = tmp_path / "root" / "auth.json"

    monkeypatch.setattr(A, "_auth_file_path", lambda: profile_path)
    monkeypatch.setattr(A, "_global_auth_file_path", lambda: root_path)
    monkeypatch.setenv("HOME", str(tmp_path / "not-the-root"))
    return profile_path, root_path








def test_global_write_through_preserves_concurrent_root_update(
    profile_and_root, monkeypatch
):
    """A stale profile write-through must not erase a concurrent root login."""
    _profile_path, root_path = profile_and_root
    _write_store(
        root_path,
        {
            "version": 1,
            "providers": {
                "xai-oauth": {
                    "tokens": {"access_token": "old-xai", "refresh_token": "old-r"}
                }
            },
            "credential_pool": {
                "anthropic": [{"id": "anthropic-existing"}],
                "openrouter": [{"id": "openrouter-existing"}],
            },
        },
    )

    helper_loaded = threading.Event()
    helper_has_target_lock = threading.Event()
    allow_helper_save = threading.Event()
    writer_started = threading.Event()
    writer_done = threading.Event()
    real_auth_load = A._load_auth_store

    def paused_helper_load(path=None):
        store = real_auth_load(path)
        if threading.current_thread().name == "profile-write-through":
            target_holder = A._auth_lock_holder_for(root_path)
            if getattr(target_holder, "depth", 0) > 0:
                helper_has_target_lock.set()
            helper_loaded.set()
            assert allow_helper_save.wait(timeout=5)
        return store

    monkeypatch.setattr(A, "_load_auth_store", paused_helper_load)
    # The pre-fix implementation imported the loader directly; patch both
    # bindings so reverting the safe helper still exercises the stale ordering.
    monkeypatch.setattr(CP, "_load_auth_store", paused_helper_load)

    def profile_write_through():
        CP._write_through_provider_state_to_global_root(
            "xai-oauth",
            {"tokens": {"access_token": "new-xai", "refresh_token": "new-r"}},
        )

    def concurrent_codex_login():
        writer_started.set()
        with A._auth_store_lock(target_path=root_path):
            store = A._load_auth_store(root_path)
            A._store_provider_state(
                store,
                "openai-codex",
                {"tokens": {"access_token": "codex-a", "refresh_token": "codex-r"}},
                set_active=False,
            )
            pool = store.setdefault("credential_pool", {})
            pool["openai-codex"] = [{"id": "codex-login"}]
            A._save_auth_store(store, target_path=root_path)
        writer_done.set()

    helper = threading.Thread(target=profile_write_through, name="profile-write-through")
    helper.start()
    assert helper_loaded.wait(timeout=5)

    writer = threading.Thread(target=concurrent_codex_login, name="concurrent-login")
    writer.start()
    assert writer_started.wait(timeout=5)
    # A fixed helper already owns the target lock, so the writer will merge
    # after release. A reverted unlocked helper must first let the competing
    # login finish; only then do we release its stale save. This makes the
    # losing pre-fix ordering deterministic rather than scheduler-dependent.
    if not helper_has_target_lock.is_set():
        assert writer_done.wait(timeout=5)
    allow_helper_save.set()
    helper.join(timeout=5)
    writer.join(timeout=5)
    assert not helper.is_alive()
    assert not writer.is_alive()

    root = _read_store(root_path)
    assert root["providers"]["xai-oauth"]["tokens"]["refresh_token"] == "new-r"
    assert root["providers"]["openai-codex"]["tokens"]["refresh_token"] == "codex-r"
    assert root["credential_pool"]["openai-codex"] == [{"id": "codex-login"}]
    assert root["credential_pool"]["anthropic"] == [{"id": "anthropic-existing"}]
    assert root["credential_pool"]["openrouter"] == [{"id": "openrouter-existing"}]


def test_write_through_fires_on_every_refresh_not_just_first(
    profile_and_root, monkeypatch
):
    """Write-through to root must fire on the 2nd, 3rd, … refresh too (#74339).

    The old key-presence check decided write-through on whether the *profile*
    store had ``providers.<id>`` BEFORE the save — a key that
    ``_store_provider_state()`` unconditionally created.  Net effect: first
    refresh → write-through fires; every later refresh → silently disabled
    because the profile now "owned" the block, even though it never
    performed its own OAuth grant.

    The fix skips ``_store_provider_state`` entirely when the grant was
    resolved from root, so the profile never accrues a shadowing key and
    ``_load_provider_state_with_source`` always resolves from root.
    """
    profile_path, root_path = profile_and_root
    _write_store(
        root_path,
        {
            "version": 1,
            "providers": {
                "openai-codex": {
                    "tokens": {"access_token": "root-ac", "refresh_token": "root-rf"}
                }
            },
        },
    )

    provider = "openai-codex"
    # After patching A's module-level attributes, the bare-name imports in
    # credential_pool.py still hold references to the original functions
    # (``from X import Y`` creates a local binding that does not update when
    # ``X.Y`` is reassigned).  Patch CP's bindings separately so the
    # ``_sync_device_code_entry_to_auth_store`` method — whose __globals__
    # are ``agent.credential_pool.pool.__dict__`` — sees the mocked paths.
    monkeypatch.setattr(CP, "_global_auth_file_path", lambda: root_path)
    monkeypatch.setattr(CP, "_same_path", lambda a, b: a == b)
    # Let _write_through_provider_state_to_global_root run for real so it
    # persists the rotated token pair to the root auth.json — the test
    # asserts the on-disk values after each refresh.

    # ---- REFRESH 1 ----
    _write_store(profile_path, {"version": 1})
    entry1 = _entry(
        provider, id="c1", access_token="ac1", refresh_token="rf1"
    )
    pool1 = CredentialPool(provider, [entry1])
    pool1._sync_device_code_entry_to_auth_store(entry1)

    # Verify root was updated with the rotated tokens from refresh 1.
    root_store = _read_store(root_path)
    root_tokens = root_store["providers"]["openai-codex"]["tokens"]
    assert root_tokens["access_token"] == "ac1"
    assert root_tokens["refresh_token"] == "rf1"

    # After refresh 1 the profile should NOT have a providers.openai-codex
    # block (the fix skipped _store_provider_state because the grant came
    # from root).  This prevents the self-sealing that broke refresh 2+.
    profile_store = _read_store(profile_path)
    assert "openai-codex" not in profile_store.get("providers", {}), (
        "profile must NOT accrue a shadowing providers.<id> block when the "
        "grant was resolved from root — that key would disable write-through "
        "on the next refresh (#74339)"
    )

    # ---- REFRESH 2 (same scenario, rotated tokens) ----
    entry2 = _entry(
        provider, id="c2", access_token="ac2", refresh_token="rf2"
    )
    pool2 = CredentialPool(provider, [entry2])
    pool2._sync_device_code_entry_to_auth_store(entry2)

    # Verify root was updated with the rotated tokens from refresh 2.
    # The old key-presence check would have silently skipped this write.
    root_store = _read_store(root_path)
    root_tokens = root_store["providers"]["openai-codex"]["tokens"]
    assert root_tokens["access_token"] == "ac2", (
        "refresh 2: root must carry the rotated token pair. "
        "The old code self-disabled write-through here (#74339)"
    )
    assert root_tokens["refresh_token"] == "rf2"


def test_hermes_pkce_refresh_writes_back_to_singleton(tmp_path, monkeypatch):
    """A successful hermes_pkce refresh must update
    ~/.hermes/.anthropic_oauth.json, or ``_seed_from_singletons()`` on the
    next ``load_pool()`` re-seeds the pre-refresh (already-consumed,
    single-use) token pair over the freshly rotated one.
    """
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr("hermes_cli.auth.is_provider_explicitly_configured", lambda pid: True)

    oauth_file = hermes_home / ".anthropic_oauth.json"
    oauth_file.write_text(
        json.dumps({"accessToken": "sk-ant-oat-rt0", "refreshToken": "rt0", "expiresAt": 0}),
        encoding="utf-8",
    )
    _write_store(hermes_home / "auth.json", {"version": 1, "providers": {}})

    monkeypatch.setattr(
        "agent.anthropic_credentials.refresh_anthropic_oauth_pure",
        lambda refresh_token, use_json=False: {
            "access_token": "sk-ant-oat-rt1",
            "refresh_token": "rt1",
            "expires_at_ms": int(time.time() * 1000) + 3_600_000,
        },
    )
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: None)

    entry = PooledCredential(
        provider="anthropic",
        id="pool-entry",
        label="cred",
        auth_type=AUTH_TYPE_OAUTH,
        priority=0,
        source="hermes_pkce",
        access_token="sk-ant-oat-rt0",
        refresh_token="rt0",
    )
    pool = CredentialPool("anthropic", [entry])
    updated = pool._refresh_entry(entry, force=True)
    assert updated is not None
    assert updated.refresh_token == "rt1"

    on_disk = json.loads(oauth_file.read_text(encoding="utf-8"))
    assert on_disk["refreshToken"] == "rt1", (
        "successful hermes_pkce refresh must write back to "
        "~/.hermes/.anthropic_oauth.json, or _seed_from_singletons() will "
        "revert the pool entry to the pre-refresh (spent) token on next load"
    )

    reloaded = load_pool("anthropic")
    reloaded_entries = [e for e in reloaded.entries() if e.source.endswith("hermes_pkce")]
    assert reloaded_entries, "hermes_pkce entry should still be present after reload"
    assert reloaded_entries[0].refresh_token == "rt1", (
        "regression: fresh load_pool() re-seeded the pre-refresh refresh "
        "token from the stale singleton file, reverting a successful "
        "rotation and orphaning the already-consumed rt0"
    )


def test_manual_hermes_pkce_refresh_does_not_create_duplicate_singleton(
    tmp_path, monkeypatch
):
    """A pool-owned manual:hermes_pkce entry must not create a second source."""
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr("hermes_cli.auth.is_provider_explicitly_configured", lambda pid: True)
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: None)
    monkeypatch.setattr(
        "agent.anthropic_credentials.refresh_anthropic_oauth_pure",
        lambda refresh_token, use_json=False: {
            "access_token": "manual-at-1",
            "refresh_token": "manual-rt-1",
            "expires_at_ms": int(time.time() * 1000) + 3_600_000,
        },
    )
    _write_store(hermes_home / "auth.json", {"version": 1, "providers": {}})

    entry = PooledCredential(
        provider="anthropic",
        id="manual-entry",
        label="cred",
        auth_type=AUTH_TYPE_OAUTH,
        priority=0,
        source="manual:hermes_pkce",
        access_token="manual-at-0",
        refresh_token="manual-rt-0",
        expires_at_ms=0,
    )
    pool = CredentialPool("anthropic", [entry])
    refreshed = pool._refresh_entry(entry, force=True)

    assert refreshed is not None
    assert refreshed.refresh_token == "manual-rt-1"
    oauth_file = hermes_home / ".anthropic_oauth.json"
    assert not oauth_file.exists(), (
        "manual:hermes_pkce is already pool-owned; refreshing it must not "
        "create a second hermes_pkce singleton source"
    )

    reloaded = load_pool("anthropic")
    matching = [e for e in reloaded.entries() if e.id == "manual-entry"]
    assert len(matching) == 1
    assert matching[0].source == "manual:hermes_pkce"
    assert matching[0].refresh_token == "manual-rt-1"


_STALE_CODEX_ERROR = {
    "provider": "openai-codex",
    "code": "refresh_token_reused",
    "message": "Your refresh token has already been used to generate a new access token.",
    "reason": "credential_pool_refresh_failure",
    "relogin_required": True,
    "at": "2026-12-20T00:00:00+00:00",
}


def test_codex_commit_rotation_clears_stale_last_auth_error_on_disk(
    tmp_path, monkeypatch
):
    """A confirmed Codex pool rotation sync-back retires a superseded last_auth_error (#176874)."""
    from hermes_cli.provider_auth_health import evaluate_provider_auth_health

    hermes_home = tmp_path / "hermes"
    auth_path = hermes_home / "auth.json"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    old = PooledCredential(
        provider="openai-codex",
        id="codex-1",
        label="primary",
        auth_type=AUTH_TYPE_OAUTH,
        priority=0,
        source="device_code",
        access_token="dummy-a0",
        refresh_token="dummy-r0",
        last_refresh="2026-12-20T01:00:00+00:00",
    )
    _write_store(
        auth_path,
        {
            "version": 1,
            "active_provider": "openai-codex",
            "providers": {
                "openai-codex": {
                    "tokens": {"access_token": "dummy-a0", "refresh_token": "dummy-r0"},
                    "last_refresh": "2026-12-20T01:00:00+00:00",
                    "last_auth_error": dict(_STALE_CODEX_ERROR),
                }
            },
            "credential_pool": {"openai-codex": [old.to_dict()]},
        },
    )

    updated = replace(
        old,
        access_token="dummy-a1",
        refresh_token="dummy-r1",
        last_refresh="2026-12-26T12:00:00+00:00",
    )
    pool = CredentialPool("openai-codex", [old])
    pool._commit_rotation(old, updated)

    persisted = _read_store(auth_path)["providers"]["openai-codex"]
    assert persisted["tokens"]["access_token"] == "dummy-a1"
    assert persisted["tokens"]["refresh_token"] == "dummy-r1"
    assert persisted["last_refresh"] == "2026-12-26T12:00:00+00:00"
    assert "last_auth_error" not in persisted

    health = evaluate_provider_auth_health("openai-codex", attempt_refresh=False)
    assert health.status == "healthy"


def test_codex_root_writethrough_clears_last_auth_error_only_in_root(
    profile_and_root, monkeypatch
):
    """For a profile borrowing the root Codex grant, cleanup stays in the root store (#176874)."""
    profile_path, root_path = profile_and_root
    _write_store(
        root_path,
        {
            "version": 1,
            "providers": {
                "openai-codex": {
                    "tokens": {"access_token": "root-a0", "refresh_token": "root-r0"},
                    "last_refresh": "2026-12-20T01:00:00+00:00",
                    "last_auth_error": dict(_STALE_CODEX_ERROR),
                }
            },
        },
    )
    _write_store(profile_path, {"version": 1})
    monkeypatch.setattr(CP, "_global_auth_file_path", lambda: root_path)
    monkeypatch.setattr(CP, "_same_path", lambda a, b: a == b)

    updated = PooledCredential(
        provider="openai-codex",
        id="codex-root",
        label="root",
        auth_type=AUTH_TYPE_OAUTH,
        priority=0,
        source="device_code",
        access_token="root-a1",
        refresh_token="root-r1",
        last_refresh="2026-12-26T12:00:00+00:00",
    )
    pool = CredentialPool("openai-codex", [updated])
    assert pool._sync_device_code_entry_to_auth_store(updated, spent="root-r0") is True

    root_codex = _read_store(root_path)["providers"]["openai-codex"]
    assert root_codex["tokens"]["access_token"] == "root-a1"
    assert root_codex["tokens"]["refresh_token"] == "root-r1"
    assert "last_auth_error" not in root_codex
    assert "openai-codex" not in _read_store(profile_path).get("providers", {})


def test_codex_sync_back_preserves_last_auth_error_on_cas_refusal_and_manual_entry(
    tmp_path, monkeypatch
):
    """A compare-and-swap refusal or an independent manual:* row must not clear last_auth_error (#176874)."""
    hermes_home = tmp_path / "hermes"
    auth_path = hermes_home / "auth.json"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    _write_store(
        auth_path,
        {
            "version": 1,
            "providers": {
                "openai-codex": {
                    "tokens": {"access_token": "peer-a", "refresh_token": "peer-r"},
                    "last_refresh": "2026-12-26T13:00:00+00:00",
                    "last_auth_error": dict(_STALE_CODEX_ERROR),
                }
            },
        },
    )

    # 1. CAS refusal: singleton holds a newer peer token, so stale rotation is refused.
    stale_updated = PooledCredential(
        provider="openai-codex",
        id="codex-1",
        label="stale",
        auth_type=AUTH_TYPE_OAUTH,
        priority=0,
        source="device_code",
        access_token="stale-a1",
        refresh_token="stale-r1",
        last_refresh="2026-12-26T12:00:00+00:00",
    )
    pool = CredentialPool("openai-codex", [stale_updated])
    assert pool._sync_device_code_entry_to_auth_store(stale_updated, spent="older-r0") is False
    persisted = _read_store(auth_path)["providers"]["openai-codex"]
    assert persisted["tokens"]["refresh_token"] == "peer-r"
    assert persisted["last_auth_error"] == _STALE_CODEX_ERROR

    # 2. Independent manual:* account rotation must not clear the singleton's error.
    manual_old = PooledCredential(
        provider="openai-codex",
        id="manual-1",
        label="secondary",
        auth_type=AUTH_TYPE_OAUTH,
        priority=1,
        source="manual:device_code",
        access_token="manual-a0",
        refresh_token="manual-r0",
        last_refresh="2026-12-26T12:00:00+00:00",
    )
    manual_updated = replace(
        manual_old,
        access_token="manual-a1",
        refresh_token="manual-r1",
        last_refresh="2026-12-26T14:00:00+00:00",
    )
    manual_pool = CredentialPool("openai-codex", [manual_old])
    manual_pool._commit_rotation(manual_old, manual_updated)
    persisted_after_manual = _read_store(auth_path)["providers"]["openai-codex"]
    assert persisted_after_manual["tokens"]["refresh_token"] == "peer-r"
    assert persisted_after_manual["last_auth_error"] == _STALE_CODEX_ERROR
