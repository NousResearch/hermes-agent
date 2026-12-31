"""Tests for the Codex upstream-quota-restored probe and cooldown clearing.

Covers issue #43747 (externally-reset variant): Codex 429s persist a
``last_error_reset_at`` that can be days in the future, but the upstream
window can reopen early (banked reset redeemed, plan upgrade, upstream
reset).  Hermes must detect that and lift the stale local cooldown instead
of refusing requests until re-auth.
"""

import base64
import json
import time
from types import SimpleNamespace

import pytest

import hermes_cli.auth as auth_mod
from hermes_cli import auth_codex
from hermes_cli.auth import (
    AuthError,
    _probe_codex_quota_restored,
    resolve_codex_runtime_credentials,
)


@pytest.fixture(autouse=True)
def _clear_probe_cache():
    auth_mod._codex_quota_probe_cache.clear()
    yield
    auth_mod._codex_quota_probe_cache.clear()


def _jwt(claims: dict) -> str:
    def _part(payload: dict) -> str:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    return f"{_part({'alg': 'none'})}.{_part(claims)}.sig"


class _StubResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx

            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}", request=None, response=self  # type: ignore[arg-type]
            )


class _StubClient:
    def __init__(self, calls, response):
        self._calls = calls
        self._response = response

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get(self, url, headers=None):
        self._calls.append({"url": url, "headers": dict(headers or {})})
        return self._response


def _patch_httpx(monkeypatch, response, calls=None):
    calls = calls if calls is not None else []
    monkeypatch.setattr(
        auth_mod.httpx, "Client", lambda **kwargs: _StubClient(calls, response)
    )
    return calls


def _usage_payload(primary_used: float, secondary_used: float) -> dict:
    return {
        "rate_limit": {
            "primary_window": {"used_percent": primary_used},
            "secondary_window": {"used_percent": secondary_used},
        }
    }


# ---------------------------------------------------------------------------
# _is_codex_rate_limit_shaped
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# _codex_usage_probe_url
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# _probe_codex_quota_restored
# ---------------------------------------------------------------------------




def test_probe_sends_chatgpt_account_id_from_jwt(monkeypatch):
    calls = _patch_httpx(monkeypatch, _StubResponse(200, _usage_payload(0.0, 0.0)))
    token = _jwt(
        {
            "exp": time.time() + 3600,
            "https://api.openai.com/auth": {"chatgpt_account_id": "acct-123"},
        }
    )
    assert _probe_codex_quota_restored(token) is True
    assert calls[0]["headers"].get("ChatGPT-Account-ID") == "acct-123"


def _freeze_monotonic(monkeypatch, now: float) -> None:
    """Pin ``time.monotonic`` as seen by ``hermes_cli.auth_codex`` to a fixed clock."""
    frozen = SimpleNamespace(**{**vars(time), "monotonic": lambda: now})
    monkeypatch.setattr(auth_codex, "time", frozen)


def test_purge_stale_codex_quota_probe_cache_entries():
    cache = auth_mod._codex_quota_probe_cache
    cache.update({"stale": (100.0, True), "fresh": (250.0, False)})

    auth_codex._purge_stale_codex_quota_probe_cache(300.0, 100.0)

    assert cache == {"fresh": (250.0, False)}


def test_probe_lookup_evicts_expired_entries_and_keeps_fresh_verdict_throttled(monkeypatch):
    interval = auth_codex.CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS
    _freeze_monotonic(monkeypatch, 1000.0)
    calls = _patch_httpx(monkeypatch, _StubResponse(200, _usage_payload(0, 0)))
    fresh_token = _jwt({"exp": time.time() + 3600})
    fresh_key = auth_codex._codex_quota_probe_cache_key(fresh_token)
    cache = auth_mod._codex_quota_probe_cache
    # One token exactly at the throttle boundary and one older than it: both are dead
    # to every reader, so the lookup must drop them instead of letting them pile up.
    cache.update({
        fresh_key: (1000.0 - interval + 1.0, False),
        "expired-at-boundary": (1000.0 - interval, True),
        "expired-earlier": (1000.0 - 2 * interval, None),
    })

    assert _probe_codex_quota_restored(fresh_token) is False
    assert not calls
    assert cache == {fresh_key: (1000.0 - interval + 1.0, False)}


def test_live_quota_429_writer_evicts_expired_entries(monkeypatch):
    interval = auth_codex.CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS
    _freeze_monotonic(monkeypatch, 1000.0)
    cache = auth_mod._codex_quota_probe_cache
    cache["expired"] = (1000.0 - interval, True)

    auth_codex._record_codex_quota_exhausted(SimpleNamespace(access_token="tok-live", last_error_code=429))

    assert cache == {auth_codex._codex_quota_probe_cache_key("tok-live"): (1000.0, False)}


def test_mirrored_probe_lookup_evicts_expired_entries(monkeypatch):
    interval = auth_codex.CODEX_QUOTA_PROBE_MIN_INTERVAL_SECONDS
    _freeze_monotonic(monkeypatch, 1000.0)
    cache = auth_mod._codex_quota_probe_cache
    cache["expired"] = (1000.0 - interval, auth_codex._ProbeAuth.DENIED)
    token = _jwt({"exp": time.time() + 3600})
    cache[auth_codex._codex_quota_probe_cache_key(token)] = (999.0, auth_codex._ProbeAuth.DENIED)

    monkeypatch.setattr(auth_codex, "_codex_pool_cooling_rows", list)

    auth_codex._check_codex_mirrored_probe(token)

    assert cache == {auth_codex._codex_quota_probe_cache_key(token): (999.0, auth_codex._ProbeAuth.DENIED)}


# ---------------------------------------------------------------------------
# clear_codex_pool_quota_cooldowns
# ---------------------------------------------------------------------------


def _write_auth_store(hermes_home, payload):
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(json.dumps(payload, indent=2))


# ---------------------------------------------------------------------------
# resolve_codex_runtime_credentials — stale cooldown lifted by live probe
# ---------------------------------------------------------------------------


def _pool_only_rate_limited_store(now=None):
    now = now or time.time()
    return {
        "version": 1,
        "providers": {},
        "credential_pool": {
            "openai-codex": [
                {
                    "id": "cred-quota",
                    "label": "quota-frozen",
                    "auth_type": "oauth",
                    "priority": 0,
                    "source": "device_code",
                    "access_token": "tok-quota",
                    "last_status": "exhausted",
                    "last_status_at": now,
                    "last_error_code": 429,
                    "last_error_reason": "usage_limit_reached",
                    "last_error_message": "The usage limit has been reached",
                    "last_error_reset_at": now + 3 * 24 * 3600,
                }
            ]
        },
    }


def test_resolver_recovers_when_probe_confirms_reset(tmp_path, monkeypatch):
    """The screenshot bug: pool-only cooldown raises `quota exhausted (429);
    retry after Ns` even though the upstream window already reset.  A positive
    probe must clear the cooldown and return the pool credential."""
    hermes_home = tmp_path / "hermes"
    _write_auth_store(hermes_home, _pool_only_rate_limited_store())
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    monkeypatch.setattr(
        auth_mod, "_probe_codex_quota_restored", lambda token, **kw: True
    )
    monkeypatch.setattr(
        auth_codex, "_probe_codex_quota_restored", lambda token, **kw: True
    )

    resolved = resolve_codex_runtime_credentials()
    assert resolved["api_key"] == "tok-quota"
    assert resolved["source"] == "credential_pool"

    store = json.loads((hermes_home / "auth.json").read_text())
    entry = store["credential_pool"]["openai-codex"][0]
    assert entry["last_status"] is None
    assert entry["last_error_reset_at"] is None


def test_resolver_probe_recovery_keeps_other_accounts_benched(tmp_path, monkeypatch):
    """#138121: a positive probe proves ONE account's quota is back; another pool account
    still at 100% must keep its cooldown instead of being un-benched with it."""
    now = time.time()
    store = _pool_only_rate_limited_store(now)
    other = dict(store["credential_pool"]["openai-codex"][0])
    other.update({"id": "cred-still-exhausted", "priority": 1, "access_token": "tok-other",
                  "last_error_reset_at": now + 4 * 24 * 3600})
    store["credential_pool"]["openai-codex"].append(other)
    hermes_home = tmp_path / "hermes"
    _write_auth_store(hermes_home, store)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    probed = []
    monkeypatch.setattr(
        auth_codex, "_probe_codex_quota_restored", lambda token, **kw: probed.append(token) or True
    )

    assert resolve_codex_runtime_credentials()["api_key"] == "tok-quota"

    stored = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))
    rows = {row["id"]: row for row in stored["credential_pool"]["openai-codex"]}
    assert probed == ["tok-quota"]
    assert rows["cred-quota"]["last_status"] is None
    assert rows["cred-still-exhausted"]["last_status"] == "exhausted"
    assert rows["cred-still-exhausted"]["last_error_reset_at"] == other["last_error_reset_at"]


def test_resolver_selects_entry_with_expired_millisecond_reset(tmp_path, monkeypatch):
    """#103349: a millisecond ``last_error_reset_at`` that is already in the past must not
    read as far-future in selection while the rate-limit lookup reads it as elapsed."""
    now = time.time()
    store = _pool_only_rate_limited_store(now)
    main = store["credential_pool"]["openai-codex"][0]
    main["access_token"] = "tok-main"
    main["last_error_reset_at"] = (now - 3600) * 1000
    reserve = dict(main)
    reserve.update(
        {
            "id": "cred-reserve",
            "access_token": "tok-reserve",
            "priority": 1,
            "last_error_reset_at": now + 886,
        }
    )
    store["credential_pool"]["openai-codex"].append(reserve)
    hermes_home = tmp_path / "hermes"
    _write_auth_store(hermes_home, store)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(auth_mod, "_probe_codex_quota_restored", lambda token, **kw: False)
    monkeypatch.setattr(auth_codex, "_probe_codex_quota_restored", lambda token, **kw: False)

    resolved = resolve_codex_runtime_credentials()

    assert resolved["api_key"] == "tok-main"
    assert resolved["source"] == "credential_pool"




# ---------------------------------------------------------------------------
# CredentialPool._available_entries — frozen entry recovers via probe
# ---------------------------------------------------------------------------




def test_pool_probe_not_fired_for_non_quota_exhaustion(tmp_path, monkeypatch):
    """Entries frozen by auth-shaped failures must not trigger the probe."""
    now = time.time()
    store = _pool_only_rate_limited_store(now)
    entry = store["credential_pool"]["openai-codex"][0]
    entry["last_error_code"] = 401
    entry["last_error_reason"] = "token_expired"
    entry["last_error_message"] = "expired"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    _write_auth_store(tmp_path / "hermes", store)

    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")
    probes = []

    def _spy(token, **kw):
        probes.append(token)
        return True

    monkeypatch.setattr(auth_mod, "_probe_codex_quota_restored", _spy)
    monkeypatch.setattr(auth_codex, "_probe_codex_quota_restored", _spy)
    pool._available_entries(clear_expired=True, refresh=False)
    assert probes == []




# ---------------------------------------------------------------------------
# /usage reset redemption clears persisted pool cooldowns
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# #89415 — the mid-cooldown probe must refresh an expired stored token first
# ---------------------------------------------------------------------------


def _expired_jwt_pool_store(now):
    store = _pool_only_rate_limited_store(now)
    entry = store["credential_pool"]["openai-codex"][0]
    entry["access_token"] = _jwt({"exp": now - 7200})  # expired hours ago
    entry["refresh_token"] = "rf-old"
    return store


class _ExpiryAwareClient(_StubClient):
    """Behaves like the real usage endpoint: an expired bearer gets 401 token_expired."""

    def get(self, url, headers=None):
        token = (headers or {}).get("Authorization", "").removeprefix("Bearer ")
        if auth_codex._codex_access_token_is_expiring(token, 0):
            self._calls.append({"url": url, "headers": dict(headers or {})})
            return _StubResponse(401, {"error": {"code": "token_expired"}})
        return super().get(url, headers=headers)


def _patch_expiry_aware_httpx(monkeypatch, response):
    calls: list = []
    monkeypatch.setattr(
        auth_mod.httpx, "Client", lambda **kwargs: _ExpiryAwareClient(calls, response)
    )
    return calls


def _fake_refresh(monkeypatch, fresh_token, calls):
    def _refresh(access_token, refresh_token, **kw):
        calls.append(refresh_token)
        return {"access_token": fresh_token, "refresh_token": "rf-new", "last_refresh": "now"}

    monkeypatch.setattr(auth_codex, "refresh_codex_oauth_pure", _refresh)
    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", _refresh)  # the pool's refresh path


@pytest.mark.parametrize("via_pool", [False, True, "setup"])
@pytest.mark.parametrize("retry_status", [200, 401, 429, "refresh-429"])
def test_unexpired_codex_probe_rejection_rotates_only_once(tmp_path, monkeypatch, via_pool, retry_status):
    """The second GET, not token expiry or the old cooldown, decides whether the row can serve."""
    from agent.credential_pool import load_pool

    now = time.time()
    home = tmp_path / "hermes"
    store = _expired_jwt_pool_store(now)
    old, fresh = _jwt({"exp": now + 3600}), _jwt({"exp": now + 7200})
    row = store["credential_pool"]["openai-codex"][0]
    row.update(access_token=old, source="manual:device_code")
    resolve = resolve_codex_runtime_credentials
    if via_pool == "setup":
        from functools import partial
        from hermes_cli.runtime_provider import resolve_runtime_provider

        row["source"] = "device_code"
        store["providers"]["openai-codex"] = {"tokens": {"access_token": old, "refresh_token": "rf-old"}}
        resolve = partial(resolve_runtime_provider, requested="openai-codex")
    _write_auth_store(home, store)
    monkeypatch.setenv("HERMES_HOME", str(home))
    rotations = []
    if retry_status == "refresh-429":
        def throttled(access_token, refresh_token):
            rotations.append(refresh_token)
            raise auth_codex._codex_quota_exhausted_error(60)

        monkeypatch.setattr(auth_codex, "refresh_codex_oauth_pure", throttled)
    else:
        _fake_refresh(monkeypatch, fresh, rotations)
    calls = []
    replies = iter([_StubResponse(401, {}), _StubResponse(retry_status, _usage_payload(0, 0))])
    monkeypatch.setattr(auth_mod.httpx, "Client", lambda **kw: _StubClient(calls, next(replies)))
    if via_pool is True:
        selected = load_pool("openai-codex").select()
        assert (selected.access_token if selected else None) == (fresh if retry_status == 200 else None)
        assert rotations == ["rf-old"]
    for _ in range(2):
        if retry_status == 200:
            assert resolve()["api_key"] == fresh
        else:
            with pytest.raises(AuthError) as err:
                resolve()
            assert err.value.relogin_required == (retry_status == 401)
            assert ("429" in str(err.value)) == (retry_status in (429, "refresh-429"))
            if retry_status == 429:
                assert err.value.retry_after and err.value.retry_after > 0
    assert rotations == ["rf-old"]
    expected = [old] if retry_status == "refresh-429" else [old, fresh]
    assert [c["headers"]["Authorization"] for c in calls] == [f"Bearer {token}" for token in expected]
    row = json.loads((home / "auth.json").read_text())["credential_pool"]["openai-codex"][0]
    assert row["refresh_token"] == ("rf-old" if retry_status == "refresh-429" else "rf-new")
    assert row.get("last_error_code") == (None if retry_status == 200 else 429)


@pytest.mark.parametrize("outcome", ["same", "rotated", "failed"])
def test_newer_quota_wall_wins_during_probe_rotation(monkeypatch, outcome):
    token = _jwt({"exp": time.time() - 7200})
    current = _jwt({"exp": time.time() + 3600}) if outcome == "rotated" else token

    def rotate(access_token, refresh_token):
        auth_codex._record_codex_quota_exhausted(SimpleNamespace(access_token=access_token, last_error_code=429))
        if outcome == "failed":
            raise AuthError("sign-in rejected", relogin_required=True)
        return {"access_token": current, "refresh_token": "rf-new"}

    monkeypatch.setattr(auth_codex, "refresh_codex_oauth_pure", rotate)
    calls = _patch_httpx(monkeypatch, _StubResponse(200, _usage_payload(0, 0)))
    auth_codex._refresh_expired_codex_probe_token(token, "rf-old")
    assert _probe_codex_quota_restored(current) is False
    assert not calls


def test_resolver_refreshes_expired_token_before_probe(tmp_path, monkeypatch):
    """Exhausted entries are skipped by the refresh chain, so the stored access token has
    expired by the time the probe runs: /usage answers 401 -> None -> cooldown kept forever,
    even after a top-up / plan upgrade. Refresh (keeping the cooldown) and probe live."""
    now = time.time()
    hermes_home = tmp_path / "hermes"
    _write_auth_store(hermes_home, _expired_jwt_pool_store(now))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    fresh = _jwt({"exp": now + 3600})
    refresh_calls: list = []
    _fake_refresh(monkeypatch, fresh, refresh_calls)
    http_calls = _patch_expiry_aware_httpx(monkeypatch, _StubResponse(200, _usage_payload(0.0, 0.0)))

    resolved = resolve_codex_runtime_credentials()

    assert refresh_calls == ["rf-old"]
    assert http_calls[0]["headers"]["Authorization"] == f"Bearer {fresh}"
    assert resolved["api_key"] == fresh
    entry = json.loads((hermes_home / "auth.json").read_text())["credential_pool"]["openai-codex"][0]
    assert entry["refresh_token"] == "rf-new"
    assert entry["last_status"] is None


@pytest.mark.parametrize("via_pool", [False, True])
def test_pool_probe_refresh_keeps_a_grant_rotated_during_the_refresh(tmp_path, monkeypatch, via_pool):
    """A peer rotated the row after this probe read it: the stale probe must adopt that newer
    single-use grant, and never POST the refresh token the peer already spent."""
    now = time.time()
    hermes_home = tmp_path / "hermes"
    store = _expired_jwt_pool_store(now)
    entry = dict(store["credential_pool"]["openai-codex"][0])
    newer = _jwt({"exp": now + 7200, "n": "other-process"})
    store["credential_pool"]["openai-codex"][0].update({"access_token": newer, "refresh_token": "rf-other"})
    _write_auth_store(hermes_home, store)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    refresh_calls: list = []
    _fake_refresh(monkeypatch, _jwt({"exp": now + 3600}), refresh_calls)
    calls = _patch_httpx(monkeypatch, _StubResponse(401, {}))
    # The peer's replacement already spent the retry. Its own rejection cannot spend another grant.
    if via_pool:
        from dataclasses import replace
        from agent.credential_pool import load_pool

        pool = load_pool("openai-codex")
        # An unchanged bearer can still have a new, single-use refresh token on disk.
        stale = replace(pool.entries()[0], refresh_token="rf-old")
        assert not pool._codex_quota_restored_upstream(stale)
        pool._refresh_cooling_codex_grant(stale)
        assert not refresh_calls
    with pytest.raises(AuthError) as error:
        if via_pool:
            resolve_codex_runtime_credentials()
        else:
            auth_codex._probe_codex_pool_entry_quota_restored(entry)
    assert error.value.relogin_required
    with pytest.raises(AuthError):
        resolve_codex_runtime_credentials()

    row = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"]["openai-codex"][0]
    assert refresh_calls == []
    assert (row["access_token"], row["refresh_token"]) == (newer, "rf-other")
    assert [c["headers"]["Authorization"] for c in calls] == [f"Bearer {newer}"]
    if not via_pool:
        assert entry["access_token"] == newer


def test_borrowed_pool_probe_refresh_survives_the_profile_gaining_its_own_rows(tmp_path, monkeypatch):
    """The owner of a borrowed row is pinned before its grant is spent: a profile that gains Codex
    rows of its own mid-refresh must not divert the rotated pair away from root's row."""
    import threading

    now = time.time()
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    root, profile = tmp_path / ".hermes", tmp_path / ".hermes" / "profiles" / "coder"
    _write_auth_store(root, _expired_jwt_pool_store(now))
    _write_auth_store(profile, {"version": 1, "providers": {}, "credential_pool": {}})
    monkeypatch.setenv("HERMES_HOME", str(profile))
    own_row = dict(_expired_jwt_pool_store(now)["credential_pool"]["openai-codex"][0], id="own", refresh_token="rf-own")
    added = threading.Event()

    def _add_own_row():
        auth_mod.write_credential_pool("openai-codex", [own_row])
        added.set()

    def _refresh_while_the_profile_adds_a_row(access_token, refresh_token, **kw):
        threading.Thread(target=_add_own_row, daemon=True).start()
        added.wait(0.5)  # a correct refresh holds the profile lock, so the add waits for it
        return {"access_token": _jwt({"exp": now + 3600}), "refresh_token": "rf-new"}

    monkeypatch.setattr(auth_codex, "refresh_codex_oauth_pure", _refresh_while_the_profile_adds_a_row)
    monkeypatch.setattr(auth_codex, "_probe_codex_quota_restored", lambda token, **kw: None)
    entry = dict(json.loads((root / "auth.json").read_text())["credential_pool"]["openai-codex"][0])

    auth_codex._probe_codex_pool_entry_quota_restored(entry)

    assert added.wait(5)
    root_row = json.loads((root / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"]["openai-codex"][0]
    assert root_row["refresh_token"] == "rf-new"
    profile_rows = json.loads((profile / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"]["openai-codex"]
    assert [row["id"] for row in profile_rows] == ["own"]


def test_borrowed_pool_probe_refresh_lands_in_root_and_releases_the_row(tmp_path, monkeypatch):
    """A profile with no Codex rows borrows root's pool: the pre-probe refresh must rotate
    ROOT's row (single-use refresh token) so the scoped cooldown clear finds it by token."""
    now = time.time()
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    root, profile = tmp_path / ".hermes", tmp_path / ".hermes" / "profiles" / "coder"
    _write_auth_store(root, _expired_jwt_pool_store(now))
    _write_auth_store(profile, {"version": 1, "providers": {}, "credential_pool": {"openai-codex": []}})
    monkeypatch.setenv("HERMES_HOME", str(profile))
    fresh = _jwt({"exp": now + 3600})
    _fake_refresh(monkeypatch, fresh, [])
    _patch_expiry_aware_httpx(monkeypatch, _StubResponse(200, _usage_payload(0.0, 0.0)))

    assert resolve_codex_runtime_credentials()["api_key"] == fresh

    entry = json.loads((root / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"]["openai-codex"][0]
    assert entry["refresh_token"] == "rf-new"
    assert entry["last_status"] is None


def test_borrowed_cooling_row_is_not_refreshed_when_root_refuses_new_files(tmp_path, monkeypatch):
    """#162931: the quota-probe sweep must not spend root's single-use token when root cannot save the rotation."""
    import tempfile

    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    root, profile = tmp_path / ".hermes", tmp_path / ".hermes" / "profiles" / "coder"
    _write_auth_store(root, _expired_jwt_pool_store(time.time()))
    _write_auth_store(profile, {"version": 1, "providers": {}, "credential_pool": {}})
    monkeypatch.setenv("HERMES_HOME", str(profile))
    before, refresh_calls, mkstemp = (root / "auth.json").read_text(), [], tempfile.mkstemp
    _fake_refresh(monkeypatch, "unused", refresh_calls)

    def no_create_in_root(*a, **kw):
        if kw.get("dir") == str(root):
            raise PermissionError(13, "Permission denied")
        return mkstemp(*a, **kw)

    monkeypatch.setattr(tempfile, "mkstemp", no_create_in_root)
    from agent.credential_pool import load_pool

    assert load_pool("openai-codex").select() is None
    assert refresh_calls == [] and (root / "auth.json").read_text() == before


def test_pool_selection_refreshes_expired_token_before_probe(tmp_path, monkeypatch):
    """Control at the pool's hot selection path: refresh succeeds, live probe still says 100%
    -> cooldown stays, the rotated (single-use) pair is what the probe used and it is persisted
    on BOTH sides (pool row + ``providers.openai-codex`` singleton) so the next selection's
    auth-store sync cannot re-adopt the consumed pair and lift the cooldown with it."""
    now = time.time()
    hermes_home = tmp_path / "hermes"
    store = _expired_jwt_pool_store(now)
    stale = store["credential_pool"]["openai-codex"][0]
    store["providers"]["openai-codex"] = {
        "tokens": {"access_token": stale["access_token"], "refresh_token": "rf-old"}}
    _write_auth_store(hermes_home, store)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    fresh = _jwt({"exp": now + 3600})
    refresh_calls: list = []
    _fake_refresh(monkeypatch, fresh, refresh_calls)
    http_calls = _patch_expiry_aware_httpx(monkeypatch, _StubResponse(200, _usage_payload(0.0, 100.0)))
    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")

    assert pool.select() is None
    assert pool.select() is None  # second pass: auth-store sync must not resurrect rf-old

    assert refresh_calls == ["rf-old"]
    assert [c["headers"]["Authorization"] for c in http_calls] == [f"Bearer {fresh}"]
    entry = pool._entries[0]
    assert (entry.access_token, entry.refresh_token, entry.last_status) == (fresh, "rf-new", "exhausted")
    disk = json.loads((hermes_home / "auth.json").read_text())
    assert disk["credential_pool"]["openai-codex"][0]["refresh_token"] == "rf-new"
    assert disk["providers"]["openai-codex"]["tokens"]["refresh_token"] == "rf-new"


def test_pool_selection_keeps_probe_rotated_tokens_when_quota_restored(tmp_path, monkeypatch):
    """The restored twin of the control above: the cooldown clear must build on the row the
    probe rotated, not on the selection loop's pre-probe copy, or the consumed refresh token
    goes back into the pool and the same select() replays it (``refresh_token_reused``)."""
    now = time.time()
    hermes_home = tmp_path / "hermes"
    store = _expired_jwt_pool_store(now)
    store["credential_pool"]["openai-codex"][0]["source"] = "manual:device_code"  # no singleton re-sync
    _write_auth_store(hermes_home, store)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    fresh = _jwt({"exp": now + 3600})
    refresh_calls: list = []
    _fake_refresh(monkeypatch, fresh, refresh_calls)
    http_calls = _patch_expiry_aware_httpx(monkeypatch, _StubResponse(200, _usage_payload(0.0, 0.0)))
    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")
    selected = pool.select()

    assert refresh_calls == ["rf-old"]
    assert [c["headers"]["Authorization"] for c in http_calls] == [f"Bearer {fresh}"]
    assert (selected.access_token, selected.refresh_token, selected.last_status) == (fresh, "rf-new", "ok")
    assert pool.entries()[0].refresh_token == "rf-new"  # the pool's own row, not just the returned copy
    disk = json.loads((hermes_home / "auth.json").read_text())
    assert disk["credential_pool"]["openai-codex"][0]["refresh_token"] == "rf-new"


@pytest.mark.parametrize("source", ["manual:device_code", "device_code"])
def test_pool_instances_probing_one_cooling_row_spend_its_refresh_token_once(tmp_path, monkeypatch, source):
    """Direct integrations load a pool per request, so N instances (or processes) probe the same expired cooling
    row at once. The pre-probe refresh spends a single-use token: it must run under the store lock and re-read
    the row, or every instance POSTs it and OpenAI answers ``refresh_token_reused`` (the login is lost).

    A ``device_code`` row is the ``hermes auth`` singleton: the winner writes the renewed pair there too, and the
    other instances adopting it must keep the 429 cooldown, not treat a token rotation as a re-login."""
    import threading

    now = time.time()
    hermes_home = tmp_path / "hermes"
    store = _expired_jwt_pool_store(now)
    row = store["credential_pool"]["openai-codex"][0]
    row["source"] = source
    if source == "device_code":
        store["providers"]["openai-codex"] = {"auth_mode": "chatgpt", "tokens": {
            "access_token": row["access_token"], "refresh_token": row["refresh_token"]}}
    _write_auth_store(hermes_home, store)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    spent: list = []

    def _slow_refresh(access_token, refresh_token, **kw):
        spent.append(refresh_token)
        # health: allow HX013 -- the token endpoint's round trip is the window the peer instances race into
        time.sleep(0.2)
        return {"access_token": _jwt({"exp": now + 3600, "n": len(spent)}), "refresh_token": f"rf-{len(spent)}"}

    monkeypatch.setattr(auth_codex, "refresh_codex_oauth_pure", _slow_refresh)
    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", _slow_refresh)
    _patch_expiry_aware_httpx(monkeypatch, _StubResponse(200, _usage_payload(0.0, 100.0)))
    from agent.credential_pool import load_pool

    pools = [load_pool("openai-codex") for _ in range(4)]
    barrier = threading.Barrier(len(pools))
    results: list = []

    def _select(pool):
        barrier.wait()
        try:
            results.append(pool.select())
        except BaseException as exc:  # surfaced by the assertion below, not lost in the thread
            results.append(exc)

    threads = [threading.Thread(target=_select, args=(pool,)) for pool in pools]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert not any(thread.is_alive() for thread in threads)
    assert results == [None] * len(pools)  # every selector finished; the 100%-used login stays benched
    assert spent == ["rf-old"]
    row = json.loads((hermes_home / "auth.json").read_text())["credential_pool"]["openai-codex"][0]
    assert (row["refresh_token"], row["last_status"]) == ("rf-1", "exhausted")  # rotated, cooldown kept


def test_pool_selection_throttles_failing_pre_probe_refresh(tmp_path, monkeypatch):
    """Regression control: a frozen entry whose refresh keeps failing (revoked grant, network
    down) must not POST to the token endpoint on every selection — at most one attempt per
    probe interval, the same budget the probe itself has (<= 1 network call per 5 min)."""
    now = time.time()
    hermes_home = tmp_path / "hermes"
    _write_auth_store(hermes_home, _expired_jwt_pool_store(now))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    attempts: list = []

    def _failing_refresh(access_token, refresh_token, **kw):
        attempts.append(refresh_token)
        raise RuntimeError("invalid_grant")

    monkeypatch.setattr(auth_codex, "refresh_codex_oauth_pure", _failing_refresh)
    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", _failing_refresh)
    http_calls = _patch_expiry_aware_httpx(monkeypatch, _StubResponse(200, _usage_payload(0.0, 0.0)))
    from agent.credential_pool import load_pool

    pool = load_pool("openai-codex")
    for _ in range(5):
        assert pool.select() is None

    assert attempts == ["rf-old"]
    assert len(http_calls) <= 1


def test_probe_counts_additional_rate_limits(monkeypatch):
    """#97315: a model-scoped allowance at 100% still 429s that model; the account-wide
    windows being open must not report the quota as restored."""
    payload = _usage_payload(0.0, 0.0)
    payload["additional_rate_limits"] = [
        {"limit_name": "codex_model_scoped",
         "rate_limit": {"primary_window": {"used_percent": 100.0}}}]
    _patch_httpx(monkeypatch, _StubResponse(200, payload))

    assert _probe_codex_quota_restored(_jwt({"exp": time.time() + 3600})) is False
