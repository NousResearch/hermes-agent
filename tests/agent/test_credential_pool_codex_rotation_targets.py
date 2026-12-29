"""Codex rotation hands out a usable sibling instead of giving up or an expired bearer.

#127722: an unmatched-identity rotation declined whenever only one entry was available, even in a
multi-entry pool whose other login was cooling. #134327: a stale cached "quota restored" verdict lifted
the bench a 429 had just written, the no-recovery guard saw the failed entry come back and gave up instead
of trying the next account. #142473: rotation selected with token refresh deferred, so an expired Codex
access token was handed out and the retry 401'd again (the refresh now runs outside the pool lock).
"""

from __future__ import annotations

import base64
import json
import threading
import time

import pytest

import hermes_cli.auth as auth_mod
from hermes_cli import auth_codex
from tests.waiting import wait_until


def _jwt(account: str, expires_in: float) -> str:
    def part(payload: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")

    claims = {"exp": time.time() + expires_in, "sub": account,
              "https://api.openai.com/auth": {"chatgpt_account_id": account}}
    return f"{part({'alg': 'none'})}.{part(claims)}.sig"


def _row(idx: int, token: str, **extra) -> dict:
    return {"id": f"codex-{idx}", "label": f"codex-{idx}", "auth_type": "oauth", "priority": idx,
            "source": "manual:device_code", "access_token": token, "refresh_token": f"rt-{idx}", **extra}


@pytest.fixture
def load(tmp_path, monkeypatch):
    auth_mod._codex_quota_probe_cache.clear()
    def offline(**_kw):
        raise ConnectionError("synthetic: no network in this test")

    monkeypatch.setattr(auth_codex, "_codex_http_client", offline)

    def _load(rows: list[dict]):
        home = tmp_path / "hermes"
        home.mkdir(exist_ok=True)
        (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openai-codex": rows}}), encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))
        from agent.credential_pool import load_pool
        return load_pool("openai-codex")

    yield _load
    auth_mod._codex_quota_probe_cache.clear()


@pytest.mark.parametrize("lease", [False, True], ids=["select", "lease"])
@pytest.mark.parametrize("ttl, expected", [(7200, "codex-0"), (-60, "codex-1")], ids=["renewed", "still-due"])
def test_fill_first_with_a_due_primary_and_ready_backup(load, monkeypatch, lease, ttl, expected):
    posts = []
    renewed = _jwt("A", ttl)
    backup = _jwt("B", 7200)

    def refresh(access_token, refresh_token, **_kw):
        posts.append(refresh_token)
        return {"access_token": renewed, "refresh_token": refresh_token + "-next"}

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", refresh)
    pool = load([_row(0, _jwt("A", -60)), _row(1, backup)])

    chosen = pool.acquire_lease() if lease else pool.select().id

    assert posts == ["rt-0"]
    assert chosen == expected
    assert pool.current().id == chosen
    assert pool.current().access_token == (renewed if chosen == "codex-0" else backup)
    if lease:
        assert pool._active_leases == {chosen: 1}
        pool.release_lease(chosen)
        assert not pool._active_leases
    counts = {row["id"]: row.get("request_count", 0) for row in auth_mod.read_credential_pool("openai-codex")}
    assert counts[chosen] == (0 if lease else 1)
    assert sum(counts.values()) == counts[chosen]


@pytest.mark.parametrize("lease", [False, True], ids=["select", "lease"])
@pytest.mark.parametrize("late", [False, True], ids=["before-pick", "before-refresh"])
def test_fill_first_respects_a_peer_quota_hold_during_renewal(load, monkeypatch, lease, late):
    from agent.credential_pool import load_pool

    pool = load([_row(0, _jwt("A", 60)), _row(1, _jwt("B", 7200))])
    peer = load_pool(pool.provider)
    sweep = pool._refresh_pending_entries
    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", lambda *_: {
        "access_token": _jwt("A", 7200), "refresh_token": "rt-next"})

    def hit_limit():
        peer.mark_exhausted_and_rotate(
            credential_id="codex-0", status_code=429, failure_reason="rate_limit",
            error_context={"reason": "usage_limit_reached", "reset_at": time.time() + 3600})

    def hit_limit_then_refresh(pending, **kwargs):
        hit_limit()
        sweep(pending, **kwargs)

    if late:
        monkeypatch.setattr(pool, "_refresh_pending_entries", hit_limit_then_refresh)
    else:
        hit_limit()

    chosen = pool.acquire_lease() if lease else pool.select().id

    assert chosen == "codex-1"
    primary, backup = auth_mod.read_credential_pool(pool.provider)
    assert (primary["last_status"], primary["last_error_code"]) == ("exhausted", 429)
    assert primary.get("request_count", 0) == 0
    assert backup["request_count"] == (1 if lease else 2)  # the peer's rotation counted once
    if lease:
        assert pool._active_leases == {chosen: 1}
        pool.release_lease(chosen)

    # A later quota probe can still reopen the primary.
    monkeypatch.setattr(auth_mod, "_probe_codex_quota_restored", lambda *_a, **_kw: True)
    assert pool.select().id == "codex-0"


def test_lease_skips_a_row_removed_from_the_store_after_refresh(load, monkeypatch):
    pool = load([_row(0, _jwt("A", -60)), _row(1, _jwt("B", 7200))])
    sweep = pool._refresh_pending_entries

    def renew_then_remove(pending, **kwargs):
        sweep(pending, **kwargs)
        auth_mod.write_credential_pool(pool.provider, [], removed_ids=["codex-0"])

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", lambda *_: {
        "access_token": _jwt("A", 7200), "refresh_token": "rt-next"})
    monkeypatch.setattr(pool, "_refresh_pending_entries", renew_then_remove)

    assert pool.acquire_lease() == "codex-1"
    assert [e.id for e in pool.entries()] == ["codex-1"]
    pool.release_lease("codex-1")


def test_unmatched_rotation_uses_the_one_available_sibling(load):
    now = time.time()
    pool = load([
        _row(0, _jwt("A", 7200), last_status="exhausted", last_status_at=now, last_error_code=429,
             last_error_reset_at=now + 3600),
        _row(1, _jwt("B", 7200)),
    ])

    nxt = pool.mark_exhausted_and_rotate(
        status_code=429, error_context={"reason": "usage_limit_reached"}, api_key_hint="matches-no-entry")

    assert nxt is not None and nxt.id == "codex-1"


def test_429_rotates_past_a_stale_restored_probe_and_stays_rotated(load):
    primary = _jwt("primary", 7 * 86400)
    pool = load([_row(0, primary), _row(1, _jwt("secondary", 7 * 86400))])
    # A probe that ran a minute before the account hit its cap.
    auth_mod._codex_quota_probe_cache[auth_codex._codex_quota_probe_cache_key(primary)] = (time.monotonic() - 60, True)

    nxt = pool.mark_exhausted_and_rotate(
        status_code=429, credential_id="codex-0", failure_reason="rate_limit",
        error_context={"reason": "usage_limit_reached", "message": "The usage limit has been reached",
                       "reset_at": time.time() + 3600})

    assert nxt is not None and nxt.id == "codex-1"
    assert pool.select().id == "codex-1"


def test_unmatched_401_rotation_refreshes_an_expired_codex_token(load, monkeypatch):
    posts, lock_free = [], []

    def other_thread_can_take_the_pool_lock() -> bool:
        got = []

        def take_and_release():
            got.append(pool._lock.acquire(timeout=5))
            if got[-1]:
                pool._lock.release()

        probe = threading.Thread(target=take_and_release)
        probe.start()
        probe.join()
        return got == [True]

    def fake_refresh(access_token, refresh_token, **_kw):
        posts.append(refresh_token)
        lock_free.append(other_thread_can_take_the_pool_lock())  # the POST must not stall every pool consumer
        return {"access_token": _jwt("same", 7200), "refresh_token": refresh_token + "-next"}

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", fake_refresh)
    pool = load([_row(0, _jwt("same", -60)), _row(1, _jwt("same", -60))])

    nxt = pool.mark_exhausted_and_rotate(
        status_code=401, error_context={"reason": "unauthorized"}, api_key_hint="expired-bearer")

    assert nxt is not None and len(posts) == 1 and lock_free == [True]
    assert not auth_codex._codex_access_token_is_expiring(nxt.access_token, 0)


def test_a_429_rotation_onto_an_expired_anthropic_login_never_holds_the_pool_lock_across_a_post(tmp_path, monkeypatch):
    """Only Codex/xAI refresh POSTs release the pool lock; an Anthropic one in a rotation stalled every session."""
    from agent import anthropic_credentials

    home = tmp_path / "hermes"
    home.mkdir()
    rows = [{"id": rid, "label": rid, "auth_type": "oauth", "priority": prio, "source": "manual:dashboard_pkce",
             "access_token": f"sk-ant-oat01-{rid}", "refresh_token": f"rt-{rid}",
             "expires_at_ms": int((time.time() + exp) * 1000)} for rid, exp, prio in (("ok", 3600, 0), ("old", -60, 1))]
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": rows}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    from agent.credential_pool import load_pool
    pool, lock_free = load_pool("anthropic"), []

    def take_and_release():
        if pool._lock.acquire(timeout=2):
            pool._lock.release()
            lock_free.append(True)
        else:
            lock_free.append(False)

    def refresh(refresh_token, **_kw):  # another session must still get the pool lock during the POST
        probe = threading.Thread(target=take_and_release)
        probe.start()
        probe.join()
        return {"access_token": "sk-ant-oat01-new", "refresh_token": refresh_token + "-next",
                "expires_at_ms": int((time.time() + 3600) * 1000)}

    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure", refresh)

    nxt = pool.mark_exhausted_and_rotate(status_code=429, credential_id="ok")

    assert nxt is not None and nxt.id == "old" and False not in lock_free


def test_rotation_never_returns_a_row_removed_during_its_refresh(load, monkeypatch):
    def remove_while_refreshing(access_token, refresh_token, **_kw):
        if refresh_token == "rt-0":  # `hermes auth remove` from another thread lands mid-refresh
            with pool._lock:
                pool._entries = [e for e in pool._entries if e.id != "codex-0"]
        return {"access_token": _jwt("same", 7200), "refresh_token": refresh_token + "-next"}

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", remove_while_refreshing)
    pool = load([_row(0, _jwt("same", -60)), _row(1, _jwt("same", -60))])

    nxt = pool.mark_exhausted_and_rotate(
        status_code=401, error_context={"reason": "unauthorized"}, api_key_hint="expired-bearer")

    assert nxt is not None and nxt.id == "codex-1"
    assert [e.id for e in pool.entries()] == ["codex-1"]


def test_overlapping_rotations_refresh_the_replacement_login_once(load, monkeypatch):
    """Two rotations that pick the same expired login spend its refresh token once; the later one adopts it."""
    posts, second_started = [], threading.Event()

    def single_use_refresh(access_token, refresh_token, **_kw):
        if refresh_token in posts:
            raise auth_mod.AuthError("refresh_token_reused", provider="openai-codex",
                                     code="codex_refresh_failed", relogin_required=True)
        posts.append(refresh_token)
        if len(posts) == 1:
            second_started.wait(5)  # the overlapping rotation starts while this POST is in flight
        return {"access_token": _jwt("same", 7200), "refresh_token": refresh_token + "-next"}

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", single_use_refresh)
    rows = [_row(0, _jwt("same", -60)), _row(1, _jwt("same", -60))]
    first, second = load(rows), load(rows)  # two runtimes holding the same expired pair (e.g. main + auxiliary)
    results: dict[str, object] = {}

    def rotate(name, pool):
        if name == "second":
            second_started.set()
        results[name] = pool.mark_exhausted_and_rotate(
            status_code=401, error_context={"reason": "unauthorized"}, api_key_hint="expired-bearer")

    racer = threading.Thread(target=rotate, args=("second", second))
    first_thread = threading.Thread(target=rotate, args=("first", first))
    first_thread.start()
    wait_until(lambda: posts, timeout=10)
    racer.start()
    first_thread.join(30)
    racer.join(30)

    assert posts == ["rt-0"]
    assert [getattr(results[name], "refresh_token", None) for name in ("first", "second")] == ["rt-0-next"] * 2


def test_concurrent_429_rotations_onto_one_expired_login_neither_stall_nor_time_out(load, monkeypatch):
    """Four sessions on one pool rotate off a 429'd login onto one expired sibling (a gateway at a usage limit).

    The first rotation's refresh holds the store lock across its POST; the others mark the failure under the pool
    lock and wait for the store lock to save it. The refresh used to block on that pool lock after its POST: every
    rotation stalled until a waiter's flock timed out and raised TimeoutError to the caller.
    """
    posts, release = [], threading.Event()

    def slow_refresh(access_token, refresh_token, **_kw):
        posts.append(refresh_token)
        release.wait(10)
        return {"access_token": _jwt("b", 7200), "refresh_token": refresh_token + "-next"}

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", slow_refresh)
    contended, real_contention = threading.Event(), auth_mod._is_lock_contention

    def noting_contention(exc):  # a rotation is polling for the store lock the refresh holds
        if hit := real_contention(exc):
            contended.set()
        return hit

    monkeypatch.setattr(auth_mod, "_is_lock_contention", noting_contention)
    pool = load([_row(0, _jwt("a", 7200)), _row(1, _jwt("b", -60))])
    results, errors = [], []

    def rotate():
        try:
            results.append(pool.mark_exhausted_and_rotate(status_code=429, credential_id="codex-0"))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=rotate, daemon=True) for _ in range(4)]
    started = time.monotonic()
    threads[0].start()
    wait_until(lambda: posts, timeout=10)
    for thread in threads[1:]:
        thread.start()
    assert contended.wait(5)  # a later rotation holds the pool lock and waits to save its 429 mark
    release.set()
    for thread in threads:
        thread.join(8)

    assert not any(t.is_alive() for t in threads) and errors == [] and time.monotonic() - started < 5
    assert posts == ["rt-1"] and [getattr(r, "refresh_token", None) for r in results] == ["rt-1-next"] * 4
