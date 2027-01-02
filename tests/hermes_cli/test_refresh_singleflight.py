"""Native HTTP replay boundaries and deterministic provider-level concurrency."""
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli.dashboard_auth import clear_providers, register_provider
from hermes_cli.dashboard_auth import refresh_singleflight as replay
from hermes_cli.dashboard_auth.base import ProviderError, RefreshExpiredError, Session
from hermes_cli.dashboard_auth.routes import router
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider


class Provider(StubAuthProvider):
    def __init__(self, name, outcome="success"):
        super().__init__()
        self.name = name
        self.outcome = outcome
        self.calls = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def refresh_session(self, *, refresh_token):
        self.calls += 1
        self.entered.set()
        assert self.release.wait(5), "test provider timed out"
        if self.outcome == "expired":
            raise RefreshExpiredError("expired")
        if self.outcome == "outage":
            raise ProviderError("temporarily unavailable")
        return Session(user_id=self.name, email="test@example.test", display_name=self.name,
                       org_id="test", provider=self.name, expires_at=int(time.time()) + 3600,
                       access_token=f"access-{self.name}", refresh_token=f"rotated-{self.name}")


@pytest.fixture(autouse=True)
def isolated_registry():
    clear_providers()
    with replay._guard:
        replay._cache.clear()
        replay._flights.clear()
        replay._token_to_chain.clear()
    yield
    clear_providers()
    with replay._guard:
        assert not replay._flights
        replay._cache.clear()
        replay._token_to_chain.clear()


@pytest.mark.parametrize("case", ["hint-fallback", "negative", "outage", "replacement",
                                      "ttl", "capacity", "independent", "network-hop"])
def test_native_http_refresh_boundaries(case, monkeypatch):
    owner = Provider("owner", "expired" if case == "negative" else "outage" if case == "outage" else "success")
    other = Provider("other", "success" if case == "independent" else "expired")
    register_provider(owner)
    register_provider(other)
    app = FastAPI()
    app.include_router(router)
    now = [100.0]
    monkeypatch.setattr(replay.time, "monotonic", lambda: now[0])
    with TestClient(app) as client:
        def request(hint="owner", token="opaque-old-token", **kwargs):
            return client.post("/auth/native/refresh", json={"refresh_token": token, "provider": hint}, **kwargs)

        first = request()
        assert first.status_code == (401 if case == "negative" else 503 if case == "outage" else 200)
        if case in {"hint-fallback", "negative", "outage"}:
            for hint in ("other", "", "unknown-a", "unknown-b", "owner"):
                response = request(hint)
                assert response.status_code == first.status_code
                if first.status_code == 200:
                    assert response.json() == first.json()
            assert owner.calls == (6 if case == "outage" else 1)
            assert other.calls == 1
        elif case == "replacement":
            clear_providers()
            replacement = Provider("owner")
            register_provider(replacement)
            assert request().status_code == 200
            assert replacement.calls == 1
        elif case == "ttl":
            assert request().json() == first.json()
            now[0] += replay._SUCCESS_TTL
            assert request().status_code == 200
            assert owner.calls == 2
        elif case == "capacity":
            monkeypatch.setattr(replay, "_MAX_ENTRIES", 2)
            for token in ("new-token-1", "new-token-2", "new-token-3"):
                assert request(token=token).status_code == 200
            assert len(replay._cache) == 2
            assert all(isinstance(key[1], bytes) and len(key[1]) == 32 for key in replay._cache)
        elif case == "independent":
            response = request("other")
            assert response.status_code == 200
            assert response.json()["provider"] == "other"
            assert first.json()["provider"] == "owner"
            assert owner.calls == other.calls == 1
        else:
            # A burst that straddles a network change (laptop wakes on another Wi-Fi) still
            # coalesces: the RT identifies the session, the peer address does not.
            with TestClient(app, client=("192.0.2.12", 2345)) as another_client:
                assert another_client.post("/auth/native/refresh", json={"refresh_token": "opaque-old-token"}).json() == first.json()
            assert owner.calls == 1


@pytest.mark.parametrize("outcome, independent", [("success", False), ("expired", False),
                                                  ("outage", False), ("success", True)])
def test_concurrent_refresh_uses_concrete_provider_identity(outcome, independent):
    def coalesced(token, hint):
        return replay.refresh_session_coalesced(
            token, hint, phase="test", log=logging.getLogger(__name__))

    owner = Provider("owner", outcome)
    other = Provider("other", "success" if independent else "expired")
    owner.release.clear()
    if independent:
        other.release.clear()
    register_provider(owner)
    register_provider(other)
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(coalesced, "same-token", "owner")
        assert owner.entered.wait(3)
        second = pool.submit(coalesced, "same-token", "other")
        try:
            if independent:
                assert other.entered.wait(3), "unrelated providers must not share a lock"
            else:
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    with replay._guard:
                        if any(key[0] == id(owner) and flight.users == 2 for key, flight in replay._flights.items()):
                            break
                    time.sleep(0.005)
                else:
                    pytest.fail("different hints did not converge on the concrete issuer lock")
                assert owner.calls == 1
        finally:
            owner.release.set()
            other.release.set()
        if outcome == "outage":
            for future in (first, second):
                with pytest.raises(ProviderError):
                    future.result(timeout=3)
            assert owner.calls == 2
        else:
            results = [first.result(timeout=3), second.result(timeout=3)]
            if outcome == "expired":
                assert results == [None, None]
            else:
                assert [result[1] for result in results] == ["owner", "other" if independent else "owner"]
            assert owner.calls == 1
        assert not replay._flights


class _RotatingReuseDetectingProvider(Provider):
    """A rotating-RT IdP with reuse detection: replaying a rotated RT kills the session."""

    def __init__(self):
        super().__init__("stub")
        self.rotated: set[str] = set()

    def verify_session(self, *, access_token):
        return None  # every AT presented is expired -> the gate must refresh

    def refresh_session(self, *, refresh_token):
        self.calls += 1
        if refresh_token in self.rotated:
            raise RefreshExpiredError("refresh token reuse detected")
        self.rotated.add(refresh_token)
        self.entered.set()
        assert self.release.wait(5), "test provider timed out"
        return Session(user_id="u", email="u@example.test", display_name="u", org_id="o",
                       provider=self.name, expires_at=int(time.time()) + 900,
                       access_token="fresh-at", refresh_token=f"rt-{self.calls}")


@pytest.fixture
def gated_web_app():
    from hermes_cli import web_server

    prev = {k: getattr(web_server.app.state, k, None) for k in ("bound_host", "bound_port", "auth_required")}
    web_server.app.state.bound_host = "gw.example.test"
    web_server.app.state.bound_port = 443
    web_server.app.state.auth_required = True
    yield web_server.app
    for k, v in prev.items():
        setattr(web_server.app.state, k, v)


def test_cookie_gate_burst_with_stale_rt_rotates_once(gated_web_app):
    """#55712: a browser burst after AT expiry carries one stale RT in N requests; exactly one
    reaches the provider and every sibling is served under the rotated session."""
    provider = _RotatingReuseDetectingProvider()
    provider.release.clear()
    register_provider(provider)
    cookies = {"hermes_session_at": "expired-at", "hermes_session_rt": "stale-rt",
               "hermes_session_provider": "stub"}
    clients_ready = threading.Barrier(5)

    def call():
        # One TestClient per request: a shared jar would hand later requests the rotated RT.
        with TestClient(gated_web_app, base_url="http://gw.example.test") as client:
            clients_ready.wait(timeout=60)
            return client.get("/api/auth/me", cookies=cookies)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(call) for _ in range(4)]
        clients_ready.wait(timeout=60)
        try:
            assert provider.entered.wait(10)
        finally:
            provider.release.set()
        statuses = sorted(f.result(timeout=10).status_code for f in futures)
    assert statuses == [200, 200, 200, 200]
    assert provider.calls == 1


def _refresh(token="copied-rt"):
    return replay.refresh_session_coalesced(token, "owner", phase="refresh", log=logging.getLogger(__name__))


@pytest.mark.parametrize("logout_rt", ["replayed", "rotated"])
def test_forget_drops_a_cached_rotation_by_either_of_its_rts(logout_rt):
    owner = Provider("owner")
    register_provider(owner)
    session, _ = _refresh()
    replay.forget("copied-rt" if logout_rt == "replayed" else session.refresh_token)
    _refresh()
    assert owner.calls == 2


def test_forget_during_a_refresh_keeps_its_result_out_of_the_replay_cache():
    owner = Provider("owner")
    register_provider(owner)
    owner.release.clear()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_refresh)
        assert owner.entered.wait(5)
        replay.forget("copied-rt")  # logout lands while the provider is rotating
        owner.release.set()
        assert pending.result(5) is not None
    _refresh()
    assert owner.calls == 2


def test_a_provider_without_reuse_detection_gets_no_cached_success():
    """Its used refresh tokens stay valid, so every replay must reach the provider (and its
    revocation check); failures are still absorbed."""
    owner = Provider("owner")
    owner.refresh_reuse_detection = False
    register_provider(owner)
    _refresh()
    _refresh()
    assert owner.calls == 2
    owner.outcome = "expired"
    assert _refresh("dead-rt") is None and _refresh("dead-rt") is None
    assert owner.calls == 3


def test_an_unrelated_logout_keeps_a_rotating_burst_on_one_rotation():
    """Another login's logout during this burst's rotation must not make the burst's waiting
    requests replay the consumed RT (reuse detection would end this login)."""
    from tests.waiting import wait_until

    owner = Provider("owner")
    register_provider(owner)
    owner.release.clear()
    key = (id(owner), replay._digest("copied-rt"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(_refresh)
        assert owner.entered.wait(5)
        follower = pool.submit(_refresh)
        wait_until(lambda: replay._flights[key].users == 2, what="follower joined the flight")
        replay.forget("another-logins-rt")
        owner.release.set()
        assert leader.result(5) is not None and follower.result(5) is not None
    assert owner.calls == 1


class _StrictChainProvider(StubAuthProvider):
    """Models a Portal that rotates each RT and revokes the family on any replayed token."""

    def __init__(self):
        super().__init__()
        self.name = "owner"
        self.refresh_reuse_detection = True
        self.current_rt = "rt-0"
        self.used_rt: set[str] = set()
        self.calls = 0
        self.reuse_attempts = 0
        self.revoked = False
        self.active = 0
        self.max_active = 0
        self.refresh_entered = threading.Event()
        self.second_entered = threading.Event()
        self.allow_refresh = threading.Event()
        self.allow_refresh.set()
        self._mu = threading.Lock()

    def refresh_session(self, *, refresh_token):
        with self._mu:
            if self.active > 0:
                self.second_entered.set()  # entered while another provider call is still in flight
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.refresh_entered.set()
            assert self.allow_refresh.wait(5), "test provider timed out"
            with self._mu:
                self.calls += 1
                if self.revoked or refresh_token in self.used_rt:
                    self.reuse_attempts += 1
                    self.revoked = True
                    raise RefreshExpiredError("refresh token reuse detected")
                if refresh_token != self.current_rt:
                    raise RefreshExpiredError("stale refresh token")
                self.used_rt.add(refresh_token)
                self.current_rt = f"rt-{len(self.used_rt)}"
                return Session(user_id="u", email="u@example.test", display_name="u",
                               org_id="o", provider=self.name, expires_at=int(time.time()) + 900,
                               access_token=f"at-{self.calls}", refresh_token=self.current_rt)
        finally:
            with self._mu:
                self.active -= 1


def test_chain_grace_coalesces_new_tip_token_without_extra_rotation(monkeypatch):
    provider = _StrictChainProvider()
    register_provider(provider)
    now = [1000.0]
    monkeypatch.setattr(replay.time, "monotonic", lambda: now[0])

    first, _ = _refresh("rt-0")
    assert first is not None and first.refresh_token == "rt-1"
    now[0] += 5  # inside the 30 s rotation-grace window, but "rt-1" has its own exact cache key
    second, _ = _refresh("rt-1")

    assert second is not None and second.refresh_token == "rt-1"
    assert provider.calls == 1 and provider.reuse_attempts == 0


def test_staggered_ancestor_retry_past_grace_rotates_tip_not_consumed_rt(monkeypatch):
    provider = _StrictChainProvider()
    register_provider(provider)
    now = [1000.0]
    monkeypatch.setattr(replay.time, "monotonic", lambda: now[0])

    first, _ = _refresh("rt-0")
    assert first is not None  # chain tip becomes rt-1
    now[0] += replay._SUCCESS_TTL + 10  # past the 30 s grace cache, within the chain-link lifetime
    result = _refresh("rt-0")  # lagging client task retries with the already-consumed ancestor
    retry = result[0] if result is not None else None

    assert retry is not None and retry.refresh_token == "rt-2"
    assert provider.calls == 2
    assert provider.reuse_attempts == 0 and not provider.revoked


def test_overlapping_rotations_across_chain_tokens_serialize_portal_calls(monkeypatch):
    provider = _StrictChainProvider()
    register_provider(provider)
    now = [1000.0]
    monkeypatch.setattr(replay.time, "monotonic", lambda: now[0])

    assert _refresh("rt-0") is not None
    now[0] += replay._SUCCESS_TTL + 10
    provider.refresh_entered.clear()
    provider.allow_refresh.clear()
    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(_refresh, "rt-0")
        assert provider.refresh_entered.wait(3)
        follower = pool.submit(_refresh, "rt-1")
        # While the leader holds Portal I/O, the follower must wait on chain.lock, not enter the
        # provider. On a no-chain-lock mutation the follower's entry sets second_entered here.
        assert not provider.second_entered.wait(timeout=0.15)
        assert provider.max_active == 1
        provider.allow_refresh.set()
        assert leader.result(5) is not None
        assert follower.result(5) is not None
    assert provider.reuse_attempts == 0 and not provider.revoked


def test_chain_link_expiry_during_rotation_keeps_waiting_descendant(monkeypatch):
    provider = _StrictChainProvider()
    register_provider(provider)
    now = [1000.0]
    monkeypatch.setattr(replay.time, "monotonic", lambda: now[0])
    original_refresh_in_chain = replay._refresh_in_chain
    descendant_resolved = threading.Event()

    def mark_descendant_resolved(provider_arg, token, chain):
        if token == "rt-1":
            descendant_resolved.set()
        return original_refresh_in_chain(provider_arg, token, chain)

    monkeypatch.setattr(replay, "_refresh_in_chain", mark_descendant_resolved)
    assert _refresh("rt-0") is not None
    now[0] += replay._SUCCESS_TTL + 10
    provider.refresh_entered.clear()
    provider.allow_refresh.clear()

    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(_refresh, "rt-0")
        assert provider.refresh_entered.wait(3)
        follower = pool.submit(_refresh, "rt-1")
        assert descendant_resolved.wait(3)

        # Expire every mapping while the leader is in Portal I/O. The follower no longer appears
        # in the map, but its already-resolved chain must still advance to the leader's new tip.
        now[0] += replay._CHAIN_LINK_TTL
        with replay._guard:
            replay._prune_chain_links(now[0])
        provider.allow_refresh.set()

        rotated = leader.result(5)
        descended = follower.result(5)

    assert rotated is not None and rotated[0].refresh_token == "rt-2"
    assert descended is not None and descended[0].refresh_token == "rt-2"
    assert provider.calls == 2
    assert provider.reuse_attempts == 0 and not provider.revoked


def test_consumed_tip_link_is_relinked_when_ancestor_rotates_the_tip(monkeypatch):
    provider = _StrictChainProvider()
    register_provider(provider)
    now = [2000.0]
    monkeypatch.setattr(replay.time, "monotonic", lambda: now[0])

    first, _ = _refresh("rt-0")
    assert first is not None  # tip rt-1 issued at t=2000 (link expiry 2300)

    # Ancestor-driven rotation of tip rt-1 at t=2290 (past the grace window) must re-link the
    # consumed tip on the rotation clock, not leave its link expiring at 2300.
    now[0] += replay._CHAIN_LINK_TTL - 10
    rotated, _ = _refresh("rt-0")
    assert rotated is not None and rotated.refresh_token == "rt-2"

    # rt-1 retry at t=2310 (20s after being consumed): must resolve to the chain's rt-2 session
    # instead of falling through to the legacy path and replaying the consumed RT.
    now[0] = 2310.0
    result = _refresh("rt-1")
    retried = result[0] if result is not None else None
    assert retried is not None and retried.refresh_token == "rt-2"
    assert provider.reuse_attempts == 0 and not provider.revoked


def test_ancestor_chain_link_expires_without_renewal_on_grace_hits(monkeypatch):
    provider = _StrictChainProvider()
    register_provider(provider)
    now = [2000.0]
    monkeypatch.setattr(replay.time, "monotonic", lambda: now[0])

    assert _refresh("rt-0") is not None  # tip rt-1; rt-0's own link expires at t=2300

    # Repeated ancestor retries keep rotating the chain tip, but they must not renew rt-0's link.
    now[0] += 50  # t=2050, outside the 30s grace window but inside the link TTL
    assert _refresh("rt-0") is not None
    now[0] += 50  # t=2100
    assert _refresh("rt-0") is not None

    # Past rt-0's fixed 300s link expiry, a stale ancestor retry falls back to the legacy path,
    # and a strict reuse-detecting IdP refuses it rather than being kept alive indefinitely.
    now[0] = 2301.0
    result = _refresh("rt-0")
    assert result is None and provider.reuse_attempts == 1 and provider.revoked

