"""A Nous 401 on a still-valid agent key must not kill the turn in ~1.5 s.

Nov 1 2026 incident: Nous answered ``401 {"error": "authentication required"}`` in bursts for
unexpired agent keys. Two invariants pinned here:

1. The forced refresh after a 401 compares the store against the bearer the request actually
   sent. A pool row that is older than the agent's key (the pre-expiry adoption swaps the agent's
   key without touching its pool row) must not "adopt" the store's key when that key IS the one
   that just failed: that replayed the dead bearer with no refresh at all.
2. One Nous 401 episode redeems the refresh token at most once; later 401s on the fresh,
   unexpired key back off and retry instead of re-minting or giving up after three tries.
"""

import time

import hermes_cli.auth as auth_mod
from hermes_cli import auth_nous
from agent.agent_runtime_helpers import _recover_auth_failure
from agent.credential_pool import load_pool

from tests.hermes_cli.test_auth_nous_provider import _invoke_jwt, _setup_nous_auth


def _future(seconds: int) -> str:
    return auth_mod.datetime.fromtimestamp(time.time() + seconds, tz=auth_mod.timezone.utc).isoformat()


def _seed(hermes_home, token: str, refresh_token: str) -> None:
    _setup_nous_auth(hermes_home, access_token=token, refresh_token=refresh_token,
                     scope=auth_mod.DEFAULT_NOUS_SCOPE, expires_at=_future(3000), expires_in=3000)


def _peer_rotates(hermes_home, token: str) -> None:
    """Another process rotated the grant: the store's invoke JWT is also its agent key, on the
    canonical Nous route (the route a real Portal refresh persists)."""
    import json
    _setup_nous_auth(hermes_home, access_token=token, refresh_token="rt-peer", scope=auth_mod.DEFAULT_NOUS_SCOPE,
                     expires_at=_future(3500), expires_in=3500, agent_key=token, agent_key_expires_at=_future(3500))
    path = hermes_home / "auth.json"
    store = json.loads(path.read_text())
    store["providers"]["nous"]["inference_base_url"] = auth_mod.DEFAULT_NOUS_INFERENCE_URL
    path.write_text(json.dumps(store))


def _count_refresh_posts(monkeypatch) -> list[str]:
    posts: list[str] = []

    def _fake_refresh_access_token(*, client, portal_base_url, client_id, refresh_token, scope=None, access_token=None):
        posts.append(refresh_token)
        return {"access_token": _invoke_jwt(seconds=3600), "refresh_token": f"rt-minted-{len(posts)}",
                "expires_in": 3600, "token_type": "Bearer", "scope": auth_mod.DEFAULT_NOUS_SCOPE}

    monkeypatch.setattr(auth_mod, "_refresh_access_token", _fake_refresh_access_token)
    monkeypatch.setattr(auth_nous, "_refresh_access_token", _fake_refresh_access_token)
    return posts


def test_forced_refresh_never_adopts_the_bearer_that_just_failed(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    _seed(hermes_home, _invoke_jwt(seconds=2000), "rt-old")
    pool = load_pool("nous")  # this process's pool row: the older key
    (entry,) = pool.entries()
    # Another agent in the process adopted the rotated key from the store; the request sent it
    # and Nous rejected it.
    failing = _invoke_jwt(seconds=3000)
    _seed(hermes_home, failing, "rt-current")
    posts = _count_refresh_posts(monkeypatch)

    refreshed = pool.try_refresh_matching(api_key_hint=failing, credential_id=entry.id)

    assert refreshed is not None
    assert refreshed.runtime_api_key != failing, "the 'refresh' handed back the bearer that just 401'd"
    assert posts == ["rt-current"], f"expected exactly one real refresh POST, got {posts}"


class _Agent:
    provider = "nous"
    api_mode = "chat_completions"
    log_prefix = ""
    _interrupt_requested = False

    def __init__(self, api_key: str, base_url: str = "https://inference.example.com/v1") -> None:
        self.api_key, self.base_url = api_key, base_url  # default: the fixture store's own route
        self.swapped: list[str] = []

    def _is_entitlement_failure(self, *_a) -> bool:
        return False

    def _swap_credential(self, entry) -> bool:
        self.api_key = entry.runtime_api_key
        self.base_url = entry.runtime_base_url or self.base_url
        self.swapped.append(entry.runtime_api_key)
        return True

    def _vprint(self, *_a, **_k) -> None:
        pass

    def _touch_activity(self, *_a) -> None:
        pass


def test_one_refresh_per_episode_then_bounded_backoff(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    key = _invoke_jwt(seconds=3000)
    _seed(hermes_home, key, "rt-seed")
    pool = load_pool("nous")
    (entry,) = pool.entries()
    posts = _count_refresh_posts(monkeypatch)
    try:  # absent on base: let the refresh-POST count, not an ImportError, be what fails there
        from agent import credential_auth_recovery
        monkeypatch.setattr(credential_auth_recovery, "TRANSIENT_AUTH_BACKOFF_S", (0.01, 0.02, 0.03))
    except ImportError:
        pass
    agent = _Agent(key)
    agent._credential_pool_entry_id = entry.id

    def _on_401():
        return _recover_auth_failure(
            agent, pool, status_code=401, has_retried_429=False,
            error_context={"message": "authentication required"}, api_key_hint=agent.api_key,
            credential_id=entry.id, rotate_and_swap=lambda *_a: False)

    # Nous keeps refusing a key that is valid: refresh once, then three backoff retries.
    outcomes = [_on_401()[0] for _ in range(5)]

    assert outcomes == [True, True, True, True, False], outcomes
    assert len(posts) == 1, f"one 401 episode redeemed the refresh token {len(posts)}x"
    assert agent.swapped and set(agent.swapped[1:]) == {agent.swapped[0]}, (
        "backoff retries must keep the freshly minted key, not re-mint")


def test_a_401_retries_at_once_with_a_key_a_peer_rotated_into_the_store(tmp_path, monkeypatch):
    """Another process rotated the grant after this episode's one refresh: the store already holds a
    different key, so the retry uses it immediately (no refresh POST, no 5 s backoff)."""
    from agent import credential_auth_recovery
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    _seed(hermes_home, _invoke_jwt(seconds=3000), "rt-seed")
    pool = load_pool("nous")
    (entry,) = pool.entries()
    posts = _count_refresh_posts(monkeypatch)
    waits: list[float] = []
    monkeypatch.setattr(credential_auth_recovery, "_interruptible_wait", lambda _agent, s: waits.append(s) or True)
    agent = _Agent(entry.runtime_api_key)

    def _on_401():
        return _recover_auth_failure(
            agent, pool, status_code=401, has_retried_429=False,
            error_context={"message": "authentication required"}, api_key_hint=agent.api_key,
            credential_id=entry.id, rotate_and_swap=lambda *_a: False)

    assert _on_401()[0] is True and len(posts) == 1  # the episode's one forced refresh
    rotated = _invoke_jwt(seconds=3500)
    _peer_rotates(hermes_home, rotated)
    assert _on_401()[0] is True

    assert agent.api_key == rotated, "the retry must use the key the store holds now"
    assert waits == [], f"waited {waits}s although the store already held a different key"
    assert len(posts) == 1, "adopting a peer's key must not redeem the refresh token again"


def test_a_store_that_keeps_changing_gets_bounded_fast_retries_and_a_stop_ends_them(tmp_path, monkeypatch):
    """Different is not newer: a store flipping between keys must not retry forever, never back
    onto a key that already failed, and never past a stop request."""
    from agent import credential_auth_recovery
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    _seed(hermes_home, _invoke_jwt(seconds=3000), "rt-seed")
    pool = load_pool("nous")
    (entry,) = pool.entries()
    posts = _count_refresh_posts(monkeypatch)
    waits: list[float] = []
    monkeypatch.setattr(credential_auth_recovery, "_interruptible_wait", lambda _agent, s: waits.append(s) or True)
    agent = _Agent(entry.runtime_api_key)

    def _store(key):
        _peer_rotates(hermes_home, key)

    def _on_401():
        return _recover_auth_failure(
            agent, pool, status_code=401, has_retried_429=False,
            error_context={"message": "authentication required"}, api_key_hint=agent.api_key,
            credential_id=entry.id, rotate_and_swap=lambda *_a: False)[0]

    assert _on_401() is True and len(posts) == 1  # the episode's one forced refresh
    keys = [_invoke_jwt(seconds=3500 - n) for n in range(12)]
    agent._interrupt_requested = True
    _store(keys[0])
    held = agent.api_key
    assert _on_401() is False and agent.api_key == held, "retried after the user asked to stop"
    agent._interrupt_requested = False

    outcomes, fast = [], []
    for n in range(1, 12):
        _store(keys[n % 2])  # a store flipping between two keys
        before = len(waits)
        outcomes.append(_on_401())
        fast.append(len(waits) == before)
        if outcomes[-1] is False:
            break
    assert outcomes[-1] is False, f"a flipping store kept the episode alive: {outcomes}"
    assert sum(fast[:-1]) <= 2, f"more than two immediate retries in one episode: {fast}"
    assert len(waits) == 3 and len(posts) == 1


def test_a_401_retry_never_moves_the_key_to_a_non_nous_stored_route(tmp_path, monkeypatch):
    """The store's row carries a non-canonical inference URL (the fixture's example host): neither
    the immediate nor the delayed retry may send the agent's key there."""
    from agent import credential_auth_recovery
    hermes_home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    monkeypatch.delenv("NOUS_INFERENCE_BASE_URL", raising=False)
    _seed(hermes_home, _invoke_jwt(seconds=3000), "rt-seed")
    pool = load_pool("nous")
    (entry,) = pool.entries()
    monkeypatch.setattr(credential_auth_recovery, "_interruptible_wait", lambda *_a: True)
    canonical = "https://inference-api.nousresearch.com/v1"
    agent = _Agent(entry.runtime_api_key, base_url=canonical)
    agent._auth_pool_refresh_counts = {("nous", entry.id): {"refreshes": 1, "waits": 0, "last": time.monotonic()}}
    rotated = _invoke_jwt(seconds=3500)
    _setup_nous_auth(hermes_home, access_token=rotated, refresh_token="rt-peer", scope=auth_mod.DEFAULT_NOUS_SCOPE,
                     expires_at=_future(3500), expires_in=3500, agent_key=rotated, agent_key_expires_at=_future(3500))

    for _ in range(2):  # the immediate path, then the delayed one
        _recover_auth_failure(
            agent, pool, status_code=401, has_retried_429=False,
            error_context={"message": "authentication required"}, api_key_hint=agent.api_key,
            credential_id=entry.id, rotate_and_swap=lambda *_a: False)

    assert agent.base_url == canonical, f"the key moved to the stored route {agent.base_url}"


def test_a_served_response_does_not_hand_back_the_spent_nous_refresh(tmp_path, monkeypatch):
    from agent import credential_auth_recovery
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    _seed(tmp_path / "hermes", _invoke_jwt(seconds=3000), "rt-seed")
    pool = load_pool("nous")
    (entry,) = pool.entries()
    posts = _count_refresh_posts(monkeypatch)
    monkeypatch.setattr(credential_auth_recovery, "TRANSIENT_AUTH_BACKOFF_S", (0.01, 0.02, 0.03))
    agent = _Agent(entry.runtime_api_key)

    def _on_401():
        return _recover_auth_failure(
            agent, pool, status_code=401, has_retried_429=False,
            error_context={"message": "authentication required"}, api_key_hint=agent.api_key,
            credential_id=entry.id, rotate_and_swap=lambda *_a: False)

    assert _on_401()[0] is True
    credential_auth_recovery.end_auth_episodes(agent)
    assert _on_401()[0] is True

    assert len(posts) == 1, "a served response must not re-open the turn's one forced Nous refresh"
