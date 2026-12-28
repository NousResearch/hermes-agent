"""Claude subscription refusal on the dispatched login, not a stale token (#166644)."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import pytest

from agent.credential_pool import (
    AUTH_TYPE_API_KEY, AUTH_TYPE_OAUTH, STATUS_DEAD, STATUS_EXHAUSTED, CredentialPool, PooledCredential, load_pool,
)
from hermes_cli.auth import _auth_store_lock
from hermes_constants import get_hermes_home
from tests.agent import test_run_agent as base

agent = base.agent
_mock_plugin_discovery = base._mock_plugin_discovery
_PROVIDER = "claude-subscription-directsdk-experimental"
_MODEL = "claude-sonnet-4-6"
_DENIAL = "OAuth authentication is currently not allowed for this organization"
_CODE = "oauth_not_allowed_for_organization"
_RELAY = ("Incomplete upstream response (first upstream attempt: status 403, capture incomplete, "
          "native retries denied: 0, upstream said: {}): native error")


class _Forbidden(RuntimeError):
    status_code = 403


def _login(provider, name, priority):
    return PooledCredential(
        provider=provider, id=name, label=name, priority=priority, auth_type=AUTH_TYPE_OAUTH,
        source="manual:claude_config_dir", access_token=f"claude-config-dir:{name}",
        base_url=f"process://{provider}",
    )


@pytest.mark.parametrize("message", ["Forbidden", _CODE + "_other", "not_" + _CODE, "see " + _CODE])
def test_unrelated_relay_errors_keep_normal_auth_recovery(agent, fake_pool_store, message):
    first = _login(_PROVIDER, "a", 0)
    pool = CredentialPool(_PROVIDER, [first])
    agent.provider, agent.model, agent.base_url = _PROVIDER, _MODEL, first.base_url
    agent.api_key, agent._credential_pool_entry_id = first.access_token, first.id
    agent._credential_pool = pool
    with patch.object(pool, "try_refresh_matching", return_value=None) as refresh:
        agent._recover_with_credential_pool(
            status_code=403, has_retried_429=False, error_context={"message": _RELAY.format(message)},
        )
    refresh.assert_called_once()


@pytest.mark.parametrize("denial", [_DENIAL, _RELAY.format(_CODE)])
@pytest.mark.parametrize("partial", [False, True])
def test_subscription_denial_retries_only_before_output(agent, partial, fake_pool_store, denial):
    first, second = _login(_PROVIDER, "a", 0), _login(_PROVIDER, "b", 1)
    pool = CredentialPool(_PROVIDER, [first, second])
    agent.provider, agent.model, agent.base_url = _PROVIDER, _MODEL, first.base_url
    agent.api_key, agent._credential_pool_entry_id = first.access_token, first.id
    agent._credential_pool = pool
    agent._cached_system_prompt = "Test"
    agent.compression_enabled = agent.save_trajectories = False
    calls, output = [], []
    agent.stream_delta_callback = output.append

    def send(kwargs, **_):
        calls.append((agent.api_key, kwargs["model"]))
        if len(calls) == 1:
            if partial:
                agent._fire_stream_delta("started")
            raise _Forbidden(denial)
        agent._fire_stream_delta("OK")
        return base._mock_response(content="OK")

    with (
        patch.object(agent, "_interruptible_streaming_api_call", side_effect=send),
        patch.object(agent, "_try_activate_fallback", return_value=False) as fallback,
        patch.object(pool, "try_refresh_matching", wraps=pool.try_refresh_matching) as refresh,
    ):
        result = agent.run_conversation("hello")
    refresh.assert_not_called()
    if partial:
        fallback.assert_not_called()
        assert calls == [(first.access_token, _MODEL)]
        assert output == ["started"]
        return
    assert calls == [(first.access_token, _MODEL), (second.access_token, _MODEL)]
    assert output == ["OK"] and result["final_response"] == "OK"
    assert pool.entries()[0].last_status == STATUS_EXHAUSTED
    assert (chosen := pool.select(model=_MODEL)) and chosen.id == second.id
    with patch("time.time", return_value=time.time() + 3601):
        assert (chosen := pool.select(model=_MODEL)) and chosen.id == first.id


@pytest.mark.parametrize("denial, available", [(_DENIAL, False), ("Forbidden", True), (_DENIAL, True)])
def test_only_an_eligible_subscription_can_take_over(agent, fake_pool_store, denial, available):
    provider = "anthropic"
    url = "https://api.anthropic.com"

    def login(name, priority, **fields):
        return replace(_login(provider, name, priority), source="manual:hermes_pkce", base_url=url,
                       access_token=f"login-{name}", expires_at_ms=int((time.time() + 7200) * 1000), **fields)

    first = login("first", 0)
    rows = [first, replace(login("paid", 1), auth_type=AUTH_TYPE_API_KEY),
            login("dead", 2, last_status=STATUS_DEAD),
            login("cooling", 3, model_cooldowns={_MODEL: time.time() + 600}),
            replace(login("other", 4), base_url="https://other.invalid"),
            replace(login("expired", 5), expires_at_ms=int((time.time() - 7200) * 1000))]
    if available:
        rows.append(login("next", 6))
    pool = CredentialPool(provider, rows)
    agent.provider, agent.model, agent.base_url = provider, _MODEL, url
    agent.api_mode, agent.api_key = "anthropic_messages", first.access_token
    agent._credential_pool, agent._credential_pool_entry_id = pool, first.id
    with (
        patch.object(agent, "_build_direct_anthropic_client"),
        patch.object(pool, "try_refresh_matching", wraps=pool.try_refresh_matching) as refresh,
    ):
        recovered, _ = agent._recover_with_credential_pool(
            status_code=403, has_retried_429=False, error_context={"message": denial},
        )
    refresh.assert_not_called()
    if available and denial == _DENIAL:
        assert recovered and agent.api_key == "login-next"
    else:
        assert not recovered and agent.api_key == first.access_token
        assert pool.entries()[0].last_status == first.last_status


@pytest.mark.parametrize("spare", [False, True])
def test_expiry_during_pick_never_reaches_the_client(agent, fake_pool_store, monkeypatch, spare):
    provider, url = "anthropic", "https://api.anthropic.com"
    now = int(time.time())
    rows = [replace(_login(provider, k, i), source="manual:hermes_pkce", base_url=url,
                    access_token=f"login-{k}", expires_at_ms=(now + (300 if k == "b" else 7200)) * 1000)
            for i, k in enumerate("abc" if spare else "ab")]
    pool = CredentialPool(provider, rows)
    agent.provider, agent.model, agent.base_url = provider, _MODEL, url
    agent.api_mode, agent.api_key = "anthropic_messages", "login-a"
    agent._credential_pool, agent._credential_pool_entry_id = pool, "a"
    record = pool._record_pick

    def reserve(*args, **kwargs):
        picked = record(*args, **kwargs)
        monkeypatch.setattr(time, "time", lambda: now + 300)
        return picked

    monkeypatch.setattr(pool, "_record_pick", reserve)
    with patch.object(agent, "_build_direct_anthropic_client") as build:
        recovered, _ = agent._recover_with_credential_pool(
            status_code=403, has_retried_429=False, error_context={"message": _DENIAL},
        )
        if spare:
            build.assert_called_once_with("login-c", url)
            with patch.object(agent, "_build_anthropic_client_for_key") as wire:
                agent._create_request_anthropic_client(reason="retry")
                assert wire.call_args.args[0][1] == "login-c"
        else:
            build.assert_not_called()
    assert recovered is spare
    assert (pool.entries()[0].last_status == STATUS_EXHAUSTED) is spare


@pytest.mark.parametrize("change", ["remove", "cool", "reset", "remove_at_pick", "contend"])
def test_subscription_rotation_observes_committed_changes(agent, change, monkeypatch):
    rows = [_login(_PROVIDER, k, i) for i, k in enumerate("ab")]
    if change == "reset":
        rows[1].model_cooldowns = {_MODEL: time.time() + 600}
    store = get_hermes_home() / "auth.json"
    store.write_text(json.dumps({"version": 1, "credential_pool": {_PROVIDER: [r.to_dict() for r in rows]}}))
    pool, peer = load_pool(_PROVIDER), load_pool(_PROVIDER)
    agent.provider, agent.model, agent.base_url = _PROVIDER, _MODEL, rows[0].base_url
    agent.api_key, agent._credential_pool_entry_id = rows[0].access_token, "a"
    agent._credential_pool = pool
    if change == "remove":
        assert (removed := peer.remove_index(2)) and removed.id == "b"
    elif change == "cool":
        peer.mark_exhausted_and_rotate(status_code=429, credential_id="b", model=_MODEL)
    elif change == "reset":
        assert peer.reset_status("b")
    pick = pool._record_pick
    observed = []

    def try_remove():
        # Never wait for the caller's lock: the other thread must finish inside the pick.
        with _auth_store_lock(timeout_seconds=0, target_path=store):
            peer.remove_index(2)

    def reserve(entry, available, **kwargs):
        if change == "remove_at_pick":
            # Same-thread store locks are reentrant. This removal really did commit.
            assert (removed := peer.remove_index(2)) and removed.id == "b"
            assert [r.id for r in load_pool(_PROVIDER).entries()] == ["a"]
        elif change == "contend":
            with ThreadPoolExecutor(max_workers=1) as executor:
                error = executor.submit(try_remove).exception(timeout=5)
            assert isinstance(error, TimeoutError)
        observed.append(entry.id)
        return pick(entry, available, **kwargs)

    monkeypatch.setattr(pool, "_record_pick", reserve)
    with patch.object(agent, "_swap_credential", return_value=True) as swap:
        recovered, _ = agent._recover_with_credential_pool(
            status_code=403, has_retried_429=False, error_context={"message": _DENIAL},
        )
    live = {r.id: r for r in load_pool(_PROVIDER).entries()}
    if change in ("reset", "contend"):
        assert recovered and swap.call_args.args[0].id == "b"
        assert observed == ["b"] and live["b"].request_count == 1
        assert live["a"].last_status == STATUS_EXHAUSTED
    else:
        assert not recovered and live["a"].last_status != STATUS_EXHAUSTED
        swap.assert_not_called()
        assert observed == (["b"] if change == "remove_at_pick" else [])
        assert ("b" in live) == (change == "cool")
