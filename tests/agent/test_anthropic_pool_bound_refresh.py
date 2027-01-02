"""Pre-request Anthropic refresh must keep the pool-bound account on the wire.

``_try_refresh_anthropic_client_credentials`` runs before every native Anthropic
request. On a pool-bound agent it used to call the global ``resolve_anthropic_token``
(env vars, Claude Code credentials, first pool row) and rebuild the client with
whatever that returned, reverting pool rotation while 429/401 attribution still
pointed at the bound entry.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import httpx
import pytest

from agent import anthropic_adapter, anthropic_credentials
from agent.credential_pool import STATUS_DEAD, CredentialPool, PooledCredential, load_pool
from agent.credential_pool_bound_refresh import refresh_bound_entry
from agent.runtime_scope import bind_profile_scope
from hermes_cli.auth import (
    _auth_store_lock, read_credential_pool, suppress_credential_source, unsuppress_credential_source,
    write_credential_pool)
from run_agent import AIAgent


BOUND = "sk-ant-oat01-bound-account-test-only"
OTHER = "sk-ant-oat01-other-account-test-only"
CLI = "sk-ant-oat01-claude-code-login-test-only"
RENEWED = "sk-ant-oat01-bound-account-renewed-test-only"


def _entry(entry_id: str, token: str, priority: int, **overrides) -> PooledCredential:
    entry = PooledCredential(
        provider="anthropic", id=entry_id, label=entry_id, auth_type="oauth", priority=priority,
        source="manual:hermes_pkce", access_token=token, refresh_token=f"fake-refresh-{entry_id}",
        expires_at_ms=int((time.time() + 3600) * 1000), base_url="https://api.anthropic.com",
    )
    return replace(entry, **overrides)


@pytest.fixture
def pool(tmp_path, monkeypatch):
    """Two pooled accounts plus a Claude Code login the global resolver would pick first."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cli_dir = tmp_path / ".claude"
    cli_dir.mkdir()
    (cli_dir / ".credentials.json").write_text(json.dumps({
        "claudeAiOauth": {"accessToken": CLI, "expiresAt": int((time.time() + 3600) * 1000)},
    }), encoding="utf-8")
    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text("model:\n  provider: anthropic\n", encoding="utf-8")
    (home / "auth.json").write_text(json.dumps({
        "credential_pool": {"anthropic": [_entry("first", OTHER, 0).to_dict(), _entry("second", BOUND, 1).to_dict()]},
        "suppressed_sources": {"anthropic": ["claude_code"]},
    }), encoding="utf-8")
    return load_pool("anthropic")


@pytest.fixture
def no_refresh_post(monkeypatch):
    refresh = Mock(side_effect=AssertionError("a healthy token must not be renewed"))
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure", refresh)
    return refresh


@pytest.fixture
def wire(monkeypatch):
    captured = []

    def send(client, request, **kwargs):
        captured.append(request)
        return httpx.Response(200, request=request, json={
            "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-test",
            "content": [{"type": "text", "text": "OK"}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })

    monkeypatch.setattr(httpx.Client, "send", send)
    return captured


def _agent(pool, entry_id="second"):
    entry = next(e for e in pool.entries() if e.id == entry_id)
    agent = AIAgent.__new__(AIAgent)
    agent.provider, agent.model, agent.api_mode = "anthropic", "claude-test", "anthropic_messages"
    agent.base_url = agent._anthropic_base_url = "https://api.anthropic.com"
    agent.api_key = agent._anthropic_api_key = entry.runtime_api_key
    agent._credential_pool, agent._credential_pool_entry_id = pool, entry.id
    agent._oauth_1m_beta_disabled = False
    agent._anthropic_client = anthropic_adapter.build_anthropic_client(entry.runtime_api_key, agent.base_url)
    return agent


def _send(agent):
    client = agent._create_request_anthropic_client(reason="pool_bound_refresh_test")
    try:
        client.messages.create(model=agent.model, max_tokens=8, messages=[{"role": "user", "content": "OK"}])
    finally:
        agent._close_request_anthropic_client(client, reason="request_error_cleanup")
        agent._anthropic_client.close()


def test_rotated_account_stays_on_the_wire(pool, wire, no_refresh_post):
    """After rotation to the second entry, the next request must not revert to another account."""
    pool.select()  # The pool cursor is on "first"; the agent is bound to "second" (post-rotation).
    agent = _agent(pool, "second")
    _send(agent)
    assert wire[0].headers["Authorization"] == f"Bearer {BOUND}"
    assert agent.api_key == agent._anthropic_api_key == BOUND
    assert agent._credential_pool_entry_id == "second"
    assert pool.current().id == "first"  # A pre-request refresh never moves the cursor.
    no_refresh_post.assert_not_called()


def test_expiring_bound_entry_renews_in_place_and_keeps_attribution(pool, wire, monkeypatch):
    entry = next(e for e in pool.entries() if e.id == "second")
    pool._replace_entry(entry, replace(entry, expires_at_ms=int(time.time() * 1000) - 1))
    refresh = Mock(return_value={
        "access_token": RENEWED, "refresh_token": "fake-refresh-second-next",
        "expires_at_ms": int((time.time() + 3600) * 1000),
    })
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure", refresh)
    agent = _agent(pool, "second")
    _send(agent)
    assert wire[0].headers["Authorization"] == f"Bearer {RENEWED}"
    assert agent.api_key == agent._anthropic_api_key == RENEWED
    assert agent._credential_pool_entry_id == "second"
    assert pool.entry_id_for_api_key(agent.api_key) == "second"
    refresh.assert_called_once_with("fake-refresh-second", use_json=True)
    assert agent._try_refresh_anthropic_client_credentials() is False  # Fresh now: no second POST.
    assert refresh.call_count == 1


def test_in_place_renewal_moves_every_holder_of_the_revoked_token(pool, no_refresh_post):
    """A renewal revokes the old token: the compressor and fallback-restore snapshot must follow it."""
    from types import SimpleNamespace
    agent = _agent(pool, "second")
    agent.context_compressor = SimpleNamespace(api_key=BOUND)
    agent._primary_runtime = {"api_key": BOUND, "anthropic_api_key": BOUND, "compressor_api_key": BOUND}
    entry = next(e for e in pool.entries() if e.id == "second")
    pool._replace_entry(entry, replace(entry, access_token=RENEWED))
    assert agent._try_refresh_anthropic_client_credentials() is True
    assert agent.context_compressor.api_key == RENEWED
    assert set(agent._primary_runtime[k] for k in ("api_key", "anthropic_api_key", "compressor_api_key")) == {RENEWED}
    agent._anthropic_client.close()


def test_bound_entry_renewed_elsewhere_is_adopted(pool, no_refresh_post):
    agent = _agent(pool, "second")
    entry = next(e for e in pool.entries() if e.id == "second")
    pool._replace_entry(entry, replace(entry, access_token=RENEWED))
    assert agent._try_refresh_anthropic_client_credentials() is True
    assert agent.api_key == agent._anthropic_api_key == RENEWED
    assert agent._credential_pool_entry_id == "second"
    agent._anthropic_client.close()


def test_key_binding_beats_a_stale_entry_id(pool, no_refresh_post):
    agent = _agent(pool, "second")
    agent._credential_pool_entry_id = "first"
    assert agent._try_refresh_anthropic_client_credentials() is True
    assert agent.api_key == agent._anthropic_api_key == BOUND
    assert agent._credential_pool_entry_id == "second"
    agent._anthropic_client.close()


def test_missing_bound_entry_keeps_its_key_instead_of_borrowing(pool, no_refresh_post):
    agent = _agent(pool, "second")
    agent._credential_pool = CredentialPool("anthropic", [])
    assert agent._try_refresh_anthropic_client_credentials() is False
    assert agent.api_key == agent._anthropic_api_key == BOUND
    agent._anthropic_client.close()


def test_unknown_binding_without_a_key_does_not_fall_back_to_the_cursor(pool, no_refresh_post):
    agent = _agent(pool, "second")
    agent.api_key, agent._credential_pool_entry_id = "", "removed-entry"
    assert agent._try_refresh_anthropic_client_credentials() is False
    assert agent._anthropic_api_key == BOUND
    agent._anthropic_client.close()


@pytest.mark.parametrize("auth_type,token", [("api_key", "sk-ant-api03-test-only"), ("oauth", BOUND)])
def test_unrefreshable_bound_entry_is_not_benched(pool, auth_type, token):
    entry = replace(pool.entries()[1], auth_type=auth_type, access_token=token, refresh_token=None, expires_at_ms=1)
    single = CredentialPool("anthropic", [entry])
    agent = _agent(single, entry.id)
    assert agent._try_refresh_anthropic_client_credentials() is False
    assert single.entries()[0].last_status is None
    assert agent.api_key == agent._anthropic_api_key == token
    agent._anthropic_client.close()


def test_borrowed_claude_code_entry_follows_its_own_file(pool, no_refresh_post, tmp_path):
    """A bound ``claude_code`` row adopts the CLI's out-of-band rotation of that same login."""
    unsuppress_credential_source("anthropic", "claude_code")  # the fixture removed it; here it is in use
    borrowed = _entry("cli", OTHER, 0, source="claude_code", refresh_token="fake-refresh-cli")
    single = CredentialPool("anthropic", [borrowed])
    agent = _agent(single, "cli")
    assert agent._try_refresh_anthropic_client_credentials() is True
    assert agent.api_key == agent._anthropic_api_key == CLI
    assert agent._credential_pool_entry_id == "cli"
    agent._anthropic_client.close()


@pytest.mark.parametrize("other_account", [False, True])
def test_an_open_chat_stops_sending_a_disconnected_claude_code_login(pool, wire, no_refresh_post, other_account):
    """Disconnect ends the use of the token the chat holds in memory; connecting again resumes the chat."""
    unsuppress_credential_source("anthropic", "claude_code")
    if not other_account:
        write_credential_pool("anthropic", [], removed_ids=["first", "second"])
    live = load_pool("anthropic")
    agent = _agent(live, next(e.id for e in live.entries() if e.source == "claude_code"))
    _send(agent)
    suppress_credential_source("anthropic", "claude_code")
    load_pool("anthropic")  # any other reader prunes the stored row
    for _ in range(2):  # the turn's retry must not fall back to the token either
        if other_account:
            _send(agent)
        else:
            with pytest.raises(ValueError, match="disconnected in Hermes"):
                _send(agent)
    sent = [request.headers["Authorization"] for request in wire]
    assert sent == [f"Bearer {CLI}"] + [f"Bearer {OTHER}"] * (2 if other_account else 0)
    if not other_account:
        unsuppress_credential_source("anthropic", "claude_code")
        _send(agent)
        assert wire[-1].headers["Authorization"] == f"Bearer {CLI}"


def test_a_disconnected_chat_never_moves_to_another_server(pool, wire, no_refresh_post):
    """The pool can hold a key for a proxy; the chat's messages must not go there (#68237)."""
    unsuppress_credential_source("anthropic", "claude_code")
    proxied = _entry("proxy", OTHER, 0, base_url="https://proxy.example.com")
    write_credential_pool("anthropic", [proxied.to_dict()], removed_ids=["first", "second"])
    live = load_pool("anthropic")
    agent = _agent(live, next(e.id for e in live.entries() if e.source == "claude_code"))
    suppress_credential_source("anthropic", "claude_code")
    with pytest.raises(ValueError, match="disconnected in Hermes"):
        _send(agent)
    assert wire == [] and agent.base_url == "https://api.anthropic.com"


def test_a_login_hermes_just_renewed_is_disconnected_too(pool, wire, monkeypatch):
    """The renewed token was never read from the file, only written there."""
    unsuppress_credential_source("anthropic", "claude_code")
    borrowed = _entry("cli", CLI, 0, source="claude_code", expires_at_ms=int(time.time() * 1000) - 1)
    path = anthropic_credentials.claude_code_credentials_path()
    path.write_text(json.dumps({"claudeAiOauth": {
        "accessToken": CLI, "refreshToken": borrowed.refresh_token, "expiresAt": borrowed.expires_at_ms}}), encoding="utf-8")
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure", lambda *_a, **_kw: {
        "access_token": RENEWED, "refresh_token": "fake-refresh-next", "expires_at_ms": int((time.time() + 3600) * 1000)})
    agent = _agent(CredentialPool("anthropic", [borrowed]), "cli")
    _send(agent)
    suppress_credential_source("anthropic", "claude_code")
    with pytest.raises(ValueError, match="disconnected in Hermes"):
        _send(agent)
    assert [request.headers["Authorization"] for request in wire] == [f"Bearer {RENEWED}"]


@pytest.mark.parametrize("change", ["remove", "bench", "undated", "relogin", "disable", "peer_login_dead",
                                    "peer_login_bench_then_relogin"])
def test_bound_claude_code_respects_peer_changes(tmp_path, monkeypatch, no_refresh_post, change):
    from types import SimpleNamespace

    from hermes_cli.auth_commands import auth_remove_command

    def login(token, refresh, expires_in):
        (tmp_path / ".credentials.json").write_text(json.dumps({"claudeAiOauth": {
            "accessToken": token, "refreshToken": refresh, "expiresAt": int((time.time() + expires_in) * 1000),
        }}), encoding="utf-8")

    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text("model:\n  provider: anthropic\n", encoding="utf-8")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    login(CLI, "fake-refresh-cli", 3600 if change == "disable" else -1)
    live = load_pool("anthropic")
    row, = live.entries()
    assert row.source == "claude_code"
    if change == "remove":
        auth_remove_command(SimpleNamespace(provider="anthropic", target="1"))
        assert not load_pool("anthropic").entries()
    elif change == "disable":
        (home / "config.yaml").write_text(
            "auth:\n  adopt_external_logins: false\n", encoding="utf-8")
    else:
        if change == "peer_login_dead":  # another process saw the next login and recorded it dead
            login(RENEWED, "fake-next", -1)
        if change == "peer_login_bench_then_relogin":  # a peer benched a login this process never saw
            login(OTHER, "fake-other", 3600)
        peer = load_pool("anthropic")
        if change in ("undated", "peer_login_dead"):
            peer._adopt(peer.entries()[0], last_status="dead", last_status_at=None)
        else:
            peer._mark_exhausted(peer.entries()[0], 429, {"reset_at": time.time() + 7200})
        if change in ("relogin", "peer_login_bench_then_relogin"):
            login(RENEWED, "fake-next", 3600)

    result = refresh_bound_entry(live, row.id)
    no_refresh_post.assert_not_called()
    if change in ("relogin", "peer_login_bench_then_relogin"):
        assert result is not None and result.access_token == RENEWED
        # The previous login's bench stays in the store; it must not catch the new login later.
        again = refresh_bound_entry(live, row.id)
        assert again is not None and again.access_token == RENEWED
        return
    assert result is None
    if change == "remove":
        assert not live.entries()
    elif change in ("bench", "undated"):
        assert live.entries()[0].access_token == CLI
        expected = "dead" if change == "undated" else "exhausted"
        assert load_pool("anthropic").entries()[0].last_status == expected


def test_unbound_agent_keeps_the_global_resolver(pool, monkeypatch):
    agent = _agent(pool, "second")
    agent._credential_pool = None
    monkeypatch.setattr(anthropic_credentials, "resolve_anthropic_token", lambda **_: RENEWED)
    assert agent._try_refresh_anthropic_client_credentials() is True
    assert agent._anthropic_api_key == RENEWED
    agent._anthropic_client.close()


@pytest.mark.parametrize("provider,base", [
    ("minimax", "https://api.minimax.io/anthropic"),
    ("anthropic", "https://example.azure.com/anthropic"),
])
def test_non_native_routes_are_unchanged(pool, provider, base):
    agent = _agent(pool, "second")
    agent.provider, agent._anthropic_base_url = provider, base
    assert agent._try_refresh_anthropic_client_credentials() is False
    assert agent.api_key == agent._anthropic_api_key == BOUND
    agent._anthropic_client.close()


def test_benched_bound_entry_is_neither_renewed_nor_revived(pool, monkeypatch):
    """A row the pool benched (refresh cap, 401/429) keeps its status and spends no grant before the request."""
    refresh = Mock(return_value={"access_token": RENEWED, "refresh_token": "fake-refresh-second-next",
                                 "expires_at_ms": int((time.time() + 3600) * 1000)})
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure", refresh)
    entry = next(e for e in pool.entries() if e.id == "second")
    pool._replace_entry(entry, replace(entry, expires_at_ms=1, last_status="exhausted", last_status_at=time.time(),
                                       last_error_code=401, last_error_reset_at=time.time() + 600))
    agent = _agent(pool, "second")
    assert agent._try_refresh_anthropic_client_credentials() is False
    assert next(e for e in pool.entries() if e.id == "second").last_status == "exhausted"
    assert agent.api_key == agent._anthropic_api_key == BOUND
    refresh.assert_not_called()
    agent._anthropic_client.close()


def test_peer_cooldown_does_not_downgrade_dead_bound_row(pool, no_refresh_post):
    entry = next(e for e in pool.entries() if e.id == "second")
    pool._replace_entry(entry, replace(entry, last_status="dead", last_status_at=time.time() - 60))
    peer = load_pool("anthropic")
    peer._mark_exhausted(next(e for e in peer.entries() if e.id == entry.id), 429)
    assert refresh_bound_entry(pool, entry.id) is None
    assert next(e for e in pool.entries() if e.id == entry.id).last_status == "dead"


@pytest.mark.parametrize("case", ["extend", "delayedDead", "undatedDead", "undatedBench", "equalExtension"])
def test_bound_row_honours_stored_bench(pool, no_refresh_post, case):
    entry = next(e for e in pool.entries() if e.id == "second")
    entry = pool._adopt(entry, expires_at_ms=1)
    peer = load_pool("anthropic")
    other = next(e for e in peer.entries() if e.id == entry.id)
    now = time.time()
    if case in ("extend", "delayedDead", "equalExtension"):
        pool._adopt(entry, last_status="exhausted", last_status_at=now - 7200,
                    last_error_code=429, last_error_reset_at=now - 60)
    if case == "extend":
        peer._mark_exhausted(other, 429, {"reset_at": now + 600})
    elif case in ("delayedDead", "undatedDead"):
        peer._adopt(other, last_status="dead", last_status_at=now - 7250 if case == "delayedDead" else None)
    else:
        peer._adopt(other, last_status="exhausted", last_status_at=now - 7200 if case == "equalExtension" else None,
                    last_error_code=429, last_error_reset_at=now + 600)

    result = refresh_bound_entry(pool, entry.id)
    no_refresh_post.assert_not_called()
    assert result is None
    if case in ("delayedDead", "undatedDead"):
        assert next(e for e in pool.entries() if e.id == entry.id).last_status == "dead"


def test_bound_row_does_not_inherit_the_previous_pairs_bench(pool, no_refresh_post):
    entry = next(e for e in pool.entries() if e.id == "second")
    newer = replace(entry, access_token=RENEWED, refresh_token="fake-next")
    pool._replace_entry(entry, newer)
    peer = load_pool("anthropic")
    peer._mark_exhausted(next(e for e in peer.entries() if e.id == entry.id), 429)
    assert refresh_bound_entry(pool, entry.id) == newer


def test_peer_process_rotation_of_the_bound_row_goes_out_on_the_next_request(pool, wire, no_refresh_post):
    """Another process renewed the bound row in auth.json: send its token, not the revoked one."""
    home = Path(os.environ["HERMES_HOME"])
    store = json.loads((home / "auth.json").read_text(encoding="utf-8-sig"))
    for row in store["credential_pool"]["anthropic"]:
        if row["id"] == "second":
            row.update(access_token=RENEWED, refresh_token="fake-refresh-second-next")
    (home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    agent = _agent(pool, "second")
    _send(agent)
    assert wire[0].headers["Authorization"] == f"Bearer {RENEWED}"
    assert agent._credential_pool_entry_id == "second"


def test_bound_row_removed_by_another_process_is_not_renewed_or_resurrected(pool, monkeypatch):
    """`hermes auth remove` in another process deleted the bound account: no grant is spent and the row stays gone."""
    refresh = Mock(return_value={"access_token": RENEWED, "refresh_token": "fake-refresh-second-next",
                                 "expires_at_ms": int((time.time() + 3600) * 1000)})
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure", refresh)
    entry = next(e for e in pool.entries() if e.id == "second")
    pool._replace_entry(entry, replace(entry, expires_at_ms=int(time.time() * 1000) - 1))
    agent = _agent(pool, "second")
    assert load_pool("anthropic").remove_index(2).id == "second"  # the peer process's `hermes auth remove`
    assert agent._try_refresh_anthropic_client_credentials() is False
    refresh.assert_not_called()
    store = json.loads((Path(os.environ["HERMES_HOME"]) / "auth.json").read_text(encoding="utf-8-sig"))
    assert [row["id"] for row in store["credential_pool"]["anthropic"]] == ["first"]
    assert "second" not in [e.id for e in pool.entries()]
    agent._anthropic_client.close()


def _use_previous_refresh_signature(pool, monkeypatch):
    """A pool held across an update still has v1.0.4's method, without the recheck callback."""
    refresh = pool._refresh_entry

    def previous(entry, *, force, failed_key=None, allow_post=True):
        return refresh(entry, force=force, failed_key=failed_key, allow_post=allow_post)

    monkeypatch.setattr(pool, "_refresh_entry", previous)


@pytest.mark.parametrize("previous", [False, True], ids=["current", "previous"])
@pytest.mark.parametrize("source", ["claude_code", "manual:hermes_pkce"])
@pytest.mark.parametrize("change", ["remove", "bench", "rotate_bench", "rotate", "unchanged"])
def test_bound_renewal_observes_peer_commit_while_waiting(tmp_path, monkeypatch, source, change, previous):
    """The peer owns the store lock until renewal has passed its unlocked read."""
    def login(access, refresh, expiry):
        (tmp_path / ".credentials.json").write_text(json.dumps({"claudeAiOauth": {
            "accessToken": access, "refreshToken": refresh, "expiresAt": expiry,
        }}), encoding="utf-8")

    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text("model:\n  provider: anthropic\n", encoding="utf-8")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    due = int(time.time() * 1000) - 1
    fresh = due + 3600000
    if source == "claude_code":
        login(BOUND, "fake-refresh-seat", due)
    else:
        write_credential_pool("anthropic", [_entry("seat", BOUND, 0, expires_at_ms=due).to_dict()])
    live = load_pool("anthropic")
    row, = live.entries()
    assert row.source == source
    if previous:
        _use_previous_refresh_signature(live, monkeypatch)
    post = Mock(return_value={"access_token": RENEWED, "refresh_token": "fake-next", "expires_at_ms": fresh})
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure", post)
    waiting = Event()
    # For a file-only rotation, wait for the inner lock: a read just before taking it is stale too.
    file_only = source == "claude_code" and change == "rotate"
    lock_name = "_claude_code_credentials_lock" if file_only else "_enter_store_locks"
    enter = getattr(live, lock_name)

    def signal_then_enter(*args):
        waiting.set()
        return enter(*args)

    monkeypatch.setattr(live, lock_name, signal_then_enter)
    with ThreadPoolExecutor(max_workers=1) as worker:
        with _auth_store_lock(target_path=tmp_path / ".credentials.json" if file_only else None):
            pending = worker.submit(refresh_bound_entry, live, row.id)
            pending.add_done_callback(lambda _: waiting.set())
            assert waiting.wait(5)
            if pending.done():
                pending.result()
                pytest.fail("renewal finished before taking the lock")
            if change.startswith("rotate") and source == "claude_code":
                # A bearer-only change exposes a late read: the old method skips POST only on a new grant.
                login(OTHER, "fake-refresh-seat" if previous and file_only else "fake-peer", fresh)
            if not file_only:
                peer = load_pool("anthropic")
                if change.startswith("rotate") and source != "claude_code":
                    peer._adopt(peer.entries()[0], access_token=OTHER, refresh_token="fake-peer", expires_at_ms=fresh)
                if change == "remove":
                    peer.remove_index(1)
                elif change.endswith("bench"):
                    peer._mark_exhausted(peer.entries()[0], 429, {"reset_at": time.time() + 7200})
        result = pending.result(timeout=10)

    if change == "unchanged":
        post.assert_called_once_with("fake-refresh-seat", use_json=source != "claude_code")
        assert result.access_token == RENEWED
        return
    post.assert_not_called()
    if change == "rotate":
        assert result.access_token == OTHER
    else:
        assert result is None
        if change == "remove":
            assert not live.entries()
        else:
            assert read_credential_pool("anthropic")[0]["last_status"] == "exhausted"


@pytest.mark.parametrize("borrowed", [False, True], ids=["owner", "borrower"])
@pytest.mark.parametrize("due", [False, True], ids=["fresh", "due"])
@pytest.mark.parametrize("change", [
    "removed", "removed_after", "retained", "benched", "dead", "benched_previous", "benched_other"])
def test_bound_login_save_respects_concurrent_removal(tmp_path, monkeypatch, borrowed, due, change):
    root = Path(os.environ["HERMES_HOME"])
    config = "model:\n  provider: anthropic\n"
    (root / "config.yaml").write_text(config, encoding="utf-8")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    fresh = int((time.time() + 3600) * 1000)
    THIRD = "sk-ant-oat01-third-login-test-only"

    def login(token, grant, expiry):
        (tmp_path / ".credentials.json").write_text(json.dumps({"claudeAiOauth": {
            "accessToken": token, "refreshToken": grant, "expiresAt": expiry,
        }}), encoding="utf-8")

    login(CLI, "fake-first", fresh)
    peer = load_pool("anthropic")
    home = root / "profiles" / "child" if borrowed else root
    if borrowed:
        home.mkdir(parents=True)
        (home / "config.yaml").write_text(config, encoding="utf-8")
    with bind_profile_scope(home):
        live = load_pool("anthropic")
    row, = live.entries()
    assert row.access_token == CLI and row.id == peer.entries()[0].id
    assert (row.id in live._borrowed_root_ids) == borrowed
    login(OTHER, "fake-second", 1 if due else fresh)
    post = Mock(return_value={"access_token": RENEWED, "refresh_token": "fake-next", "expires_at_ms": fresh})
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure", post)
    saving, saved_other = Event(), Event()
    persist = live._persist

    def signal_then_save(**kwargs):
        saving.set()
        saved = persist(**kwargs)
        if change == "removed_after" and not saved_other.is_set():  # the save went through, then a removal
            saved_other.set()
            with bind_profile_scope(root):
                assert peer.remove_index(1).id == row.id
        if change == "benched_other" and not saved_other.is_set():  # a later login, benched before the re-read
            saved_other.set()
            login(THIRD, "fake-third", fresh)
            third = peer._sync_anthropic_entry_from_credentials_file(peer.entries()[0])
            peer._mark_exhausted(third, 429, {"reset_at": time.time() + 7200})
            login(OTHER, "fake-second", 1 if due else fresh)
        return saved

    def renew():
        with bind_profile_scope(home):
            return refresh_bound_entry(live, row.id)

    monkeypatch.setattr(live, "_persist", signal_then_save)
    with ThreadPoolExecutor(max_workers=1) as worker:
        with _auth_store_lock():
            pending = worker.submit(renew)
            assert saving.wait(5)
            if change == "removed":
                assert peer.remove_index(1).id == row.id
            elif change == "benched_previous":  # a different login's cooldown is not the new login's
                peer._mark_exhausted(peer.entries()[0], 429, {"reset_at": time.time() + 7200})
            elif change in ("benched", "dead"):  # the owner adopts the new login, then benches it
                adopted = peer._sync_anthropic_entry_from_credentials_file(peer.entries()[0])
                if change == "benched":
                    peer._mark_exhausted(adopted, 429, {"reset_at": time.time() + 7200})
                else:
                    peer._adopt(adopted, last_status=STATUS_DEAD, last_status_at=time.time())
        result = pending.result(timeout=10)

    if change in ("removed", "removed_after"):
        post.assert_not_called()
        assert result is None
        assert not live.entries()
        assert not read_credential_pool("anthropic")
    elif change in ("benched", "dead"):
        post.assert_not_called()
        assert result is None
        assert read_credential_pool("anthropic")[0]["last_status"] == ("exhausted" if change == "benched" else "dead")
    elif change == "benched_other":
        assert result is None or result.access_token != THIRD
        if borrowed:  # the saved bench names another login, so the new one still serves
            assert result.access_token == (RENEWED if due else OTHER)
            assert post.call_count == int(due)
    elif due:
        post.assert_called_once_with("fake-second", use_json=False)
        assert result.access_token == RENEWED
    else:
        post.assert_not_called()
        assert result.access_token == OTHER


def test_bound_previous_pool_respects_post_cap(pool, monkeypatch, no_refresh_post):
    row = next(e for e in pool.entries() if e.id == "second")
    pool._adopt(row, expires_at_ms=1)
    _use_previous_refresh_signature(pool, monkeypatch)
    assert refresh_bound_entry(pool, row.id, allow_post=False) is None
    no_refresh_post.assert_not_called()
