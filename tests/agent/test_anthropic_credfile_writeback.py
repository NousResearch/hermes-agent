"""A Hermes refresh of the borrowed Claude Code login writes back a file Claude Code still accepts.

The refresh POSTs to a loopback token endpoint (``_OAUTH_TOKEN_URLS`` points at it), so the real
request/parse/commit path runs; ``CLAUDE_CONFIG_DIR`` points the credentials file into ``tmp_path``.
"""

import json
import time
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock

import pytest

from agent import anthropic_credentials as ac


@pytest.fixture
def token_endpoint(monkeypatch):
    """Loopback OAuth token endpoint; ``state['response']`` is the JSON it returns, ``state['posts']`` counts hits."""
    state = {"response": {}, "posts": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            state["posts"] += 1
            body = json.dumps(state["response"]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(ac, "_OAUTH_TOKEN_URLS", [f"http://127.0.0.1:{server.server_port}/v1/oauth/token"])
    yield state
    server.shutdown()


@pytest.fixture
def claude_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    (tmp_path / ".claude").mkdir()
    return tmp_path / ".claude"


def _configure_anthropic(monkeypatch, claude_dir):
    home = claude_dir.parent / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("model:\n  provider: anthropic\n  default: claude-sonnet-4-6\n")
    return home


def _write_creds(claude_dir, oauth):
    (claude_dir / ".credentials.json").write_text(json.dumps({"claudeAiOauth": oauth}))


def _read_oauth(claude_dir):
    return json.loads((claude_dir / ".credentials.json").read_text())["claudeAiOauth"]


def test_refresh_keeps_subscription_metadata_and_stores_the_granted_scopes(token_endpoint, claude_dir):
    """#83338 + #148136: the rotation keeps ``subscriptionType``/``rateLimitTier`` and writes the granted
    ``scope`` as ``scopes`` even when the stored record had none (Claude Code gates on ``user:inference``)."""
    _write_creds(claude_dir, {"accessToken": "sk-ant-oat01-old", "refreshToken": "rt-old", "expiresAt": 1,
                              "subscriptionType": "max", "rateLimitTier": "default_claude_max_20x"})
    token_endpoint["response"] = {"access_token": "sk-ant-oat01-new", "refresh_token": "rt-new",
                                  "expires_in": 3600, "scope": "user:inference user:profile"}

    assert ac._resolve_claude_code_token_from_credentials() == "sk-ant-oat01-new"

    oauth = _read_oauth(claude_dir)
    assert oauth["refreshToken"] == "rt-new"
    assert oauth["subscriptionType"] == "max"
    assert oauth["rateLimitTier"] == "default_claude_max_20x"
    assert oauth["scopes"] == ["user:inference", "user:profile"]


def test_refresh_without_a_granted_scope_keeps_the_stored_scopes(token_endpoint, claude_dir):
    _write_creds(claude_dir, {"accessToken": "sk-ant-oat01-old", "refreshToken": "rt-old", "expiresAt": 1,
                              "scopes": ["user:inference"]})
    token_endpoint["response"] = {"access_token": "sk-ant-oat01-new", "refresh_token": "rt-new", "expires_in": 3600}

    assert ac._resolve_claude_code_token_from_credentials() == "sk-ant-oat01-new"
    assert _read_oauth(claude_dir)["scopes"] == ["user:inference"]


@pytest.mark.parametrize("corrupt", ["soon", {}, [], True, False, 0.5])
def test_a_corrupt_stored_expiry_reads_as_expired_and_refreshes(token_endpoint, claude_dir, corrupt):
    """#118714: a non-numeric ``expiresAt`` neither crashes the resolver nor counts as a managed key."""
    _write_creds(claude_dir, {"accessToken": "sk-ant-oat01-old", "refreshToken": "rt-old", "expiresAt": corrupt})
    token_endpoint["response"] = {"access_token": "sk-ant-oat01-new", "refresh_token": "rt-new", "expires_in": 3600}

    creds = ac.read_claude_code_credentials()
    assert creds is not None and not ac.is_claude_code_token_valid(creds)
    assert ac._resolve_claude_code_token_from_credentials() == "sk-ant-oat01-new"


def test_a_different_login_in_the_file_keeps_none_of_its_metadata(token_endpoint, claude_dir):
    """The rotated pair belongs to another login (the Keychain's): the file's account ids and plan must not
    end up beside it."""
    _write_creds(claude_dir, {"accessToken": "sk-ant-oat01-other", "refreshToken": "rt-other", "expiresAt": 1,
                              "accountUuid": "acct-other", "subscriptionType": "pro"})

    ac._write_claude_code_credentials("sk-ant-oat01-new", "rt-new", 5, spent_refresh_token="rt-keychain-login")

    assert _read_oauth(claude_dir) == {"accessToken": "sk-ant-oat01-new", "refreshToken": "rt-new", "expiresAt": 5}


@pytest.mark.parametrize("expires_in", ["3600", None, -5, 1e400])
def test_a_corrupt_expires_in_from_the_endpoint_falls_back_to_an_hour(token_endpoint, expires_in):
    token_endpoint["response"] = {"access_token": "a", "refresh_token": "r", "expires_in": expires_in}

    state = ac.refresh_anthropic_oauth_pure("rt")

    assert isinstance(state["expires_at_ms"], int)
    assert 3500_000 < state["expires_at_ms"] - time.time() * 1000 <= 3600_000


@pytest.mark.allow_macos_keychain
def test_an_oversized_keychain_item_is_never_spent(monkeypatch, token_endpoint):
    """#123184: a Keychain item too big for one ``security -i`` line could not take the rotation, so the
    refresh must not POST (spending the token would sign Claude Code out) and nothing is written."""
    item = ("bob", {"claudeAiOauth": {"accessToken": "A0", "refreshToken": "R0"},
                    "mcpOAuth": {f"srv-{i}": {"t": "x" * 40} for i in range(60)}})
    monkeypatch.setattr(ac, "_find_claude_code_keychain_item", lambda: item)
    run = MagicMock(return_value=MagicMock(returncode=0))
    monkeypatch.setattr(subprocess, "run", run)
    token_endpoint["response"] = {"access_token": "A1", "refresh_token": "R1", "expires_in": 3600}

    with pytest.raises(ValueError, match="Keychain"):
        ac.refresh_anthropic_oauth_pure("R0")
    assert token_endpoint["posts"] == 0
    run.assert_not_called()

    small = ("bob", {"claudeAiOauth": {"accessToken": "A0", "refreshToken": "R0"}})
    monkeypatch.setattr(ac, "_find_claude_code_keychain_item", lambda: small)
    assert ac.refresh_anthropic_oauth_pure("R0")["access_token"] == "A1"


# ── Keychain-held logins: the ``security`` boundary is mocked (``_find_claude_code_keychain_item`` and
# ``subprocess.run``), so these run on every host and never touch a real Keychain.

def _keychain(monkeypatch, item=None, *, unreadable=False, mirror_rc=0):
    """Stand in for the Keychain item; returns the mock that receives ``security -i`` mirror writes."""
    def find():
        if unreadable:
            raise ac.KeychainUnreadableError("security find-generic-password exited 51")
        return item
    monkeypatch.setattr(ac, "_find_claude_code_keychain_item", find)
    monkeypatch.setattr(ac, "_read_claude_code_credentials_from_keychain",
                        lambda: ac._claude_oauth_record(item[1], "macos_keychain") if item else None)
    run = MagicMock(return_value=MagicMock(returncode=mirror_rc, stderr="denied"))
    monkeypatch.setattr(subprocess, "run", run)
    return run


def _mirrored_oauth(run):
    (argv,), kwargs = run.call_args
    assert argv == ["security", "-i"]
    return json.loads(bytes.fromhex(kwargs["input"].split(" -X ", 1)[1].strip()))["claudeAiOauth"]


@pytest.mark.allow_macos_keychain
@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("rotation", ["keychain", "file", "split_file", "access_only", "early_access", "another_login",
                                      "unknown_owner", "spent", "unknown_expiry", "opt_out", "no_grant",
                                      "moved_to_file", "conflict"])
def test_rotation_during_oversize_preflight(monkeypatch, claude_dir, token_endpoint, pooled, rotation):
    """Only a verifiable renewal of the same login can rescue the current attempt."""
    from agent.credential_pool import load_pool

    home = _configure_anthropic(monkeypatch, claude_dir)
    old = {"accessToken": "A0", "refreshToken": "R0", "expiresAt": 1, "accountUuid": "acct-A"}
    new = {**old, "accessToken": "A1", "refreshToken": "R1", "expiresAt": int(time.time() * 1000) + 3600000}
    new.update({
        "access_only": {"refreshToken": old["refreshToken"]},
        "early_access": {"refreshToken": old["refreshToken"]},
        "moved_to_file": {"refreshToken": old["refreshToken"]},
        "another_login": {"accountUuid": "acct-B"},  # same Mac, different Anthropic account
        "unknown_expiry": {"expiresAt": 0},
    }.get(rotation, {}))
    if rotation == "no_grant":
        new.pop("refreshToken")
    if rotation == "unknown_owner":
        old.pop("accountUuid")
        new.pop("accountUuid")
    if rotation == "spent":
        monkeypatch.setattr(ac, "_SPENT_ROTATION_FINGERPRINTS", ac._SPENT_ROTATION_FINGERPRINTS.copy())
        ac.mark_rotation_consumed_uncommitted("R1", source_path=ac.claude_code_credentials_path())

    item = ("example", {"claudeAiOauth": old, "mcpOAuth": {"example": {"padding": "x" * 4096}}})
    mirror = _keychain(monkeypatch, item)
    selected_access = old["accessToken"]
    if rotation == "split_file":  # later expiry wins, but both sources are stale and share R0
        selected_access = "stale-file"
        _write_creds(claude_dir, {**old, "accessToken": selected_access, "expiresAt": 2})
        new["refreshToken"] = old["refreshToken"]
    file_renewal = rotation in ("file", "split_file", "no_grant", "moved_to_file", "conflict")
    pool = load_pool("anthropic") if pooled else None
    reads = []

    def rotate():
        if reads and rotation == "moved_to_file":
            return None
        if reads and rotation == "conflict":
            return item[0], {"claudeAiOauth": {**old, "accountUuid": "acct-B"}}
        if rotation == "early_access":  # after selection, before the preflight snapshot
            item[1]["claudeAiOauth"] = new
        snapshot = (item[0], item[1].copy())
        if not reads:  # owner writes just as the old snapshot fails the size check
            if rotation == "opt_out":
                (home / "config.yaml").write_text("auth:\n  adopt_external_logins: false\n")
            if file_renewal:
                _write_creds(claude_dir, new)
            else:
                item[1]["claudeAiOauth"] = new
        reads.append(True)
        return snapshot

    monkeypatch.setattr(ac, "_find_claude_code_keychain_item", rotate)
    if pool is not None:
        assert pool.entry_id_for_api_key(selected_access)
        selected = pool.try_refresh_matching(api_key_hint=selected_access)
        if rotation == "no_grant":
            assert selected is not None and not selected.refresh_token
        token = selected.access_token if selected else None
    else:
        token = ac.resolve_anthropic_token()
    assert reads and token_endpoint["posts"] == 0
    mirror.assert_not_called()
    assert (claude_dir / ".credentials.json").exists() == file_renewal
    success = (file_renewal and rotation != "conflict") or rotation in ("keychain", "access_only", "early_access")
    assert token == ("A1" if success else None)


@pytest.mark.allow_macos_keychain
@pytest.mark.parametrize("source", ["keychain", "file"])
@pytest.mark.parametrize("with_hint", [True, False])
def test_oversize_preflight_after_locked_bearer_sync(monkeypatch, claude_dir, token_endpoint, source, with_hint):
    """The owner renewed just before sync, not during preflight. Never retry the rejected bearer."""
    from agent.credential_pool import load_pool

    _configure_anthropic(monkeypatch, claude_dir)
    now = int(time.time() * 1000)
    old = {"accessToken": "A0", "refreshToken": "R0", "accountUuid": "acct-A",
           "expiresAt": 1 if source == "keychain" else now + 1800000}
    item = ("example", {"claudeAiOauth": old, "mcpOAuth": {"padding": "x" * 4096}})
    mirror = _keychain(monkeypatch, item)
    pool = load_pool("anthropic")
    row_id = pool.entry_id_for_api_key("A0")
    assert row_id

    fresh = {**old, "accessToken": "A1", "expiresAt": now + 3600000}
    if source == "keychain":
        item[1]["claudeAiOauth"] = fresh
    else:
        # A0 still looks valid in Keychain even though the provider rejected it.
        _write_creds(claude_dir, fresh)

    selected = pool.try_refresh_matching(credential_id=row_id, api_key_hint="A0" if with_hint else None)
    assert token_endpoint["posts"] == 0
    mirror.assert_not_called()
    assert selected is not None
    assert (selected.id, selected.access_token, selected.refresh_token) == (row_id, "A1", "R0")


@pytest.mark.allow_macos_keychain
@pytest.mark.parametrize("timing", ["before", "during", "unchanged"])
def test_oversize_prefers_newest_owner_bearer(monkeypatch, claude_dir, token_endpoint, timing):
    """The Keychain bearer differs from the rejected one, but predates even the failed request."""
    from agent.credential_pool import load_pool

    _configure_anthropic(monkeypatch, claude_dir)
    now = int(time.time() * 1000)
    old = {"accessToken": "A0", "refreshToken": "R0", "accountUuid": "acct-A", "expiresAt": now + 1200000}
    item = ("example", {"claudeAiOauth": old, "mcpOAuth": {"padding": "x" * 4096}})
    mirror = _keychain(monkeypatch, item)
    _write_creds(claude_dir, {**old, "accessToken": "A1", "expiresAt": now + 1800000})
    pool = load_pool("anthropic")
    assert pool.entry_id_for_api_key("A1")
    fresh = {**old, "accessToken": "A2", "expiresAt": now + 3600000}
    if timing == "before":
        _write_creds(claude_dir, fresh)
    elif timing == "during":
        def renew():
            _write_creds(claude_dir, fresh)
            return item
        monkeypatch.setattr(ac, "_find_claude_code_keychain_item", renew)

    selected = pool.try_refresh_matching(api_key_hint="A1")
    assert token_endpoint["posts"] == 0
    mirror.assert_not_called()
    assert (selected.access_token if selected else None) == (None if timing == "unchanged" else "A2")


@pytest.mark.allow_macos_keychain
@pytest.mark.parametrize("path", ["direct", "reactive", "bound"])
@pytest.mark.parametrize("change", ["account", "null_org_account", "organization", "missing", "same"])
def test_owner_at_selection_binds_renewal(monkeypatch, claude_dir, token_endpoint, path, change):
    """The login can change before the lock is acquired, not only between preflight reads."""
    from agent.credential_pool import load_pool
    from agent.credential_pool_bound_refresh import refresh_bound_entry

    _configure_anthropic(monkeypatch, claude_dir)
    old = {"accessToken": "A0", "refreshToken": "R0", "accountUuid": "acct-A",
           "organizationUuid": None if change == "null_org_account" else "org-A", "expiresAt": 1}
    item = ("example", {"claudeAiOauth": old, "mcpOAuth": {"padding": "x" * 4096}})
    mirror = _keychain(monkeypatch, item)
    initial = ac.read_claude_code_credentials()
    pool = load_pool("anthropic")
    row_id = pool.entry_id_for_api_key("A0")
    assert row_id
    fresh = {**old, "accessToken": "A1", "refreshToken": "R1", "expiresAt": int(time.time() * 1000) + 3600000}
    if change in ("account", "null_org_account"):
        fresh["accountUuid"] = "acct-B"
    elif change == "organization":
        fresh["organizationUuid"] = "org-B"
    elif change == "missing":
        fresh.pop("accountUuid")
    item[1]["claudeAiOauth"] = fresh
    if path == "direct":
        token = ac._refresh_oauth_token(initial)
    else:
        row = (refresh_bound_entry(pool, row_id) if path == "bound" else
               pool.try_refresh_matching(credential_id=row_id, api_key_hint="A0"))
        token = row.access_token if row else None
    assert token_endpoint["posts"] == 0
    mirror.assert_not_called()
    assert token == ("A1" if change == "same" else None)
    if change != "same":
        assert pool.entry_id_for_api_key("A0") == row_id
    assert "acct-A" not in json.dumps(pool.entries()[0].to_dict())


@pytest.mark.allow_macos_keychain
@pytest.mark.parametrize("replacement", ["fresh", "expired", "different_owner", "same_bearer", "unknown", "no_expiry"])
def test_rejected_grant_does_not_quarantine_its_replacement(monkeypatch, claude_dir, replacement):
    """The owner rotates just before the first preflight. Only the old grant was rejected."""
    from agent.credential_pool import load_pool

    _configure_anthropic(monkeypatch, claude_dir)
    future = int(time.time() * 1000) + 3600000
    old = {"accessToken": "A0", "refreshToken": "R0", "accountUuid": "acct-A", "expiresAt": 1}
    if replacement == "unknown":
        del old["accountUuid"]
    if replacement == "no_expiry":
        old["expiresAt"] = future  # A local expiry is not evidence about the next bearer.
    item = ("example", {"claudeAiOauth": old, "mcpOAuth": {"padding": "x" * 4096}})
    mirror = _keychain(monkeypatch, item)
    pool = load_pool("anthropic")
    assert pool.entry_id_for_api_key("A0")
    new = {**old, "accessToken": "A1", "refreshToken": "R1", "expiresAt": future}
    new.update({"fresh": {}, "expired": {"expiresAt": 1}, "different_owner": {"accountUuid": "acct-B"},
                "same_bearer": {"accessToken": "A0"}, "unknown": {}, "no_expiry": {"expiresAt": 0}}[replacement])

    def rotate():
        item[1]["claudeAiOauth"] = new
        return item

    def reject(body, **kwargs):
        assert b"refresh_token=R0" in body
        raise ac.AnthropicOAuthError(400, "invalid_grant", "old grant already spent", what="refresh")

    post = MagicMock(side_effect=reject)
    monkeypatch.setattr(ac, "_find_claude_code_keychain_item", rotate)
    monkeypatch.setattr(ac, "_post_oauth_token", post)
    selected = pool.try_refresh_matching(api_key_hint="A0")
    post.assert_called_once()
    mirror.assert_not_called()
    assert pool.entries()[0].last_status is None
    if replacement == "fresh":
        assert selected is not None and (selected.access_token, selected.refresh_token) == ("A1", "R1")
    else:
        assert selected is None


@pytest.mark.allow_macos_keychain
def test_rotating_only_the_grant_does_not_replay_a_failed_bearer(monkeypatch, claude_dir, token_endpoint):
    from agent.credential_pool import load_pool

    _configure_anthropic(monkeypatch, claude_dir)
    old = {"accessToken": "A0", "refreshToken": "R0", "accountUuid": "acct-A",
           "expiresAt": int(time.time() * 1000) + 3600000}
    item = ("example", {"claudeAiOauth": old, "mcpOAuth": {"padding": "x" * 4096}})
    mirror = _keychain(monkeypatch, item)
    pool = load_pool("anthropic")
    assert pool.entry_id_for_api_key("A0")
    item[1]["claudeAiOauth"] = {**old, "refreshToken": "R1"}
    assert pool.try_refresh_matching(api_key_hint="A0") is None
    assert token_endpoint["posts"] == 0
    mirror.assert_not_called()


def _dead_claude_login(monkeypatch, claude_dir, *, known=True):
    from agent.credential_pool import load_pool

    _configure_anthropic(monkeypatch, claude_dir)
    old = {"accessToken": "A0", "refreshToken": "R0", "expiresAt": 1,
           "accountUuid": "acct-A", "organizationUuid": "team-A"}
    if not known:
        del old["accountUuid"]
    item = ("example", {"claudeAiOauth": old})
    mirror = _keychain(monkeypatch, item)
    post = MagicMock(side_effect=ac.AnthropicOAuthError(400, "invalid_grant", "old grant rejected", what="refresh"))
    monkeypatch.setattr(ac, "_post_oauth_token", post)
    pool = load_pool("anthropic")
    ident = pool.entry_id_for_api_key("A0")
    assert ident and pool.try_refresh_matching(credential_id=ident, api_key_hint="A0") is None
    assert pool.entries()[0].last_status == "dead"
    return pool, ident, item, post, mirror


@pytest.mark.allow_macos_keychain
@pytest.mark.parametrize("replacement", ["fresh", "expired", "spent"])
def test_same_owner_bearer_cannot_inherit_a_dead_grant(monkeypatch, claude_dir, replacement):
    pool, ident, item, post, mirror = _dead_claude_login(monkeypatch, claude_dir)
    login = item[1]["claudeAiOauth"]
    del login["refreshToken"]
    login["accessToken"] = "A1"
    if replacement != "expired":
        login["expiresAt"] = int(time.time() * 1000) + 3600000
    if replacement == "spent":
        monkeypatch.setattr(ac, "is_rotation_consumed_uncommitted", lambda token, **kw: token == "A1")
    selected = pool.select()
    if replacement == "fresh":
        assert selected and selected.access_token == "A1" and selected.id == ident
        assert selected.refresh_token is None
    else:
        assert selected is None and pool.entries()[0].last_status == "dead"
    post.assert_called_once()
    mirror.assert_not_called()
    assert not (claude_dir / ".credentials.json").exists()


@pytest.mark.allow_macos_keychain
@pytest.mark.parametrize("login", ["account", "organization", "metadata", "bearer_only", "expired", "unknown",
                                    "same_bearer", "spent"])
def test_only_new_selection_can_replace_a_dead_claude_login(monkeypatch, claude_dir, login):
    from agent.credential_pool import load_pool
    from agent.credential_pool_bound_refresh import refresh_bound_entry

    pool, ident, item, post, mirror = _dead_claude_login(monkeypatch, claude_dir, known=login != "metadata")
    new = {"accessToken": "A1", "refreshToken": "R1", "expiresAt": int(time.time() * 1000) + 3600000,
           "accountUuid": "acct-B", "organizationUuid": "team-A"}
    new.update({"organization": {"accountUuid": "acct-A", "organizationUuid": "team-B"},
                "expired": {"expiresAt": 1}, "unknown": {"accountUuid": None},
                "same_bearer": {"accessToken": "A0"}}.get(login, {}))
    if login in ("bearer_only", "expired"):
        del new["refreshToken"]
    if login == "spent":
        monkeypatch.setattr(ac, "is_rotation_consumed_uncommitted", lambda token, **kw: token == "R1")
    item[1]["claudeAiOauth"] = new
    assert pool.try_refresh_matching(credential_id=ident, api_key_hint="A0") is None
    assert refresh_bound_entry(pool, ident) is None
    assert pool.reclaim(ident) is None
    selected = pool.select()
    if login in ("expired", "unknown", "same_bearer", "spent"):
        assert selected is None
        assert pool.entry_id_for_api_key("A0") == ident
    else:
        assert selected and selected.access_token == "A1" and selected.id != ident
        assert selected.claude_owner == (new["accountUuid"], new["organizationUuid"])
        assert selected.refresh_token == new.get("refreshToken")
        assert "claude_owner" not in selected.to_dict()
        assert refresh_bound_entry(pool, ident) is None
        assert pool.try_refresh_matching(credential_id=ident, api_key_hint="A0") is None
        assert pool.try_refresh_matching(credential_id=ident) is None
        reloaded = load_pool("anthropic")
        again = reloaded.select()
        assert len(reloaded.entries()) == 1 and again and again.id == selected.id
    post.assert_called_once()
    mirror.assert_not_called()
    assert not (claude_dir / ".credentials.json").exists()


@pytest.mark.allow_macos_keychain
@pytest.mark.parametrize("renewal", ["same", "account", "organization", "original"])
def test_direct_renewal_after_two_grant_changes(monkeypatch, claude_dir, token_endpoint, renewal):
    """The locked read sees an intermediate pair; preflight races the final renewal."""
    initial = {"accessToken": "A0", "refreshToken": "R0", "expiresAt": 1,
               "accountUuid": "acct-A", "organizationUuid": "team-A"}
    item = ("example", {"claudeAiOauth": initial, "mcpOAuth": {"padding": "x" * 4096}})
    mirror = _keychain(monkeypatch, item)
    selected = ac.read_claude_code_credentials()
    item[1]["claudeAiOauth"] = {**initial, "accessToken": "A1", "refreshToken": "R1"}
    final = {**initial, "accessToken": "A2", "refreshToken": "R2", "expiresAt": int(time.time() * 1000) + 3600000}
    final.update({"same": {}, "account": {"accountUuid": "acct-B"}, "organization": {"organizationUuid": "team-B"},
                  "original": {"accessToken": "A0"}}[renewal])

    def rotate():
        snapshot = (item[0], item[1].copy())
        item[1]["claudeAiOauth"] = final
        return snapshot

    monkeypatch.setattr(ac, "_find_claude_code_keychain_item", rotate)
    with ac.capture_claude_code_refusal() as refused:
        token = ac._resolve_claude_code_token_from_credentials(selected)
        assert token == ("A2" if renewal == "same" else None)
        assert refused() == (renewal != "same")
    assert token_endpoint["posts"] == 0
    mirror.assert_not_called()
    assert not (claude_dir / ".credentials.json").exists()


@pytest.mark.allow_macos_keychain
def test_oversize_preflight_does_not_follow_a_login_switch_under_lock(monkeypatch, claude_dir, token_endpoint):
    """The selected grant, not just the two later Keychain reads, must match."""
    selected = {"accessToken": "A0", "refreshToken": "R0", "expiresAt": 1}
    other = {"accessToken": "B0", "refreshToken": "R2", "expiresAt": 1, "accountUuid": "acct-B"}
    item = ("example", {"claudeAiOauth": other, "mcpOAuth": {"padding": "x" * 4096}})
    mirror = _keychain(monkeypatch, item)

    def rotate():
        snapshot = (item[0], item[1].copy())
        item[1]["claudeAiOauth"] = {**other, "accessToken": "B1", "expiresAt": int(time.time() * 1000) + 3600000}
        return snapshot

    monkeypatch.setattr(ac, "_find_claude_code_keychain_item", rotate)
    assert ac._refresh_oauth_token(selected) is None
    assert token_endpoint["posts"] == 0
    mirror.assert_not_called()


@pytest.mark.allow_macos_keychain
def test_a_keychain_only_login_keeps_its_metadata_in_the_file(monkeypatch, claude_dir):
    """The spent pair lived only in the Keychain: the file (absent here) gets the rotated pair WITH that login's
    plan and account, and the Keychain item is rotated in place."""
    run = _keychain(monkeypatch, ("bob", {"claudeAiOauth": {
        "accessToken": "A0", "refreshToken": "R0", "expiresAt": 1, "subscriptionType": "max",
        "accountUuid": "acct-A"}}))

    ac._write_claude_code_credentials("A1", "R1", 5, spent_refresh_token="R0")

    expected = {"accessToken": "A1", "refreshToken": "R1", "expiresAt": 5, "subscriptionType": "max",
                "accountUuid": "acct-A"}
    assert _read_oauth(claude_dir) == expected
    assert _mirrored_oauth(run) == expected


@pytest.mark.allow_macos_keychain
@pytest.mark.parametrize("keychain_holds_spent", [True, False])
def test_a_tokenless_file_record_lends_no_metadata(monkeypatch, claude_dir, keychain_holds_spent):
    """A file record without a refresh token (another account's leftovers) is not the rotated login: its
    account and plan never sit beside the rotated tokens; the Keychain's record for the spent pair does."""
    _write_creds(claude_dir, {"accessToken": "A-other", "accountUuid": "acct-B", "subscriptionType": "pro"})
    _keychain(monkeypatch, ("bob", {"claudeAiOauth": {"accessToken": "A0", "refreshToken": "R0",
                                                      "accountUuid": "acct-A", "subscriptionType": "max"}})
              if keychain_holds_spent else None)

    ac._write_claude_code_credentials("A1", "R1", 5, spent_refresh_token="R0")

    metadata = {k: v for k, v in _read_oauth(claude_dir).items() if k not in ("accessToken", "refreshToken", "expiresAt")}
    assert metadata == ({"accountUuid": "acct-A", "subscriptionType": "max"} if keychain_holds_spent else {})


@pytest.mark.allow_macos_keychain
def test_an_unreadable_keychain_item_never_spends_the_claude_code_token(monkeypatch, token_endpoint, claude_dir):
    """An item that exists but cannot be read may hold the token Claude Code signs in with: the borrowed login's
    refresh must not POST, on the direct path or through the pool. Hermes's own login still refreshes."""
    _write_creds(claude_dir, {"accessToken": "A0", "refreshToken": "R0-unreadable", "expiresAt": 1})
    run = _keychain(monkeypatch, unreadable=True)
    token_endpoint["response"] = {"access_token": "A1", "refresh_token": "R1", "expires_in": 3600}

    assert ac._refresh_oauth_token({"accessToken": "A0", "refreshToken": "R0-unreadable", "expiresAt": 1}) is None
    with pytest.raises(ValueError, match="Keychain"):  # the pool's refresh POSTs through here
        ac.refresh_anthropic_oauth_pure("R0-unreadable")
    assert token_endpoint["posts"] == 0
    assert _read_oauth(claude_dir)["refreshToken"] == "R0-unreadable"
    run.assert_not_called()

    assert ac.refresh_anthropic_oauth_pure("hermes-own-rt")["access_token"] == "A1"  # control


@pytest.mark.allow_macos_keychain
@pytest.mark.parametrize("failure", ["token_grew_past_the_line_limit", "security_write_failed"])
def test_a_rotation_the_keychain_could_not_take_is_not_a_success(monkeypatch, token_endpoint, claude_dir, failure):
    """The Keychain held the spent pair but the rotated pair never reached it (a returned token that outgrew
    the pre-POST headroom, or a failed ``security`` write): Claude Code is signed out, so the refresh reports
    failure; the file keeps the rotated pair so the only live token is not lost."""
    spent = f"R0-{failure}"  # the process-local spent-rotation registry outlives one parametrized case
    _write_creds(claude_dir, {"accessToken": "A0", "refreshToken": spent, "expiresAt": 1})
    run = _keychain(monkeypatch, ("bob", {"claudeAiOauth": {"accessToken": "A0", "refreshToken": spent, "expiresAt": 1}}),
                    mirror_rc=0 if failure == "token_grew_past_the_line_limit" else 1)
    grown = "R1" + "x" * (3000 if failure == "token_grew_past_the_line_limit" else 0)
    token_endpoint["response"] = {"access_token": "A1", "refresh_token": grown, "expires_in": 3600}

    assert ac._refresh_oauth_token({"accessToken": "A0", "refreshToken": spent, "expiresAt": 1}) is None
    assert token_endpoint["posts"] == 1
    assert _read_oauth(claude_dir)["refreshToken"] == grown
    assert run.call_count == (0 if failure == "token_grew_past_the_line_limit" else 1)


@pytest.mark.allow_macos_keychain
def test_the_security_i_line_guard_counts_utf8_bytes(monkeypatch, token_endpoint):
    """``security -i`` reads 4095 BYTES per line: a non-ASCII account name that fits in characters but not in
    bytes is refused before the POST and never handed to the tool."""
    account = "\u20ac" * 1500  # 1500 characters, 4500 UTF-8 bytes
    item = (account, {"claudeAiOauth": {"accessToken": "A0", "refreshToken": "R0"}})
    run = _keychain(monkeypatch, item)
    line = ac._keychain_mirror_command(*item)[1].rstrip("\n")
    assert len(line) + ac._KEYCHAIN_ROTATION_HEADROOM <= ac._SECURITY_I_LINE_LIMIT < len(line.encode("utf-8"))
    token_endpoint["response"] = {"access_token": "A1", "refresh_token": "R1", "expires_in": 3600}

    with pytest.raises(ValueError, match="Keychain"):
        ac.refresh_anthropic_oauth_pure("R0")
    assert token_endpoint["posts"] == 0
    with pytest.raises(ac.CredentialPersistError):
        ac._mirror_claude_code_credentials_to_keychain("A1", "R1", 1, spent_refresh_token="R0")
    run.assert_not_called()
