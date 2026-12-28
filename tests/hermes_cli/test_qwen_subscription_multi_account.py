"""Multi-account credential pool for qwen-subscription (Codex/xAI independent-account parity).

Pins the ordered behavior:
  (a) adding a second account keeps the first entry and the CLI singleton;
  (b) the pool relays to the next entry when the active one is depleted;
  (c) an independent entry refreshes via its OWN refresh_token (pure, no shared-file write);
  (d) the singleton is not clobbered by an independent entry's refresh (success or terminal);
  (e) two pool instances resync a rotated independent row through the pool store, never replaying
      the consumed single-use refresh token.
"""

from __future__ import annotations

import json
import time

import pytest

import hermes_cli.auth as auth_mod
from hermes_cli.auth import AuthError
from hermes_cli.auth_constants import (
    QWEN_SUBSCRIPTION_AUTH_BASE_URL, QWEN_SUBSCRIPTION_BASE_URL, QWEN_SUBSCRIPTION_CLIENT_ID,
)


def _ms(seconds_from_now: float) -> int:
    return int((time.time() + seconds_from_now) * 1000)


def _row(rid: str, access: str, refresh: str, *, priority: int = 0, expires_at_ms=None) -> dict:
    return {
        "id": rid, "label": rid, "auth_type": "oauth", "priority": priority,
        "source": "manual:device_code", "access_token": access, "refresh_token": refresh,
        "base_url": QWEN_SUBSCRIPTION_BASE_URL,
        "expires_at_ms": _ms(3600) if expires_at_ms is None else expires_at_ms,
    }


def _write_pool(home, rows: list[dict]) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "auth.json").write_text(
        json.dumps({"version": 1, "credential_pool": {"qwen-subscription": rows}}), encoding="utf-8")


def _write_singleton(path, access: str = "singleton-at", refresh: str = "singleton-rt") -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "revision": "rev-singleton", "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
        "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
        "tokens": {"access_token": access, "refresh_token": refresh, "token_type": "Bearer",
                   "scope": "model:invoke profile:read", "expires_in": 3600, "expiresAt": _ms(3600)},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path.read_bytes()


@pytest.fixture()
def singleton_path(tmp_path, monkeypatch):
    path = tmp_path / ".qwen" / "subscription_credentials.json"
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: path)
    return path


# ---------------------------------------------------------------------------
# (a) adding a second account keeps the first entry and the singleton
# ---------------------------------------------------------------------------

def test_add_second_account_keeps_first_and_singleton(tmp_path, monkeypatch, singleton_path):
    from hermes_cli import auth_commands as ac
    import argparse

    home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    singleton_before = _write_singleton(singleton_path)

    # The CLI singleton seeds one row; the add path mints a distinct independent account.
    accounts = iter([("acct-A-at", "acct-A-rt"), ("acct-B-at", "acct-B-rt")])

    def fake_device_login(**kwargs):
        assert kwargs["write_shared_file"] is False
        access, refresh = next(accounts)
        return {"provider": "qwen-subscription", "base_url": QWEN_SUBSCRIPTION_BASE_URL,
                "api_key": access, "refresh_token": refresh, "source": "device_code",
                "expires_at_ms": _ms(3600), "auth_file": str(singleton_path)}

    monkeypatch.setattr(
        "hermes_cli.auth_qwen_subscription._qwen_subscription_device_code_login", fake_device_login)

    args = argparse.Namespace(provider="qwen-subscription", auth_type="oauth", label=None,
                              priority=None, timeout=30.0, no_browser=True)
    ac.auth_add_command(args)
    ac.auth_add_command(args)

    from agent.credential_pool import load_pool
    entries = load_pool("qwen-subscription").entries()
    manual = [e for e in entries if e.source == "manual:device_code"]
    assert {e.access_token for e in manual} == {"acct-A-at", "acct-B-at"}
    assert {e.refresh_token for e in manual} == {"acct-A-rt", "acct-B-rt"}
    # The singleton seed row survives, and the shared CLI file is byte-identical.
    assert any(e.source == "qwen-cli-subscription" for e in entries)
    assert singleton_path.read_bytes() == singleton_before


# ---------------------------------------------------------------------------
# (b) the pool relays to the next entry when the active one is depleted
# ---------------------------------------------------------------------------

def test_pool_relays_to_next_entry_when_active_refresh_is_terminal(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    # Entry A is expiring and its grant is dead; entry B is healthy.
    _write_pool(home, [
        _row("a", "A-at", "A-rt", priority=0, expires_at_ms=_ms(-60)),
        _row("b", "B-at", "B-rt", priority=1, expires_at_ms=_ms(3600)),
    ])
    monkeypatch.setenv("HERMES_HOME", str(home))

    def refresh(access_token, refresh_token, **_kw):
        if refresh_token == "A-rt":
            raise AuthError("invalid_grant", provider="qwen-subscription",
                            code="qwen_subscription_refresh_invalid_grant", relogin_required=True)
        return {"access_token": access_token, "refresh_token": refresh_token,
                "expires_at_ms": _ms(3600), "last_refresh": "now"}

    monkeypatch.setattr(auth_mod, "refresh_qwen_subscription_oauth_pure", refresh)
    from agent.credential_pool import load_pool
    pool = load_pool("qwen-subscription")
    chosen = pool.select()
    assert chosen is not None and chosen.id == "b"
    dead = pool._find(lambda e: e.id == "a")
    assert dead is not None and dead.last_status == "dead"


def test_pool_relays_on_429_exhaustion(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    _write_pool(home, [
        _row("a", "A-at", "A-rt", priority=0),
        _row("b", "B-at", "B-rt", priority=1),
    ])
    monkeypatch.setenv("HERMES_HOME", str(home))
    from agent.credential_pool import load_pool
    pool = load_pool("qwen-subscription")
    first = pool.select()
    assert first.id == "a"
    nxt = pool.mark_exhausted_and_rotate(status_code=429, api_key_hint="A-at")
    assert nxt is not None and nxt.id == "b"
    assert pool._find(lambda e: e.id == "a").last_status == "exhausted"


# ---------------------------------------------------------------------------
# (c) an independent entry refreshes via its OWN refresh_token, no shared-file write
# ---------------------------------------------------------------------------

class _TokenResp:
    """Stub of the token-endpoint HTTP response (the network boundary only)."""

    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)
        self.headers = {"Retry-After": "30"}

    def json(self):
        return self._payload


def test_independent_entry_refreshes_own_token_without_touching_singleton(tmp_path, monkeypatch, singleton_path):
    import hermes_cli.auth_qwen_subscription as aqs

    home = tmp_path / "hermes"
    _write_pool(home, [_row("m", "M-at", "M-rt", expires_at_ms=_ms(-60))])
    monkeypatch.setenv("HERMES_HOME", str(home))
    singleton_before = _write_singleton(singleton_path, access="singleton-at", refresh="singleton-rt")

    posted: list[str] = []

    def fake_post(url, *, headers=None, data=None, timeout=None):
        posted.append(data["refresh_token"])
        return _TokenResp(200, {"access_token": "M-at-next", "refresh_token": "M-rt-next",
                                "token_type": "Bearer", "scope": "model:invoke", "expires_in": 900})

    # The REAL pure refresh runs; only the HTTP transport is stubbed.
    monkeypatch.setattr(aqs.httpx, "post", fake_post)
    from agent.credential_pool import load_pool
    pool = load_pool("qwen-subscription")
    pool.select()  # the deferred sweep refreshes the expiring independent row
    chosen = pool._find(lambda e: e.id == "m")
    assert chosen is not None
    assert posted == ["M-rt"]  # the entry's OWN grant, never the singleton's
    assert chosen.access_token == "M-at-next" and chosen.refresh_token == "M-rt-next"
    assert chosen.expires_at_ms > int(time.time() * 1000)
    # The rotated pair lives in the pool store; the shared CLI file is untouched.
    assert singleton_path.read_bytes() == singleton_before
    row = json.loads((home / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"]["qwen-subscription"][0]
    assert row["refresh_token"] == "M-rt-next"


# ---------------------------------------------------------------------------
# (d) the singleton is not clobbered by an independent entry's refresh
# ---------------------------------------------------------------------------

def test_terminal_independent_refresh_leaves_singleton_intact(tmp_path, monkeypatch, singleton_path):
    import hermes_cli.auth_qwen_subscription as aqs

    home = tmp_path / "hermes"
    _write_pool(home, [_row("m", "M-at", "M-rt", expires_at_ms=_ms(-60))])
    monkeypatch.setenv("HERMES_HOME", str(home))
    singleton_before = _write_singleton(singleton_path)

    def fake_post(url, *, headers=None, data=None, timeout=None):
        return _TokenResp(400, {"error": "invalid_grant"})

    monkeypatch.setattr(aqs.httpx, "post", fake_post)
    from agent.credential_pool import load_pool
    pool = load_pool("qwen-subscription")
    pool.select()
    dead = pool._find(lambda e: e.id == "m")
    assert dead is not None and dead.last_status == "dead"
    # The shared-file refresh would DELETE the singleton on invalid_grant; the pure path must not.
    assert singleton_path.exists()
    assert singleton_path.read_bytes() == singleton_before


# ---------------------------------------------------------------------------
# (e) cross-process resync of a rotated independent row (no consumed-token replay)
# ---------------------------------------------------------------------------

def test_second_pool_instance_adopts_peer_rotation_instead_of_replaying(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    _write_pool(home, [_row("m", "M-at", "RT-0", expires_at_ms=_ms(-60))])
    monkeypatch.setenv("HERMES_HOME", str(home))
    posted: list[str] = []

    def refresh_once(access_token, refresh_token, **_kw):
        if refresh_token in posted:
            raise AuthError("refresh_token_reused", provider="qwen-subscription",
                            code="qwen_subscription_refresh_invalid_grant", relogin_required=True)
        posted.append(refresh_token)
        return {"access_token": "M-at-next", "refresh_token": refresh_token + "-next",
                "expires_at_ms": _ms(3600), "last_refresh": "now"}

    monkeypatch.setattr(auth_mod, "refresh_qwen_subscription_oauth_pure", refresh_once)
    from agent.credential_pool import load_pool
    first, second = load_pool("qwen-subscription"), load_pool("qwen-subscription")
    assert first.select().refresh_token == "RT-0-next"
    adopted = second.select()
    assert posted == ["RT-0"]  # the consumed grant is never re-POSTed
    assert adopted is not None and adopted.refresh_token == "RT-0-next"
    row = json.loads((home / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"]["qwen-subscription"][0]
    assert (row["refresh_token"], row.get("last_status")) == ("RT-0-next", "ok")


# ---------------------------------------------------------------------------
# pure refresh: terminal vs transient classification
# ---------------------------------------------------------------------------

def test_pure_refresh_invalid_grant_is_terminal(monkeypatch):
    import hermes_cli.auth_qwen_subscription as aqs

    class _Resp:
        status_code = 400
        text = '{"error": "invalid_grant"}'
        headers: dict = {}

        def json(self):
            return {"error": "invalid_grant"}

    monkeypatch.setattr(aqs.httpx, "post", lambda *a, **k: _Resp())
    with pytest.raises(AuthError) as ei:
        aqs.refresh_qwen_subscription_oauth_pure("at", "rt")
    assert ei.value.code == "qwen_subscription_refresh_invalid_grant"
    assert auth_mod._is_terminal_qwen_subscription_refresh_error(ei.value) is True


def test_pure_refresh_429_is_transient(monkeypatch):
    import hermes_cli.auth_qwen_subscription as aqs

    class _Resp:
        status_code = 429
        text = ""
        headers = {"Retry-After": "30"}

        def json(self):
            return {}

    monkeypatch.setattr(aqs.httpx, "post", lambda *a, **k: _Resp())
    with pytest.raises(AuthError) as ei:
        aqs.refresh_qwen_subscription_oauth_pure("at", "rt")
    assert ei.value.code == "qwen_subscription_rate_limited"
    assert auth_mod._is_terminal_qwen_subscription_refresh_error(ei.value) is False


def test_pure_refresh_rotates_pair_and_stamps_expiry(monkeypatch):
    import hermes_cli.auth_qwen_subscription as aqs

    class _Resp:
        status_code = 200
        text = ""
        headers: dict = {}

        def json(self):
            return {"access_token": "at-new", "refresh_token": "rt-new", "token_type": "Bearer",
                    "scope": "model:invoke", "expires_in": 900}

    monkeypatch.setattr(aqs.httpx, "post", lambda *a, **k: _Resp())
    out = aqs.refresh_qwen_subscription_oauth_pure("at-old", "rt-old")
    assert out["access_token"] == "at-new" and out["refresh_token"] == "rt-new"
    assert out["expires_at_ms"] > int(time.time() * 1000)
    assert out["last_refresh"]


def test_pure_refresh_missing_refresh_token_is_terminal():
    import hermes_cli.auth_qwen_subscription as aqs
    with pytest.raises(AuthError) as ei:
        aqs.refresh_qwen_subscription_oauth_pure("at", "  ")
    assert ei.value.code == "qwen_subscription_refresh_token_missing"
    assert auth_mod._is_terminal_qwen_subscription_refresh_error(ei.value) is True


# ---------------------------------------------------------------------------
# (f) `hermes model` offers Add another account (keep existing), not only replace
# ---------------------------------------------------------------------------

def test_model_flow_add_option_registers_independent_account_keeps_singleton(tmp_path, monkeypatch, singleton_path):
    """Choosing "Add another account" in the `hermes model` Qwen Plus flow mints an independent
    pool entry through the same path as `hermes auth add`, keeping the prior entry and the CLI
    singleton (shared file byte-identical), and still completes the model pick."""
    from hermes_cli import model_setup_flows as flows

    home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    singleton_before = _write_singleton(singleton_path)
    _write_pool(home, [_row("prior", "prior-at", "prior-rt")])

    new_access = "new-at"
    new_refresh = "new-rt"

    def fake_device_login(**kwargs):
        assert kwargs["write_shared_file"] is False
        return {"provider": "qwen-subscription", "base_url": QWEN_SUBSCRIPTION_BASE_URL,
                "api_key": new_access, "refresh_token": new_refresh, "source": "device_code",
                "expires_at_ms": _ms(3600), "auth_file": str(singleton_path)}

    monkeypatch.setattr(
        "hermes_cli.auth_qwen_subscription._qwen_subscription_device_code_login", fake_device_login)
    monkeypatch.setattr("hermes_cli.auth.get_qwen_subscription_auth_status", lambda: {"logged_in": True})
    monkeypatch.setattr("hermes_cli.model_setup_flows_common._prompt_auth_credentials_choice",
                        lambda _title, **_kw: "add")
    monkeypatch.setattr("hermes_cli.auth.resolve_qwen_subscription_runtime_credentials",
                        lambda **kw: {"api_key": new_access, "base_url": QWEN_SUBSCRIPTION_BASE_URL})
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *a, **k: ["qwen4-max"])
    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection", lambda models, **kw: models[0])
    activated = {}
    monkeypatch.setattr(flows, "_activate_provider_model", lambda *a, **k: activated.update(args=a))

    flows._model_flow_qwen_subscription({}, current_model="")

    from agent.credential_pool import load_pool
    entries = load_pool("qwen-subscription").entries()
    manual = [e for e in entries if e.source == "manual:device_code"]
    assert {e.access_token for e in manual} == {"prior-at", new_access}
    assert any(e.refresh_token == new_refresh for e in manual)
    assert singleton_path.read_bytes() == singleton_before
    assert activated["args"][1] == "qwen-subscription"


def test_auth_credentials_choice_offers_add_only_when_allowed(monkeypatch):
    from hermes_cli import model_setup_flows_common as common
    monkeypatch.setattr("hermes_cli.setup._curses_prompt_choice", lambda *a, **k: -1)
    answers = iter(["2", "2"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    # With allow_add the second choice is "add"; without it the second choice stays "reauth".
    assert common._prompt_auth_credentials_choice("Credentials:", allow_add=True) == "add"
    assert common._prompt_auth_credentials_choice("Credentials:", allow_add=False) == "reauth"


def test_oauth_gate_add_choice_runs_add_fn_not_login(monkeypatch):
    import argparse
    from hermes_cli import model_setup_flows_common as common
    calls = []
    monkeypatch.setattr(common, "_prompt_auth_credentials_choice", lambda _title, **kw: "add")
    ok = common._oauth_gate(
        True, "Qwen Plus", lambda *a, **k: calls.append("login"), argparse.Namespace(),
        add_fn=lambda *a, **k: calls.append("add"))
    assert ok is True
    assert calls == ["add"]


def test_status_reports_independent_pool_account_without_cli_file(tmp_path, monkeypatch, singleton_path):
    """`hermes auth add qwen-subscription` stores pool-only tokens; status/doctor/web must see them."""
    home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _write_pool(home, [_row("solo", "solo-at", "solo-rt")])
    assert not singleton_path.exists()

    status = auth_mod.get_qwen_subscription_auth_status(refresh=False)

    assert status["logged_in"] is True
    assert status["source"] == "pool:solo"
    assert status["api_key"] == "solo-at"
    assert status["has_refresh_token"] is True
    assert auth_mod.get_auth_status("qwen-subscription")["logged_in"] is True
    assert not singleton_path.exists()


def test_model_flow_resolves_independent_pool_account_when_cli_file_absent(
    tmp_path, monkeypatch, singleton_path,
):
    """The picker flow falls back to pool-aware runtime resolution for pool-only accounts."""
    from hermes_cli import model_setup_flows as flows
    from hermes_cli import runtime_provider

    home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _write_pool(home, [_row("solo", "solo-at", "solo-rt")])
    monkeypatch.setattr("hermes_cli.model_setup_flows_common._prompt_auth_credentials_choice",
                        lambda _title, **_kw: "use")

    def no_file(**kw):
        raise AuthError("missing", provider="qwen-subscription", code="qwen_subscription_auth_missing")

    monkeypatch.setattr("hermes_cli.auth.resolve_qwen_subscription_runtime_credentials", no_file)
    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider",
                        lambda **kw: {"api_key": "solo-at", "base_url": QWEN_SUBSCRIPTION_BASE_URL})
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *a, **k: ["qwen4-max"])
    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection", lambda models, **kw: models[0])
    activated = {}
    monkeypatch.setattr(flows, "_activate_provider_model", lambda *a, **k: activated.update(args=a))

    flows._model_flow_qwen_subscription({}, current_model="")

    assert activated["args"][1] == "qwen-subscription"
    assert not singleton_path.exists()
