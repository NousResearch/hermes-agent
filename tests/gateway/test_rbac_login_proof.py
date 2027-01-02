"""RBAC stage D part 6c (Req 21b + 21a/c/d): the gateway itself proves every login.

No RBAC login subject ``auth:v1:[provider,issuer,user]`` exists without a proof the gateway
ran itself (``gateway/login_proof.py``):

* OIDC (``self-hosted`` / ``nous``): the token is verified against the configured provider's
  JWKS, pinned ``iss``/``aud`` and ``exp`` with leeway; a JWKS outage fails closed
  (``unavailable``, HTTP 503).
* Basic: the HMAC session token of the configured credential (expiry + revocation list).
* Session token (deployment): a deployment principal, never a person login, never ``auth:v1``.
* WS ticket: minted only from a verified login session, single-use, inherits the minter login.
* Internal PTY child / peer / native: never a login subject; a peer stays the local peer path.
* Asserted ``auth:v1``: a forwarded claim counts only with the gateway's own signature
  (control socket ``actor_subject_token``) or a verified session (HTTP ``request.state.session``).
* Transport binding (B9): a shared session binds each caller to its own transport login; the
  creator stamp ``session["auth_user_id"]`` never makes another caller the owner.

Invariants exercised here (operator addendum 31.12.2026):

* I1 fail-closed: every refusal is deny + exactly one WARN from the refusing site; never a
  fallback to owner, local or ``default_role``.
* I2 central core: role and owner decisions run through ``gateway.toolset_access`` only.
* I3 no bypass: no token-free forward and no ``auth:v1`` mint without the gateway's own proof;
  the handler side effect never runs on deny.
* I4 compatibility: without a ``toolset_rbac`` block every check answers as today.
* I5 no asserted identity: header/body/query/forwarded claims without the gateway signature
  never count; ``principal_subject`` / ``host_owner_subject`` are never consulted for RBAC.

Symmetric on POSIX and Windows: run for real on both host families, never patch ``sys.platform``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import importlib.util
import json
import logging
import secrets
import time
from types import SimpleNamespace

import pytest

from gateway.control_socket import GatewayControlServer
from gateway.runtime_bootstrap import TicketStore
from gateway.toolset_access import (
    AccessSubject,
    OwnerRequired,
    actor_subject_from_request,
    apply_role,
    dashboard_forward_actor,
    is_owner,
    load_toolset_policy,
    permits,
    require_owner,
)

# Symmetric on POSIX and Windows: run for real on both host families, no sys.platform fake.
pytestmark = pytest.mark.platforms("posix", "windows")

PROFILE = "default"
PEER = "uid:501"

OIDC_ISSUER = "https://idp.example.test/realms/hermes"
OIDC_CLIENT_ID = "hermes-dashboard"
NOUS_PORTAL = "https://portal.example.test"
NOUS_CLIENT_ID = "agent:inst-1"

OWNER_LOGIN = 'auth:v1:["self-hosted","https://idp.example.test/realms/hermes","alice"]'
NOUS_LOGIN = 'auth:v1:["nous","https://portal.example.test","bob"]'
BASIC_LOGIN = 'auth:v1:["basic","","frank"]'
MEMBER_LOGIN = 'auth:v1:["basic","","bob"]'
DEPLOY_LOGIN = 'auth:v1:["session-token","","deployment-token"]'
INTERNAL_LOGIN = 'auth:v1:["server-internal","","server-internal"]'

BASIC_USER = "frank"
BASIC_PASSWORD = "fixture-password"
BASIC_SECRET = b"fixture-basic-secret-32-chars-ok"


# --------------------------------------------------------------------------- lazy wrappers


def _login_proof():
    """Import ``gateway.login_proof`` lazily so a base-branch run fails per test, not at import."""
    from gateway import login_proof

    return login_proof


def _classify_ticket_subject(value):
    """Lazy wrapper: ``classify_ticket_subject`` does not exist on the D5 base."""
    from gateway.toolset_access import classify_ticket_subject

    return classify_ticket_subject(value)


def _ticket_access_subject(grant):
    """Lazy wrapper so a base-branch run fails per test, not at import."""
    from gateway.toolset_access import ticket_access_subject

    return ticket_access_subject(grant)


def _dashboard_login_proof(request):
    from gateway.toolset_access import dashboard_login_proof

    return dashboard_login_proof(request)


@contextlib.contextmanager
def _forward_login_scope(subject):
    from gateway.toolset_access import forward_login_scope

    with forward_login_scope(subject):
        yield


def _guard(handler, *, verb="active-work", owner_only=True):
    from gateway.rbac_forward_gate import guard_forward_verb

    return guard_forward_verb(handler, verb=verb, owner_only=owner_only)


def _owner_refusal_marker():
    from gateway.toolset_access import OWNER_REFUSAL_MARKER

    return OWNER_REFUSAL_MARKER


@contextlib.contextmanager
def _bound_transport(transport):
    from tui_gateway.transport import bind_transport, reset_transport

    token = bind_transport(transport)
    try:
        yield
    finally:
        reset_transport(token)


def _tui_subject(session=None):
    from tui_gateway.rbac_owner_gate import tui_subject

    return tui_subject(session)


def _owner_denied(session=None, *, subject=None):
    from tui_gateway.rbac_owner_gate import owner_denied

    return owner_denied(session, subject=subject)


# --------------------------------------------------------------------------- policy helpers


def _policy_config(subjects=None):
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web"]},
            "subjects": {"tui": dict(subjects or {OWNER_LOGIN: "owner", MEMBER_LOGIN: "member"})},
            "default_role": "member",
        }
    }


def _policy(subjects=None):
    return load_toolset_policy(_policy_config(subjects))


@pytest.fixture
def gating_on(monkeypatch):
    config = _policy_config()
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: config)
    return config


@pytest.fixture
def gating_off(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: {})
    return {}


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


@pytest.fixture(autouse=True)
def _clean_ws_tickets():
    from hermes_cli.dashboard_auth import ws_tickets

    ws_tickets._reset_for_tests()
    yield
    ws_tickets._reset_for_tests()


@pytest.fixture
def register_provider():
    """Install fixture providers in the dashboard-auth registry and restore them afterwards."""
    from hermes_cli.dashboard_auth import registry

    saved = {}

    def install(provider):
        name = provider.name
        if name not in saved:
            saved[name] = registry.snapshot_registration(name)
        registry.register_global_provider(provider)
        return provider

    yield install
    for name, previous in saved.items():
        registry.restore_registration(name, registry.get_provider(name), previous)


# --------------------------------------------------------------------------- warning counters


def _warnings(caplog):
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


def _denials(caplog):
    """WARN records from the gateway's own refusal points (core + control socket).

    A provider's ``verify_jwt`` logs its own diagnostic on an aud/iss mismatch; that record is
    not a denial and is excluded here so every refusal is counted at the refusing gateway site.
    """
    return [r for r in caplog.records
            if r.levelno >= logging.WARNING and r.name in {"gateway.toolset_access", "gateway.control_socket"}]


# --------------------------------------------------------------------------- OIDC fixtures


@pytest.fixture(scope="module")
def rsa_signers():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    def _pair(kid):
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pem = key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption()).decode()
        return {"kid": kid, "pem": pem, "public": key.public_key()}

    return {"good": _pair("kid-good"), "evil": _pair("kid-evil")}


def _jwks_client(public_key):
    from unittest.mock import MagicMock

    key = MagicMock()
    key.key = public_key
    client = MagicMock()
    client.get_signing_key_from_jwt.return_value = key
    return client


class _OutageJWKS:
    """JWKS endpoint unreachable: the same error the real backoff client raises."""

    def get_signing_key_from_jwt(self, token):
        import jwt

        raise jwt.PyJWKClientConnectionError("simulated: JWKS unreachable")


def _jwt(claims, key=None, *, algorithm="RS256", kid=None):
    import jwt

    if algorithm == "none":
        return jwt.encode(claims, None, algorithm="none")
    return jwt.encode(claims, key, algorithm=algorithm, headers={"kid": kid} if kid else None)


def _oidc_claims(*, iss=OIDC_ISSUER, aud=OIDC_CLIENT_ID, sub="alice", iat=None, exp=None, **extra):
    now = int(time.time())
    return {"iss": iss, "aud": aud, "sub": sub, "iat": now if iat is None else iat,
            "exp": now + 900 if exp is None else exp, **extra}


def _oidc_token(signers, *, signer="good", algorithm="RS256", key=None, kid=None, **claims):
    token_key = signers[signer]["pem"] if key is None else key
    jwt_kid = signers[signer]["kid"] if kid is None else kid
    return _jwt(_oidc_claims(**claims), token_key, algorithm=algorithm, kid=jwt_kid)


def _nous_token(signers, **overrides):
    claims = {"iss": NOUS_PORTAL, "aud": NOUS_CLIENT_ID, "sub": "bob",
              "scope": "agent_dashboard:access", "oauth_contract_version": 1,
              "agent_instance_id": "inst-1", **overrides}
    return _oidc_token(signers, **claims)


def _self_hosted_provider(signers, *, outage=False):
    from plugins.dashboard_auth.self_hosted import SelfHostedOIDCProvider

    provider = SelfHostedOIDCProvider(issuer=OIDC_ISSUER, client_id=OIDC_CLIENT_ID)
    provider._discovery = {
        "issuer": OIDC_ISSUER,
        "authorization_endpoint": f"{OIDC_ISSUER}/authorize",
        "token_endpoint": f"{OIDC_ISSUER}/token",
        "jwks_uri": f"{OIDC_ISSUER}/jwks",
        "revocation_endpoint": "",
        "token_endpoint_auth_methods_supported": [],
    }
    provider._discovery_fetched_at = time.time()
    provider._jwks_client = _OutageJWKS() if outage else _jwks_client(signers["good"]["public"])
    return provider


def _nous_provider(signers):
    from plugins.dashboard_auth.nous import NousDashboardAuthProvider

    provider = NousDashboardAuthProvider(client_id=NOUS_CLIENT_ID, portal_url=NOUS_PORTAL)
    provider._jwks_client = _jwks_client(signers["good"]["public"])
    return provider


@functools.lru_cache(maxsize=1)
def _basic_password_hash():
    from plugins.dashboard_auth.basic import hash_password

    return hash_password(BASIC_PASSWORD)


def _basic_provider():
    from plugins.dashboard_auth.basic import BasicAuthProvider

    return BasicAuthProvider(username=BASIC_USER, password_hash=_basic_password_hash(),
                             secret=BASIC_SECRET)


def _basic_session(provider=None):
    provider = provider or _basic_provider()
    return provider, provider.complete_password_login(username=BASIC_USER, password=BASIC_PASSWORD)


# --------------------------------------------------------------------------- request/socket helpers


def _request(session=None):
    return SimpleNamespace(state=SimpleNamespace(session=session))


def _forged_request():
    """No verified session; the owner login is asserted in header, body, query and cookies."""
    forged_body = {"actor_subject": OWNER_LOGIN, "subject": OWNER_LOGIN}

    async def _json():
        return dict(forged_body)

    return SimpleNamespace(
        state=SimpleNamespace(session=None),
        headers={"Authorization": "Bearer not-a-session", "X-User": OWNER_LOGIN,
                 "X-Forwarded-User": OWNER_LOGIN, "X-Remote-User": OWNER_LOGIN,
                 "X-Hermes-Subject": OWNER_LOGIN, "Forwarded": f"for={OWNER_LOGIN}"},
        query_params={"actor_subject": OWNER_LOGIN, "subject": OWNER_LOGIN, "user": "alice"},
        cookies={"actor_subject": OWNER_LOGIN, "session": OWNER_LOGIN},
        body=forged_body,
        json=_json,
        client=("loopback", 50000),
    )


def _socket_line(verb, params, request_id=21):
    return json.dumps({"protocol": 1, "id": request_id, "verb": verb, "params": params}).encode()


def _socket_response(server, line, peer=PEER):
    return json.loads(server.handle_request_line(line, peer_subject=peer))


def _server(tmp_path):
    server = GatewayControlServer(tmp_path)
    server.ticket_store = TicketStore("inst-1", frozenset({str(tmp_path), PROFILE}))
    return server


def _forward_line(profile, subject, credential=None):
    params = {"profile_id": str(profile), "instance_id": "inst-1", "purpose": "interactive",
              "subject": subject}
    if credential is not None:
        params["credential"] = credential
    return _socket_line("forward-token", params)


class _Sentinel:
    """Handler whose only job is to record whether the gate let the call through."""

    def __init__(self):
        self.calls = []

    def __call__(self, params, peer_subject=None):
        self.calls.append((dict(params), peer_subject))
        return {"sentinel": True}


def _invalid_oidc_token(signers, kind):
    now = int(time.time())
    if kind == "bad-signature":
        return _oidc_token(signers, signer="evil", kid=signers["good"]["kid"])
    if kind == "wrong-iss":
        return _oidc_token(signers, iss="https://evil-idp.example.test/realms/hermes")
    if kind == "wrong-aud":
        return _oidc_token(signers, aud="another-client")
    if kind == "expired":
        return _oidc_token(signers, iat=now - 7200, exp=now - 3600)
    if kind == "alg-none":
        return _jwt(_oidc_claims(), None, algorithm="none")
    if kind == "alg-hs256":
        return _jwt(_oidc_claims(), "shared-secret-for-hs256-tests", algorithm="HS256")
    raise AssertionError(kind)


# --------------------------------------------------------------------------- 1. OIDC


def test_oidc_self_hosted_token_verifies_to_its_canonical_login_subject(
        register_provider, rsa_signers, tmp_path, caplog):
    """Req 21b: a valid self-hosted OIDC token proves the person login and its auth:v1 subject."""
    register_provider(_self_hosted_provider(rsa_signers))
    token = _oidc_token(rsa_signers)
    lp = _login_proof()
    with caplog.at_level(logging.WARNING):
        proof = lp.verify_login_credential(credential=token, provider="self-hosted")
    assert (proof.kind, proof.verified, proof.provider, proof.issuer, proof.user) == (
        "oidc", True, "self-hosted", OIDC_ISSUER, "alice")
    assert proof.subject == OWNER_LOGIN and proof.unavailable is False
    identity = {"user_id": "alice", "provider": "self-hosted", "issuer": OIDC_ISSUER}
    assert lp.proof_from_identity(identity) == proof
    assert lp.proven_login_subject(identity) == OWNER_LOGIN
    session = SimpleNamespace(user_id="alice", provider="self-hosted", issuer=OIDC_ISSUER,
                              access_token=token)
    request = _request(session)
    assert _dashboard_login_proof(request) == (OWNER_LOGIN, token)
    assert actor_subject_from_request(request) == AccessSubject(
        "tui", OWNER_LOGIN, True, "dashboard-login")
    assert _ticket_access_subject({"subject": OWNER_LOGIN, "profile_id": PROFILE}) == AccessSubject(
        "tui", OWNER_LOGIN, True, "ticket")
    assert lp.classify_login_subject(OWNER_LOGIN) == "login"
    assert _classify_ticket_subject(OWNER_LOGIN) == "login"
    # The owner's forward-token request presents the login credential and is signed.
    response = _socket_response(_server(tmp_path), _forward_line(tmp_path, OWNER_LOGIN, token))
    assert response["ok"] is True and response["result"]["token"]
    assert _denials(caplog) == []


def test_oidc_nous_token_verifies_to_its_canonical_login_subject(
        register_provider, rsa_signers, tmp_path, caplog):
    """Req 21b: a Nous Portal access token (aud = agent:{instance}) proves its login subject."""
    register_provider(_nous_provider(rsa_signers))
    token = _nous_token(rsa_signers)
    lp = _login_proof()
    with caplog.at_level(logging.WARNING):
        proof = lp.verify_login_credential(credential=token, provider="nous")
    assert (proof.kind, proof.verified, proof.provider, proof.issuer, proof.user) == (
        "oidc", True, "nous", NOUS_PORTAL, "bob")
    assert proof.subject == NOUS_LOGIN
    assert lp.classify_login_subject(NOUS_LOGIN) == "login"
    assert _classify_ticket_subject(NOUS_LOGIN) == "login"
    response = _socket_response(_server(tmp_path), _forward_line(tmp_path, NOUS_LOGIN, token))
    assert response["ok"] is True and response["result"]["token"]
    assert _denials(caplog) == []


@pytest.mark.parametrize("kind", [
    "bad-signature", "wrong-iss", "wrong-aud", "expired", "alg-none", "alg-hs256",
])
def test_oidc_invalid_tokens_never_verify_and_never_mint_a_forward_token(
        kind, register_provider, rsa_signers, tmp_path, caplog):
    """Req 21b: wrong signature/iss/aud, expiry past leeway or a disallowed alg deny with one WARN."""
    register_provider(_self_hosted_provider(rsa_signers))
    token = _invalid_oidc_token(rsa_signers, kind)
    lp = _login_proof()
    proof = lp.verify_login_credential(credential=token, provider="self-hosted")
    assert (proof.kind, proof.verified, proof.subject, proof.unavailable) == (
        "invalid", False, None, False), kind
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        response = _socket_response(_server(tmp_path), _forward_line(tmp_path, OWNER_LOGIN, token))
    assert response["ok"] is False, kind
    assert "no person login proof" in response["error"], kind
    assert len(_denials(caplog)) == 1, kind


def test_oidc_jwks_outage_fails_closed_unavailable_and_http_503(
        register_provider, rsa_signers, tmp_path, caplog):
    """Req 21b: an unreachable JWKS proves nothing; forward-token denies and HTTP answers 503."""
    from fastapi.testclient import TestClient
    from hermes_cli import web_server
    from hermes_cli.dashboard_auth.base import ProviderError
    from hermes_cli.dashboard_auth.cookies import SESSION_AT_COOKIE

    provider = register_provider(_self_hosted_provider(rsa_signers, outage=True))
    token = _oidc_token(rsa_signers)
    lp = _login_proof()
    proof = lp.verify_login_credential(credential=token, provider="self-hosted")
    assert (proof.kind, proof.verified, proof.subject, proof.unavailable) == (
        "invalid", False, None, True)
    try:
        provider.verify_session(access_token=token)
        raise AssertionError("an unreachable JWKS must raise ProviderError")
    except ProviderError:
        pass
    with caplog.at_level(logging.WARNING):
        response = _socket_response(_server(tmp_path), _forward_line(tmp_path, OWNER_LOGIN, token))
    assert response["ok"] is False and "login proof unavailable" in response["error"]
    assert len(_denials(caplog)) == 1

    state = web_server.app.state
    previous = (getattr(state, "bound_host", None), getattr(state, "bound_port", None),
                getattr(state, "auth_required", None))
    state.bound_host, state.bound_port, state.auth_required = "fly-app.fly.dev", 443, True
    try:
        client = TestClient(web_server.app, base_url="https://fly-app.fly.dev")
        client.cookies.set(f"__Host-{SESSION_AT_COOKIE}", token)
        answer = client.get("/api/auth/me")
    finally:
        state.bound_host, state.bound_port, state.auth_required = previous
    assert answer.status_code == 503
    assert "unreachable" in answer.text.lower()


# --------------------------------------------------------------------------- 2. Basic


def test_basic_session_token_verifies_to_its_canonical_login_subject(
        register_provider, hermes_home, tmp_path, caplog):
    """Req 21b: the provider's own HMAC session token proves the password login."""
    provider, session = _basic_session()
    register_provider(provider)
    lp = _login_proof()
    with caplog.at_level(logging.WARNING):
        proof = lp.verify_login_credential(credential=session.access_token, provider="basic")
    assert (proof.kind, proof.verified, proof.provider, proof.user) == (
        "basic", True, "basic", BASIC_USER)
    assert proof.subject == BASIC_LOGIN and proof.issuer == ""
    assert lp.classify_login_subject(BASIC_LOGIN) == "login"
    assert _ticket_access_subject({"subject": BASIC_LOGIN, "profile_id": PROFILE}) == AccessSubject(
        "tui", BASIC_LOGIN, True, "ticket")
    response = _socket_response(_server(tmp_path), _forward_line(tmp_path, BASIC_LOGIN, session.access_token))
    assert response["ok"] is True and response["result"]["token"]
    assert _denials(caplog) == []


def _tampered_basic_tokens(token):
    blob = base64.urlsafe_b64decode(token.encode())
    raw, signature = blob[:-32], blob[-32:]
    flipped = bytes([signature[0] ^ 0xFF]) + signature[1:]
    bad_signature = base64.urlsafe_b64encode(raw + flipped).decode()
    payload = json.loads(raw)
    payload["sub"] = "mallory"
    bad_payload = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode() + signature).decode()
    return bad_signature, bad_payload


@pytest.mark.parametrize("kind", ["tampered-signature", "tampered-payload", "expired", "revoked"])
def test_basic_tampered_expired_and_revoked_sessions_are_denied_with_one_warn(
        kind, monkeypatch, register_provider, hermes_home, tmp_path, caplog):
    """Req 21b: a malformed, expired or revoked basic token proves nothing (deny + one WARN)."""
    provider = register_provider(_basic_provider())
    if kind == "expired":
        clock = [1_000_000.0]
        monkeypatch.setattr("plugins.dashboard_auth.basic.time.time", lambda: clock[0])
        session = provider.complete_password_login(username=BASIC_USER, password=BASIC_PASSWORD)
        clock[0] += provider._ttl + 1
        token = session.access_token
    else:
        session = provider.complete_password_login(username=BASIC_USER, password=BASIC_PASSWORD)
        token = session.access_token
        if kind == "tampered-signature":
            token, _ = _tampered_basic_tokens(token)
        elif kind == "tampered-payload":
            _, token = _tampered_basic_tokens(token)
        else:
            provider.revoke_session(refresh_token=session.refresh_token)
    proof = _login_proof().verify_login_credential(credential=token, provider="basic")
    assert (proof.kind, proof.verified, proof.subject) == ("invalid", False, None), kind
    with caplog.at_level(logging.WARNING):
        response = _socket_response(_server(tmp_path), _forward_line(tmp_path, BASIC_LOGIN, token))
    assert response["ok"] is False and "no person login proof" in response["error"], kind
    assert len(_denials(caplog)) == 1, kind


# --------------------------------------------------------------------------- 3. Deployment session token


def test_deployment_session_token_is_a_deployment_principal_never_a_login(
        register_provider, gating_on, hermes_home, tmp_path, caplog):
    """Req 21b: ``hmac.compare_digest`` proves the deployment token, never a person auth:v1."""
    from plugins.dashboard_auth.session_token import SessionTokenProvider

    token = secrets.token_urlsafe(32)
    register_provider(SessionTokenProvider(token=token))
    lp = _login_proof()
    proof = lp.verify_login_credential(credential=token, provider="session-token")
    assert (proof.kind, proof.verified, proof.subject, proof.provider, proof.user) == (
        "deployment", False, None, "session-token", "deployment-token")
    assert lp.proof_from_identity(
        {"user_id": "deployment-token", "provider": "session-token", "issuer": ""}) == proof
    assert lp.proven_login_subject({"user_id": "deployment-token", "provider": "session-token"}) is None
    assert lp.classify_login_subject(DEPLOY_LOGIN) == "deployment"
    assert _classify_ticket_subject(DEPLOY_LOGIN) == "deployment"

    session = SimpleNamespace(user_id="deployment-token", provider="session-token", issuer="",
                              access_token=token)
    request = _request(session)
    assert _dashboard_login_proof(request) == ("", None)
    assert actor_subject_from_request(request).verified is False
    with caplog.at_level(logging.WARNING):
        assert is_owner(_policy(), actor_subject_from_request(request)) is False
    assert len(_denials(caplog)) == 1

    transport = SimpleNamespace(auth_identity={"user_id": "deployment-token", "provider": "session-token"})
    with _bound_transport(transport):
        subject = _tui_subject()
    assert subject.verified is False and subject.subject_id == ""
    assert subject.provenance == "dashboard-login:deployment"

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        ticket_subject = _ticket_access_subject({"subject": DEPLOY_LOGIN, "profile_id": PROFILE})
    assert ticket_subject is None
    assert len(_warnings(caplog)) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _owner_denied(session, subject=subject) is True
    assert len(_denials(caplog)) == 1
    # The deployment token can never mint a forward token for a login subject (own or foreign).
    for subject_id in (DEPLOY_LOGIN, BASIC_LOGIN, OWNER_LOGIN):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            response = _socket_response(_server(tmp_path), _forward_line(tmp_path, subject_id, token))
        assert response["ok"] is False, subject_id
        assert "no person login proof" in response["error"], subject_id
        assert len(_denials(caplog)) == 1, subject_id


# --------------------------------------------------------------------------- 4. WS ticket


def _ws_ticket_request(session):
    from hermes_cli import web_server
    from starlette.requests import Request

    return Request({"type": "http", "app": web_server.app, "state": {"session": session},
                    "headers": [], "method": "POST", "path": "/api/auth/ws-ticket"})


def test_a_ws_ticket_minted_from_a_verified_login_session_inherits_its_login():
    """Req 21b: the WS ticket is minted only from a verified login and re-verifies to its login."""
    from hermes_cli.dashboard_auth import ws_tickets
    from hermes_cli.dashboard_auth.routes import api_auth_ws_ticket

    _, session = _basic_session()
    minted = asyncio.run(api_auth_ws_ticket(_ws_ticket_request(session)))
    assert minted["ttl_seconds"] == ws_tickets.TTL_SECONDS and minted["ticket"]
    info = ws_tickets.consume_ticket(minted["ticket"])
    assert info["user_id"] == BASIC_USER and info["provider"] == "basic"
    assert info["login_proof"] == session.access_token
    other = asyncio.run(api_auth_ws_ticket(_ws_ticket_request(session)))["ticket"]
    proof = _login_proof().verify_ws_ticket(other)
    assert proof.verified is True and proof.kind == "basic"
    assert proof.subject == BASIC_LOGIN and proof.provider == "basic" and proof.user == BASIC_USER


def test_ws_ticket_expires_at_its_exact_expiry_second_and_is_single_use(monkeypatch):
    """Req 21b: the 30 s ticket is single-use and expired at the exact expiry second."""
    from hermes_cli.dashboard_auth import ws_tickets
    from hermes_cli.dashboard_auth.ws_tickets import TTL_SECONDS, TicketInvalid, mint_ticket

    clock = [1_000_000.0]
    monkeypatch.setattr(ws_tickets.time, "time", lambda: clock[0])
    lp = _login_proof()
    live = mint_ticket(user_id="alice", provider="self-hosted", issuer=OIDC_ISSUER)
    clock[0] += TTL_SECONDS - 1
    proof = lp.verify_ws_ticket(live)
    assert proof.verified is True and proof.subject == OWNER_LOGIN
    # Single-use: the very same ticket proves nothing the second time.
    assert lp.verify_ws_ticket(live).verified is False

    clock[0] = 1_000_000.0
    edge = mint_ticket(user_id="alice", provider="self-hosted", issuer=OIDC_ISSUER)
    clock[0] += TTL_SECONDS  # now == expires_at exactly
    with pytest.raises(TicketInvalid, match="expired"):
        ws_tickets.consume_ticket(edge)
    assert lp.verify_ws_ticket(edge).verified is False
    for forged in ("not-a-minted-ticket", "", None, 42):
        assert lp.verify_ws_ticket(forged).verified is False


def test_ws_ticket_mint_without_a_verified_session_answers_401():
    """Req 21b: no verified session -> no ticket; a deployment session carries no login proof."""
    from fastapi import HTTPException
    from hermes_cli.dashboard_auth.routes import api_auth_ws_ticket

    with pytest.raises(HTTPException) as refused:
        asyncio.run(api_auth_ws_ticket(SimpleNamespace(state=SimpleNamespace())))
    assert refused.value.status_code == 401

    deployment = SimpleNamespace(user_id="deployment-token", provider="session-token", issuer="",
                                 access_token=secrets.token_urlsafe(32), email="", display_name="",
                                 org_id="", expires_at=0)
    minted = asyncio.run(api_auth_ws_ticket(_ws_ticket_request(deployment)))
    from hermes_cli.dashboard_auth import ws_tickets

    info = ws_tickets.consume_ticket(minted["ticket"])
    assert "login_proof" not in info
    assert _login_proof().verify_ws_ticket(minted["ticket"]).verified is False


# --------------------------------------------------------------------------- 5. internal / peer / native


def test_server_internal_child_identity_is_no_login_and_denies_under_gating(gating_on, caplog):
    """Req 13/21b: the PTY child's server-internal identity is never a login; gating denies + 1 WARN."""
    lp = _login_proof()
    for identity in ({"user_id": "server-internal", "provider": "server-internal"},
                     {"user_id": "pty-child", "provider": "server-internal"}):
        proof = lp.proof_from_identity(identity)
        assert (proof.kind, proof.verified, proof.subject) == ("internal", False, None), identity
    assert lp.classify_login_subject(INTERNAL_LOGIN) == "deployment"
    transport = SimpleNamespace(auth_identity={"user_id": "server-internal", "provider": "server-internal"})
    with _bound_transport(transport):
        subject = _tui_subject()
    assert subject.verified is False and subject.subject_id == ""
    assert subject.provenance == "dashboard-login:internal"
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert is_owner(_policy(), subject) is False
    assert len(_denials(caplog)) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _owner_denied(session=None, subject=subject) is True
    assert len(_denials(caplog)) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _ticket_access_subject({"subject": INTERNAL_LOGIN, "profile_id": PROFILE}) is None
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("identity", [
    {"user_id": "uid:1000", "provider": "local"},
    {"user_id": "sid:S-1-5-21-1000", "provider": "local"},
    {"user_id": "local:frank", "provider": "local"},
    {"user_id": "1000", "provider": "loopback"},
    {"user_id": "frank", "provider": "loopback"},
])
def test_peer_and_loopback_identities_classify_as_peer_never_login(identity):
    """Req 21c: uid:/sid:/local:/loopback identities are peers, never an auth:v1 login."""
    lp = _login_proof()
    proof = lp.proof_from_identity(identity)
    assert (proof.kind, proof.verified, proof.subject) == ("peer", False, None), identity
    assert lp.proven_login_subject(identity) is None
    transport = SimpleNamespace(auth_identity=identity)
    with _bound_transport(transport):
        subject = _tui_subject()
    assert subject.verified is False and subject.subject_id == ""
    assert subject.provenance == "dashboard-login:peer"


@pytest.mark.parametrize("subject_id", ["uid:1000", "sid:S-1-5-21-1000", "local:frank", "desktop"])
def test_peer_ticket_subjects_are_never_auth_v1_and_never_owner(subject_id, caplog):
    """Req 21c/21d: a peer ticket subject keeps the local peer path and is never owner."""
    subject = _ticket_access_subject({"subject": subject_id, "profile_id": PROFILE})
    assert subject is not None, subject_id
    assert subject.surface == "local" and subject.surface != "tui", subject_id
    assert not subject.subject_id.startswith("auth:v1:"), subject_id
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert is_owner(_policy(), subject) is False, subject_id
    assert len(_warnings(caplog)) == 1, subject_id


def test_control_socket_peer_path_is_platform_symmetric(caplog):
    """Req 21c/§7: POSIX same uid resolves local:<os-user> (verified), without pwd/peer denies."""
    from gateway.toolset_access import peer_actor_subject

    for peer in (None, ""):
        subject = peer_actor_subject(peer)
        assert subject == AccessSubject("local", "", False, "no-peer"), peer
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert is_owner(_policy(), subject) is False
        assert len(_warnings(caplog)) == 1
    has_pwd = importlib.util.find_spec("pwd") is not None
    for peer in ("uid:0", SimpleNamespace(login_uid=0), "uid:4294967294", "desktop-label"):
        subject = peer_actor_subject(peer)
        assert subject.surface == "local"
        assert not subject.subject_id.startswith("auth:v1:")
        if subject.verified:
            assert has_pwd, peer
            assert subject.provenance == "control-peer"
            assert subject.subject_id.startswith("local:")
        else:
            assert subject.subject_id == "", peer
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert is_owner(_policy(), subject) is False, peer
        assert len(_warnings(caplog)) == 1, peer


def test_desktop_label_is_a_peer_on_the_admission_and_grant_paths(caplog):
    """Note N2: the legacy ``desktop`` label is a peer on native_http and run_api, never a login."""
    from hermes_cli.dashboard_auth.native_http import _admit_grant_subject

    lp = _login_proof()
    assert lp.classify_login_subject("desktop") == "peer"
    assert lp.proof_from_identity({"user_id": "desktop", "provider": "local"}).kind == "peer"
    assert _admit_grant_subject({"subject": "desktop", "profile_id": PROFILE}) == "desktop"
    subject = _ticket_access_subject({"subject": "desktop", "profile_id": PROFILE})
    assert subject is not None and subject.surface != "tui" and subject.verified is False
    with caplog.at_level(logging.WARNING):
        assert is_owner(_policy(), subject) is False
    assert len(_warnings(caplog)) == 1


# --------------------------------------------------------------------------- 6. asserted auth:v1


def test_control_socket_forwarded_login_needs_the_gateway_signed_token(gating_on, tmp_path, caplog):
    """Req 21a/21b: a forwarded actor_subject counts only with this gateway's own forward token."""
    sentinel = _Sentinel()
    server = GatewayControlServer(tmp_path, verb_handlers={"active-work": _guard(sentinel)})
    server.ticket_store = TicketStore("inst-1", frozenset({str(tmp_path), PROFILE}))
    valid = server.ticket_store.sign_forward(OWNER_LOGIN, profile_id=str(tmp_path), purpose="interactive")
    bad = {
        "no-token": {"actor_subject": OWNER_LOGIN},
        "garbage-token": {"actor_subject": OWNER_LOGIN, "actor_subject_token": "not-a-token"},
        "other-subject": {"actor_subject": OWNER_LOGIN, "actor_subject_token": server.ticket_store.sign_forward(
            MEMBER_LOGIN, profile_id=str(tmp_path), purpose="interactive")},
        "other-profile": {"actor_subject": OWNER_LOGIN, "actor_subject_token": TicketStore(
            "inst-1", frozenset({"other-profile"})).sign_forward(
                OWNER_LOGIN, profile_id="other-profile", purpose="interactive")},
        "other-purpose": {"actor_subject": OWNER_LOGIN, "actor_subject_token": server.ticket_store.sign_forward(
            OWNER_LOGIN, profile_id=str(tmp_path), purpose="native-http")},
    }
    for case, params in bad.items():
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            response = _socket_response(server, _socket_line("active-work", params), peer="uid:0")
        assert response["ok"] is False, case
        assert _owner_refusal_marker() in response["error"], case
        assert len(_denials(caplog)) == 1, case
    assert sentinel.calls == []
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        allowed = _socket_response(server, _socket_line(
            "active-work", {"actor_subject": OWNER_LOGIN, "actor_subject_token": valid}), peer="uid:0")
    assert allowed["ok"] is True and allowed["result"] == {"sentinel": True}
    assert len(sentinel.calls) == 1 and _denials(caplog) == []


def test_control_socket_forwarded_claim_with_expired_token_and_token_as_identity(
        gating_on, monkeypatch, tmp_path, caplog):
    """Req 21b: an expired token denies, and actor_subject_token never itself counts as identity."""
    clock = [1_000_000.0]
    monkeypatch.setattr("gateway.runtime_bootstrap.time.time", lambda: clock[0])
    sentinel = _Sentinel()
    server = GatewayControlServer(tmp_path, verb_handlers={"active-work": _guard(sentinel)})
    server.ticket_store = TicketStore("inst-1", frozenset({str(tmp_path), PROFILE}))
    token = server.ticket_store.sign_forward(OWNER_LOGIN, profile_id=str(tmp_path), purpose="interactive")
    clock[0] += server.ticket_store.TTL_SECONDS + 1
    for params in ({"actor_subject": OWNER_LOGIN, "actor_subject_token": token},
                   {"actor_subject": token, "actor_subject_token": token},
                   {"actor_subject_token": token}):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            response = _socket_response(server, _socket_line("active-work", params), peer=None)
        assert response["ok"] is False, params
        assert _owner_refusal_marker() in response["error"], params
        assert len(_denials(caplog)) == 1, params
    assert sentinel.calls == []


def test_http_owner_gated_route_denies_a_forged_login_claim_and_admits_a_verified_login(
        gating_on, monkeypatch, caplog):
    """Req 21b/D6d: header/body/query claims without a verified session deny with 403 + 1 WARN."""
    from fastapi import HTTPException
    from hermes_cli import web_server_cron
    from hermes_cli.web_routers import cron as cron_router

    calls = []
    job = {"id": "job-1", "enabled": True,
           "origin": {"platform": "tui", "user_id": OWNER_LOGIN, "chat_id": "c1"}}
    monkeypatch.setattr(cron_router, "_job_profile", lambda job_id, profile, exact=False: PROFILE)
    monkeypatch.setattr(web_server_cron, "_cron_rbac_policy_for_profile", lambda profile: _policy())
    monkeypatch.setattr(web_server_cron, "_notify_cron_provider_for_profile", lambda profile: None)

    def _store_call(profile, func_name, *args, **kwargs):
        calls.append(func_name)
        return job if func_name == "get_job" else {**job, "enabled": False}

    monkeypatch.setattr(web_server_cron, "_call_cron_for_profile", _store_call)

    forged = _forged_request()
    assert dashboard_forward_actor(forged) == ""
    assert actor_subject_from_request(forged).verified is False
    assert _dashboard_login_proof(forged) == ("", None)
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(HTTPException) as refused:
        asyncio.run(cron_router.pause_cron_job("job-1", request=forged))
    assert refused.value.status_code == 403
    assert len(_warnings(caplog)) == 1
    assert "pause_job" not in calls

    verified = _request(SimpleNamespace(user_id="alice", provider="self-hosted", issuer=OIDC_ISSUER,
                                        access_token="oidc-session"))
    caplog.clear()
    calls.clear()
    with caplog.at_level(logging.WARNING):
        asyncio.run(cron_router.pause_cron_job("job-1", request=verified))
    assert "pause_job" in calls
    assert _denials(caplog) == []


# --------------------------------------------------------------------------- 7. transport binding (B9)


def _transport(identity):
    return SimpleNamespace(auth_identity=identity, write=lambda obj: True, close=lambda: None)


def test_a_shared_fanout_session_binds_each_caller_to_its_own_transport_login(gating_on, caplog):
    """B9: a shared session never lends the creator's login to another caller's transport."""
    from tui_gateway.transport import FanoutTransport

    transport_a = _transport({"user_id": "alice", "provider": "self-hosted", "issuer": OIDC_ISSUER})
    transport_b = _transport({"user_id": "bob", "provider": "basic", "issuer": ""})
    fanout = FanoutTransport(transport_a, transport_b)
    assert fanout.contains(transport_a) and fanout.contains(transport_b)
    session = {"session_key": "s-shared", "auth_user_id": OWNER_LOGIN, "transport": fanout}
    policy = _policy()

    # Caller B gets its OWN login, never the creator's stamp (session["auth_user_id"]).
    with _bound_transport(transport_b):
        subject_b = _tui_subject(session)
        assert subject_b == AccessSubject("tui", MEMBER_LOGIN, True, "dashboard-login")
        assert subject_b.subject_id != session["auth_user_id"]
        assert apply_role(policy, subject_b, "tui", ["web", "terminal", "file"]) == ["web"]
        assert permits(policy, subject_b, "web") is True and permits(policy, subject_b, "terminal") is False
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert _owner_denied(session) is True
        assert len(_denials(caplog)) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(OwnerRequired):
        require_owner(policy, subject_b)
    assert len(_denials(caplog)) == 1

    # Caller A (the creator) is verified as its own login and passes the owner check.
    caplog.clear()
    with _bound_transport(transport_a):
        subject_a = _tui_subject(session)
        assert subject_a == AccessSubject("tui", OWNER_LOGIN, True, "dashboard-login")
        with caplog.at_level(logging.WARNING):
            assert _owner_denied(session) is False
    assert _denials(caplog) == []
    assert apply_role(policy, subject_a, "tui", ["web", "terminal", "file"]) == ["web", "terminal", "file"]

    # Without a bound transport the stamp alone counts nothing; the fanout itself names no login.
    with _bound_transport(None):
        assert _tui_subject(session).verified is False
        assert _tui_subject(session).subject_id == ""
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert _owner_denied(session) is True
        assert len(_denials(caplog)) == 1
    with _bound_transport(fanout):
        assert _tui_subject(session).verified is False
    bare = {"session_key": "s-bare", "auth_user_id": OWNER_LOGIN}
    with _bound_transport(None):
        assert _tui_subject(bare).verified is False


# --------------------------------------------------------------------------- 8. invariants I1-I5


def test_i1_every_denial_warns_exactly_once_and_never_falls_back(gating_on, caplog):
    """I1: deny + exactly one WARN from the core; no fallback to owner, local or default_role."""
    policy = _policy()
    unverified = AccessSubject("tui", "", False, "no-login")

    def check_is_owner():
        return is_owner(policy, unverified)

    def check_permits():
        return permits(policy, unverified, "web")

    def check_apply_role():
        return apply_role(policy, unverified, "tui", ["web", "terminal"])

    def check_owner_gate():
        require_owner(policy, AccessSubject("tui", MEMBER_LOGIN, True, "dashboard-login"))

    for check in (check_is_owner, check_permits, check_apply_role, check_owner_gate):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            try:
                result = check()
            except OwnerRequired:
                result = "denied"
        assert result in (False, [], "denied"), check
        assert len(_denials(caplog)) == 1, check
    # default_role ("member") and a local OS subject never rescue an unverified or unlisted identity.
    assert apply_role(policy, unverified, "tui", ["web"]) == []
    local = AccessSubject("local", "local:webserver-os-user", True, "os-process")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert is_owner(policy, local) is False
    assert len(_denials(caplog)) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _ticket_access_subject({"subject": DEPLOY_LOGIN, "profile_id": PROFILE}) is None
    assert len(_warnings(caplog)) == 1


def test_i2_role_and_owner_decisions_run_through_the_central_policy_core(
        register_provider, rsa_signers, gating_on, monkeypatch, caplog):
    """I2: the owner/role decision on a login-proof subject happens only in gateway.toolset_access."""
    import gateway.toolset_access as core

    register_provider(_self_hosted_provider(rsa_signers))
    token = _oidc_token(rsa_signers)
    proof = _login_proof().verify_login_credential(credential=token, provider="self-hosted")
    assert proof.verified is True
    request = _request(SimpleNamespace(user_id="alice", provider="self-hosted", issuer=OIDC_ISSUER,
                                       access_token=token))
    subject = actor_subject_from_request(request)
    assert subject == AccessSubject("tui", OWNER_LOGIN, True, "dashboard-login")

    seen_owner, seen_require, seen_apply, seen_permits = [], [], [], []
    real_owner, real_require = core.is_owner, core.require_owner
    real_apply, real_permits = core.apply_role, core.permits

    def spy_owner(policy, who):
        seen_owner.append(who)
        return real_owner(policy, who)

    def spy_require(policy, who):
        seen_require.append(who)
        return real_require(policy, who)

    def spy_apply(policy, who, surface, base):
        seen_apply.append(who)
        return real_apply(policy, who, surface, base)

    def spy_permits(policy, who, toolset, **kwargs):
        seen_permits.append(who)
        return real_permits(policy, who, toolset, **kwargs)

    monkeypatch.setattr(core, "is_owner", spy_owner)
    monkeypatch.setattr(core, "require_owner", spy_require)
    monkeypatch.setattr(core, "apply_role", spy_apply)
    monkeypatch.setattr(core, "permits", spy_permits)

    policy = _policy()
    with caplog.at_level(logging.WARNING):
        assert _owner_denied(session=None, subject=subject) is False
        core.require_owner(policy, subject)
        assert core.apply_role(policy, subject, "tui", ["web", "terminal"]) == ["web", "terminal"]
        assert core.permits(policy, subject, "web") is True
    assert seen_owner == [subject, subject]
    assert seen_require == [subject] and seen_apply == [subject] and seen_permits == [subject]
    assert _denials(caplog) == []


def test_i2_the_tui_owner_gate_asks_the_core_with_the_callers_own_login(
        gating_on, monkeypatch, caplog):
    """I2: the TUI owner gate hands the caller's proven login to core.is_owner, never a stamp."""
    import gateway.toolset_access as core

    transport_b = _transport({"user_id": "bob", "provider": "basic", "issuer": ""})
    session = {"session_key": "s-shared", "auth_user_id": OWNER_LOGIN, "transport": transport_b}
    seen = []
    real_owner = core.is_owner

    def spy_owner(policy, who):
        seen.append(who)
        return real_owner(policy, who)

    monkeypatch.setattr(core, "is_owner", spy_owner)
    caplog.clear()
    with _bound_transport(transport_b), caplog.at_level(logging.WARNING):
        denied = _owner_denied(session)
    assert denied is True
    assert [who.subject_id for who in seen] == [MEMBER_LOGIN]
    assert [who.verified for who in seen] == [True]
    assert len(_denials(caplog)) == 1


def test_i3_no_token_free_forward_and_no_auth_v1_mint_without_proof(gating_on, tmp_path, caplog):
    """I3: the gate sits before the side effect; a forwarded login without proof mints nothing."""
    sentinel = _Sentinel()
    server = GatewayControlServer(tmp_path, verb_handlers={"active-work": _guard(sentinel)})
    server.ticket_store = TicketStore("inst-1", frozenset({str(tmp_path), PROFILE}))
    with caplog.at_level(logging.WARNING):
        refused = _socket_response(server, _socket_line("active-work", {"actor_subject": OWNER_LOGIN}),
                                   peer="uid:0")
    assert refused["ok"] is False and _owner_refusal_marker() in refused["error"]
    assert sentinel.calls == [] and len(_denials(caplog)) == 1

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        response = _socket_response(server, _forward_line(tmp_path, OWNER_LOGIN), peer=PEER)
    assert response["ok"] is False and "login proof required" in response["error"]
    assert len(_denials(caplog)) == 1

    store = server.ticket_store
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(
            PermissionError, match="forwarded subject requires signature"):
        store.mint(profile_id=str(tmp_path), subject=OWNER_LOGIN, purpose="interactive")
    assert len(_warnings(caplog)) == 1
    foreign = store.sign_forward(MEMBER_LOGIN, profile_id=str(tmp_path), purpose="interactive")
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(
            PermissionError, match="forwarded subject requires signature"):
        store.mint(profile_id=str(tmp_path), subject=OWNER_LOGIN, purpose="interactive",
                   forward_token=foreign)
    assert len(_warnings(caplog)) == 1
    assert not store.outstanding()


def test_i4_without_a_policy_block_login_proof_and_checks_behave_as_today(
        gating_off, register_provider, rsa_signers, caplog):
    """I4: with no toolset_rbac block the proof still classifies and every check answers as today."""
    register_provider(_self_hosted_provider(rsa_signers))
    lp = _login_proof()
    with caplog.at_level(logging.WARNING):
        proof = lp.verify_login_credential(credential=_oidc_token(rsa_signers), provider="self-hosted")
        bad = lp.verify_login_credential(credential=_invalid_oidc_token(rsa_signers, "expired"),
                                         provider="self-hosted")
    assert proof.verified is True and proof.subject == OWNER_LOGIN
    assert bad.verified is False and bad.subject is None
    subject = AccessSubject("tui", proof.subject, True, "dashboard-login")
    assert load_toolset_policy({}) is None
    assert is_owner(None, subject) is True
    require_owner(None, subject)
    assert permits(None, subject, "terminal") is True
    assert apply_role(None, subject, "tui", ["web", "terminal"]) == ["web", "terminal"]
    assert _ticket_access_subject({"subject": OWNER_LOGIN, "profile_id": PROFILE}) == AccessSubject(
        "tui", OWNER_LOGIN, True, "ticket")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert _owner_denied(session=None, subject=AccessSubject("tui", "", False, "no-login")) is False
    assert _denials(caplog) == []


def test_i5_asserted_claims_and_owner_forms_never_count_without_gateway_proof(
        monkeypatch, gating_on, caplog):
    """I5: header/body/query/forwarded claims never verify; owner/principal forms never consulted."""
    from gateway import owner_identity
    from gateway.toolset_access import (
        dashboard_forward_actor,
        forward_actor_subject,
        login_subject_from_forward,
    )

    touched = []
    monkeypatch.setattr(owner_identity, "host_owner_subject",
                        lambda: touched.append("host_owner_subject") or "uid:1000")
    monkeypatch.setattr(owner_identity, "principal_subject",
                        lambda identity: touched.append("principal_subject") or "uid:1000")

    forged = _forged_request()
    assert dashboard_forward_actor(forged) == ""
    assert actor_subject_from_request(forged) == AccessSubject("tui", "", False, "no-login")
    assert _dashboard_login_proof(forged) == ("", None)
    # A forwarded auth:v1 claim is unverified without the gateway-verified scope, and a scope
    # for another login never verifies it either.
    assert login_subject_from_forward(OWNER_LOGIN) == AccessSubject("tui", "", False, "dashboard-forward")
    with _forward_login_scope(MEMBER_LOGIN):
        assert login_subject_from_forward(OWNER_LOGIN).verified is False
        assert forward_actor_subject({"actor_subject": OWNER_LOGIN}, peer_subject="uid:0").verified is False
    with caplog.at_level(logging.WARNING):
        assert is_owner(_policy(), AccessSubject("tui", "", False, "dashboard-login")) is False
    assert len(_denials(caplog)) == 1
    assert touched == []


def test_classify_ticket_subject_matches_the_login_proof_classifier_for_every_shape(caplog):
    """Req 21b/d: one shared classifier decides login/deployment/peer/invalid for every caller."""
    lp = _login_proof()
    cases = {
        OWNER_LOGIN: "login", BASIC_LOGIN: "login", NOUS_LOGIN: "login",
        DEPLOY_LOGIN: "deployment", INTERNAL_LOGIN: "deployment",
        "local:frank": "peer", "desktop": "peer", "uid:1000": "peer", "sid:S-1-5-21-1000": "peer",
        "auth:v1:not-json": "invalid", 'auth:v1:["basic","hermes"]': "invalid",
        'auth:v1:["basic", "hermes", "frank"]': "invalid",
        "admin": "invalid", "": "invalid", None: "invalid", 42: "invalid",
    }
    with caplog.at_level(logging.WARNING):
        for value, expected in cases.items():
            assert _classify_ticket_subject(value) == expected, value
            assert lp.classify_login_subject(value) == expected, value
            subject = _ticket_access_subject({"subject": value, "profile_id": PROFILE})
            if expected == "login":
                assert subject == AccessSubject("tui", value, True, "ticket"), value
            elif expected in ("deployment", "invalid"):
                assert subject is None, value
            else:
                assert subject is not None and subject.surface != "tui", value


# --------------------------------------------------------------------------- fakes for dict keys


def test_an_unhashable_claim_never_counts_as_a_login(caplog):
    """I5: a non-string claim (list/dict) is invalid, never a verified login or a crash."""
    lp = _login_proof()
    with caplog.at_level(logging.WARNING):
        for value in (["auth:v1:[]"], {"subject": OWNER_LOGIN}, b"auth:v1:[]"):
            assert lp.classify_login_subject(value) == "invalid", value
            assert _classify_ticket_subject(value) == "invalid", value
            assert _ticket_access_subject({"subject": value, "profile_id": PROFILE}) is None, value


def _unused_import_guard():
    """Keep ``functools``/``base64``/``importlib.util`` imports referenced for linters."""
    return functools, base64, importlib.util
