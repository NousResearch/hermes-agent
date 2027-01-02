"""A forwarded mutation acts as the dashboard's authenticated principal, not the socket UID (#138915).

The standalone dashboard's owner-forward mints its ticket over the private control socket, whose
POSIX/pipe peer gate trusts the same user. The minted grant must carry the dashboard's
authenticated subject when one is named — ``authorize_history`` compares that subject against a
cold row's stored owner — while an unverified peer, or a malformed subject, still fails closed.
Req 21a/d: the peer's word alone never mints a login ticket; the forwarded ``auth:v1`` subject
needs the gateway's own forward token over exactly (profile, subject, purpose).
"""

import json
import logging
import time

import pytest

from gateway.control_socket import GatewayControlServer
from gateway.runtime_bootstrap import TicketStore

FORWARDED = 'auth:v1:["basic","","wweic"]'


def _server(tmp_path):
    server = GatewayControlServer(tmp_path)
    server.ticket_store = TicketStore("inst-1", frozenset({str(tmp_path)}))
    return server


def _mint_line(profile, subject=None, *, with_subject=True, subject_token=None):
    params = {
        "profile_id": str(profile),
        "instance_id": "inst-1",
        "purpose": "interactive",
    }
    if with_subject:
        params["subject"] = subject
    if subject_token is not None:
        params["subject_token"] = subject_token
    return json.dumps(
        {"protocol": 1, "id": 7, "verb": "session-ticket", "params": params}
    ).encode()


def _forward_line(profile, subject, *, purpose="interactive", instance_id="inst-1", credential=None):
    params = {"profile_id": str(profile), "instance_id": instance_id,
              "purpose": purpose, "subject": subject}
    if credential is not None:
        params["credential"] = credential
    return json.dumps({
        "protocol": 1, "id": 8, "verb": "forward-token",
        "params": params,
    }).encode()


@pytest.fixture
def login_proof_provider():
    """Register a fixture person-login provider (``basic``) proving test credentials.

    Credentials have the opaque shape ``cred|<issuer>|<user>``; the provider returns the matching
    session or ``None``, so the gateway's own provider verification path runs for real.
    """
    from hermes_cli.dashboard_auth import registry
    from hermes_cli.dashboard_auth.base import DashboardAuthProvider, Session

    class _ProofProvider(DashboardAuthProvider):
        name = "basic"
        display_name = "Basic (fixture)"

        def start_login(self, *, redirect_uri):
            raise NotImplementedError

        def complete_login(self, **kwargs):
            raise NotImplementedError

        def verify_session(self, *, access_token):
            parts = access_token.split("|")
            if len(parts) != 3 or parts[0] != "cred" or not parts[2]:
                return None
            issuer, user = parts[1], parts[2]
            return Session(user_id=user, email="", display_name=user, org_id="", provider="basic",
                           expires_at=int(time.time()) + 60, access_token=access_token,
                           refresh_token="", issuer=issuer)

        def refresh_session(self, *, refresh_token):
            raise NotImplementedError

        def revoke_session(self, *, refresh_token):
            return None

    provider = _ProofProvider()
    previous = registry.snapshot_registration("basic")
    registry.register_global_provider(provider)
    try:
        yield provider
    finally:
        registry.restore_registration("basic", provider, previous)


def test_a_verified_peer_mints_for_the_named_dashboard_principal(tmp_path):
    server = _server(tmp_path)
    token = server.ticket_store.sign_forward(FORWARDED, profile_id=str(tmp_path), purpose="interactive")
    response = json.loads(
        server.handle_request_line(
            _mint_line(tmp_path, FORWARDED, subject_token=token), peer_subject="uid:501"
        )
    )
    assert response["ok"] is True
    grant = server.ticket_store.redeem(
        response["result"]["ticket"], profile_id=None, purpose="interactive"
    )
    assert grant["subject"] == FORWARDED
    # authorize_history's capability gate: the forwarded actor must still carry it.
    assert "session:create" in grant["capabilities"]


def test_the_forward_token_verb_signs_what_session_ticket_accepts(tmp_path, caplog, login_proof_provider):
    """The dashboard's own path (Req 21a/21b): the gateway re-verifies the presented login
    credential, then one private ``forward-token`` call, then the mint carrying it."""
    server = _server(tmp_path)
    signed = json.loads(server.handle_request_line(
        _forward_line(tmp_path, FORWARDED, credential="cred||wweic"), peer_subject="uid:501"))
    assert signed["ok"] is True
    result = signed["result"]
    assert set(result) == {"token", "expires_in_seconds", "instance_id", "profile_id"}
    assert (result["expires_in_seconds"], result["instance_id"], result["profile_id"]) == (
        30, "inst-1", str(tmp_path))
    response = json.loads(
        server.handle_request_line(
            _mint_line(tmp_path, FORWARDED, subject_token=result["token"]), peer_subject="uid:501"
        )
    )
    assert response["ok"] is True
    grant = server.ticket_store.redeem(
        response["result"]["ticket"], profile_id=None, purpose="interactive"
    )
    assert grant["subject"] == FORWARDED
    # Req 21b: no credential, a foreign login's credential or an unverifiable one never sign.
    for params, error in (
        (_forward_line(tmp_path, FORWARDED), "login proof required"),
        (_forward_line(tmp_path, FORWARDED, credential="cred||someone-else"), "subject mismatch"),
        (_forward_line(tmp_path, FORWARDED, credential="not-a-credential"), "no person login proof"),
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            refused = json.loads(server.handle_request_line(params, peer_subject="uid:501"))
        assert refused["ok"] is False, params
        assert error in refused["error"]
        assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 1


def test_a_forwarded_login_without_a_gateway_signature_fails_closed(tmp_path, caplog):
    """Req 21a/d: a forwarded ``auth:v1`` without a gateway-signed forward token is denied."""
    server = _server(tmp_path)
    token = server.ticket_store.sign_forward(FORWARDED, profile_id=str(tmp_path), purpose="interactive")
    for bad in (None, "not-a-token", token.rsplit(".", 1)[0] + ".deadbeef"):
        with caplog.at_level(logging.WARNING):
            response = json.loads(
                server.handle_request_line(
                    _mint_line(tmp_path, FORWARDED, subject_token=bad), peer_subject="uid:501"
                )
            )
        assert response["ok"] is False, bad
        assert "forwarded subject requires signature" in response["error"]
        assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 1
        caplog.clear()


def test_a_forward_token_is_bound_to_the_exact_profile(tmp_path):
    two = TicketStore("inst-1", frozenset({str(tmp_path), str(tmp_path / "other")}))
    server = GatewayControlServer(tmp_path)
    server.ticket_store = two
    token = two.sign_forward(FORWARDED, profile_id=str(tmp_path), purpose="interactive")
    response = json.loads(
        server.handle_request_line(
            _mint_line(tmp_path / "other", FORWARDED, subject_token=token), peer_subject="uid:501"
        )
    )
    assert response["ok"] is False
    assert "forwarded subject requires signature" in response["error"]


def test_an_unverified_peer_cannot_name_a_principal(tmp_path):
    response = json.loads(
        _server(tmp_path).handle_request_line(
            _mint_line(tmp_path, FORWARDED), peer_subject=None
        )
    )
    assert response["ok"] is False
    assert "authenticated runtime bootstrap unavailable" in response["error"]
    assert json.loads(
        _server(tmp_path).handle_request_line(_forward_line(tmp_path, FORWARDED), peer_subject=None)
    )["error"].startswith("PermissionError: authenticated runtime bootstrap unavailable")


def test_a_malformed_forwarded_subject_fails_closed(tmp_path):
    for bad in ("", "x" * 257, 501, None):
        response = json.loads(
            _server(tmp_path).handle_request_line(
                _mint_line(tmp_path, bad), peer_subject="uid:501"
            )
        )
        assert response["ok"] is False, bad
        assert "invalid bootstrap subject" in response["error"]


def test_a_bare_forwarded_label_fails_closed(tmp_path):
    """Only a structured login subject is nameable: a bare label like ``admin`` (or a UID label)
    could collide with another stored owner representation, the invariant
    test_private_control_peer_mints_profile_bound_ticket guards."""
    for bad in ("admin", "basic:wweic", "uid:501", 'auth:v1:"basic"', "auth:v1:[1,2,3]"):
        response = json.loads(
            _server(tmp_path).handle_request_line(
                _mint_line(tmp_path, bad), peer_subject="uid:501"
            )
        )
        assert response["ok"] is False, bad
        assert "invalid bootstrap subject" in response["error"]


def test_a_forwarded_subject_matching_the_row_owner_takes_the_mutation(tmp_path):
    """The reviewer-repro shape: a stored ``desktop`` row owned by a dashboard account is
    deletable by a forwarded actor acting as that account, and refused for any other."""
    from gateway.session_contract import SessionActor
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    with open_persistence(profile_scope(home=tmp_path)) as store:
        seed_session(store, "cold-desktop", "desktop", user_id=FORWARDED)
        same = SessionActor(
            FORWARDED,
            str(tmp_path),
            frozenset({"session:read", "session:create"}),
            "native-http:x",
        )
        other = SessionActor(
            'auth:v1:["basic","","someone-else"]',
            str(tmp_path),
            frozenset({"session:read", "session:create"}),
            "native-http:y",
        )
        assert store.bindings.authorize_history(
            session_id="cold-desktop", profile_id=same.profile_id, subject=same.subject,
            may_create="session:create" in same.capabilities, owner=None) is True
        try:
            store.bindings.authorize_history(
                session_id="cold-desktop", profile_id=other.profile_id, subject=other.subject,
                may_create="session:create" in other.capabilities, owner=None)
        except Exception as exc:
            assert getattr(exc, "reason", None) == "permission_denied"
        else:
            raise AssertionError("a foreign principal must not take the mutation")


# --- Req 21b: the gateway's own credential verification per login kind --------------
#
# The forward-token verb above leans on ``gateway.login_proof.verify_login_credential``.
# These pin that seam itself against the real bundled providers: OIDC (self-hosted and
# nous) through the provider's JWT/JWKS verify, basic through its HMAC session token
# (expiry + revocation), and the deployment session token, which never names a person.

_ISSUER = "https://auth.example.com/application/o/hermes"
_PORTAL = "https://portal.example.com"


@pytest.fixture(scope="module")
def signing_key():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()).decode()
    return pem, key.public_key()


def _stub_jwks(provider, public_key):
    from unittest.mock import MagicMock

    key = MagicMock()
    key.key = public_key
    client = MagicMock()
    client.get_signing_key_from_jwt.return_value = key
    provider._jwks_client = client
    return client


def _registered(provider):
    """Register *provider* globally and return an undo callable."""
    from hermes_cli.dashboard_auth import registry

    previous = registry.snapshot_registration(provider.name)
    registry.register_global_provider(provider)

    def undo():
        registry.restore_registration(provider.name, provider, previous)
    return undo


def _self_hosted(signing_key):
    from plugins.dashboard_auth import self_hosted

    provider = self_hosted.SelfHostedOIDCProvider(issuer=_ISSUER, client_id="hermes-dashboard")
    provider._discovery = {
        "issuer": _ISSUER,
        "authorization_endpoint": f"{_ISSUER}/authorize",
        "token_endpoint": f"{_ISSUER}/token",
        "jwks_uri": f"{_ISSUER}/jwks",
        "revocation_endpoint": "",
        "token_endpoint_auth_methods_supported": [],
    }
    provider._discovery_fetched_at = time.time()
    return provider, _stub_jwks(provider, signing_key[1])


def _id_token(signing_key, **overrides):
    import jwt

    now = int(time.time())
    claims = {"iss": _ISSUER, "aud": "hermes-dashboard", "sub": "usr_abc", "iat": now, "exp": now + 900}
    claims.update(overrides)
    return jwt.encode(claims, signing_key[0], algorithm="RS256", headers={"kid": "test-key"})


def test_verify_login_credential_proves_a_self_hosted_oidc_login_and_refuses_the_rest(signing_key):
    import jwt

    from gateway.login_proof import verify_login_credential

    provider, jwks = _self_hosted(signing_key)
    undo = _registered(provider)
    try:
        proof = verify_login_credential(credential=_id_token(signing_key))
        assert (proof.kind, proof.provider, proof.issuer, proof.user) == (
            "oidc", "self-hosted", _ISSUER, "usr_abc")
        assert proof.verified is True
        assert proof.subject == f'auth:v1:["self-hosted","{_ISSUER}","usr_abc"]'

        valid = _id_token(signing_key)
        head, sig = valid.rsplit(".", 1)
        bad_signature = head + "." + sig[:-1] + ("A" if sig[-1] != "A" else "B")
        foreign_aud = _id_token(signing_key, aud="someone-elses-client")
        wrong_issuer = _id_token(signing_key, iss="https://evil.example.com")
        expired = _id_token(signing_key, iat=int(time.time()) - 4000, exp=int(time.time()) - 600)
        unsigned = jwt.encode({"iss": _ISSUER, "aud": "hermes-dashboard", "sub": "usr_abc",
                               "iat": int(time.time()), "exp": int(time.time()) + 900},
                              None, algorithm="none")
        for bad in (bad_signature, foreign_aud, wrong_issuer, expired, unsigned, "opaque"):
            refused = verify_login_credential(credential=bad)
            assert (refused.kind, refused.verified, refused.subject, refused.unavailable) == (
                "invalid", False, None, False), bad
    finally:
        undo()
    assert jwks is provider._jwks_client or provider._jwks_client is jwks


def test_verify_login_credential_proves_a_nous_portal_token(signing_key):
    import jwt

    from gateway.login_proof import verify_login_credential
    from plugins.dashboard_auth import nous

    provider = nous.NousDashboardAuthProvider(client_id="agent:inst-1", portal_url=_PORTAL)
    _stub_jwks(provider, signing_key[1])
    now = int(time.time())
    claims = {"iss": _PORTAL, "aud": "agent:inst-1", "sub": "usr_nous", "iat": now, "exp": now + 600,
              "scope": "agent_dashboard:access", "sid": "acg_test"}
    token = jwt.encode(claims, signing_key[0], algorithm="RS256", headers={"kid": "portal-key"})
    undo = _registered(provider)
    try:
        proof = verify_login_credential(credential=token)
        assert (proof.kind, proof.verified, proof.provider, proof.user) == ("oidc", True, "nous", "usr_nous")
        assert proof.subject == f'auth:v1:["nous","{_PORTAL}","usr_nous"]'
        # A token for another audience, or one without the dashboard scope, proves nothing here.
        for bad in (
            jwt.encode({**claims, "aud": "agent:someone-else"}, signing_key[0], algorithm="RS256",
                       headers={"kid": "portal-key"}),
            jwt.encode({k: v for k, v in claims.items() if k != "scope"}, signing_key[0], algorithm="RS256",
                       headers={"kid": "portal-key"}),
        ):
            refused = verify_login_credential(credential=bad)
            assert (refused.kind, refused.verified, refused.subject) == ("invalid", False, None)
    finally:
        undo()


def test_an_unreachable_jwks_fails_closed_as_unavailable(signing_key):
    """A JWKS outage is not a wrong credential: the proof stays ``invalid`` and flags
    ``unavailable`` so the caller answers 503 instead of pretending the login is bad."""
    import jwt

    from gateway.login_proof import verify_login_credential

    provider, jwks = _self_hosted(signing_key)
    jwks.get_signing_key_from_jwt.side_effect = jwt.PyJWKClientConnectionError("jwks down")
    undo = _registered(provider)
    try:
        proof = verify_login_credential(credential=_id_token(signing_key))
        assert (proof.kind, proof.verified, proof.subject, proof.unavailable) == (
            "invalid", False, None, True)
    finally:
        undo()


def test_verify_login_credential_proves_basic_hmac_and_refuses_tampered_expired_or_revoked():
    import hashlib

    from gateway.login_proof import verify_login_credential
    from plugins.dashboard_auth import basic

    signing_secret = hashlib.sha256(b"basic-test-signing-secret").digest()
    provider = basic.BasicAuthProvider(
        username="admin", password_hash=basic.hash_password("secret-pw"), secret=signing_secret)
    undo = _registered(provider)
    try:
        session = provider.complete_password_login(username="admin", password="secret-pw")
        proof = verify_login_credential(credential=session.access_token)
        assert (proof.kind, proof.verified, proof.provider, proof.issuer, proof.user) == (
            "basic", True, "basic", "", "admin")
        assert proof.subject == 'auth:v1:["basic","","admin"]'

        token = session.access_token
        tampered = token[:-3] + ("AAA" if not token.endswith("AAA") else "BBB")
        # A payload past its own exp, signed with the provider's own key: the provider's
        # _unsign expiry still rejects it.
        expired = basic._sign(
            {"sub": "admin", "jti": "x", "sid": "s", "kind": "access", "exp": int(time.time()) - 1},
            provider._secret)
        for bad in (tampered, expired, "opaque"):
            refused = verify_login_credential(credential=bad)
            assert (refused.kind, refused.verified, refused.subject) == ("invalid", False, None), bad

        # Logout revokes the login: the HMAC still checks out, the proof must not.
        provider.revoke_session(refresh_token=session.refresh_token)
        revoked = verify_login_credential(credential=session.access_token)
        assert (revoked.kind, revoked.verified, revoked.subject) == ("invalid", False, None)
    finally:
        undo()


def test_a_deployment_session_token_never_proves_a_login_subject():
    """The deployment token is a credential but nobody's login: ``kind="deployment"``,
    ``verified=False`` and no subject, whatever the ``provider=`` preselection."""
    import secrets

    from gateway.login_proof import verify_login_credential
    from plugins.dashboard_auth import session_token

    token = secrets.token_urlsafe(32)
    undo = _registered(session_token.SessionTokenProvider(token=token))
    try:
        proof = verify_login_credential(credential=token)
        assert (proof.kind, proof.provider, proof.subject, proof.verified) == (
            "deployment", "session-token", None, False)
        for preselected in ("session-token", "basic", "unknown-provider", ""):
            other = verify_login_credential(credential=token, provider=preselected)
            assert other.subject is None and other.verified is False, preselected
        # A wrong token stays invalid under every preselection.
        for preselected in (None, "session-token"):
            wrong = verify_login_credential(credential=token + "x", provider=preselected)
            assert (wrong.kind, wrong.subject) == ("invalid", None)
    finally:
        undo()


def test_verify_login_credential_builds_the_configured_stack_when_no_plugin_registered(monkeypatch):
    """Registry empty (provider plugins not loaded): ``_configured_providers`` resolves
    each bundled provider from config/env through its own ``_settings()``, skips a broken
    one instead of guessing, and the deployment token still yields no login subject."""
    import secrets

    from gateway.login_proof import _configured_providers, verify_login_credential
    from hermes_cli.dashboard_auth import registry

    registry.clear_providers()
    token = secrets.token_urlsafe(32)
    monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", token)
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "admin")
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD_HASH", "not-a-scrypt-hash")
    monkeypatch.delenv("HERMES_DASHBOARD_OIDC_ISSUER", raising=False)
    monkeypatch.delenv("HERMES_DASHBOARD_OIDC_CLIENT_ID", raising=False)
    monkeypatch.delenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", raising=False)
    assert [name for name, _ in _configured_providers()] == ["session-token"]
    proof = verify_login_credential(credential=token)
    assert (proof.kind, proof.provider, proof.subject, proof.verified) == (
        "deployment", "session-token", None, False)
    assert verify_login_credential(credential=token, provider="session-token").kind == "deployment"
    assert verify_login_credential(credential=token + "x").kind == "invalid"
