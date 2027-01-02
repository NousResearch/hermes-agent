"""RBAC stage D part 5a/5c (Req 21a/c/d): tickets carry only gateway-signed identities.

A bootstrap ticket is a store MAC over ``instance|profile|subject|purpose|expiry``; a structured
dashboard-login subject (``auth:v1:[provider,issuer,user]``) is minted only against the gateway's
own forward token over exactly ``(profile, subject, purpose)``, and a redeemed grant is mapped to
its RBAC subject by ``gateway.toolset_access.ticket_access_subject``.

Part 5c adds the whole path, not only the store: the control socket's ``forward-token`` and
``session-ticket`` verbs, every peer ticket minter (dials without a subject), the loopback Webapp
tab (bound to its login only with gating, never to the host owner or a principal label), the
native-HTTP grant admission (401 + one WARN for an unbound login claim), and owner-only verbs on
the redeemed login subject through the central policy core.

Invariants exercised here (operator addendum 31.12.2026):

* I1 fail-closed: a forged or missing MAC, an expired credential, a foreign subject or a scope
  violation is denied with exactly one WARN; there is no fallback to owner/local/default_role.
* I2 central core: the role and owner decision comes from ``gateway.toolset_access``
  (``ticket_access_subject`` -> ``apply_role`` / ``permits`` / ``is_owner`` / ``require_owner``).
* I3 no bypass: a forwarded login without a valid gateway signature never mints a login ticket.
* I4 compatibility: without a ``toolset_rbac`` block the classification still happens and every
  role/owner check answers as today (gating off).
* I5 no asserted identity: a bare label or a claimed owner/principal form never maps to a verified
  login; ``principal_subject`` / ``host_owner_subject`` are never consulted for RBAC.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from types import SimpleNamespace

import pytest

from gateway.control_socket import GatewayControlServer
from gateway.runtime_bootstrap import TicketStore
from gateway.toolset_access import (
    AccessSubject,
    OwnerRequired,
    apply_role,
    is_owner,
    load_toolset_policy,
    permits,
    require_owner,
)


def ticket_access_subject(grant):
    """Resolve the classifier lazily so a base-branch run fails per test, not at import."""
    from gateway.toolset_access import ticket_access_subject as classify

    return classify(grant)


# Symmetric on POSIX and Windows: run for real on both host families, never patch sys.platform.
pytestmark = pytest.mark.platforms("posix", "windows")

PROFILE = "default"
LOGIN = 'auth:v1:["basic","hermes","frank"]'
MEMBER_LOGIN = 'auth:v1:["basic","hermes","bob"]'
PEER = "uid:501"


def _policy():
    return load_toolset_policy({
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web"]},
            "subjects": {"tui": {LOGIN: "owner", MEMBER_LOGIN: "member"}},
            "default_role": "member",
        }
    })


def _store(profiles=(PROFILE,)):
    return TicketStore("inst-1", frozenset(profiles))


def _warnings(caplog):
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


def _policy_config():
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web"]},
            "subjects": {"tui": {LOGIN: "owner", MEMBER_LOGIN: "member"}},
            "default_role": "member",
        }
    }


def _server(tmp_path):
    server = GatewayControlServer(tmp_path)
    server.ticket_store = TicketStore("inst-1", frozenset({str(tmp_path), str(tmp_path / "other")}))
    return server


@pytest.fixture
def login_proof_provider():
    """Register a fixture person-login provider (``basic``) proving test credentials.

    Credentials have the opaque shape ``cred|<issuer>|<user>``; the provider returns the matching
    session or ``None``, so the gateway's own provider verification path (Req 21b) runs for real.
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


def _socket_line(verb, params, request_id=11):
    return json.dumps({"protocol": 1, "id": request_id, "verb": verb, "params": params}).encode()


def _forward_params(profile, subject, *, purpose="interactive", instance_id="inst-1", credential=None):
    params = {"profile_id": str(profile), "instance_id": instance_id, "purpose": purpose, "subject": subject}
    if credential is not None:
        params["credential"] = credential
    return params


def _ticket_params(profile, *, purpose="interactive", subject=None, subject_token=None, scope=None):
    params = {"profile_id": str(profile), "instance_id": "inst-1", "purpose": purpose}
    if subject is not None:
        params["subject"] = subject
    if subject_token is not None:
        params["subject_token"] = subject_token
    if scope is not None:
        params["scope"] = scope
    return params


class _StopDial(Exception):
    """Raised by the fake ticket mint so a minter stops before it opens any socket."""


@pytest.fixture
def dial_calls(monkeypatch):
    """Capture every ``gateway_client._session_ticket`` call; minters import it at call time."""
    from hermes_cli import gateway_client

    calls = []

    def fake_ticket(home, endpoint, **kwargs):
        calls.append(kwargs)
        raise _StopDial

    monkeypatch.setattr(gateway_client, "_session_ticket", fake_ticket)
    return calls


def test_a_forged_or_missing_ticket_mac_is_denied_with_one_warn(caplog):
    """I1: the ticket is a store MAC; a tampered, truncated or foreign ticket denies with one WARN."""
    store = _store()
    ticket = store.mint(profile_id=PROFILE, subject=PEER, purpose="interactive")
    nonce = ticket.split(".")[0]
    for bad in (nonce, f"{nonce}.", f"{nonce}.{'0' * 64}", ticket.replace(".", ""), "admin"):
        caplog.clear()
        with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="invalid bootstrap ticket"):
            store.redeem(bad, profile_id=PROFILE, purpose="interactive")
        assert len(_warnings(caplog)) == 1, bad
    # A ticket from another instance never verifies here either.
    other = _store(profiles=(PROFILE,))
    foreign = other.mint(profile_id=PROFILE, subject=PEER, purpose="interactive")
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="invalid bootstrap ticket"):
        store.redeem(foreign, profile_id=PROFILE, purpose="interactive")
    assert len(_warnings(caplog)) == 1
    assert store.outstanding()


def test_a_foreign_subject_never_mints_a_login_ticket_without_its_own_signature(caplog):
    """I1/I3: a forward token is bound to one subject; another login is refused with one WARN."""
    store = _store(profiles=(PROFILE, "other"))
    token = store.sign_forward(LOGIN, profile_id=PROFILE, purpose="interactive")
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="forwarded subject requires signature"):
        store.mint(profile_id=PROFILE, subject=MEMBER_LOGIN, purpose="interactive", forward_token=token)
    assert len(_warnings(caplog)) == 1
    assert not store.outstanding()
    # The same token does not cross the profile or purpose binding either.
    for profile, purpose in (("other", "interactive"), (PROFILE, "native-http")):
        caplog.clear()
        with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="forwarded subject requires signature"):
            store.mint(profile_id=profile, subject=LOGIN, purpose=purpose, forward_token=token)
        assert len(_warnings(caplog)) == 1


def test_an_expired_forward_token_or_ticket_is_denied_with_one_warn(monkeypatch, caplog):
    """I1: expiry is enforced for both credentials; an expired one denies with one WARN."""
    now = [1_000_000.0]
    monkeypatch.setattr("gateway.runtime_bootstrap.time.time", lambda: now[0])
    monkeypatch.setattr("gateway.runtime_bootstrap.time.monotonic", lambda: now[0])
    store = _store()
    token = store.sign_forward(LOGIN, profile_id=PROFILE, purpose="interactive")
    ticket = store.mint(profile_id=PROFILE, subject=LOGIN, purpose="interactive", forward_token=token)
    now[0] += store.TTL_SECONDS + 1
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="forwarded subject requires signature"):
        store.mint(profile_id=PROFILE, subject=LOGIN, purpose="interactive", forward_token=token)
    assert len(_warnings(caplog)) == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="expired bootstrap ticket"):
        store.redeem(ticket, profile_id=PROFILE, purpose="interactive")
    assert len(_warnings(caplog)) == 1


def test_a_scope_violation_is_denied_with_one_warn(caplog):
    """I1: a host scope is interactive-only and a grant only redeems for its own profile/purpose."""
    store = _store(profiles=(PROFILE, "other"))
    with pytest.raises(PermissionError, match="binding rejected"):
        store.mint(profile_id=PROFILE, subject=PEER, purpose="native-http", scope="host")
    ticket = store.mint(profile_id=PROFILE, subject=PEER, purpose="interactive", scope="profile")
    for profile, purpose in (("other", "interactive"), (PROFILE, "native-http")):
        caplog.clear()
        with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="binding rejected"):
            store.redeem(ticket, profile_id=profile, purpose=purpose)
        assert len(_warnings(caplog)) == 1
    # A wrong-purpose redeem does not spend the ticket.
    grant = store.redeem(ticket, profile_id=PROFILE, purpose="interactive")
    assert grant["scope"] == "profile"


def test_own_login_subject_non_owner_gets_its_role_and_no_owner_rights(caplog):
    """Req 21a + I2: a signed-in non-owner mints for its own subject, but is never an owner."""
    store = _store()
    token = store.sign_forward(MEMBER_LOGIN, profile_id=PROFILE, purpose="interactive")
    grant = store.redeem(
        store.mint(profile_id=PROFILE, subject=MEMBER_LOGIN, purpose="interactive", forward_token=token),
        profile_id=PROFILE, purpose="interactive",
    )
    subject = ticket_access_subject(grant)
    assert subject == AccessSubject("tui", MEMBER_LOGIN, True, "ticket")
    policy = _policy()
    assert apply_role(policy, subject, "tui", ["web", "terminal", "file"]) == ["web"]
    assert permits(policy, subject, "web") is True
    assert permits(policy, subject, "terminal") is False
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(OwnerRequired):
        require_owner(policy, subject)
    assert len(_warnings(caplog)) == 1


def test_owner_only_verbs_decide_by_is_owner_on_the_login_subject_only(caplog):
    """Req 21d + I2: only the configured owner login passes; a peer ticket is never an owner."""
    store = _store()
    token = store.sign_forward(LOGIN, profile_id=PROFILE, purpose="interactive")
    grant = store.redeem(
        store.mint(profile_id=PROFILE, subject=LOGIN, purpose="interactive", forward_token=token),
        profile_id=PROFILE, purpose="interactive",
    )
    owner = ticket_access_subject(grant)
    peer = ticket_access_subject(
        store.redeem(store.mint(profile_id=PROFILE, subject=PEER, purpose="interactive"),
                     profile_id=PROFILE, purpose="interactive")
    )
    policy = _policy()
    assert is_owner(policy, owner) is True
    require_owner(policy, owner)
    assert peer is not None and peer.surface != "tui"
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert is_owner(policy, peer) is False
    assert len(_warnings(caplog)) == 1
    with pytest.raises(OwnerRequired):
        require_owner(policy, peer)
    # A peer ticket never becomes an owner through default_role or the login's owner role.
    assert apply_role(policy, peer, None, ["web", "terminal"]) == []


def test_a_grant_with_a_claimed_or_bare_subject_is_refused_with_one_warn(caplog):
    """I1/I5: a bare label, a non-string or a malformed login form is refused with one WARN."""
    claimed = (
        "admin", "", None, 501,
        'auth:v1:["basic", "hermes", "frank"]',  # non-canonical JSON form is not the mints' form
        'auth:v1:["basic","hermes"]',
    )
    for value in claimed:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            result = ticket_access_subject({"subject": value, "profile_id": PROFILE})
        assert result is None, value
        assert len(_warnings(caplog)) == 1, value


def test_a_host_owner_or_principal_form_is_only_a_peer_label_never_a_login(caplog):
    """I5/Req 21d: the host-owner/principal form is a ``uid:``/``sid:`` peer label and takes the
    local peer path through ``peer_actor_subject`` (no WARN); it is never a verified login surface.

    On POSIX the peer path resolves to ``local:<os-user>`` (verified, provenance ``control-peer``,
    design sections 7/8, ``subjects.local``); on Windows without ``pwd`` it stays unverified.
    """
    from gateway.owner_identity import host_owner_subject, principal_subject

    for value in (host_owner_subject(),
                  principal_subject({"user_id": "frank", "provider": "basic", "issuer": "hermes"})):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            subject = ticket_access_subject({"subject": value, "profile_id": PROFILE})
        assert subject is not None, value
        assert subject.surface == "local" and subject.surface != "tui", value
        assert not (subject.verified and subject.surface == "tui"), value
        assert not subject.subject_id.startswith("auth:v1:"), value
        assert len(_warnings(caplog)) == 0, value


def test_gating_off_keeps_todays_role_and_owner_behaviour():
    """I4: without a toolset_rbac block the grant is still classified, and every check passes."""
    store = _store()
    token = store.sign_forward(MEMBER_LOGIN, profile_id=PROFILE, purpose="interactive")
    grant = store.redeem(
        store.mint(profile_id=PROFILE, subject=MEMBER_LOGIN, purpose="interactive", forward_token=token),
        profile_id=PROFILE, purpose="interactive",
    )
    subject = ticket_access_subject(grant)
    assert subject == AccessSubject("tui", MEMBER_LOGIN, True, "ticket")
    assert load_toolset_policy({}) is None
    assert is_owner(None, subject) is True
    require_owner(None, subject)
    assert permits(None, subject, "terminal") is True
    assert apply_role(None, subject, "tui", ["web", "terminal"]) == ["web", "terminal"]


def test_the_forward_token_client_wrapper_sends_one_line_and_the_ticket_ride_carries_it(monkeypatch):
    """The client half: ``_forward_token`` asks for the signature and ``_session_ticket`` sends it."""
    from types import SimpleNamespace

    from hermes_cli import gateway_client, gateway_runtime

    sent = []

    def fake_query(home, request, timeout=5):
        sent.append(request)
        result = ({"token": "nonce.mac", "expires_in_seconds": 30, "instance_id": "inst-1",
                   "profile_id": PROFILE} if json.loads(request)["verb"] == "forward-token"
                  else {"ticket": "t.m", "expires_in_seconds": 30, "instance_id": "inst-1",
                        "profile_id": PROFILE, "runtime_protocol": 1})
        return json.dumps({"ok": True, "protocol": 1, "id": 1, "result": result}).encode() + b"\n"

    monkeypatch.setattr(gateway_runtime, "control_home_for", lambda home, endpoint: home)
    monkeypatch.setattr(gateway_client, "private_control_query", fake_query)
    endpoint = SimpleNamespace(profile_id=PROFILE, instance_id="inst-1")

    assert gateway_client._forward_token("/home", endpoint, LOGIN, credential="cred|hermes|frank") == "nonce.mac"
    assert sent[0].endswith(b"\n") and not sent[0].endswith(b"\\n") and sent[0].count(b"\n") == 1
    assert json.loads(sent[0]) == {
        "protocol": 1, "id": 1, "verb": "forward-token",
        "params": {"profile_id": PROFILE, "instance_id": "inst-1", "purpose": "interactive",
                   "subject": LOGIN, "credential": "cred|hermes|frank"},
    }
    # Req 21b: without a credential the wrapper still sends the field empty; the owner refuses.
    gateway_client._forward_token("/home", endpoint, LOGIN)
    assert json.loads(sent[1])["params"]["credential"] is None

    gateway_client._session_ticket("/home", endpoint, subject=LOGIN, subject_token="nonce.mac")
    params = json.loads(sent[2])["params"]
    assert params["subject"] == LOGIN and params["subject_token"] == "nonce.mac"
    # Existing callers without a token (peer path, no subject) send neither key.
    gateway_client._session_ticket("/home", endpoint)
    assert "subject_token" not in json.loads(sent[3])["params"]
    assert "subject" not in json.loads(sent[3])["params"]


def test_all_ticket_signatures_carry_no_key_and_expire_inside_the_ttl():
    """The store key never leaves the store; a ticket's expiry is whole epoch seconds within TTL."""
    store = _store()
    ticket = store.mint(profile_id=PROFILE, subject=PEER, purpose="interactive")
    grant = store.redeem(ticket, profile_id=PROFILE, purpose="interactive")
    assert isinstance(grant["expiry"], int)
    assert abs(grant["expiry"] - (int(time.time()) + store.TTL_SECONDS)) <= 2
    assert not any(value in repr(store) for value in (grant["mac"],))
    assert store.mint(profile_id=PROFILE, subject=PEER, purpose="interactive") != ticket


# --- whole path: control socket verbs -> ticket -> redeem -> RBAC subject (Req 21a/c/d) ---


def test_socket_forward_token_mints_the_signed_in_login_and_its_owner_entry(tmp_path, caplog, login_proof_provider):
    """Req 21a/21b: ``forward-token`` verifies the presented login credential, signs the login once;
    ``session-ticket`` spends it; the redeemed grant is the verified owner entry of ``subjects.tui``."""
    server = _server(tmp_path)
    with caplog.at_level(logging.WARNING):
        signed = json.loads(server.handle_request_line(
            _socket_line("forward-token",
                         _forward_params(tmp_path, LOGIN, credential="cred|hermes|frank")),
            peer_subject=PEER))
    assert signed["ok"] is True
    assert set(signed["result"]) == {"token", "expires_in_seconds", "instance_id", "profile_id"}
    assert signed["result"]["expires_in_seconds"] == server.ticket_store.TTL_SECONDS
    minted = json.loads(server.handle_request_line(
        _socket_line("session-ticket", _ticket_params(
            tmp_path, subject=LOGIN, subject_token=signed["result"]["token"])),
        peer_subject=PEER))
    assert minted["ok"] is True
    grant = server.ticket_store.redeem(
        minted["result"]["ticket"], profile_id=str(tmp_path), purpose="interactive")
    assert grant["subject"] == LOGIN
    owner = ticket_access_subject(grant)
    assert owner == AccessSubject("tui", LOGIN, True, "ticket")
    policy = _policy()
    require_owner(policy, owner)
    assert is_owner(policy, owner) is True
    assert _warnings(caplog) == []
    # The member login mints for itself, but the same policy keeps it out of owner verbs.
    member_token = server.ticket_store.sign_forward(
        MEMBER_LOGIN, profile_id=str(tmp_path), purpose="interactive")
    member_ticket = json.loads(server.handle_request_line(
        _socket_line("session-ticket", _ticket_params(
            tmp_path, subject=MEMBER_LOGIN, subject_token=member_token)),
        peer_subject=PEER))["result"]["ticket"]
    member = ticket_access_subject(server.ticket_store.redeem(
        member_ticket, profile_id=str(tmp_path), purpose="interactive"))
    assert member == AccessSubject("tui", MEMBER_LOGIN, True, "ticket")
    with caplog.at_level(logging.WARNING):
        assert is_owner(policy, member) is False
    assert len(_warnings(caplog)) == 1


def test_socket_peer_ticket_carries_only_the_kernel_peer_label(tmp_path, caplog):
    """Req 21c: a peer path with no named login mints a non-login ticket only."""
    server = _server(tmp_path)
    with caplog.at_level(logging.WARNING):
        minted = json.loads(server.handle_request_line(
            _socket_line("session-ticket", _ticket_params(tmp_path)), peer_subject=PEER))
    assert minted["ok"] is True
    grant = server.ticket_store.redeem(
        minted["result"]["ticket"], profile_id=str(tmp_path), purpose="interactive")
    assert grant["subject"] == PEER and not grant["subject"].startswith("auth:v1:")
    subject = ticket_access_subject(grant)
    assert subject is not None and subject.surface != "tui"
    assert _warnings(caplog) == []


def test_the_store_refuses_a_login_subject_without_a_forward_token(caplog):
    """Req 21a/c: an auth:v1 mint must carry a gateway signature; a peer label needs none."""
    store = _store()
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(
            PermissionError, match="forwarded subject requires signature"):
        store.mint(profile_id=PROFILE, subject=LOGIN, purpose="interactive")
    assert len(_warnings(caplog)) == 1
    assert not store.outstanding()
    granted = store.redeem(store.mint(profile_id=PROFILE, subject=PEER, purpose="interactive"),
                           profile_id=PROFILE, purpose="interactive")
    assert granted["subject"] == PEER


@pytest.mark.parametrize("kind", [
    "no-token", "garbage", "bitflip", "other-subject", "other-profile", "other-purpose",
    "expired", "non-canonical",
])
def test_socket_denies_a_forwarded_login_without_its_own_signature(tmp_path, monkeypatch, caplog, kind):
    """Req 21a/21d: only a token signed by this gateway for exactly (profile, subject, purpose),
    still live, admits a forwarded login; everything else denies with exactly one WARN."""
    server = _server(tmp_path)
    clock = [1_000_000.0]
    monkeypatch.setattr("gateway.runtime_bootstrap.time.time", lambda: clock[0])
    subject = LOGIN
    token = server.ticket_store.sign_forward(LOGIN, profile_id=str(tmp_path), purpose="interactive")
    if kind == "no-token":
        token = None
    elif kind == "garbage":
        token = "not-a-token"
    elif kind == "bitflip":
        token = token[:-1] + ("0" if token[-1] != "0" else "1")
    elif kind == "other-subject":
        token = server.ticket_store.sign_forward(
            MEMBER_LOGIN, profile_id=str(tmp_path), purpose="interactive")
    elif kind == "other-profile":
        token = server.ticket_store.sign_forward(
            LOGIN, profile_id=str(tmp_path / "other"), purpose="interactive")
    elif kind == "other-purpose":
        token = server.ticket_store.sign_forward(
            LOGIN, profile_id=str(tmp_path), purpose="native-http")
    elif kind == "expired":
        clock[0] += server.ticket_store.TTL_SECONDS + 1
    else:
        subject = 'auth:v1:["basic", "hermes", "frank"]'
    with caplog.at_level(logging.WARNING):
        response = json.loads(server.handle_request_line(
            _socket_line("session-ticket", _ticket_params(
                tmp_path, subject=subject, subject_token=token)),
            peer_subject=PEER))
    assert response["ok"] is False, kind
    assert "forwarded subject requires signature" in response["error"], kind
    assert len(_warnings(caplog)) == 1, kind
    assert not server.ticket_store.outstanding()


@pytest.mark.parametrize("kind", ["blank", "bare-label", "local-os", "host-owner", "principal"])
def test_socket_refuses_a_forwarded_non_login_label_and_the_classifier_keeps_its_surface(
        tmp_path, caplog, kind):
    """I5/Req 21d: only a structured login is nameable as a forwarded subject; ``local:``,
    ``host_owner_subject`` and ``principal_subject`` never become a verified tui login."""
    from gateway.owner_identity import host_owner_subject, principal_subject

    values = {
        "blank": "",
        "bare-label": "admin",
        "local-os": "local:os-user",
        "host-owner": host_owner_subject(),
        "principal": principal_subject({"user_id": "frank", "provider": "basic", "issuer": "hermes"}),
    }
    value = values[kind]
    server = _server(tmp_path)
    with caplog.at_level(logging.WARNING):
        response = json.loads(server.handle_request_line(
            _socket_line("session-ticket", _ticket_params(tmp_path, subject=value)), peer_subject=PEER))
    assert response["ok"] is False
    assert "invalid bootstrap subject" in response["error"]
    assert len(_warnings(caplog)) == 1
    assert not server.ticket_store.outstanding()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        subject = ticket_access_subject({"subject": value, "profile_id": str(tmp_path)})
    if kind in ("blank", "bare-label"):
        assert subject is None
        assert len(_warnings(caplog)) == 1
    else:
        assert subject is None or subject.surface != "tui"


def test_a_spent_ticket_cannot_be_redeemed_twice_and_warns_once(caplog):
    """Req 21d: a ticket is single-use, both for a peer label and for a gateway-signed login."""
    store = _store()
    ticket = store.mint(profile_id=PROFILE, subject=PEER, purpose="interactive")
    assert store.redeem(ticket, profile_id=PROFILE, purpose="interactive")["subject"] == PEER
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="invalid bootstrap ticket"):
        store.redeem(ticket, profile_id=PROFILE, purpose="interactive")
    assert len(_warnings(caplog)) == 1
    token = store.sign_forward(LOGIN, profile_id=PROFILE, purpose="interactive")
    login_ticket = store.mint(profile_id=PROFILE, subject=LOGIN, purpose="interactive", forward_token=token)
    assert store.redeem(login_ticket, profile_id=PROFILE, purpose="interactive")["subject"] == LOGIN
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(PermissionError, match="invalid bootstrap ticket"):
        store.redeem(login_ticket, profile_id=PROFILE, purpose="interactive")
    assert len(_warnings(caplog)) == 1


# --- Req 21c: every peer minter dials without a subject (no auth:v1 claim) -----------------


def test_every_peer_minter_dials_without_a_subject_or_login_claim(monkeypatch, tmp_path, dial_calls):
    """Req 21c: every peer ticket minter passes no subject (never an auth:v1 claim)."""
    from agent import runtime_session_store
    from bots import live_delivery
    from gateway import session_a2a
    from hermes_cli import gateway_client, gateway_runtime_attach
    from tui_gateway import owner_forward

    home = tmp_path
    endpoint = SimpleNamespace(profile_id=str(tmp_path), instance_id="inst-1", control_home=None)

    with pytest.raises(_StopDial):
        gateway_runtime_attach.mint_ticket(home, endpoint)
    assert dial_calls[-1] == {}
    with pytest.raises(_StopDial):
        gateway_runtime_attach.mint_ticket(home, endpoint, scope="host")
    assert dial_calls[-1] == {"scope": "host"}

    async def _open():
        async with owner_forward.connect_owner(home, endpoint, scope="host"):
            pass

    with pytest.raises(_StopDial):
        asyncio.run(_open())
    assert dial_calls[-1] == {"scope": "host"}

    monkeypatch.setattr("hermes_cli.gateway_runtime.ensure_gateway_runtime",
                        lambda home_arg, **kwargs: SimpleNamespace(state="ready", endpoint=endpoint))
    with pytest.raises(_StopDial):
        asyncio.run(session_a2a.forward_to_owner(
            home, agent="a", tenant="t", peer="p", context_id="c", input_id="i", text="hi", timeout=5))
    assert dial_calls[-1] == {}

    monkeypatch.setattr("hermes_cli.gateway_runtime.discover_gateway_endpoint",
                        lambda home_arg, timeout=5: SimpleNamespace(state="ready", endpoint=endpoint))
    with pytest.raises(live_delivery.PreDialError):
        live_delivery._authority_rpc(home, "bot_relay.deliver", {})
    assert dial_calls[-1] == {}

    monkeypatch.setattr("hermes_cli.gateway_runtime_discovery.query_identify",
                        lambda home_arg, timeout=5: {"pid": os.getpid() + 1})
    with pytest.raises(_StopDial):
        runtime_session_store.WorkerRPC(home)._connection()
    assert dial_calls[-1] == {"purpose": "worker-adoption"}

    async def _connect(endpoint_arg, **kwargs):
        async with gateway_client.connect_gateway(endpoint=endpoint_arg, **kwargs):
            pass

    with pytest.raises(_StopDial):
        asyncio.run(_connect(endpoint))
    assert dial_calls[-1] == {"subject": None}

    monkeypatch.delenv("HERMES_TUI_GATEWAY_URL", raising=False)
    monkeypatch.setattr("hermes_cli.gateway_runtime.run_elsewhere_verdict", lambda home_arg: None)
    with pytest.raises(_StopDial):
        asyncio.run(_connect(None))
    assert "subject" not in dial_calls[-1] and "subject_token" not in dial_calls[-1]


@pytest.mark.asyncio
async def test_a_bare_label_grant_is_closed_with_4403_at_the_admission_with_one_warn(
        tmp_path, monkeypatch, caplog):
    """I1/I5/N1: the ``/api/ws`` admission refuses a minted bare-label grant itself, with a 4403
    close and one WARN, and never reaches the session handler or the legacy fallback."""
    from gateway.run_api import GatewayRuntimeAPI
    from hermes_cli import web_server as web
    from hermes_cli import web_server_chat

    tickets = _store(profiles=(str(tmp_path),))
    ticket = tickets.mint(profile_id=str(tmp_path), subject="human", purpose="interactive")
    authority = SimpleNamespace(
        persistence=SimpleNamespace(scope=SimpleNamespace(profile_dir=tmp_path.resolve())),
        profile_id=str(tmp_path), runner=None)
    runner = SimpleNamespace(_draining=False, _running=True,
                             session_runtime_descriptor={"state": "ready"},
                             session_authority=authority, session_ticket_store=tickets)
    seen, sent = [], []

    async def fallback(*args):
        pytest.fail("a refused grant must not enter the legacy fallback")

    async def handle(ws, **kwargs):
        seen.append(kwargs["auth_identity"]["user_id"])
        await ws.accept(subprotocol="hermes-gateway-v1")

    monkeypatch.setattr("tui_gateway.ws.handle_ws", handle)
    monkeypatch.setattr(web, "_DASHBOARD_EMBEDDED_CHAT_ENABLED", True)
    monkeypatch.setattr(web_server_chat, "_ws_request_is_allowed", lambda ws: True)

    async def receive():
        return {"type": "websocket.connect"}

    async def send(value):
        sent.append(value)

    scope = {"type": "websocket", "path": "/api/ws", "scheme": "ws", "query_string": b"",
             "client": ("127.0.0.1", 1234), "server": ("127.0.0.1", 9999),
             "headers": [(b"sec-websocket-protocol",
                          ("hermes-gateway-v1, hermes-gateway-ticket." + ticket).encode())],
             "subprotocols": ["hermes-gateway-v1", "hermes-gateway-ticket." + ticket]}

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await GatewayRuntimeAPI(fallback, runner, web.app)(scope, receive, send)
    assert seen == []
    assert sent[-1]["type"] == "websocket.close"
    assert sent[-1]["code"] == 4403
    denied = [r for r in _warnings(caplog) if r.name == "gateway.toolset_access"]
    assert len(denied) == 1
    assert "ticket grant with non-canonical subject" in denied[0].getMessage()


@pytest.mark.asyncio
async def test_desktop_grant_label_is_a_peer_on_both_admission_paths(tmp_path, monkeypatch, caplog):
    """Note N2: the legacy ``desktop`` label is a PEER on native_http and run_api alike.

    Never a person login, never the owner and no ``auth:v1`` claim: the native-HTTP grant check
    admits it and the ``/api/ws`` ticket-grant check admits it too (no 4403, no WARN).
    """
    from gateway.run_api import GatewayRuntimeAPI
    from gateway.toolset_access import classify_ticket_subject, forward_login_scope, is_owner, login_subject_from_forward
    from hermes_cli import web_server as web
    from hermes_cli import web_server_chat
    from hermes_cli.dashboard_auth.native_http import _admit_grant_subject

    home = str(tmp_path)
    # Shared classifier + native-HTTP admission: peer, never a login subject or owner.
    assert classify_ticket_subject("desktop") == "peer"
    assert _admit_grant_subject({"subject": "desktop", "profile_id": home}) == "desktop"
    desktop = ticket_access_subject({"subject": "desktop", "profile_id": home})
    assert desktop is not None and desktop.verified is False and desktop.surface != "tui"
    assert is_owner(_policy(), desktop) is False
    with forward_login_scope("desktop"):
        assert login_subject_from_forward("desktop").verified is False

    # run_api path: the minted desktop grant reaches the session handler, no 4403 and no WARN.
    tickets = _store(profiles=(home,))
    ticket = tickets.mint(profile_id=home, subject="desktop", purpose="interactive")
    authority = SimpleNamespace(
        persistence=SimpleNamespace(scope=SimpleNamespace(profile_dir=tmp_path.resolve())),
        profile_id=home, runner=None)
    runner = SimpleNamespace(_draining=False, _running=True,
                             session_runtime_descriptor={"state": "ready"},
                             session_authority=authority, session_ticket_store=tickets)
    seen, sent = [], []

    async def fallback(*args):
        pytest.fail("an admitted desktop grant must not enter the legacy fallback")

    async def handle(ws, **kwargs):
        seen.append(kwargs["auth_identity"])
        await ws.accept(subprotocol="hermes-gateway-v1")

    monkeypatch.setattr("tui_gateway.ws.handle_ws", handle)
    monkeypatch.setattr(web, "_DASHBOARD_EMBEDDED_CHAT_ENABLED", True)
    monkeypatch.setattr(web_server_chat, "_ws_request_is_allowed", lambda ws: True)

    async def receive():
        return {"type": "websocket.connect"}

    async def send(value):
        sent.append(value)

    scope = {"type": "websocket", "path": "/api/ws", "scheme": "ws", "query_string": b"",
             "client": ("127.0.0.1", 1234), "server": ("127.0.0.1", 9999),
             "headers": [(b"sec-websocket-protocol",
                          ("hermes-gateway-v1, hermes-gateway-ticket." + ticket).encode())],
             "subprotocols": ["hermes-gateway-v1", "hermes-gateway-ticket." + ticket]}

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await GatewayRuntimeAPI(fallback, runner, web.app)(scope, receive, send)
    assert seen and seen[0]["user_id"] == "desktop" and seen[0]["provider"] == "local"
    assert not any(m.get("type") == "websocket.close" and m.get("code") == 4403 for m in sent)
    assert _warnings(caplog) == []


# --- loopback Webapp tab and native-HTTP admission (Req 21d) ------------------------------


def test_the_loopback_tab_subject_is_never_the_host_owner_or_a_principal_label(monkeypatch):
    """Req 21d/I5: a signed-in tab is bound to its canonical login only under active gating;
    without gating it claims no subject (peer ticket), and host owner/principal never appear."""
    from gateway import owner_identity
    from hermes_cli import web_server_session_relay as relay

    monkeypatch.setattr(owner_identity, "host_owner_subject", lambda: "uid:1000")
    principal_calls = []
    monkeypatch.setattr(owner_identity, "principal_subject",
                        lambda identity: principal_calls.append(identity) or "uid:1000")
    tab = {"user_id": "alice", "provider": "basic", "issuer": "hermes"}
    assert relay.ticket_subject(tab) is None
    bound = relay.ticket_subject(tab, bind_login=True)
    assert bound == 'auth:v1:["basic","hermes","alice"]'
    assert bound != owner_identity.host_owner_subject()
    assert principal_calls == []
    assert relay.ticket_subject({"user_id": "uid:1000", "provider": "local"}, bind_login=True) is None
    assert relay.ticket_subject({"user_id": "uid:2000", "provider": "local"}, bind_login=True) == "uid:2000"
    assert relay.ticket_subject({"user_id": "child", "provider": "server-internal"}, bind_login=True) is None


def test_a_loopback_tab_without_a_forward_token_claims_no_login_subject(monkeypatch, tmp_path):
    """Req 21a/d: the dial rides the login only with the gateway's own signature; when no token
    can be obtained the tab falls back to the peer ticket (no subject, no subject_token)."""
    from gateway.runtime_bootstrap import DASHBOARD_LOGIN
    from hermes_cli import gateway_client
    from hermes_cli import web_server_session_relay as relay

    endpoint = SimpleNamespace(profile_id=PROFILE, instance_id="inst-1")
    minted = []

    def capture(home, endpoint_arg, **kwargs):
        minted.append(kwargs)
        return "ticket"

    monkeypatch.setattr(gateway_client, "_session_ticket", capture)
    monkeypatch.setattr(gateway_client, "_forward_token",
                        lambda home, endpoint_arg, subject, *, credential=None: "nonce.mac")
    # Req 21b: only with the presented login credential does the dial ask for a forward token.
    assert relay._dial_ticket(tmp_path, endpoint, LOGIN, dashboard_login=True,
                              credential="cred|hermes|frank") == "ticket"
    assert minted[-1] == {"scope": "host", "subject": LOGIN, "subject_token": "nonce.mac",
                          "via": DASHBOARD_LOGIN}
    token_calls = []
    monkeypatch.setattr(gateway_client, "_forward_token",
                        lambda home, endpoint_arg, subject, *, credential=None: token_calls.append((subject, credential)) or "nonce.mac")
    assert relay._dial_ticket(tmp_path, endpoint, LOGIN, dashboard_login=True) == "ticket"
    assert minted[-1] == {"scope": "host", "via": DASHBOARD_LOGIN}
    assert token_calls == []
    assert relay._dial_ticket(tmp_path, endpoint, None, dashboard_login=True) == "ticket"
    assert minted[-1] == {"scope": "host", "subject": None, "via": DASHBOARD_LOGIN}
    assert relay._dial_ticket(tmp_path, endpoint, "uid:2000", dashboard_login=True) == "ticket"
    assert minted[-1] == {"scope": "host", "subject": "uid:2000", "via": DASHBOARD_LOGIN}
    assert token_calls == []

    def no_token(home, endpoint_arg, subject, *, credential=None):
        raise gateway_client.GatewayClientError("gateway refused the signature")

    monkeypatch.setattr(gateway_client, "_forward_token", no_token)
    assert relay._dial_ticket(tmp_path, endpoint, LOGIN, dashboard_login=True,
                              credential="cred|hermes|frank") == "ticket"
    assert minted[-1] == {"scope": "host", "via": DASHBOARD_LOGIN}
    assert "subject" not in minted[-1] and "subject_token" not in minted[-1]


@pytest.mark.asyncio
async def test_native_http_rejects_unbound_or_malformed_login_grants_with_401_and_one_warn(
        monkeypatch, tmp_path, caplog):
    """Req 21d: a loopback HTTP grant claiming a login without the ticket binding, or with a
    malformed login, answers 401 with exactly one WARN; a bound login and peer grants pass."""
    from hermes_cli.dashboard_auth import native_http

    home = str(tmp_path)

    class _Headers(dict):
        def getlist(self, key):
            return [self[key]] if key in self else []

    def _request():
        return SimpleNamespace(headers=_Headers({"content-type": "text/plain",
                                                 "x-hermes-gateway-ticket": "ticket"}),
                               state=SimpleNamespace(), method="GET",
                               url=SimpleNamespace(path="/api/config"), query_params=_Headers())

    class _Store:
        def __init__(self, grant):
            self.grant = grant

        def redeem(self, ticket, *, profile_id, purpose, warn=True):
            return dict(self.grant)

    def grant(**overrides):
        base = {"instance_id": "inst-1", "profile_id": home, "subject": LOGIN, "purpose": "native-http",
                "capabilities": frozenset({"http:owner"}), "scope": "profile"}
        base.update(overrides)
        return base

    monkeypatch.setattr("gateway.session_authorities.authority_for_profile_id",
                        lambda runner, profile_id: object())

    for bad in (grant(), grant(subject='auth:v1:["basic","hermes"]')):
        monkeypatch.setattr(native_http, "_native_store",
                            lambda request, tickets, bad=bad: (object(), _Store(bad)))
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            response = await native_http.authenticate_native_http(_request())
        assert response is not None and response.status_code == 401
        assert len(_warnings(caplog)) == 1, bad["subject"]

    bound = grant(mac="ab" * 32, expiry=int(time.time()) + 30)
    monkeypatch.setattr(native_http, "_native_store",
                        lambda request, tickets: (object(), _Store(bound)))
    request = _request()
    with caplog.at_level(logging.WARNING):
        assert await native_http.authenticate_native_http(request) is None
    assert request.state.native_http_principal["subject"] == LOGIN

    peer = grant(subject="uid:501")
    monkeypatch.setattr(native_http, "_native_store",
                        lambda request, tickets: (object(), _Store(peer)))
    request = _request()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert await native_http.authenticate_native_http(request) is None
    assert request.state.native_http_principal["subject"] == "uid:501"
    assert _warnings(caplog) == []


# --- owner-only verbs on the redeemed ticket subject (Req 21d, I2/I3) ----------------------


@pytest.fixture
def rbac_config(monkeypatch):
    config = _policy_config()
    monkeypatch.setattr("hermes_cli.config.load_config", lambda *args, **kwargs: config)
    return config


def test_an_owner_only_verb_decides_on_the_redeemed_login_subject_through_the_core(
        monkeypatch, rbac_config, caplog):
    """Req 21d + I2/I3: the owner decision for an owner-only verb on a redeemed login ticket runs
    through toolset_access (is_owner/require_owner) and never reaches the side effect on deny."""
    import gateway.toolset_access as core
    from tui_gateway.rbac_owner_gate import owner_denied

    store = _store()

    def grant_for(login):
        token = store.sign_forward(login, profile_id=PROFILE, purpose="interactive")
        return store.redeem(
            store.mint(profile_id=PROFILE, subject=login, purpose="interactive", forward_token=token),
            profile_id=PROFILE, purpose="interactive")

    owner_subject = ticket_access_subject(grant_for(LOGIN))
    member_subject = ticket_access_subject(grant_for(MEMBER_LOGIN))
    assert owner_subject == AccessSubject("tui", LOGIN, True, "ticket")
    assert member_subject == AccessSubject("tui", MEMBER_LOGIN, True, "ticket")

    seen_owner, seen_require = [], []
    real_owner, real_require = core.is_owner, core.require_owner
    monkeypatch.setattr(core, "is_owner",
                        lambda policy, subject: (seen_owner.append(subject), real_owner(policy, subject))[1])
    monkeypatch.setattr(core, "require_owner",
                        lambda policy, subject: (seen_require.append(subject), real_require(policy, subject))[1])

    side_effects = []

    def owner_only_verb(grant):
        subject = ticket_access_subject(grant)
        if owner_denied(session=None, subject=subject):
            return "denied"
        core.require_owner(core.load_policy_from_config(rbac_config), subject)
        side_effects.append(subject.subject_id)
        return "ok"

    assert owner_only_verb(grant_for(LOGIN)) == "ok"
    assert side_effects == [LOGIN]
    assert seen_require == [owner_subject]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert owner_only_verb(grant_for(MEMBER_LOGIN)) == "denied"
    assert len(_warnings(caplog)) == 1
    assert side_effects == [LOGIN]
    # require_owner asks is_owner too: the owner subject is seen twice, the member once.
    assert seen_owner == [owner_subject, owner_subject, member_subject]


def test_gating_never_consults_principal_or_host_owner_subjects(monkeypatch, caplog):
    """I5: is_owner and ticket_access_subject never read principal_subject or host_owner_subject."""
    from gateway import owner_identity

    touched = []
    monkeypatch.setattr(owner_identity, "host_owner_subject",
                        lambda: touched.append("host_owner_subject") or "uid:1000")
    monkeypatch.setattr(owner_identity, "principal_subject",
                        lambda identity: touched.append("principal_subject") or "uid:1000")
    policy = _policy()
    store = _store()
    token = store.sign_forward(LOGIN, profile_id=PROFILE, purpose="interactive")
    login = ticket_access_subject(store.redeem(
        store.mint(profile_id=PROFILE, subject=LOGIN, purpose="interactive", forward_token=token),
        profile_id=PROFILE, purpose="interactive"))
    peer = ticket_access_subject(store.redeem(
        store.mint(profile_id=PROFILE, subject=PEER, purpose="interactive"),
        profile_id=PROFILE, purpose="interactive"))
    assert is_owner(policy, login) is True
    for subject in (peer, None, AccessSubject("tui", LOGIN, False, "ticket"),
                    AccessSubject("tui", "uid:1000", True, "ticket")):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            assert is_owner(policy, subject) is False
        assert len(_warnings(caplog)) == 1
    assert touched == []


def test_without_a_policy_block_the_peer_ticket_flow_is_unchanged(tmp_path, caplog):
    """I4: with no toolset_rbac block a peer ticket mints/redeems as today and every check passes."""
    server = _server(tmp_path)
    with caplog.at_level(logging.WARNING):
        minted = json.loads(server.handle_request_line(
            _socket_line("session-ticket", _ticket_params(tmp_path)), peer_subject=PEER))
    assert minted["ok"] is True
    grant = server.ticket_store.redeem(
        minted["result"]["ticket"], profile_id=str(tmp_path), purpose="interactive")
    assert grant["subject"] == PEER
    subject = ticket_access_subject(grant)
    assert subject is not None and subject.surface != "tui"
    assert load_toolset_policy({}) is None
    assert is_owner(None, subject) is True
    require_owner(None, subject)
    assert _warnings(caplog) == []
