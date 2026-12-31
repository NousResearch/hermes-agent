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


def _forward_line(profile, subject, *, purpose="interactive", instance_id="inst-1"):
    return json.dumps({
        "protocol": 1, "id": 8, "verb": "forward-token",
        "params": {"profile_id": str(profile), "instance_id": instance_id,
                   "purpose": purpose, "subject": subject},
    }).encode()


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


def test_the_forward_token_verb_signs_what_session_ticket_accepts(tmp_path):
    """The dashboard's own path: one private ``forward-token`` call, then the mint carrying it."""
    server = _server(tmp_path)
    signed = json.loads(server.handle_request_line(_forward_line(tmp_path, FORWARDED), peer_subject="uid:501"))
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
