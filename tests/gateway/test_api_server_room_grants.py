"""RoomLink grant authority: policy drift, gateway-owned secret, superseded authority."""

import time
from unittest.mock import MagicMock

import pytest
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from hermes_constants import get_hermes_home

from gateway.platforms import api_server

def test_room_grant_secret_stays_gateway_owned_on_named_profile(
    tmp_path, monkeypatch
):
    from gateway.hosted_room_peer import gateway_room_grant_secret

    adapter = api_server.APIServerAdapter.__new__(api_server.APIServerAdapter)
    adapter._api_key = "gateway-api-key-1234567890"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    profile_token = api_server._api_request_profile.set("reviewer")
    try:
        assert adapter._room_grant_secret() == gateway_room_grant_secret()
    finally:
        api_server._api_request_profile.reset(profile_token)

def test_superseded_room_authority_cannot_reuse_its_grant(tmp_path, monkeypatch):
    from gateway import hosted_rooms
    from gateway.hosted_room_peer import (
        gateway_room_grant_secret,
        issue_room_grant,
    )

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    secret = gateway_room_grant_secret()
    now = time.time()
    common = {
        "grant_id": "grant-old",
        "room_id": "room-1",
        "home_install_id": "install-home",
        "authority_gateway_id": "gateway-old",
        "authority_epoch": 1,
        "member_id": "member-reviewer",
        "target_install_id": hosted_rooms.local_authority_gateway_id(),
        "target_profile": "reviewer",
        "execution_policy_digest": "d" * 64,
        "issued_at": now,
        "ttl_seconds": 3600,
    }
    old_grant = issue_room_grant(secret, **common)
    old_claims = {
        key: value
        for key, value in common.items()
        if key
        in {
            "room_id",
            "home_install_id",
            "authority_gateway_id",
            "authority_epoch",
            "member_id",
            "target_install_id",
            "target_profile",
        }
    }
    hosted_rooms.reserve_peer_room(
        storage_handle(get_hermes_home()), placement="shared",
        claims=old_claims,
        expires_at=now + 3600,
        now=now,
    )

    adapter = api_server.APIServerAdapter.__new__(api_server.APIServerAdapter)
    request = MagicMock(headers={"Authorization": f"HermesRoom {old_grant}"})
    assert adapter._room_grant_claims(request, permission="status")[
        "authority_gateway_id"
    ] == "gateway-old"

    hosted_rooms.reserve_peer_room(
        storage_handle(get_hermes_home()), placement="shared",
        claims={
            **old_claims,
            "authority_gateway_id": "gateway-new",
            "authority_epoch": 2,
            "member_id": "member-new",
        },
        expires_at=now + 3600,
        now=now,
    )

    with pytest.raises(ValueError, match="no longer current"):
        adapter._room_grant_claims(request, permission="status")


def test_a_revoked_older_grant_stays_revoked_after_the_scope_is_invited_again(tmp_path, monkeypatch):
    """The revocation is made with a short-lived grant; an older grant of the same scope lives longer."""
    from gateway import hosted_rooms
    from gateway.hosted_room_peer import gateway_room_grant_secret, issue_room_grant
    from gateway.platforms.api_server_room_grants import RoomGrantReauthorizationRequired

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    clock = {"now": 100.0}
    monkeypatch.setattr("gateway.hosted_rooms_common.time.time", lambda: clock["now"])
    store = storage_handle(get_hermes_home())
    adapter = api_server.APIServerAdapter.__new__(api_server.APIServerAdapter)

    def claims_of(grant):
        request = MagicMock(headers={"Authorization": f"HermesRoom {grant}"})
        return adapter._room_grant_claims(request, permission="status")

    def invite(grant_id, status_ttl_seconds):
        scope = {
            "room_id": "room-1", "home_install_id": "install-home", "authority_gateway_id": "gateway-home",
            "authority_epoch": 1, "member_id": "member-reviewer",
            "target_install_id": hosted_rooms.local_authority_gateway_id(), "target_profile": "reviewer"}
        grant = issue_room_grant(
            gateway_room_grant_secret(), grant_id=grant_id, **scope, execution_policy_digest="d" * 64,
            issued_at=clock["now"], ttl_seconds=60, status_ttl_seconds=status_ttl_seconds)
        hosted_rooms.reserve_peer_room(
            store, placement="shared", claims=scope, expires_at=clock["now"] + status_ttl_seconds)
        return grant

    old = invite("grant-old-long", 1000)
    clock["now"] = 150.0
    short = invite("grant-short", 100)
    assert claims_of(old)["grant_id"] == "grant-old-long"

    clock["now"] = 200.0
    hosted_rooms.revoke_room_grant_scope(store, placement="shared", claims=claims_of(short), expires_at=250.0)
    clock["now"] = 201.0
    new = invite("grant-new", 1000)

    clock["now"] = 251.0  # past the short grant's own horizon
    assert claims_of(new)["grant_id"] == "grant-new"
    with pytest.raises(RoomGrantReauthorizationRequired, match="revoked"):
        claims_of(old)
