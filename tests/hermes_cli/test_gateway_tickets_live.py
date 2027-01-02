"""Live multiplexing-daemon HTTP and WebSocket ticket tests for ``hermes gateway tickets``."""
import asyncio
import json

import httpx
import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from tests.gateway.test_native_http_auth import headers
from tests.hermes_cli.test_gateway_attach import _attach
from tests.hermes_cli.test_gateway_tickets import (
    _channel,
    _multiplexing_daemon,
    _settled,
    _stored_sessions,
)


async def _socket_calls(origin, ticket, calls):
    """Dial /api/ws with *ticket* and answer each (method, params): its result, or its error message."""
    url = origin.replace("http:", "ws:") + "/api/ws"
    answers = []
    async with connect(url, subprotocols=["hermes-gateway-v1", "hermes-gateway-ticket." + ticket], proxy=None) as ws:
        assert ws.subprotocol == "hermes-gateway-v1"
        for number, (method, params) in enumerate(calls):
            await ws.send(json.dumps({"jsonrpc": "2.0", "id": number, "method": method, "params": params}))
            async with asyncio.timeout(30):
                while (reply := json.loads(await ws.recv())).get("id") != number:
                    pass
            answers.append(reply["result"] if "result" in reply else reply["error"]["message"])
    return answers


@pytest.mark.platforms("linux")
def test_the_gateway_takes_a_named_profiles_ticket_on_that_profiles_routes_only(tmp_path):
    with _multiplexing_daemon(tmp_path, ("beta", "gamma")) as (home, descriptor), _channel(home) as (hello, ask, _done):
        assert hello["endpoint"]["instance_id"] == descriptor["instance_id"]

        def ticket(profile=None):
            reply = ask(json.dumps({"id": 1, "purpose": "native-http", **({"profile": profile} if profile else {})}))
            return headers(reply["ticket"])

        with httpx.Client(base_url=hello["endpoint"]["api_origin"], trust_env=False, timeout=60) as client:
            assert client.get("/api/config?profile=beta", headers=ticket("beta")).status_code == 200
            assert client.get("/api/profiles/beta/soul", headers=ticket("beta")).status_code == 200
            # Bound to beta: refused on the launch profile's routes and on a sibling's.
            for path in ("/api/config?profile=default", "/api/config?profile=gamma", "/api/profiles/gamma/soul"):
                refused = client.get(path, headers=ticket("beta"))
                assert (refused.status_code, refused.json()) == (403, {"detail": "profile_scope_mismatch"}), path
            # A request with no `profile` is the launch profile's ticket, as before: beta refuses it.
            assert client.get("/api/config", headers=ticket()).status_code == 200
            assert client.get("/api/config?profile=beta", headers=ticket()).status_code == 403
            assert client.get("/api/config?profile=default", headers=ticket("default")).status_code == 200


@pytest.mark.platforms("linux")
def test_the_gateway_takes_profile_management_tickets_on_their_own_routes_only(tmp_path):
    with _multiplexing_daemon(tmp_path, ("beta", "gamma")) as (home, _descriptor), _channel(home) as (hello, ask, _done):
        def ticket(purpose, profile=None):
            reply = ask(json.dumps({"id": 1, "purpose": purpose, **({"profile": profile} if profile else {})}))
            return headers(reply["ticket"])

        create, registry, made = "native-profile-create", "native-profile-registry", {"name": "made"}
        with httpx.Client(base_url=hello["endpoint"]["api_origin"], trust_env=False, timeout=60) as client:
            # An ordinary ticket creates, renames and deletes nothing, whichever profile it names.
            assert client.post("/api/profiles", json=made, headers=ticket("native-http")).status_code == 403
            for method, body in (("DELETE", None), ("PATCH", {"new_name": "renamed"})):
                refused = client.request(method, "/api/profiles/beta", json=body, headers=ticket("native-http", "beta"))
                assert refused.status_code == 403, (method, refused.text)
            # Each management ticket is for its own route: no read, and not the other's operation.
            for purpose, profile, method, path, body in (
                    (create, None, "GET", "/api/config", None),
                    (create, "beta", "DELETE", "/api/profiles/beta", None),
                    (create, "beta", "PATCH", "/api/profiles/beta", {"new_name": "renamed"}),
                    (registry, "beta", "GET", "/api/config?profile=beta", None),
                    (registry, "beta", "GET", "/api/profiles/beta/soul", None),
                    (registry, "beta", "POST", "/api/profiles", made)):
                refused = client.request(method, path, json=body, headers=ticket(purpose, profile))
                assert refused.status_code == 401, (purpose, method, path, refused.text)
            # A registry ticket is for the one profile it names.
            assert client.delete("/api/profiles/gamma", headers=ticket(registry, "beta")).status_code == 403
            assert client.delete("/api/profiles/gamma", headers=ticket(registry)).status_code == 403
            assert not (home / "profiles" / "made").exists()
            assert (home / "profiles" / "beta").is_dir() and (home / "profiles" / "gamma").is_dir()

            created = client.post("/api/profiles", json=made, headers=ticket(create))
            assert created.status_code == 200, created.text
            assert (home / "profiles" / "made").is_dir()
            _settled(home)
            renamed = client.patch("/api/profiles/gamma", json={"new_name": "delta"}, headers=ticket(registry, "gamma"))
            assert (renamed.status_code, renamed.json()["name"]) == (200, "delta"), renamed.text
            assert not (home / "profiles" / "gamma").exists() and (home / "profiles" / "delta").is_dir()
            _settled(home)
            assert client.delete("/api/profiles/beta", headers=ticket(registry, "beta")).status_code == 200
            assert not (home / "profiles" / "beta").exists()
            _settled(home)
            # The deleted profile is unknown from then on; the renamed one answers under its new name.
            gone = ask('{"id":9,"purpose":"native-http","profile":"beta"}')
            assert (gone["ok"], gone["error"]["code"]) == (False, "unknown_profile")
            assert client.get("/api/profiles/delta/soul", headers=ticket("native-http", "delta")).status_code == 200


@pytest.mark.platforms("linux")
def test_one_served_interactive_ticket_opens_a_socket_that_works_in_every_profile(tmp_path):
    with _multiplexing_daemon(tmp_path, ("beta",)) as (home, _descriptor), _channel(home) as (hello, ask, _done):
        origin, beta = hello["endpoint"]["api_origin"], home / "profiles" / "beta"
        ticket = ask('{"id":1,"purpose":"interactive"}')["ticket"]
        in_beta, listed, in_default, named_default, unserved = asyncio.run(_socket_calls(origin, ticket, [
            ("session.create", {"request_id": "ssh-beta", "source": "cli", "profile": "beta"}),
            ("session.list", {"profile": "beta"}),
            ("session.create", {"request_id": "ssh-default", "source": "cli"}),
            ("session.create", {"request_id": "ssh-default-named", "source": "cli", "profile": "default"}),
            ("session.list", {"profile": "nobody"})]))
        # One socket, both profiles: each session is committed in the store of the profile it named.
        assert in_beta["session_id"] in _stored_sessions(beta)
        assert in_beta["session_id"] in {row["session_id"] for row in listed["sessions"]}
        assert {in_default["session_id"], named_default["session_id"]} <= _stored_sessions(home)
        assert in_beta["session_id"] not in _stored_sessions(home)
        assert in_default["session_id"] not in _stored_sessions(beta)
        # Host scope is the profiles this gateway serves, nothing else.
        assert unserved == "profile_mismatch"
        # Single-use: the same ticket opens no second socket, and it is no HTTP ticket.
        with pytest.raises(InvalidStatus):
            asyncio.run(_socket_calls(origin, ticket, []))
        with httpx.Client(base_url=origin, trust_env=False, timeout=60) as client:
            unspent = ask('{"id":2,"purpose":"interactive"}')["ticket"]
            assert client.get("/api/config", headers=headers(unspent)).status_code == 401


@pytest.mark.platforms("linux")
def test_the_ticket_attach_returns_still_reaches_its_own_profile_only(tmp_path):
    with _multiplexing_daemon(tmp_path, ("beta",)) as (home, _descriptor):
        attached = json.loads(_attach(home).stdout)
        refused, own = asyncio.run(_socket_calls(attached["endpoint"]["api_origin"], attached["ticket"], [
            ("session.create", {"request_id": "attach-beta", "source": "cli", "profile": "beta"}),
            ("session.create", {"request_id": "attach-default", "source": "cli"})]))
        assert refused == "profile_mismatch"
        assert own["session_id"] in _stored_sessions(home)
        assert not _stored_sessions(home / "profiles" / "beta")
