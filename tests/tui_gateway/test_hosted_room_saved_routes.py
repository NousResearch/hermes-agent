"""What the home may conclude, and do, when a member's saved machine refuses or does not answer a room call."""
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest

from gateway.hosted_room_peer import issue_room_grant, saved_machine_url, validate_room_link_url
from tui_gateway import hosted_room_machine_link as machine_link
from tui_gateway import hosted_room_saved_routes as saved_routes
from tui_gateway.hosted_room_peer_http import PeerRunsHTTPClient, PeerRunsHTTPError
from tui_gateway.hosted_room_peer_transport import PeerMemberRoute

KEY = ("room-1", "reviewer")


def _grant(name):
    return issue_room_grant(
        b"s" * 32, grant_id=name, room_id="room-1", home_install_id="home", authority_gateway_id="home",
        authority_epoch=1, member_id="reviewer", target_install_id="member", target_profile="default",
        ttl_seconds=86400, status_ttl_seconds=30 * 86400)


def _route(name, digest):
    return PeerMemberRoute(
        home_install_id="home", member_id="reviewer", target_install_id="member", target_profile="default",
        capability_digest=digest * 64, execution_policy_digest=digest * 64, cancellation_scope_id="cancel",
        trace_id="trace", grant=_grant(name))


CHANGED = {"status_code": 403, "error_code": "room_execution_policy_changed", "not_admitted": True}
REVOKED = {"status_code": 403, "error_code": "room_reauthorization_required"}


class Member:
    """A scripted member gateway: each ``dispatch``/``probe`` takes the next answer."""

    connection_id, base_url = "member", saved_machine_url("member", "default")

    def __init__(self, *dispatches, probes=()):
        self.answers = {"dispatch": list(dispatches), "probe": list(probes)}
        self.sent, self.revoked = [], []

    def _next(self, name):
        answer = self.answers[name].pop(0) if self.answers[name] else {}
        if isinstance(answer, PeerRunsHTTPError):
            raise answer
        return answer

    def dispatch(self, *, dispatch, grant):
        self.sent.append((dispatch["task_id"], dispatch["execution_generation"], dispatch["capability_digest"], grant))
        return self._next("dispatch")

    def probe(self, *, grant):
        return self._next("probe")

    def close_admission(self, *, dispatch, grant):
        return {"run_id": "run-old", "replayed": True}

    def revoke_grant(self, *, grant):
        self.revoked.append(grant)

    def forget_refusals(self):
        pass


@pytest.fixture
def room(monkeypatch):
    def build(member):
        service = SimpleNamespace(
            peer_routes={KEY: _route("old", "a")}, peer_clients={KEY: member}, statuses=[],
            peer_route_lock=nullcontext(), route_authority=lambda room_id: ("home", 1),
            _set_route_status=lambda *args: service.statuses.append(args[2:]))
        routes = saved_routes.SavedRoutes(service)
        invites = []

        def invite(key, client, authority, *args, previous, **options):
            invites.append(previous.grant)
            service.peer_routes[key] = _route(f"new-{len(invites)}", "b")
            return service.peer_routes[key]
        monkeypatch.setattr(routes, "_invite", invite)
        client = saved_routes.SavedRouteClient(routes, KEY, member)

        def dispatch():
            route = _route("old", "a")
            return client.dispatch(grant=route.grant, dispatch={
                "task_id": "task-1", "execution_generation": 1, "capability_digest": route.capability_digest,
                "execution_policy_digest": route.execution_policy_digest})
        return SimpleNamespace(service=service, routes=routes, invites=invites, dispatch=dispatch)
    return build


def test_a_changed_bot_is_seated_again_once_and_the_same_attempt_is_sent(room):
    member = Member(PeerRunsHTTPError("changed", **CHANGED), {"status": "accepted"})
    r = room(member)
    assert r.dispatch() == {"status": "accepted"}
    assert [sent[:3] for sent in member.sent] == [("task-1", 1, "a" * 64), ("task-1", 1, "b" * 64)]
    assert len(r.invites) == 1 and r.service.statuses[-1] == ("ready", "")

    # A member that keeps refusing is seated once per dispatch, then not again before the wait ends.
    member = Member(*(PeerRunsHTTPError("changed", **CHANGED) for _ in range(6)))
    r = room(member)
    for _ in range(3):
        with pytest.raises(PeerRunsHTTPError) as refused:
            r.dispatch()
        assert refused.value.not_admitted
    assert len(r.invites) == 1 and len(member.sent) == 4


def test_a_revoke_on_the_member_stops_the_home_even_when_it_lands_during_the_reseat(room, monkeypatch):
    member = Member(PeerRunsHTTPError("changed", **CHANGED), probes=[PeerRunsHTTPError("revoked", **REVOKED)])
    r = room(member)
    with pytest.raises(PeerRunsHTTPError):
        r.dispatch()
    assert r.invites == [] and r.service.statuses[-1] == ("needs_attention", "access_revoked")

    member = Member(probes=[PeerRunsHTTPError("revoked", **REVOKED)])
    r = room(member)
    policy = SimpleNamespace(target_profile="default")
    catalog = SimpleNamespace(installation_id="member", execution_policy=policy)
    monkeypatch.setattr(saved_routes, "live_catalog", lambda *args, **options: catalog)
    monkeypatch.setattr(saved_routes.GatewayRoomCatalog, "from_mapping", lambda value: catalog)
    monkeypatch.setattr(saved_routes, "_call", lambda *args, **options: {"grant": "minted-after-the-revoke"})
    with pytest.raises(saved_routes.LinkRefused, match="access_revoked"):
        saved_routes.SavedRoutes(r.service)._invite(
            KEY, member, ("home", 1), "member", "default", previous=r.service.peer_routes[KEY])
    assert member.revoked == ["minted-after-the-revoke"]


def test_a_turn_whose_first_answer_was_lost_is_never_reported_as_not_admitted(room):
    lost = {**CHANGED, "ambiguous": True, "not_admitted": False}
    member = Member(PeerRunsHTTPError("changed", **lost), PeerRunsHTTPError("down", not_admitted=True, link_reason="unreachable"))
    with pytest.raises(PeerRunsHTTPError) as uncertain:
        room(member).dispatch()
    assert uncertain.value.ambiguous and not uncertain.value.not_admitted

    # It did run, under the digests pinned before the re-seat: that run is taken over, not sent again.
    member = Member(PeerRunsHTTPError("changed", **lost), PeerRunsHTTPError(
        "used", status_code=409, error_code="idempotency_key_conflict", ambiguous=True))
    assert room(member).dispatch()["run_id"] == "run-old"


@pytest.mark.parametrize("reason", ["unreachable", "machine_removed", "asleep"])
def test_an_unreached_machine_proves_only_that_a_send_was_not_admitted(monkeypatch, reason):
    def resolve(*args, **options):
        raise machine_link.MachineUnreachable(reason)
    monkeypatch.setattr(machine_link, "resolve", resolve)
    client = PeerRunsHTTPClient(base_url=saved_machine_url("member", "default"), api_key="")

    def refused(path, method):
        with pytest.raises(PeerRunsHTTPError) as exc:
            client._request(path, method=method, body={}, room_grant=_grant("g"))
        assert (exc.value.link_reason, exc.value.ambiguous) == (reason, False)
        return exc.value.not_admitted
    assert refused("/v1/runs", "POST")
    # The driver requeues on that proof: a failed read of a running turn must not carry it.
    assert not refused("/v1/runs/run-1", "GET")
    assert not refused("/v1/runs/run-1/resolve-unknown", "POST")


def test_a_machine_that_hangs_while_connecting_costs_a_caller_only_its_own_budget(monkeypatch):
    import threading
    from hermes_cli import gateway_connections, gateway_connections_reach
    release, started = threading.Event(), []
    monkeypatch.setattr(gateway_connections, "find_connection", lambda name: {"id": name, "kind": "ssh"})

    def hang(connection_id, **options):
        started.append(connection_id)
        release.wait(30)
        return "http://127.0.0.1:9", {"X-Hermes-Session-Token": "t"}
    monkeypatch.setattr(gateway_connections_reach, "resolve_target", hang)
    try:
        for _ in range(3):
            with pytest.raises(machine_link.MachineUnreachable):
                machine_link.resolve("hanging-machine", timeout=0.05)
        assert started == ["hanging-machine"]  # every caller waits on one connection attempt
    finally:
        release.set()
        machine_link.forget("hanging-machine")


def test_no_caller_or_catalog_can_name_a_saved_machine_as_an_address():
    with pytest.raises(ValueError):
        validate_room_link_url(saved_machine_url("member", "default"))


def test_an_idle_route_is_renewed_before_it_lapses_and_a_healthy_one_is_left_alone(room):
    member = Member()
    r = room(member)
    r.service.route_status = lambda key: "ready"
    r.service.runtime = SimpleNamespace(wakeup=lambda: None)
    r.routes._keep_route(KEY)
    assert r.invites == []

    soon = issue_room_grant(
        b"s" * 32, grant_id="soon", room_id="room-1", home_install_id="home", authority_gateway_id="home",
        authority_epoch=1, member_id="reviewer", target_install_id="member", target_profile="default",
        ttl_seconds=3600, status_ttl_seconds=30 * 86400)
    r.service.peer_routes[KEY] = replace(_route("old", "a"), grant=soon)
    r.routes._keep_route(KEY)
    assert r.invites == [soon] and member.sent == []


def test_machine_link_unreachable_reasons_name_the_failing_hop_and_elapsed_time(monkeypatch):
    """#180227: resolve timeout, WS handshake timeout, WS RPC timeout and HTTP probe failures
    each carry their hop instead of collapsing into a bare ``unreachable``."""
    import re
    import threading
    from hermes_cli import gateway_connections, gateway_connections_reach

    # 1. Resolve timeout names resolve_timeout + elapsed seconds.
    release = threading.Event()
    monkeypatch.setattr(gateway_connections, "find_connection", lambda name: {"id": name, "kind": "ssh"})

    def hang_resolve(connection_id, **options):
        release.wait(30)
        return "http://127.0.0.1:9", {"X-Hermes-Session-Token": "t"}

    monkeypatch.setattr(gateway_connections_reach, "resolve_target", hang_resolve)
    try:
        with pytest.raises(machine_link.MachineUnreachable) as exc:
            machine_link.resolve("hop-resolve", timeout=0.02)
        assert re.fullmatch(r"unreachable:resolve_timeout:\d+\.\ds", exc.value.reason), exc.value.reason
    finally:
        release.set()
        machine_link.forget("hop-resolve")

    # 2. WS handshake timeout names ws_handshake_timeout + elapsed seconds.
    target = machine_link.MachineTarget("https://peer.example", {"Authorization": "Bearer tok"})
    monkeypatch.setattr(machine_link, "resolve", lambda cid, timeout=30.0: target)

    def hang_handshake(*args, **kwargs):
        raise TimeoutError("timed out while waiting for handshake response")

    monkeypatch.setattr(machine_link, "_socket", hang_handshake)
    with pytest.raises(machine_link.MachineUnreachable) as exc:
        machine_link._rpc("hop-ws", "groups.peer.invite", {}, timeout=0.5)
    assert re.fullmatch(r"unreachable:ws_handshake_timeout:\d+\.\ds", exc.value.reason), exc.value.reason

    # 3. WS RPC answer timeout names ws_rpc_timeout + elapsed seconds.
    monkeypatch.setattr(machine_link, "_socket", lambda *a, **kw: nullcontext(object()))

    def hang_answer(*args, **kwargs):
        raise TimeoutError("the machine's gateway did not answer")

    monkeypatch.setattr(machine_link, "_answer", hang_answer)
    with pytest.raises(machine_link.MachineUnreachable) as exc:
        machine_link._rpc("hop-rpc", "groups.peer.invite", {}, timeout=0.5)
    assert re.fullmatch(r"unreachable:ws_rpc_timeout:\d+\.\ds", exc.value.reason), exc.value.reason

    # 4. HTTP probe failure in _require_standing names http_probe_status_<code> / http_probe_failed.
    routes = saved_routes.SavedRoutes(SimpleNamespace())
    member_502 = Member(probes=[PeerRunsHTTPError("bad gateway", status_code=502)])
    with pytest.raises(saved_routes.LinkRefused) as exc:
        routes._require_standing(member_502, _route("old", "a"))
    assert exc.value.reason == "unreachable:http_probe_status_502" and not exc.value.answered


def test_seat_passes_matching_socket_and_reach_timeouts(monkeypatch):
    """#180227: groups.peer.seat must not leave the WS socket on the 20s default while
    advertising a 90s reach_timeout."""
    from gateway import hosted_rooms

    seen_options: dict = {}
    service = SimpleNamespace(
        store=object(), placement="local", statuses=[],
        peer_route_lock=nullcontext(), route_authority=lambda room_id: ("home", 1),
        _set_route_status=lambda *args: service.statuses.append(args[2:]),
    )
    monkeypatch.setattr(
        hosted_rooms, "room_state",
        lambda *a, **kw: {
            "members": [{
                "member_id": "reviewer",
                "target": {"kind": "peer", "installation_id": "member", "profile": "default"},
            }]
        },
    )
    routes = saved_routes.SavedRoutes(service)

    def capture_invite(key, client, authority, install_id, profile, **options):
        seen_options.update(options)
        return _route("seated", "a")

    monkeypatch.setattr(routes, "_invite", capture_invite)
    routes.seat(room_id="room-1", member_id="reviewer", connection_id="peer-conn")
    assert seen_options["reach_timeout"] == saved_routes._SEAT_REACH_SECONDS
    assert seen_options["timeout"] == saved_routes._SEAT_REACH_SECONDS
