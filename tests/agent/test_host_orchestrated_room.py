"""A room setting lets the host assign two real peers at once and read both reports in one turn."""

import asyncio
from contextlib import ExitStack
import socket
import uuid

import pytest

from tests.gateway.fixtures.local_recovery_probe import daemon, rpc, websocket
from tests.gateway.test_session_group_peer_daemons import (
    _gateway,
    _last_user_text,
    _model,
    _room_link,
    _send,
    _wait_rpc,
    gateways as _gateways,
)

gateways = _gateways

pytestmark = pytest.mark.live_system_guard_bypass


def test_room_broadcast_goes_to_host_then_both_peers_then_back_to_host(
    gateways, tmp_path
):
    key = "WORK-" + uuid.uuid4().hex
    group = gateways(key)
    extra = _model("SECOND", key)
    peers = [
        ("one", group.target, group.target_env, group.target_model),
        ("two", None, None, extra),
    ]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    home, env = _gateway(tmp_path, "second-peer", extra, group.root, api_port=port)
    peers[1] = ("two", home, env, extra)
    group.home_model.reply = "@everyone " + key + " check your own target."
    answers = ["RESULT-" + uuid.uuid4().hex for _ in peers]
    for (_, _, _, model), result in zip(peers, answers):
        model.reply = result + " @everyone"

    async def exercise(home_desc, peer_descs):
        async with websocket(group.home, home_desc) as host:
            from contextlib import AsyncExitStack

            async with AsyncExitStack() as sockets:
                clients, roster = (
                    [],
                    [{"member_id": "host", "profile": "default", "handle": "host"}],
                )
                for (member, h, _, _), desc in zip(peers, peer_descs):
                    ws = await sockets.enter_async_context(websocket(h, desc))
                    catalog = (await _room_link(ws))["catalog"]
                    clients.append((member, ws, catalog))
                    roster.append(
                        {
                            "member_id": member,
                            "profile": "default",
                            "handle": member,
                            "target": {
                                "kind": "peer",
                                "peer_id": member,
                                "installation_id": catalog["installation_id"],
                                "profile": "default",
                                "capability_digest": catalog["catalog_digest"],
                            },
                        }
                    )
                created = await rpc(
                    host,
                    "groups.create",
                    room_id="linked",
                    name="Hosted project",
                    members=roster,
                )
                room = created["result"]["room"]
                for member, ws, catalog in clients:
                    grant = (
                        await rpc(
                            ws,
                            "groups.peer.invite",
                            room_id="linked",
                            member_id=member,
                            home_install_id=room["authority_gateway_id"],
                            authority_gateway_id=room["authority_gateway_id"],
                            authority_epoch=room["authority_epoch"],
                        )
                    )["result"]["grant"]
                    assert "result" in await rpc(
                        host,
                        "groups.peer.register",
                        room_id="linked",
                        member_id=member,
                        target_url=catalog["endpoint"]["url"],
                        target_profile="default",
                        grant=grant,
                        catalog=catalog,
                    )
                saved = await rpc(
                    host,
                    "groups.context",
                    room_id="linked",
                    event_id="setting",
                    purpose="Project",
                    notes="",
                    routing="orchestrator",
                    lead_member_id="host",
                )
                assert "result" in saved, (
                    "gateway must store the room's designated host"
                )
                await _send(
                    host, "first", "@everyone check the project with your peers"
                )
                try:
                    for _, _, _, model in peers:
                        arrived, _release = model.gates[key]
                        assert await asyncio.to_thread(arrived.wait, 40), (
                            "each peer must start before either returns"
                        )
                    group.home_model.reply = "Both results received."
                finally:
                    for _, _, _, model in peers:
                        model.gates[key][1].set()

                def outcomes(log):
                    events = log["events"]
                    if not any(
                        e["kind"] == "room.activity"
                        and e["payload"].get("status") == "settled"
                        for e in events
                    ):
                        return False
                    posts = [
                        e["payload"] for e in events if e["kind"] == "message.member"
                    ]
                    assert [(x["member_id"], x["text"]) for x in posts] == [
                        ("host", "@everyone " + key + " check your own target."),
                        ("one", answers[0] + " @everyone"),
                        ("two", answers[1] + " @everyone"),
                        ("host", "Both results received."),
                    ]
                    assert sum(e["kind"] == "room.host_assignment" for e in events) == 1
                    seen = [_last_user_text(req) for req in group.home_model.requests]
                    assert (
                        sum(all(answer in msg for answer in answers) for msg in seen)
                        == 1
                    )
                    return True

                await _wait_rpc(
                    host, "groups.log", outcomes, timeout=60, room_id="linked"
                )
                await _send(
                    host, "first", "@everyone check the project with your peers"
                )
                assert outcomes(
                    (await rpc(host, "groups.log", room_id="linked"))["result"]
                )

    try:
        with ExitStack() as stack:
            descs = [
                stack.enter_context(daemon(group.root, h, env, barrier=False))[1]
                for _, h, env, _ in peers
            ]
            _, h = stack.enter_context(
                daemon(group.root, group.home, group.home_env, barrier=False)
            )
            asyncio.run(exercise(h, descs))
    finally:
        for _, _, _, model in peers:
            model.gates[key][1].set()
        extra.shutdown()
        extra.server_close()
