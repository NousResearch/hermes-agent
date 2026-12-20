"""Each Webapp socket ticket opens only the socket it was minted for.

The browser never puts its session token in a socket URL. An authenticated request mints a one-use,
short-lived ticket instead, from one route, ``POST /api/webapp/socket-ticket?socket=``: ``gateway`` for
the chat socket (``/api/ws``), ``host-terminal`` for the host terminal (``/api/host-terminal``),
``speak-stream`` and ``transcribe-stream`` for the voice streams (``/api/audio/speak-stream``,
``/api/audio/transcribe-stream``). A host shell opens only with a terminal ticket, a chat ticket opens
no host shell, a terminal ticket opens no chat socket, a voice stream opens with a ticket minted for
that stream and no other, and a ticket minted with a session token that has since been replaced opens
nothing.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from tests.hermes_cli.test_web_host_terminal_persistence import IdleBridge, metadata

_TOKEN = "a" * 43
_SESSION = {"X-Hermes-Session-Token": _TOKEN}


def serve_webapp(tmp_path, monkeypatch):
    """The loopback Webapp: ``web_server.app`` mints tickets, a small app serves the host terminal,
    and ``shells`` lists the idle stand-ins it spawns for host shells."""
    from hermes_cli import web_host_terminal, web_server, web_server_chat
    from hermes_cli.web_host_terminal_sessions import host_terminal_lifespan
    from hermes_cli.web_routers.webapp import router

    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", "localhost", raising=False)
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", _TOKEN)
    monkeypatch.setattr(web_server, "_DASHBOARD_EMBEDDED_CHAT_ENABLED", True)
    monkeypatch.setattr(web_host_terminal, "shell_spec", lambda: (["/bin/sh", "-i"], "sh"))
    shells = []

    def spawn(*_args, **_kwargs):
        shells.append(IdleBridge())
        return shells[-1]

    monkeypatch.setattr(web_server_chat.PtyBridge, "spawn", spawn)
    host = FastAPI(lifespan=host_terminal_lifespan)
    host.include_router(router)
    return SimpleNamespace(server=web_server, client=TestClient(web_server.app, base_url="http://localhost"),
                           host=host, shells=shells)


@pytest.fixture
def webapp(tmp_path, monkeypatch):
    return serve_webapp(tmp_path, monkeypatch)


def _mint(client, socket, headers=_SESSION):
    response = client.post("/api/webapp/socket-ticket", params={"socket": socket}, headers=headers)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert set(body) == {"ticket", "ttl_seconds"} and 0 < body["ttl_seconds"] <= 60
    return body["ticket"]


def _refused(client, url, code=4401, **kwargs):
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(url, **kwargs) as ws:
            ws.receive_text()
    assert closed.value.code == code


def test_a_terminal_ticket_opens_one_host_shell_once(webapp):
    client, host = webapp.client, webapp.host
    assert client.post("/api/webapp/socket-ticket", params={"socket": "host-terminal"}).status_code == 401
    ticket = _mint(client, "host-terminal")
    with TestClient(host) as shells:
        with shells.websocket_connect(f"ws://localhost/api/host-terminal?ticket={ticket}") as ws:
            assert metadata(ws)["terminalId"]
        _refused(shells, f"ws://localhost/api/host-terminal?ticket={ticket}")
    assert len(webapp.shells) == 1


def test_the_host_terminal_refuses_the_session_token_and_every_other_ticket(webapp):
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket

    client, host = webapp.client, webapp.host
    others = [_mint(client, "gateway"), mint_ticket(user_id="legacy-token-owner", provider="session-token")]
    with TestClient(host) as shells:
        _refused(shells, f"ws://localhost/api/host-terminal?token={_TOKEN}")
        for ticket in others:
            _refused(shells, f"ws://localhost/api/host-terminal?ticket={ticket}")
        protocols = ["hermes-gateway-v1", f"hermes-gateway-ticket.{_mint(client, 'gateway')}"]
        _refused(shells, "ws://localhost/api/host-terminal", subprotocols=protocols)
    assert webapp.shells == []


def test_a_terminal_ticket_does_not_open_the_chat_socket(webapp):
    client = webapp.client
    protocols = ["hermes-gateway-v1", f"hermes-gateway-ticket.{_mint(client, 'host-terminal')}"]
    _refused(client, "ws://localhost/api/ws?native_dial=browser", subprotocols=protocols)
    _refused(client, f"ws://localhost/api/ws?ticket={_mint(client, 'host-terminal')}")


def test_tickets_minted_before_the_session_token_changed_open_nothing(webapp, monkeypatch):
    server, client, host = webapp.server, webapp.client, webapp.host
    terminal, chat = _mint(client, "host-terminal"), _mint(client, "gateway")
    monkeypatch.setattr(server, "_SESSION_TOKEN", "b" * 43)
    with TestClient(host) as shells:
        _refused(shells, f"ws://localhost/api/host-terminal?ticket={terminal}")
    _refused(client, f"ws://localhost/api/ws?ticket={chat}")
    assert webapp.shells == []


@pytest.mark.parametrize("surface", ["dashboard"])
def test_other_surfaces_do_not_mint_terminal_tickets(webapp, monkeypatch, surface):
    server, client = webapp.server, webapp.client
    monkeypatch.setattr(server.app.state, "ui_surface", surface)
    minted = client.post("/api/webapp/socket-ticket", params={"socket": "host-terminal"}, headers=_SESSION)
    assert minted.status_code == 404


def test_a_signed_in_browser_opens_its_host_shell_with_a_terminal_ticket(webapp, monkeypatch):
    """Wildcard host: the dashboard's cookie sign-in mints the ticket, and the shell is that login's."""
    from hermes_cli.dashboard_auth import clear_providers, register_provider
    from hermes_cli.dashboard_auth.ws_tickets import _reset_for_tests
    from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider
    from tests.hermes_cli.test_dashboard_auth_ws_auth import _logged_in

    server, host = webapp.server, webapp.host
    _reset_for_tests()
    clear_providers()
    register_provider(StubAuthProvider())
    monkeypatch.setattr(server.app.state, "bound_host", "fly-app.fly.dev")
    monkeypatch.setattr(server.app.state, "bound_port", 443, raising=False)
    monkeypatch.setattr(server.app.state, "auth_required", True)
    try:
        anonymous = TestClient(server.app, base_url="https://fly-app.fly.dev")
        assert anonymous.post("/api/webapp/socket-ticket", params={"socket": "host-terminal"}, headers=_SESSION,
                              follow_redirects=False).status_code in (302, 401)
        gated = TestClient(server.app, base_url="https://fly-app.fly.dev")
        _logged_in(gated)
        ticket = _mint(gated, "host-terminal", headers={})
        generic = gated.post("/api/auth/ws-ticket").json()["ticket"]
        with TestClient(host, base_url="https://fly-app.fly.dev") as shells:
            url = "wss://fly-app.fly.dev/api/host-terminal?ticket="
            with shells.websocket_connect(url + ticket) as ws:
                shell = metadata(ws)["terminalId"]
                assert host.state.host_terminals.owners[shell].identity[0] == "stub"
            _refused(shells, url + generic)
        assert len(webapp.shells) == 1
    finally:
        clear_providers()
        _reset_for_tests()


_SPEAK = "/api/audio/speak-stream"
_TRANSCRIBE = "/api/audio/transcribe-stream"


@pytest.fixture
def voice(monkeypatch):
    """Voice streams that answer once they admit a socket: speech yields one PCM frame, and live
    dictation reports that no live STT is configured."""
    class Streamer:
        sample_rate = 24000
        channels = 1

        def stream(self, _text):
            yield b"\x01\x02"

    monkeypatch.setattr("speech.synthesis.streaming.resolve_streaming_provider", lambda cfg: Streamer())
    monkeypatch.setattr("tools.tts_tool._load_tts_config", dict)
    monkeypatch.setattr("tools.tts_tool._get_provider", lambda cfg: "fake")
    monkeypatch.setattr("tools.tts_tool._resolve_max_text_length", lambda provider, cfg: 4000)
    monkeypatch.setattr("speech.transcription.streaming.open_streaming_session", lambda **_kwargs: None)


def _speaks(client, url):
    with client.websocket_connect(url) as ws:
        ws.send_text(json.dumps({"text": "Hello there.", "done": True}))
        assert ws.receive_json() == {"type": "start", "sample_rate": 24000, "channels": 1}


def _transcribes(client, url):
    with client.websocket_connect(url) as ws:
        # Admitted: the stream answers, here that no live STT is configured.
        assert ws.receive_json()["type"] == "error"


def test_each_voice_stream_opens_once_with_a_ticket_minted_for_it(webapp, voice):
    client = webapp.client
    assert client.post("/api/webapp/socket-ticket", params={"socket": "speak-stream"}).status_code == 401
    speak = _mint(client, "speak-stream")
    _speaks(client, f"ws://localhost{_SPEAK}?ticket={speak}")
    _refused(client, f"ws://localhost{_SPEAK}?ticket={speak}")
    transcribe = _mint(client, "transcribe-stream")
    _transcribes(client, f"ws://localhost{_TRANSCRIBE}?ticket={transcribe}")
    _refused(client, f"ws://localhost{_TRANSCRIBE}?ticket={transcribe}")


def test_live_voice_ticket_is_single_use_and_socket_specific(webapp):
    client = webapp.client
    url = "ws://localhost/api/audio/voice-live-stream"
    _refused(client, f"{url}?ticket={_mint(client, 'transcribe-stream')}")
    _refused(client, f"ws://localhost{_SPEAK}?ticket={_mint(client, 'voice-live-stream')}")
    ticket = _mint(client, "voice-live-stream")
    with client.websocket_connect(f"{url}?ticket={ticket}") as ws:
        ws.send_json({"engine": "plugin:missing"})
        assert ws.receive()["code"] == 1011
    _refused(client, f"{url}?ticket={ticket}")


def test_a_voice_stream_refuses_a_ticket_minted_for_another_socket(webapp, voice):
    """The chat socket's ticket, the host terminal's and the other voice stream's open neither voice
    stream; a voice stream's ticket opens no chat socket and no host shell."""
    client, host = webapp.client, webapp.host
    for url, other in ((_SPEAK, "transcribe-stream"), (_TRANSCRIBE, "speak-stream")):
        for ticket in (_mint(client, "gateway"), _mint(client, "host-terminal"), _mint(client, other)):
            _refused(client, f"ws://localhost{url}?ticket={ticket}")
    _refused(client, f"ws://localhost/api/ws?ticket={_mint(client, 'speak-stream')}")
    protocols = ["hermes-gateway-v1", f"hermes-gateway-ticket.{_mint(client, 'transcribe-stream')}"]
    _refused(client, "ws://localhost/api/ws?native_dial=browser", subprotocols=protocols)
    with TestClient(host) as shells:
        _refused(shells, f"ws://localhost/api/host-terminal?ticket={_mint(client, 'speak-stream')}")
    assert webapp.shells == []


def test_voice_tickets_minted_before_the_session_token_changed_open_nothing(webapp, voice, monkeypatch):
    server, client = webapp.server, webapp.client
    speak, transcribe = _mint(client, "speak-stream"), _mint(client, "transcribe-stream")
    monkeypatch.setattr(server, "_SESSION_TOKEN", "b" * 43)
    _refused(client, f"ws://localhost{_SPEAK}?ticket={speak}")
    _refused(client, f"ws://localhost{_TRANSCRIBE}?ticket={transcribe}")


def test_socket_tickets_are_minted_only_for_the_webapps_sockets_on_the_webapp(webapp, monkeypatch):
    """One route mints every socket ticket; it knows only the Webapp's four sockets, and the
    standalone dashboard and ``hermes serve`` mint none of them but ``serve``'s host terminal
    (``test_serve_host_terminal``)."""
    server, client = webapp.server, webapp.client
    for socket in ("display", "events", "speak", ""):
        response = client.post("/api/webapp/socket-ticket", params={"socket": socket}, headers=_SESSION)
        assert response.status_code == 400, socket
    for surface in ("dashboard", "serve"):
        monkeypatch.setattr(server.app.state, "ui_surface", surface)
        sockets = ("gateway", "speak-stream", "transcribe-stream") + (("host-terminal",) if surface == "dashboard" else ())
        for socket in sockets:
            response = client.post("/api/webapp/socket-ticket", params={"socket": socket}, headers=_SESSION)
            assert response.status_code == 404, (surface, socket)


def test_a_native_clients_unnamed_ticket_still_opens_a_voice_stream(webapp, voice):
    """A ticket named for no socket, as ``/api/auth/ws-ticket`` mints for native Desktop, opens a
    voice stream as it did before the streams had names."""
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket

    client = webapp.client
    _speaks(client, f"ws://localhost{_SPEAK}?ticket={mint_ticket(user_id='native', provider='stub')}")
    _transcribes(client, f"ws://localhost{_TRANSCRIBE}?ticket={mint_ticket(user_id='native', provider='stub')}")


def test_a_signed_in_browser_opens_its_voice_streams_with_their_own_tickets(webapp, voice, monkeypatch):
    """Wildcard host: the sign-in cookie mints each voice stream's ticket; the chat socket's does not
    open one."""
    from hermes_cli.dashboard_auth import clear_providers, register_provider
    from hermes_cli.dashboard_auth.ws_tickets import _reset_for_tests
    from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider
    from tests.hermes_cli.test_dashboard_auth_ws_auth import _logged_in

    server = webapp.server
    _reset_for_tests()
    clear_providers()
    register_provider(StubAuthProvider())
    monkeypatch.setattr(server.app.state, "bound_host", "fly-app.fly.dev")
    monkeypatch.setattr(server.app.state, "bound_port", 443, raising=False)
    monkeypatch.setattr(server.app.state, "auth_required", True)
    try:
        anonymous = TestClient(server.app, base_url="https://fly-app.fly.dev")
        assert anonymous.post("/api/webapp/socket-ticket", params={"socket": "speak-stream"},
                              follow_redirects=False).status_code in (302, 401)
        gated = TestClient(server.app, base_url="https://fly-app.fly.dev")
        _logged_in(gated)
        _speaks(gated, f"wss://fly-app.fly.dev{_SPEAK}?ticket={_mint(gated, 'speak-stream', headers={})}")
        _transcribes(
            gated, f"wss://fly-app.fly.dev{_TRANSCRIBE}?ticket={_mint(gated, 'transcribe-stream', headers={})}")
        _refused(gated, f"wss://fly-app.fly.dev{_SPEAK}?ticket={_mint(gated, 'gateway', headers={})}")
    finally:
        clear_providers()
        _reset_for_tests()


def test_a_wake_burst_mints_every_ticket_in_one_request(webapp):
    """A reconnect burst dials one socket per session (N up to 9 measured in #165247). The batch mints
    them all in ONE POST, and each ticket is still a real single-use ticket for its own socket."""
    from hermes_cli.dashboard_auth.ws_tickets import TicketInvalid, consume_ticket

    response = webapp.client.post("/api/webapp/socket-ticket", headers=_SESSION,
                                  json={"sockets": ["gateway", "gateway", "host-terminal"]})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert set(body) == {"tickets", "ttl_seconds"}
    tickets = body["tickets"]
    assert [entry["socket"] for entry in tickets] == ["gateway", "gateway", "host-terminal"]
    assert all(set(entry) == {"socket", "ticket", "ttl_seconds"} and 0 < entry["ttl_seconds"] <= 60
               for entry in tickets)
    assert len({entry["ticket"] for entry in tickets}) == 3
    # Batching the round trip did not batch the grant: each is one-use and bound to its own socket.
    assert consume_ticket(tickets[0]["ticket"])["socket"] == "gateway"
    with pytest.raises(TicketInvalid):
        consume_ticket(tickets[0]["ticket"])
    assert consume_ticket(tickets[2]["ticket"])["socket"] == "host-terminal"


def test_a_batched_terminal_ticket_still_opens_one_host_shell_once(webapp):
    tickets = webapp.client.post("/api/webapp/socket-ticket", headers=_SESSION,
                                 json={"sockets": ["host-terminal"]}).json()["tickets"]
    with TestClient(webapp.host) as shells:
        with shells.websocket_connect(f"ws://localhost/api/host-terminal?ticket={tickets[0]['ticket']}") as ws:
            assert metadata(ws)["terminalId"]
        _refused(shells, f"ws://localhost/api/host-terminal?ticket={tickets[0]['ticket']}")
    assert len(webapp.shells) == 1


def test_a_batch_mints_n_tickets_of_one_socket_with_count(webapp):
    body = webapp.client.post("/api/webapp/socket-ticket", headers=_SESSION,
                              json={"socket": "gateway", "count": 4}).json()
    assert [entry["socket"] for entry in body["tickets"]] == ["gateway"] * 4
    assert len({entry["ticket"] for entry in body["tickets"]}) == 4


@pytest.mark.parametrize(("body", "status"), [
    ({"sockets": []}, 400),
    ({"sockets": ["nope"]}, 400),
    ({"sockets": ["gateway", 7]}, 400),
    ({"socket": "gateway", "count": 0}, 400),
    ({"socket": "gateway", "count": "3"}, 400),
    ({"socket": "gateway", "count": True}, 400),
    ({"socket": "nope", "count": 2}, 400),
    ({"sockets": ["gateway"] * 65}, 429),
    ({"sockets": "gateway"}, 400),
    ({"sockets": ["gateway"], "count": 2}, 400),
    ([], 400),
])
def test_a_batch_a_client_cannot_read_is_refused(webapp, body, status):
    response = webapp.client.post("/api/webapp/socket-ticket", headers=_SESSION, json=body)
    assert response.status_code == status, (body, response.status_code, response.text)


def test_a_batch_body_that_is_not_json_is_refused(webapp):
    response = webapp.client.post("/api/webapp/socket-ticket", headers={**_SESSION, "Content-Type": "application/json"},
                                  content=b"{not json")
    assert response.status_code == 400, response.text


def test_an_oversized_count_is_refused_before_a_list_of_that_size_exists(webapp):
    """The cap is read off the NUMBER in the request, never off a list built from it.

    * ``2 ** 100`` first: not an index CPython can hold, so an implementation that builds the list
      before the check answers OverflowError, never 429.
    * ``10 ** 9``: would cost the serving process gigabytes if built before the cap.
    * ``MAX_BATCH_TICKETS + 1``: the boundary, through the ``count`` form.
    """
    from hermes_cli.web_session_sockets import MAX_BATCH_TICKETS

    for count in (2 ** 100, 10 ** 9, MAX_BATCH_TICKETS + 1):
        response = webapp.client.post("/api/webapp/socket-ticket", headers=_SESSION,
                                      json={"socket": "gateway", "count": count})
        assert response.status_code == 429, (count, response.status_code, response.text)


def test_an_oversized_batch_body_is_refused_with_413_without_minting(webapp, monkeypatch):
    """A batch POST past the 8 KiB body cap answers 413 and mints nothing, checking Content-Length
    first and stopping a streamed body before buffering past the cap; a 64-entry batch still works."""
    import asyncio

    from hermes_cli.web_routers import webapp as webapp_router
    from hermes_cli.web_session_sockets import MAX_BATCH_TICKETS

    minted = []
    real_mint = webapp_router.mint_socket_ticket

    def tracked_mint(*args, **kwargs):
        ticket = real_mint(*args, **kwargs)
        minted.append(ticket)
        return ticket

    monkeypatch.setattr(webapp_router, "mint_socket_ticket", tracked_mint)

    # Content-Length over the cap: refused with 413 and mints nothing.
    oversized = webapp.client.post("/api/webapp/socket-ticket", headers=_SESSION,
                                   json={"sockets": ["gateway"], "pad": "x" * (9 * 1024)})
    assert oversized.status_code == 413, (oversized.status_code, oversized.text)
    assert minted == []

    async def probe_asgi(headers, receive):
        sent = []

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
                 "scheme": "http", "path": "/api/webapp/socket-ticket", "raw_path": b"/api/webapp/socket-ticket",
                 "query_string": b"", "headers": headers, "client": ("127.0.0.1", 1234), "server": ("localhost", 80)}
        await webapp.server.app(scope, receive, send)
        return sent[0]["status"]

    base_headers = [(b"host", b"localhost"), (b"x-hermes-session-token", _TOKEN.encode()),
                    (b"content-type", b"application/json")]

    # Declared Content-Length past the cap is refused before reading a single chunk from the stream.
    declared_reads = 0

    async def should_not_read():
        nonlocal declared_reads
        declared_reads += 1
        return {"type": "http.request", "body": b"x" * 4096, "more_body": False}

    declared_status = asyncio.run(probe_asgi([*base_headers, (b"content-length", b"100000")], should_not_read))
    assert declared_status == 413
    assert declared_reads == 0
    assert minted == []

    # Chunked/streamed body without Content-Length stops reading as soon as it crosses the cap.
    stream_reads = 0

    async def chunked_receive():
        nonlocal stream_reads
        stream_reads += 1
        return {"type": "http.request", "body": b"x" * 4096, "more_body": True}

    stream_status = asyncio.run(probe_asgi(base_headers, chunked_receive))
    assert stream_status == 413
    assert stream_reads <= 4, stream_reads
    assert minted == []

    # A full 64-entry batch stays well within the cap and still mints all 64 unique tickets.
    full = webapp.client.post("/api/webapp/socket-ticket", headers=_SESSION,
                              json={"sockets": ["gateway"] * MAX_BATCH_TICKETS})
    assert full.status_code == 200, full.text
    tickets = full.json()["tickets"]
    assert len(tickets) == MAX_BATCH_TICKETS
    assert len({entry["ticket"] for entry in tickets}) == MAX_BATCH_TICKETS
    assert len(minted) == MAX_BATCH_TICKETS


def test_shared_batch_parser_is_the_single_owner_for_route_and_drain_gate(webapp):
    """The route and the restart-wait drain gate share one pure parser and one body cap in
    ``web_session_sockets``, agreeing on every form, default, type check, and boundary."""
    from gateway import drain_control
    from hermes_cli.web_session_sockets import (
        BatchTicketParseError,
        MAX_BATCH_TICKET_BODY_BYTES,
        MAX_BATCH_TICKETS,
        parse_socket_ticket_batch,
    )

    assert not hasattr(drain_control, "_is_gateway_only_ticket_batch")
    assert not hasattr(drain_control, "RESTART_WAIT_SOCKET_TICKET_BODY_MAX")

    assert parse_socket_ticket_batch(b"", "gateway") is None
    assert parse_socket_ticket_batch(json.dumps({"sockets": ["gateway", "host-terminal"]}).encode()) == [
        "gateway", "host-terminal"]
    assert parse_socket_ticket_batch(json.dumps({"count": 2}).encode(), "gateway") == ["gateway", "gateway"]
    assert parse_socket_ticket_batch(json.dumps({"socket": "", "count": 2}).encode(), "gateway") == [
        "gateway", "gateway"]

    # Exact body-size boundary: at the cap succeeds, one byte past raises 413.
    base = b'{"sockets":["gateway"]}'
    padded_ok = base + b" " * (MAX_BATCH_TICKET_BODY_BYTES - len(base))
    assert parse_socket_ticket_batch(padded_ok) == ["gateway"]
    with pytest.raises(BatchTicketParseError) as too_big:
        parse_socket_ticket_batch(padded_ok + b" ")
    assert too_big.value.status_code == 413

    for raw, expected_status in [
        (b"{not json", 400),
        (b"[]", 400),
        (json.dumps({"sockets": ["gateway"], "count": 2}).encode(), 400),
        (json.dumps({"socket": "gateway", "count": True}).encode(), 400),
        (json.dumps({"socket": False, "count": 2}).encode(), 400),
        (json.dumps({"sockets": []}).encode(), 400),
        (json.dumps({"socket": "gateway", "count": MAX_BATCH_TICKETS + 1}).encode(), 429),
        (json.dumps({"sockets": ["gateway"] * (MAX_BATCH_TICKETS + 1)}).encode(), 429),
    ]:
        with pytest.raises(BatchTicketParseError) as err:
            parse_socket_ticket_batch(raw, "gateway")
        assert err.value.status_code == expected_status, (raw, err.value)

    # Non-string falsy socket is rejected by both the route and the drain gate rather than defaulting.
    bad_socket = webapp.client.post("/api/webapp/socket-ticket", params={"socket": "gateway"},
                                    headers=_SESSION, json={"socket": False, "count": 2})
    assert bad_socket.status_code == 400, bad_socket.text
    runner = SimpleNamespace(_draining=True, _running=True,
                             session_runtime_descriptor={"state": "draining", "drain_reason": "restart_wait"})
    assert drain_control.restart_wait_socket_ticket(
        runner, "POST", "/api/webapp/socket-ticket", "socket=gateway",
        body=json.dumps({"socket": False, "count": 2}).encode()) is False
    assert drain_control.restart_wait_socket_ticket(
        runner, "POST", "/api/webapp/socket-ticket", "", body=padded_ok) is True
    assert drain_control.restart_wait_socket_ticket(
        runner, "POST", "/api/webapp/socket-ticket", "", body=padded_ok + b" ") is False


@pytest.mark.parametrize("params", [{"plugin": "example"}, {"connection_id": "conn-1"},
                                    {"socket": "relay", "plugin": "example", "connection_id": "conn-1"}])
def test_a_batch_never_carries_a_plugin_or_connection_scope(webapp, params):
    """Plugin and relayed-plugin tickets bind one plugin and one saved connection each; a batch
    names neither per entry, so a scoped batch is refused instead of minting unscoped tickets."""
    response = webapp.client.post("/api/webapp/socket-ticket", params=params, headers=_SESSION,
                                  json={"sockets": ["gateway"]})
    assert response.status_code == 400, response.text


def test_a_batched_plugin_socket_keeps_the_plugin_id_check(webapp):
    """A ``plugin`` ticket without a valid plugin id is refused in a batch exactly as alone."""
    single = webapp.client.post("/api/webapp/socket-ticket", params={"socket": "plugin"}, headers=_SESSION)
    batch = webapp.client.post("/api/webapp/socket-ticket", headers=_SESSION, json={"sockets": ["plugin"]})
    assert (single.status_code, batch.status_code) == (400, 400), (single.text, batch.text)


def test_a_batch_is_still_authenticated_before_anything_is_minted(webapp):
    assert webapp.client.post("/api/webapp/socket-ticket", json={"sockets": ["gateway"]}).status_code == 401


@pytest.mark.parametrize("content", [None, b"{}", b" { }\n"])
def test_a_bodyless_post_keeps_the_single_ticket_answer(webapp, content):
    """A pre-batch client may post ``{}`` where others post nothing; both get the single ticket."""
    response = webapp.client.post("/api/webapp/socket-ticket", params={"socket": "gateway"},
                                  headers=_SESSION, content=content)
    assert response.status_code == 200, response.text
    assert set(response.json()) == {"ticket", "ttl_seconds"}
