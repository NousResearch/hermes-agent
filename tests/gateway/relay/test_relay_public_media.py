"""An inbound relay attachment that is not a connector re-host is fetched from public addresses only.

Everything runs on loopback: an "internal" server that must never be asked, and a stand-in forward
proxy that answers for the public hosts itself.
"""

from __future__ import annotations

import http.server
import os
import socket
import threading
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.profile_routing import ProfileRoute
from gateway.relay.adapter import RelayAdapter
from gateway.relay.adapter_inbound_media import localize_inbound_media
from gateway.relay.descriptor import CapabilityDescriptor
from gateway.relay.media import MediaAddressRefused, RelayMediaClient
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from utils import url_safety

PNG = b"\x89PNG-body"
NOTE = "[The user sent an attachment (file) that could not be retrieved.]"
_PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy")


class _Handler(http.server.BaseHTTPRequestHandler):
    """Serves ``server.routes[path] = (status, headers, body)``; any other path is a small PNG."""

    def do_GET(self):
        self.server.seen.append((self.path, dict(self.headers)))
        status, headers, body = self.server.routes.get(self.path, (200, {"Content-Type": "image/png"}, PNG))
        self.send_response(status)
        for name, value in {"Content-Length": str(len(body)), **headers}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _serve():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.seen, server.routes = [], {}
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def internal(monkeypatch):
    for name in _PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
    server = _serve()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def proxy(monkeypatch, internal, public_dns):
    server = _serve()
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{server.server_port}")
    yield server
    server.shutdown()
    server.server_close()


def _client() -> RelayMediaClient:
    return RelayMediaClient("https://conn.example", "gw1", "sec")


@pytest.mark.asyncio
async def test_an_internal_address_is_never_asked(internal):
    assert await _client().download(f"http://127.0.0.1:{internal.server_port}/x.png") is None
    assert internal.seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [True, False])
async def test_the_opt_out_is_the_callers_own_profile(internal, tmp_path, allowed):
    """``security.allow_private_urls`` is read on the download's worker thread, in the caller's scope."""
    (tmp_path / "config.yaml").write_text(f"security:\n  allow_private_urls: {str(allowed).lower()}\n")
    token = set_hermes_home_override(str(tmp_path))
    try:
        path = await _client().download(f"http://127.0.0.1:{internal.server_port}/x.png")
    finally:
        reset_hermes_home_override(token)
    assert bool(path) is allowed and len(internal.seen) == int(allowed)
    if path:
        Path(path).unlink()


@pytest.mark.asyncio
async def test_an_internal_address_is_not_handed_to_a_proxy_either(proxy):
    assert await _client().download("http://127.0.0.2:9/x.png") is None
    assert proxy.seen == []


@pytest.mark.asyncio
async def test_the_address_is_checked_again_when_the_connection_opens(internal, monkeypatch):
    answers = iter(["93.184.216.34"])  # the first lookup is public, every later one is not

    def resolve(hostname, port=None, *_args, **_kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (next(answers, "127.0.0.1"), port or 0))]

    monkeypatch.setattr(url_safety, "_getaddrinfo", resolve)
    monkeypatch.setattr(socket, "getaddrinfo", resolve)  # what a client without the guard would dial
    assert await _client().download(f"http://cdn.example:{internal.server_port}/x.png") is None
    assert next(answers, None) is None  # the first check did pass
    assert internal.seen == []


@pytest.mark.asyncio
async def test_a_redirect_to_an_internal_address_is_not_followed(internal, proxy):
    target = f"http://127.0.0.1:{internal.server_port}/internal"
    proxy.routes["http://cdn.example/a.png"] = (302, {"Location": target}, b"")
    assert await _client().download("http://cdn.example/a.png") is None
    assert internal.seen == []
    assert [path for path, _headers in proxy.seen] == ["http://cdn.example/a.png"]


@pytest.mark.asyncio
async def test_a_public_url_is_still_downloaded_through_a_public_redirect(proxy):
    proxy.routes["http://cdn.example/a"] = (302, {"Location": "http://cdn2.example/b"}, b"")
    proxy.routes["http://cdn2.example/b"] = (
        200, {"Content-Type": "image/png", "Content-Disposition": 'attachment; filename="cat.png"'}, PNG)
    path, name = await _client().download_with_name("http://cdn.example/a")
    try:
        assert (Path(path).read_bytes(), Path(path).suffix, name) == (PNG, ".png", "cat.png")
    finally:
        Path(path).unlink()
    assert len(proxy.seen) == 2
    for _path, headers in proxy.seen:
        assert "Authorization" not in headers and headers["User-Agent"].startswith("HermesAgent-Relay/")


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    (404, {}, b"gone"),
    (200, {"Content-Length": "999"}, PNG),  # cut short
    (200, {"Content-Length": "x"}, PNG),
], ids=["not-found", "short", "bad-length"])
async def test_a_failed_public_download_is_no_attachment(proxy, reply):
    proxy.routes["http://cdn.example/a.png"] = reply
    assert await _client().download("http://cdn.example/a.png") is None


@pytest.mark.asyncio
async def test_a_public_body_over_the_cap_without_a_length_is_refused(proxy, monkeypatch):
    monkeypatch.setattr("gateway.relay.media.MEDIA_MAX_BYTES", 4)
    monkeypatch.setattr(_Handler, "do_GET", lambda self: (
        self.send_response(200), self.end_headers(), self.wfile.write(PNG)))
    assert await _client().download("http://cdn.example/a.png") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("with_client", [True, False])
@pytest.mark.parametrize("form", ["path", "file-url"])
async def test_the_wire_cannot_name_a_file_on_this_host(tmp_path, with_client, form):
    local = tmp_path / "notes.txt"
    local.write_text("host file")
    event = MessageEvent(text="look", media_urls=[str(local) if form == "path" else local.as_uri()],
                         media_types=["text/plain"])
    await localize_inbound_media(event, lambda: _client() if with_client else None)
    assert event.media_urls == [] and event.text == f"look\n{NOTE}"


def _event(*urls, **source):
    return MessageEvent(text="look", media_urls=list(urls), media_types=["image/png"] * len(urls),
                        source=SessionSource(platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", **source))


async def _localized(*urls, client=True) -> MessageEvent:
    event = _event(*urls)
    await localize_inbound_media(event, lambda: _client() if client else None)
    return event


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["address", "redirect", "dialed-address"])
async def test_a_refused_url_leaves_the_turn_with_a_note(request, monkeypatch, refusal):
    server = request.getfixturevalue("proxy" if refusal == "redirect" else "internal")
    url = f"http://127.0.0.1:{server.server_port}/x.png"
    if refusal == "redirect":
        url = "http://cdn.example/a.png"
        server.routes[url] = (302, {"Location": "http://127.0.0.1:9/internal"}, b"")
    elif refusal == "dialed-address":
        url = f"http://cdn.example:{server.server_port}/x.png"
        answers = iter(["93.184.216.34"])
        monkeypatch.setattr(url_safety, "_getaddrinfo", lambda _host, port=None: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (next(answers, "127.0.0.1"), port or 0))])
    event = await _localized(url)
    assert (event.media_urls, event.media_types, event.text) == ([], [], f"look\n{NOTE}")


@pytest.mark.asyncio
async def test_a_public_url_that_merely_failed_stays_in_the_turn(proxy):
    proxy.routes["http://cdn.example/a.png"] = (404, {}, b"gone")
    event = await _localized("http://cdn.example/a.png")
    assert (event.media_urls, event.text) == (["http://cdn.example/a.png"], "look")


@pytest.mark.asyncio
@pytest.mark.parametrize("client", [True, False])
async def test_a_name_dns_does_not_answer_for_is_a_failure_not_a_refusal(internal, monkeypatch, client):
    """A host whose resolver is down; an address literal needs no DNS, so it stays refused."""
    def down(_host, _port=None):
        raise socket.gaierror("no DNS")

    monkeypatch.setattr(url_safety, "_getaddrinfo", down)
    event = await _localized("https://cdn.example/a.png", "http://10.0.0.1/b.png", client=client)
    assert (event.media_urls, event.text) == (["https://cdn.example/a.png"], f"look\n{NOTE}")


@pytest.mark.asyncio
async def test_a_lookup_that_fails_only_at_connect_is_a_failure_too(internal, monkeypatch):
    answers = iter(["93.184.216.34"])

    def resolve(_host, port=None):
        if address := next(answers, None):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port or 0))]
        raise socket.gaierror("no DNS")

    monkeypatch.setattr(url_safety, "_getaddrinfo", resolve)
    event = await _localized("http://cdn.example/a.png")
    assert (event.media_urls, event.text) == (["http://cdn.example/a.png"], "look")


@contextmanager
def _socks_proxy(body: bytes, *, greeting: bytes = b"\x05\x00"):
    """A SOCKS5 server that answers the tunnelled request itself; yields ``(port, hosts asked for)``.
    Another *greeting* is all it says: a port where something else listens."""
    listener, hosts = socket.create_server(("127.0.0.1", 0)), []

    def serve():
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with conn, conn.makefile("rb") as stream:
                stream.read(stream.read(2)[1])  # version, method count, methods
                conn.sendall(greeting)
                if greeting != b"\x05\x00":
                    continue
                kind = stream.read(4)[3]
                hosts.append(stream.read(stream.read(1)[0] if kind == 3 else 4))
                stream.read(2)
                conn.sendall(b"\x05\x00\x00\x01" + bytes(6))
                while stream.readline().strip():
                    pass
                conn.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: %d\r\n\r\n" % len(body) + body)

    threading.Thread(target=serve, daemon=True).start()
    try:
        yield listener.getsockname()[1], hosts
    finally:
        listener.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["socks", "socks5"])
async def test_every_proxy_spelling_hermes_accepts_carries_the_download(internal, public_dns, monkeypatch, scheme):
    monkeypatch.setenv("NO_PROXY", "localhost,[::1]")
    rehost = f"http://127.0.0.1:{internal.server_port}/relay/media/m1"
    client = RelayMediaClient(f"http://127.0.0.1:{internal.server_port}", "gw1", "sec")
    with _socks_proxy(PNG) as (port, hosts):
        monkeypatch.setenv("ALL_PROXY", f"{scheme}://127.0.0.1:{port}")
        before = dict(os.environ)
        event = _event("http://cdn.example/a.png", rehost, "http://cdn.example/a.png")
        await localize_inbound_media(event, lambda: client)
        assert dict(os.environ) == before  # urllib, which fetches the re-hosts, needs the brackets
    assert hosts == [b"cdn.example"] * 2 and [path for path, _headers in internal.seen] == ["/relay/media/m1"]
    for path in event.media_urls:
        assert Path(path).read_bytes() == PNG
        Path(path).unlink()


@pytest.mark.asyncio
@pytest.mark.parametrize("excluded", ["*", "127.0.0.1", "127.0.0.1,[::1]"])
async def test_a_host_excluded_from_the_proxy_is_dialed_directly(internal, proxy, monkeypatch, excluded):
    monkeypatch.setattr(url_safety, "_global_allow_private_urls", lambda: True)
    monkeypatch.setenv("NO_PROXY", excluded)
    path = await _client().download(f"http://127.0.0.1:{internal.server_port}/x.png")
    Path(path).unlink()
    assert len(internal.seen) == 1 and proxy.seen == []


@pytest.mark.asyncio
async def test_a_proxy_that_does_not_speak_socks_is_a_failed_download(internal, public_dns, monkeypatch, tmp_path):
    with _socks_proxy(PNG, greeting=b"HTTP/1.1 400 Bad Request\r\n\r\n") as (port, _hosts):
        monkeypatch.setenv("ALL_PROXY", f"socks5://127.0.0.1:{port}")
        assert await _client().download("http://cdn.example/a.png") is None
        event = await _localized("http://cdn.example/a.png", str(tmp_path), "http://169.254.169.254/latest/meta-data/")
    assert (event.media_urls, event.text) == (["http://cdn.example/a.png"], f"look\n{NOTE}\n{NOTE}")


@pytest.mark.asyncio
@pytest.mark.parametrize("client", [True, False])
async def test_an_unexpected_error_costs_only_its_own_attachment(proxy, monkeypatch, tmp_path, caplog, client):
    def check(url, **_limits):
        if "bad" in url:
            raise RuntimeError(url)
        return url_safety.UrlVerdict.SAFE

    monkeypatch.setattr("gateway.relay.media.check_url", check)
    monkeypatch.setattr(url_safety, "check_url", check)
    proxy.routes["http://cdn.example/a.png"] = (404, {}, b"gone")
    event = await _localized("http://bad.example/?sig=s3cret", str(tmp_path), "http://cdn.example/a.png", client=client)
    assert (event.media_urls, event.text) == (["http://cdn.example/a.png"], f"look\n{NOTE}\n{NOTE}")
    assert "RuntimeError" in caplog.text and "s3cret" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("name, value", [
    ("ALL_PROXY", "socks4://user:hunter2@127.0.0.1:1"),
    ("ALL_PROXY", "http://user:hunter2@127.0.0.1:port"),
    ("HTTPS_PROXY", "socks4://user:hunter2@127.0.0.1:1"),
    ("NO_PROXY", "bücher.de"),
    ("NO_PROXY", "other.example:*"),
    ("NO_PROXY", "http://xn--a"),
    ("NO_PROXY", "https://xn--zz.example"),
])
async def test_a_proxy_setting_for_other_downloads_does_not_stop_this_one(proxy, monkeypatch, caplog, name, value):
    caplog.set_level("DEBUG")
    monkeypatch.setenv(name, value)
    path = await _client().download("http://cdn.example/a.png")
    assert path and [seen for seen, _headers in proxy.seen] == ["http://cdn.example/a.png"]
    Path(path).unlink()
    assert "hunter2" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("env, fetched", [
    ({"ALL_PROXY": "socks4://127.0.0.1:1"}, True),  # urllib ignores ALL_PROXY
    ({"HTTP_PROXY": "socks4://127.0.0.1:1", "NO_PROXY": "127.0.0.1"}, True),
    ({"HTTP_PROXY": "socks4://127.0.0.1:1"}, False),  # its own proxy: failing beats going around it
], ids=["all", "excluded", "own"])
async def test_an_unusable_proxy_is_only_passed_by_where_it_does_not_apply(internal, monkeypatch, env, fetched):
    monkeypatch.setattr(url_safety, "_global_allow_private_urls", lambda: True)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    path = await _client().download(f"http://127.0.0.1:{internal.server_port}/x.png")
    assert bool(path) is fetched and len(internal.seen) == int(fetched)
    if path:
        Path(path).unlink()


@pytest.mark.asyncio
@pytest.mark.parametrize("host", ["bücher.example", "xn--bcher-kva.example"])
async def test_a_unicode_name_can_be_excluded_from_the_proxy(internal, proxy, monkeypatch, host):
    monkeypatch.setattr(url_safety, "_global_allow_private_urls", lambda: True)
    monkeypatch.setattr(url_safety, "_getaddrinfo", lambda _host, port=None: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port or 0))])
    monkeypatch.setenv("NO_PROXY", "bücher.example")
    path = await _client().download(f"http://{host}:{internal.server_port}/x.png")
    assert path and len(internal.seen) == 1 and proxy.seen == []
    Path(path).unlink()


@pytest.fixture
def multiplexed(tmp_path, monkeypatch, internal):
    """``build(primary, work)``: a relay adapter of a gateway serving both profiles, each with its own
    ``allow_private_urls``. Only the primary has relay credentials; chat ``routed`` is routed to ``work``."""
    root, work = tmp_path / ".hermes", tmp_path / ".hermes" / "profiles" / "work"
    work.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("gateway.run._hermes_home", root)
    monkeypatch.setattr(url_safety, "_allow_private_resolved", False)

    def build(primary: bool, routed: bool) -> RelayAdapter:
        (root / "config.yaml").write_text(
            f"security: {{allow_private_urls: {str(primary).lower()}}}\n"
            f"gateway: {{relay_url: 'ws://127.0.0.1:{internal.server_port}/relay', relay_id: gw1, relay_secret: sec}}\n")
        (work / "config.yaml").write_text(f"security: {{allow_private_urls: {str(routed).lower()}}}\n")
        config = GatewayConfig(sessions_dir=tmp_path / "sessions")
        config.multiplex_profiles = True
        config._runtime_profile_homes = (("default", root), ("work", work))
        config.profile_routes = [ProfileRoute(name="r", platform="telegram", profile="work", chat_id="routed")]
        adapter = RelayAdapter(PlatformConfig(enabled=True),
                               CapabilityDescriptor(1, "telegram", "F", 4096, False, True, False, "plain", "chars"))
        adapter.gateway_runner = GatewayRunner(config)
        adapter.gateway_runner.adapters[Platform.RELAY] = adapter
        return adapter

    return build


async def _arrive(adapter, monkeypatch, *urls, chat_id="c1", profile=None) -> MessageEvent:
    """The event as the adapter hands it on from the socket reader."""
    seen = []

    async def handle_message(event):
        seen.append(event)

    monkeypatch.setattr(adapter, "handle_message", handle_message)
    event = _event(*urls)
    event.source.chat_id, event.source.profile = chat_id, profile
    await adapter._on_inbound(event)
    assert seen == [event]
    return event


@pytest.mark.asyncio
@pytest.mark.parametrize("target", [{"profile": "work"}, {"chat_id": "routed"}], ids=["stamped", "route"])
@pytest.mark.parametrize("routed", [True, False])
async def test_the_opt_out_is_the_routed_profiles(internal, multiplexed, monkeypatch, routed, target):
    adapter = multiplexed(not routed, routed)
    url, rehost = (f"http://127.0.0.1:{internal.server_port}{path}" for path in ("/x.png", "/relay/media/m1"))
    event = await _arrive(adapter, monkeypatch, url, rehost, **target)  # the first media message: client not built yet
    fetched = ["/x.png"] * routed + ["/relay/media/m1"]
    assert [path for path, _headers in internal.seen] == fetched
    assert [Path(path).read_bytes() for path in event.media_urls] == [PNG] * len(fetched)
    own = await _arrive(adapter, monkeypatch, url)  # and the primary's own chat keeps the primary's setting
    assert len(internal.seen) == len(fetched) + (not routed)
    for path in event.media_urls + own.media_urls:
        Path(path).unlink()


@pytest.mark.asyncio
async def test_a_profile_this_gateway_does_not_serve_fetches_nothing(internal, multiplexed, monkeypatch):
    adapter = multiplexed(True, True)
    urls = [f"http://127.0.0.1:{internal.server_port}{path}" for path in ("/x.png", "/relay/media/m1")]
    event = await _arrive(adapter, monkeypatch, *urls, profile="ghost")
    assert internal.seen == [] and event.media_urls == [] and event.text == f"look\n{NOTE}\n{NOTE}"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [OSError, ConfigBackendUnavailable], ids=["unreadable", "backend-down"])
async def test_a_profile_that_cannot_be_read_costs_only_its_opt_out(internal, proxy, multiplexed, monkeypatch, failure):
    """Admission may bind the profile a moment later, so what needs no setting of it is still fetched."""
    adapter = multiplexed(True, True)

    async def prepare(_home):
        raise failure("down")

    monkeypatch.setattr("gateway.profile_scope_prefetch.prepare_profile_scope", prepare)
    private, rehost = (f"http://127.0.0.1:{internal.server_port}{path}" for path in ("/x.png", "/relay/media/m1"))
    event = await _arrive(adapter, monkeypatch, private, rehost, "http://cdn.example/a.png", profile="work")
    assert [path for path, _headers in internal.seen] == ["/relay/media/m1"]
    assert [Path(path).read_bytes() for path in event.media_urls] == [PNG, PNG] and event.text == f"look\n{NOTE}"
    for path in event.media_urls:
        Path(path).unlink()


@pytest.mark.asyncio
async def test_an_error_leaving_the_profile_keeps_what_was_downloaded(internal, multiplexed, monkeypatch):
    adapter = multiplexed(False, False)

    @asynccontextmanager
    async def scope(_source):
        yield
        raise OSError("teardown")

    monkeypatch.setattr(adapter.gateway_runner, "_async_profile_scope_for_source", scope)
    event = await _arrive(adapter, monkeypatch, f"http://127.0.0.1:{internal.server_port}/relay/media/m1")
    assert [Path(path).read_bytes() for path in event.media_urls] == [PNG] and event.text == "look"
    assert len(internal.seen) == 1
    Path(event.media_urls[0]).unlink()


@pytest.mark.asyncio
@pytest.mark.parametrize("client", [True, False])
async def test_an_opt_out_that_cannot_be_read_counts_as_off(internal, proxy, monkeypatch, client):
    """``ConfigBackendUnavailable`` is a ``SystemExit``: past the socket reader it would end the gateway."""
    def down():
        raise ConfigBackendUnavailable("down")

    for setting in ("_global_allow_private_urls", "_global_fake_ip_ranges"):
        monkeypatch.setattr(url_safety, setting, down)
    event = await _localized("http://cdn.example/a.png", f"http://127.0.0.1:{internal.server_port}/x.png", client=client)
    assert internal.seen == [] and len(event.media_urls) == 1 and event.text == f"look\n{NOTE}"
    if client:
        assert Path(event.media_urls[0]).read_bytes() == PNG
        Path(event.media_urls[0]).unlink()


@pytest.mark.asyncio
async def test_public_only_follows_a_public_redirect_when_no_setting_can_be_read(proxy, monkeypatch):
    def down():
        raise ConfigBackendUnavailable("down")

    for setting in ("_global_allow_private_urls", "_global_fake_ip_ranges"):
        monkeypatch.setattr(url_safety, setting, down)
    proxy.routes["http://cdn.example/a.png"] = (302, {"Location": "http://cdn.example/b.png"}, b"")
    path, _name = await _client().download_with_name("http://cdn.example/a.png", public_only=True)
    assert Path(path).read_bytes() == PNG
    Path(path).unlink()


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["address", "redirect", "dialed-address"])
async def test_public_only_ignores_the_opt_out_at_every_check(request, internal, monkeypatch, refusal):
    monkeypatch.setattr(url_safety, "_global_allow_private_urls", lambda: True)
    url = target = f"http://127.0.0.1:{internal.server_port}/x.png"
    if refusal == "redirect":
        url = "http://cdn.example/a.png"
        request.getfixturevalue("proxy").routes[url] = (302, {"Location": target}, b"")
    elif refusal == "dialed-address":
        url = f"http://cdn.example:{internal.server_port}/x.png"
        answers = iter(["93.184.216.34"])
        monkeypatch.setattr(url_safety, "_getaddrinfo", lambda _host, port=None: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (next(answers, "127.0.0.1"), port or 0))])
    with pytest.raises(MediaAddressRefused):
        await _client().download_with_name(url, public_only=True)
    assert internal.seen == []


@pytest.mark.asyncio
async def test_a_connection_that_fails_to_close_leaves_no_file(monkeypatch, tmp_path):
    @contextmanager
    def opened(*_args, **_kwargs):
        yield SimpleNamespace(headers={}, read=lambda _limit: PNG)
        raise OSError("close")

    monkeypatch.setattr("gateway.relay.media._open_public_url", opened)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    assert await _client().download("http://cdn.example/a.png") is None
    assert list(tmp_path.glob("relay_media_*")) == []
