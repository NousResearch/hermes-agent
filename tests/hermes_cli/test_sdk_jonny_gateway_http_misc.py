"""Plugin buttons and routes, bounded response decoding, hosted sentinels, cron skill names and malformed URLs."""

import asyncio
import gzip
import json
import re
import tracemalloc
import zlib
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.platform_adapter import RouteResponse
from gateway.platforms.plugin import ApiRoute, TelegramButtons
from hermes_cli import plugin_oauth
from hermes_cli.plugin_host_child import describe_profile
from hermes_cli.plugin_host_profiles import _profile_proxy
from hermes_cli.plugin_sdk.cron import HostCron, _Cron
from hermes_cli.plugin_sdk.http import PluginHttp
from hermes_cli.plugin_sdk.policy import HostPolicy
from hermes_sdk.services import HttpError
from providers.base import OMIT_TEMPERATURE, ProviderProfile
from utils import url_safety

_MIB = 1024 * 1024


# ── Telegram buttons ─────────────────────────────────────────────────────────────────────────────


class _Application:
    """Telegram's dispatch rule: only the first matching handler of a group runs."""

    def __init__(self) -> None:
        self.handlers: dict[int, list] = {}

    def add_handler(self, handler, group: int = 0) -> None:
        self.handlers.setdefault(group, []).append(handler)

    def remove_handler(self, handler, group: int = 0) -> None:
        self.handlers[group].remove(handler)
        if not self.handlers[group]:
            del self.handlers[group]

    def tap(self, data: str) -> str | None:
        answers = []

        async def answer(text=None):
            answers.append(text)

        message = SimpleNamespace(chat_id=1, message_id=2, message_thread_id=None, chat=SimpleNamespace(type="private"))
        query = SimpleNamespace(data=data, from_user=SimpleNamespace(id=3, first_name="Ada"), message=message, answer=answer)
        handler = next(item for item in self.handlers[0] if re.match(item.pattern, data))
        asyncio.run(handler.callback(SimpleNamespace(callback_query=query), None))
        return answers[0]


def _buttons(prefix: str, reply: str) -> TelegramButtons:
    async def press(_tap):
        return reply

    return TelegramButtons(prefix, press)


def test_remounted_button_takes_the_taps_of_its_retired_predecessor():
    gate = SimpleNamespace(button_handler=lambda callback, pattern: SimpleNamespace(callback=callback, pattern=pattern),
                           _is_callback_user_authorized=lambda *args, **kwargs: True)
    app = _Application()
    old = _buttons("vote", "old")
    old(app, gate)
    _buttons("poll", "poll")(app, gate)
    assert app.tap("vote:yes") == "old"

    old.retire()
    _buttons("vote", "new")(app, gate)

    assert app.tap("vote:yes") == "new"
    assert app.tap("poll:yes") == "poll"
    assert len(app.handlers[0]) == 2


# ── API routes ───────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("content_type", ["application/json; charset=utf-8", "text/plain"])
def test_route_keeps_the_content_type_it_was_given(content_type):
    async def handle(_request):
        return RouteResponse(201, '{"name": "K\u00f6ln"}', content_type)

    async def exercise():
        app = web.Application()
        ApiRoute("relay", "GET", "/city", handle)(app, SimpleNamespace(_check_auth=lambda request: None))
        async with TestClient(TestServer(app)) as client:
            reply = await client.get("/plugins/relay/city")
            return reply.status, reply.headers["Content-Type"], await reply.read()

    assert asyncio.run(exercise()) == (201, content_type, '{"name": "K\u00f6ln"}'.encode())


# ── Response bodies ──────────────────────────────────────────────────────────────────────────────


class _Wire(httpx.SyncByteStream):
    def __init__(self, body: bytes, size: int = 65536) -> None:
        self.body, self.size = body, size

    def __iter__(self):
        for start in range(0, len(self.body), self.size):
            yield self.body[start:start + self.size]


@pytest.fixture
def fetch(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(url_safety, "is_safe_url", lambda url: True)
    http = PluginHttp(None, lambda: tmp_path, HostPolicy(lambda: tmp_path),
                      plugin_oauth.PluginOAuth(None, lambda: tmp_path), max_response_bytes=_MIB)

    def run(body: bytes, encoding: str | None, *, method: str = "GET", size: int = 65536, headers=None):
        seen = []

        def answer(request):
            seen.append(request.headers["accept-encoding"])
            return httpx.Response(200, headers={"Content-Encoding": encoding} if encoding else {},
                                  stream=_Wire(body, size))

        monkeypatch.setattr(url_safety, "create_ssrf_safe_client",
                            lambda **kw: httpx.Client(transport=httpx.MockTransport(answer), **kw))
        return http.request(method, "https://public.example/x", headers=headers), seen[0]

    return run


def _zeros_bomb(layers: int) -> bytes:
    packer = zlib.compressobj(9, zlib.DEFLATED, zlib.MAX_WBITS | 16)
    body = b"".join(packer.compress(bytes(_MIB)) for _ in range(64)) + packer.flush()
    for _ in range(layers - 1):
        body = gzip.compress(body, 9)
    return body


@pytest.mark.parametrize(("layers", "encoding"), [(1, "gzip"), (2, "gzip, gzip")])
def test_compressed_bomb_is_refused_without_inflating_it(fetch, layers, encoding):
    bomb = _zeros_bomb(layers)
    assert len(bomb) < _MIB // 8
    fetch(b"warm", None)
    tracemalloc.start()
    try:
        with pytest.raises(HttpError) as error:
            fetch(bomb, encoding)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert error.value.reason == "refused"
    assert peak < 4 * _MIB  # the body is 64 MiB


@pytest.mark.parametrize("size", [7, 65536])
@pytest.mark.parametrize("encoding", [None, "identity", "gzip", "deflate", "raw deflate"])
def test_supported_encodings_return_the_exact_body(fetch, encoding, size):
    body = json.dumps({"rows": ["K\u00f6ln"] * 20000}).encode()
    packed = {"gzip": gzip.compress(body), "deflate": zlib.compress(body),
              "raw deflate": zlib.compress(body, wbits=-zlib.MAX_WBITS)}.get(encoding or "", body)
    answer, advertised = fetch(packed, encoding and encoding.removeprefix("raw "), size=size)
    assert answer.body == body
    assert advertised == "gzip, deflate"


@pytest.mark.parametrize("wbits", [zlib.MAX_WBITS, -zlib.MAX_WBITS], ids=["zlib", "raw"])
@pytest.mark.parametrize("size", [1, 2, 3, 65536])
def test_deflate_body_does_not_depend_on_how_it_is_chunked(fetch, wbits, size):
    for body in (b"", b"x", json.dumps({"rows": list(range(500))}).encode()):
        assert fetch(zlib.compress(body, wbits=wbits), "deflate", size=size)[0].body == body


@pytest.mark.parametrize("size", [1, 65536])
def test_raw_deflate_bomb_is_refused_without_inflating_it(fetch, size):
    packer = zlib.compressobj(9, zlib.DEFLATED, -zlib.MAX_WBITS)
    bomb = b"".join(packer.compress(bytes(_MIB)) for _ in range(64)) + packer.flush()
    fetch(b"warm", None)
    tracemalloc.start()
    try:
        with pytest.raises(HttpError, match="limit") as error:
            fetch(bomb, "deflate", size=size)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert error.value.reason == "refused" and peak < 4 * _MIB


@pytest.mark.parametrize("size", [1, 65536])
@pytest.mark.parametrize("body", [
    b"\x78",  # only the first byte of a zlib header
    zlib.compress(b"one")[:2],
    zlib.compress(b"one", wbits=-zlib.MAX_WBITS)[:-1],
    b"\xff\xff",  # neither a zlib header nor a raw deflate block
], ids=["one-byte", "header-only", "cut-raw", "corrupt"])
def test_cut_or_corrupt_deflate_is_an_error(fetch, body, size):
    with pytest.raises(HttpError, match="DecodingError") as error:
        fetch(body, "deflate", size=size)
    assert error.value.reason == "failed"


def test_body_of_exactly_the_limit_is_returned_and_one_more_byte_is_refused(fetch):
    assert len(fetch(gzip.compress(bytes(_MIB)), "gzip")[0].body) == _MIB
    with pytest.raises(HttpError, match="limit"):
        fetch(gzip.compress(bytes(_MIB + 1)), "gzip")


@pytest.mark.parametrize("size", [1, 7, 65536])
def test_gzip_members_are_joined_and_a_cut_body_is_an_error(fetch, size):
    first, second = gzip.compress(b"one"), gzip.compress(b"two")
    for body, expected in ((first + second, b"onetwo"), (first + bytes(9), b"one"), (b"", b"")):
        assert fetch(body, "gzip", size=size)[0].body == expected
    for body, encoding in ((first[:-9], "gzip"), (first[:-1], "x-gzip"), (first + second[:-1], "gzip"),
                           (first + b"junk", "gzip"), (zlib.compress(b"one")[:-1], "deflate")):
        with pytest.raises(HttpError) as error:
            fetch(body, encoding, size=size)
        assert error.value.reason == "failed"


def test_a_later_gzip_member_counts_towards_the_limit(fetch):
    half = gzip.compress(bytes(_MIB // 2))
    assert len(fetch(half + half, "gzip")[0].body) == _MIB
    bomb = gzip.compress(b"one") + _zeros_bomb(1)
    tracemalloc.start()
    try:
        with pytest.raises(HttpError, match="limit") as error:
            fetch(bomb, "gzip")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert error.value.reason == "refused" and peak < 4 * _MIB


def test_undecodable_encodings(fetch):
    with pytest.raises(HttpError) as unsupported:
        fetch(b"x", "br", headers={"accept-encoding": "br"})
    assert unsupported.value.reason == "refused"
    with pytest.raises(HttpError) as corrupt:
        fetch(b"not gzip at all", "gzip")
    assert corrupt.value.reason == "failed"
    head, advertised = fetch(b"", "br", method="HEAD", headers={"accept-encoding": "br"})
    assert (head.body, advertised) == (b"", "br")


# ── Hosted provider profiles ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("temperature", [OMIT_TEMPERATURE, None, 0.6])
def test_hosted_profile_keeps_the_fixed_temperature_identity(tmp_path, temperature):
    entry = json.loads(json.dumps(describe_profile(ProviderProfile(name="moon", fixed_temperature=temperature))))
    hosted = _profile_proxy(ProviderProfile, str(tmp_path), "moon", entry)
    assert hosted.fixed_temperature is temperature or hosted.fixed_temperature == temperature != OMIT_TEMPERATURE


# ── Cron skill names ─────────────────────────────────────────────────────────────────────────────


def test_a_bare_string_names_one_skill(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    host = HostCron(SimpleNamespace(plugin_id="alpha", current_cron_execution=lambda: None), lambda: tmp_path)
    cron = _Cron(SimpleNamespace(cron=host), lambda: None)
    for jobs in (cron, host):
        def skills(job):
            return list(job["skills"] if isinstance(job, dict) else job.skills)

        job = jobs.create("every 1h", "check", skills="triage")
        assert skills(job) == ["triage"]
        job_id = job["id"] if isinstance(job, dict) else job.id
        assert skills(jobs.update(job_id, skills="digest")) == ["digest"]
        assert skills(jobs.update(job_id, skills=["a1", "b2"])) == ["a1", "b2"]
        assert skills(jobs.update(job_id, name="renamed")) == ["a1", "b2"]


# ── Malformed URLs ───────────────────────────────────────────────────────────────────────────────


def test_malformed_urls_are_refused_not_raised(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "security:\n  website_blocklist:\n    enabled: true\n    domains: [blocked.example]\n", encoding="utf-8")
    policy = HostPolicy(lambda: tmp_path)
    assert policy.check_fetch("http://[::1") == "Blocked: invalid URL"
    navigation = policy.check_navigation("http://[::1")
    assert (navigation["error"], navigation["url"]) == ("Blocked: invalid URL", None)

    http = PluginHttp(None, lambda: tmp_path, policy, plugin_oauth.PluginOAuth(None, lambda: tmp_path))
    monkeypatch.setattr(url_safety, "is_safe_url", lambda url: True)
    for url in ("http://[::1", "https://public.example/" + "a" * 70000):  # httpx refuses the second
        with pytest.raises(HttpError) as error:
            http.request("GET", url)
        assert (str(error.value), error.value.reason) == ("Blocked: invalid URL", "refused")
