"""Caller token for `hermes proxy`.

The proxy attaches the operator's real upstream credential to every forwarded
request, and a loopback port is reachable from every local OS account, so each
``/v1`` caller must present the proxy's own token before a credential is even
resolved. ``hermes proxy start`` takes the pinned HERMES_PROXY_TOKEN, else reuses the profile's
published token, else mints one, and publishes it owner-only under HERMES_HOME. Browser
requests are refused separately by the ``local_only`` middleware (test_proxy.py).
"""

from __future__ import annotations

import asyncio
import os
import socket
import stat
import threading
from types import SimpleNamespace
from typing import Any

import pytest

aiohttp = pytest.importorskip("aiohttp")
from aiohttp import web

from hermes_cli.proxy import cli as proxy_cli
from hermes_cli.proxy.adapters.base import UpstreamAdapter, UpstreamCredential
from hermes_cli.proxy.server import PublicationError, create_app, run_server


class FakeAdapter(UpstreamAdapter):
    """Test adapter returning a fixed credential; no disk access."""

    def __init__(self, base_url: str):
        self._base_url = base_url
        self.calls = 0
        self.health_checks = 0

    @property
    def name(self): return "fake"

    @property
    def display_name(self): return "Fake Provider"

    @property
    def allowed_paths(self): return frozenset(["/chat/completions"])

    def is_authenticated(self):
        self.health_checks += 1
        return True

    def get_credential(self):
        self.calls += 1
        return UpstreamCredential(
            bearer="real-upstream-bearer", base_url=self._base_url,
            expires_at="2099-01-01T00:00:00Z",
        )

    def get_retry_credential(self, *, failed_credential, status_code):
        return None


async def _start_runner(app: web.Application):
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, host="127.0.0.1", port=0)
    await site.start()
    port = next(iter(site._server.sockets)).getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


def _build_capturing_upstream(captured: dict[str, Any]) -> web.Application:
    async def echo(request):
        captured["auth"].append(request.headers.get("Authorization"))
        return web.json_response({"reached": True})
    app = web.Application()
    app.router.add_route("*", "/v1/chat/completions", echo)
    return app


@pytest.mark.asyncio
async def test_only_the_proxy_token_spends_the_attached_credential():
    """A caller without the token (no header, any bearer, a wrong or non-ASCII one) is refused
    before the credential is resolved; the token itself is never forwarded upstream."""
    captured: dict[str, Any] = {"auth": []}
    up_runner, up_base = await _start_runner(_build_capturing_upstream(captured))
    adapter = FakeAdapter(f"{up_base}/v1")
    px_runner, px_base = await _start_runner(create_app(adapter, proxy_token="sekrit"))
    url = f"{px_base}/v1/chat/completions"
    try:
        async with aiohttp.ClientSession() as session:
            for headers in ({}, {"Authorization": "Bearer sk-unused"}, {"Authorization": "Bearer wrong-é"},
                            {"Authorization": "Basic sekrit"}, {"Authorization": "Bearer"}):
                async with session.post(url, json={"model": "m"}, headers=headers) as resp:
                    assert resp.status == 401, headers
            assert adapter.calls == 0
            async with session.post(url, json={"model": "m"}, headers={"Authorization": "bearer sekrit"}) as resp:
                assert resp.status == 200  # the auth scheme is case-insensitive
    finally:
        await px_runner.cleanup()
        await up_runner.cleanup()
    assert captured["auth"] == ["Bearer real-upstream-bearer"]


@pytest.mark.asyncio
async def test_anthropic_style_x_api_key_is_accepted_and_never_forwarded():
    """Anthropic-SDK clients (and Chatbox's Claude provider) send the key as ``x-api-key``.
    The proxy accepts it as the caller token, still refuses a wrong value before resolving the
    credential, and strips the caller's x-api-key on the way upstream."""
    captured: dict[str, Any] = {"auth": [], "x_api_key": []}

    async def echo(request):
        captured["auth"].append(request.headers.get("Authorization"))
        captured["x_api_key"].append(request.headers.get("x-api-key"))
        return web.json_response({"reached": True})

    upstream = web.Application()
    upstream.router.add_post("/v1/chat/completions", echo)
    up_runner, up_base = await _start_runner(upstream)
    adapter = FakeAdapter(f"{up_base}/v1")
    px_runner, px_base = await _start_runner(create_app(adapter, proxy_token="sekrit"))
    url = f"{px_base}/v1/chat/completions"
    try:
        async with aiohttp.ClientSession() as session:
            for headers in ({"x-api-key": "wrong"}, {"x-api-key": "sekrit-é"}, {"x-api-key": ""}):
                async with session.post(url, json={"model": "m"}, headers=headers) as resp:
                    assert resp.status == 401, headers
            assert adapter.calls == 0
            async with session.post(url, json={"model": "m"}, headers={"x-api-key": "sekrit"}) as resp:
                assert resp.status == 200
    finally:
        await px_runner.cleanup()
        await up_runner.cleanup()
    assert captured["auth"] == ["Bearer real-upstream-bearer"]
    assert captured["x_api_key"] == [None]


@pytest.mark.asyncio
async def test_health_needs_the_token_before_it_reads_credential_state():
    """/health asks the adapter whether it is logged in (xAI may rewrite its pool doing so), so a
    caller without the token is refused before the adapter is touched; GET and HEAD alike."""
    adapter = FakeAdapter("http://127.0.0.1:1/v1")
    px_runner, px_base = await _start_runner(create_app(adapter, proxy_token="sekrit"))
    try:
        async with aiohttp.ClientSession() as session:
            for method in ("GET", "HEAD"):
                async with session.request(method, f"{px_base}/health") as resp:
                    assert resp.status == 401, method
            assert adapter.health_checks == 0
            async with session.get(f"{px_base}/health", headers={"Authorization": "Bearer sekrit"}) as resp:
                assert resp.status == 200
                assert (await resp.json())["authenticated"] is True
    finally:
        await px_runner.cleanup()
    assert adapter.health_checks == 1


def test_the_proxy_has_no_open_mode():
    """An empty token would let a bare ``Authorization: Bearer`` through, so it is refused."""
    with pytest.raises(ValueError):
        create_app(FakeAdapter("http://127.0.0.1:1/v1"), proxy_token="")


def _start(monkeypatch) -> str:
    """Run ``hermes proxy start`` through a successful bind and return the token it served."""
    served: dict[str, Any] = {}

    async def fake_run_server(adapter, **kwargs):
        served.update(kwargs)
        kwargs["on_listening"]()  # the listener is up

    monkeypatch.setattr(proxy_cli, "get_adapter", lambda _name: FakeAdapter("http://127.0.0.1:1/v1"))
    monkeypatch.setattr(proxy_cli, "run_server", fake_run_server)
    assert proxy_cli.cmd_proxy_start(SimpleNamespace(provider="fake", host=None, port=None)) == 0
    return served["proxy_token"]


def test_a_start_that_cannot_bind_leaves_the_published_token_alone(tmp_path, monkeypatch, capsys):
    """A second start on a busy port must not replace the running proxy's token or print a new one."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    published = tmp_path / proxy_cli.PROXY_TOKEN_FILE
    published.write_text("running-proxy-token\n")
    monkeypatch.setattr(proxy_cli, "get_adapter", lambda _name: FakeAdapter("http://127.0.0.1:1/v1"))
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert proxy_cli.cmd_proxy_start(SimpleNamespace(provider="fake", host="127.0.0.1", port=port)) == 1
    assert published.read_text() == "running-proxy-token\n"
    assert "API key" not in capsys.readouterr().err


@pytest.mark.asyncio
async def test_a_publication_failure_closes_the_listener_and_is_not_a_bind_error():
    """If publishing the token fails after the bind, run_server closes its listener before
    raising PublicationError (not OSError), even when the caller's loop keeps running."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    def fail_to_publish():
        raise PermissionError("read-only profile home")

    with pytest.raises(PublicationError) as raised:
        await run_server(FakeAdapter("http://127.0.0.1:1/v1"), host="127.0.0.1", port=port,
                         shutdown_event=asyncio.Event(), proxy_token="sekrit",
                         on_listening=fail_to_publish)
    assert not isinstance(raised.value, OSError)
    with socket.socket() as again:  # the listener is gone: nothing still holds or accepts on it
        assert again.connect_ex(("127.0.0.1", port)) != 0


def test_start_reports_a_publication_failure_as_such(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    monkeypatch.setattr(proxy_cli, "get_adapter", lambda _name: FakeAdapter("http://127.0.0.1:1/v1"))

    def fail(*_args):
        raise PermissionError("read-only profile home")

    monkeypatch.setattr(proxy_cli, "_write_token_file", fail)
    with socket.socket() as probe:  # a free port (0 would mean the default 8645 here)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    assert proxy_cli.cmd_proxy_start(SimpleNamespace(provider="fake", host="127.0.0.1", port=port)) == 1
    err = capsys.readouterr().err
    assert "could not publish the API key" in err
    assert "failed to bind" not in err


def test_a_directory_at_the_token_path_is_reported_not_raised(tmp_path, monkeypatch, capsys):
    """A directory where the token file belongs is neither reused nor removed: the start reports a
    publication failure instead of a traceback."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    monkeypatch.setattr(proxy_cli, "get_adapter", lambda _name: FakeAdapter("http://127.0.0.1:1/v1"))
    kept = tmp_path / proxy_cli.PROXY_TOKEN_FILE / "notes.txt"
    kept.parent.mkdir()
    kept.write_text("user data\n")
    with socket.socket() as probe:  # a free port (0 would mean the default 8645 here)
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    assert proxy_cli.cmd_proxy_start(SimpleNamespace(provider="fake", host="127.0.0.1", port=port)) == 1
    assert "could not publish the API key" in capsys.readouterr().err
    assert kept.read_text() == "user data\n"


def test_start_mints_a_token_once_and_publishes_it_owner_only(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    first = _start(monkeypatch)
    published = tmp_path / proxy_cli.PROXY_TOKEN_FILE
    assert len(first) >= 32
    assert published.read_text().strip() == first
    if os.name == "posix":
        assert stat.S_IMODE(published.stat().st_mode) == 0o600
    published.unlink()  # deleting the file is how the token is rotated
    second = _start(monkeypatch)
    assert second != first
    assert published.read_text().strip() == second


def _start_on(monkeypatch, port: int, capsys) -> tuple[str, str]:
    """Run ``hermes proxy start --port <port>`` through its bind; return (served token, stderr)."""
    served: dict[str, Any] = {}

    async def fake_run_server(adapter, **kwargs):
        served.update(kwargs)
        kwargs["on_listening"]()

    monkeypatch.setattr(proxy_cli, "get_adapter", lambda _name: FakeAdapter("http://127.0.0.1:1/v1"))
    monkeypatch.setattr(proxy_cli, "run_server", fake_run_server)
    assert proxy_cli.cmd_proxy_start(SimpleNamespace(provider="fake", host=None, port=port)) == 0
    assert served["port"] == port
    return served["proxy_token"], capsys.readouterr().err


async def _health_status(listener_token: str, presented: str) -> int:
    """Status a listener serving ``listener_token`` gives a caller presenting ``presented``."""
    px_runner, px_base = await _start_runner(create_app(FakeAdapter("http://127.0.0.1:1/v1"), proxy_token=listener_token))
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{px_base}/health", headers={"Authorization": f"Bearer {presented}"}) as resp:
                return resp.status
    finally:
        await px_runner.cleanup()


@pytest.mark.platforms("any")  # the file round trip differs on Windows (text-mode newlines)
def test_listeners_in_one_profile_share_the_published_token(tmp_path, monkeypatch, capsys):
    """A second listener (another port or provider) in the same profile reuses the published token,
    so the file keeps naming a key the first listener, still running, accepts."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    first, first_err = _start_on(monkeypatch, 18645, capsys)
    second, second_err = _start_on(monkeypatch, 18646, capsys)
    published = (tmp_path / proxy_cli.PROXY_TOKEN_FILE).read_text().strip()
    assert first == second == published
    assert (tmp_path / proxy_cli.PROXY_TOKEN_FILE).read_bytes() == published.encode() + b"\n"  # LF on Windows too
    assert "minted" in first_err and "reused from" in second_err
    if os.name == "posix":
        assert stat.S_IMODE((tmp_path / proxy_cli.PROXY_TOKEN_FILE).stat().st_mode) == 0o600
    assert asyncio.run(_health_status(first, published)) == 200  # the first listener


@pytest.mark.platforms("any")  # the file round trip differs on Windows (text-mode newlines)
def test_a_published_token_saved_with_a_crlf_ending_is_reused(tmp_path, monkeypatch, capsys):
    """A token file re-saved by a Windows editor ends in CRLF; restarts keep serving that token
    instead of minting a new one, while a token with a stray CR inside is still refused."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    published = tmp_path / proxy_cli.PROXY_TOKEN_FILE
    published.write_bytes(b"saved-on-windows-token\r\n")
    published.chmod(0o600)
    token, err = _start_on(monkeypatch, 18647, capsys)
    assert token == "saved-on-windows-token" and "reused from" in err
    published.write_bytes(b"saved-on\rwindows-token\r\n")
    published.chmod(0o600)
    token, err = _start_on(monkeypatch, 18648, capsys)
    assert token != "saved-on\rwindows-token" and "minted" in err


def _plant_symlink(path, tmp_path):
    target = tmp_path.parent / f"{tmp_path.name}-other-token"
    target.write_text("someone-elses-token\n")
    target.chmod(0o600)
    path.symlink_to(target)


def _plant_group_readable(path, _tmp_path):
    path.write_text("readable-by-the-group\n")
    path.chmod(0o640)


def _plant_unsendable(path, _tmp_path):
    path.write_text("two\nlines\n")
    path.chmod(0o600)


def _plant_oversized(path, _tmp_path):  # sendable bytes, but longer than any token the reader takes
    path.write_text("a" * 5000)
    path.chmod(0o600)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("plant", [_plant_symlink, _plant_group_readable, _plant_unsendable,
                                   _plant_oversized])
def test_start_replaces_a_token_file_it_cannot_trust(tmp_path, monkeypatch, plant):
    """Only a regular, owner-only file holding a sendable token is reused; a link, a file others
    can read, one no client could send, or one too long to be a token (never a prefix of it) gets a
    freshly minted token published over it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    published = tmp_path / proxy_cli.PROXY_TOKEN_FILE
    plant(published, tmp_path)
    token = _start(monkeypatch)
    assert token not in {"someone-elses-token", "readable-by-the-group", "two\nlines", "two"}
    assert 32 <= len(token) < 4096
    assert not published.is_symlink()
    assert published.read_text().strip() == token
    assert stat.S_IMODE(published.stat().st_mode) == 0o600


def test_the_key_is_printed_only_to_a_terminal(tmp_path, monkeypatch, capsys):
    """Under a service manager or a redirect, stderr is a journal or log file other accounts may
    read, so the banner names the token file instead of the key."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    token, err = _start_on(monkeypatch, 18649, capsys)  # capsys: stderr is not a terminal
    assert token not in err
    assert "not printed" in err
    monkeypatch.setattr(proxy_cli.sys.stderr, "isatty", lambda: True)
    token, err = _start_on(monkeypatch, 18650, capsys)
    assert token in err


class _NoIsatty:  # a service wrapper's stream that only writes
    def __init__(self):
        self.written = ""

    def write(self, text):
        self.written += text
        return len(text)

    def flush(self):
        pass


@pytest.mark.parametrize("make_stream", [lambda: None, _NoIsatty], ids=["no-stderr", "no-isatty"])
def test_a_stderr_without_terminal_detection_does_not_stop_the_start(tmp_path, monkeypatch, capsys, make_stream):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    stream = make_stream()
    monkeypatch.setattr(proxy_cli.sys, "stderr", stream)
    token = _start(monkeypatch)
    assert (tmp_path / proxy_cli.PROXY_TOKEN_FILE).read_text() == token + "\n"
    banner = capsys.readouterr().out + getattr(stream, "written", "")  # print(file=None) writes to stdout
    assert "not printed" in banner and token not in banner


@pytest.mark.platforms("posix")
def test_the_token_reader_refuses_a_fifo_without_blocking(tmp_path):
    """Opening a FIFO with no writer for reading blocks; the reader must refuse it instead."""
    fifo = tmp_path / proxy_cli.PROXY_TOKEN_FILE
    os.mkfifo(fifo)
    result: list = []
    reader = threading.Thread(target=lambda: result.append(proxy_cli._reusable_token(fifo)), daemon=True)
    reader.start()
    reader.join(5)
    blocked = reader.is_alive()
    if blocked:  # unblock the reader so the test ends
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        reader.join(10)
    assert not blocked and result == [None]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("shape", ["directory", "group-readable"])
def test_a_refused_token_file_closes_its_descriptor(tmp_path, monkeypatch, shape):
    path = tmp_path / proxy_cli.PROXY_TOKEN_FILE
    if shape == "directory":
        path.mkdir()
    else:
        path.write_text("some-token\n")
        path.chmod(0o644)
    opened: list[int] = []
    real_open = os.open

    def spy(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened.append(fd)
        return fd

    monkeypatch.setattr(proxy_cli.os, "open", spy)
    assert proxy_cli._reusable_token(path) is None
    monkeypatch.undo()
    assert opened
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_the_pin_overrides_a_published_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    minted = _start(monkeypatch)
    monkeypatch.setenv("HERMES_PROXY_TOKEN", "pinned-token")
    assert _start(monkeypatch) == "pinned-token" != minted
    assert (tmp_path / proxy_cli.PROXY_TOKEN_FILE).read_text().strip() == "pinned-token"


@pytest.mark.platforms("posix")
def test_start_replaces_a_link_at_the_token_path_instead_of_writing_through_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    marker = tmp_path.parent / f"{tmp_path.name}-marker.txt"
    marker.write_text("marker\n")
    published = tmp_path / proxy_cli.PROXY_TOKEN_FILE
    published.symlink_to(marker)
    token = _start(monkeypatch)
    assert marker.read_text() == "marker\n"
    assert not published.is_symlink()
    assert published.read_text().strip() == token
    assert stat.S_IMODE(published.stat().st_mode) == 0o600


def test_start_uses_the_pinned_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_PROXY_TOKEN", "pinned-token")
    assert _start(monkeypatch) == "pinned-token"
    assert (tmp_path / proxy_cli.PROXY_TOKEN_FILE).read_text().strip() == "pinned-token"


def test_start_reads_the_pin_from_the_active_profile_env_file(tmp_path, monkeypatch):
    """The pin lives in the profile's .env; it is read from there, not only from os.environ."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_PROXY_TOKEN", raising=False)
    (tmp_path / ".env").write_text("HERMES_PROXY_TOKEN=profile-pinned-token\n")
    assert _start(monkeypatch) == "profile-pinned-token"


@pytest.mark.parametrize("pin", [" leading", "trailing ", "   ", "line\nbreak", "carriage\rreturn",
                                 "nul\x00byte", "tab\tinside", "del\x7fchar", "pinned-é-token"])
def test_start_refuses_a_pin_clients_could_never_send(tmp_path, monkeypatch, capsys, pin):
    """Presented tokens are stripped and no header can carry a control character, so such a pin
    (as the .env reader can return it, multiline values included) would lock every client out."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(proxy_cli, "get_env_value", lambda name: pin if name == "HERMES_PROXY_TOKEN" else None)
    monkeypatch.setattr(proxy_cli, "get_adapter", lambda _name: FakeAdapter("http://127.0.0.1:1/v1"))

    async def must_not_serve(*_args, **_kwargs):
        raise AssertionError("served with an unusable token")

    monkeypatch.setattr(proxy_cli, "run_server", must_not_serve)
    assert proxy_cli.cmd_proxy_start(SimpleNamespace(provider="fake", host=None, port=None)) == 2
    assert "HERMES_PROXY_TOKEN" in capsys.readouterr().err
    assert not (tmp_path / proxy_cli.PROXY_TOKEN_FILE).exists()
    with pytest.raises(ValueError):
        create_app(FakeAdapter("http://127.0.0.1:1/v1"), proxy_token=pin)


def test_the_keys_page_offers_the_pin_as_a_secret_setting_before_it_is_set():
    """The pin is a .env secret: the dashboard Keys page lists it (unset, masked) so it can be
    added there instead of by hand-editing .env."""
    testclient = pytest.importorskip("starlette.testclient")
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = testclient.TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    row = client.get("/api/env").json()["HERMES_PROXY_TOKEN"]
    assert (row["is_set"], row["is_password"], row["category"]) == (False, True, "setting")
    assert "hermes proxy" in row["description"]


def test_published_proxy_token_is_protected_by_credential_file_guards(tmp_path, monkeypatch):
    """The live proxy_token file must not be readable/writable by file tools, mountable into
    sandboxes via skill credential_files, deliverable as gateway MEDIA:, or exposed in Files API."""
    pytest.importorskip("fastapi")
    import json

    import agent.file_safety as fs
    from gateway.platforms import base as gw_base
    from hermes_cli.ssh_workspace_fs import _ssh_rename_payload
    from hermes_cli.web_routers.files import _is_sensitive_path
    from terminal_backends.credential_files import clear_credential_files, register_credential_file

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    token_path = hermes_home / proxy_cli.PROXY_TOKEN_FILE
    token_path.write_text("live-proxy-token\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("HERMES_MEDIA_DELIVERY_STRICT", "false")
    monkeypatch.setattr(fs, "_hermes_home_path", lambda: hermes_home)
    monkeypatch.setattr(fs, "_hermes_root_path", lambda: hermes_home)
    monkeypatch.setattr(gw_base, "_HERMES_HOME", hermes_home)
    monkeypatch.setattr(gw_base, "_HERMES_ROOT", hermes_home)
    clear_credential_files()
    try:
        assert fs.get_read_block_error(str(token_path))
        assert fs.is_write_denied(str(token_path))
        assert not register_credential_file(proxy_cli.PROXY_TOKEN_FILE)
        assert gw_base.validate_media_delivery_path(str(token_path)) is None
        assert _is_sensitive_path(token_path)
        guard = json.loads(_ssh_rename_payload("a", "b", "/home/u"))  # what the remote rename refuses
        assert proxy_cli.PROXY_TOKEN_FILE in guard["hermes_protected_subpaths"]
    finally:
        clear_credential_files()
