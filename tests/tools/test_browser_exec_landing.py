"""browser_exec withholds its output when the tab it drives ended on a page the browser may not open.

The check before the run reads the URL literals in the code; an address put together at run time, or a public page
that redirects, is only visible afterwards. Hermes asks the harness daemon for the page, so these tests answer on the
daemon's real socket, next to a fake CLI that stands in for the code's own run.
"""
import contextlib
import json
import shutil
import socket
import stat
import tempfile
import threading

import pytest

import tools.browser_use_cli as bu_cli
from browser import session as bs
from browser import session_cloud as bs_cloud
from hermes_constants import socket_safe_tmpdir
from tools.browser_harness_dirs import harness_pid_file, sidecar_daemon_name

pytestmark = pytest.mark.platforms("linux", "macos")  # the fake CLI is a shell script, the daemon an AF_UNIX socket

METADATA = "http://169.254.169.254/latest/meta-data/"
PRIVATE = "http://192.168.0.1:9120/login"
PUBLIC = "https://example.com/"
NO_LITERAL = "goto_url(target)"
OUTPUT = "PAGE_TEXT"


class _Daemon:
    """Answers ``connection_status`` like browser_harness.daemon does for the asking owner's current page."""

    def __init__(self, sock_path):
        self.page_url = None
        self.owners = []
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # windows-footgun: ok — posix-only test
        self._server.bind(str(sock_path))
        self._server.listen(8)
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            with conn:
                request = json.loads(conn.makefile("rb").readline())
                assert request["meta"] == "connection_status"
                self.owners.append(request.get("owner"))
                page = {"targetId": "T", "title": "t", "url": self.page_url} if self.page_url else None
                conn.sendall((json.dumps({"target_id": "T", "session_id": "S", "page": page}) + "\n").encode())

    def close(self):
        with contextlib.suppress(OSError):  # macOS: ENOTCONN on a listening socket
            self._server.shutdown(socket.SHUT_RDWR)  # wakes accept(); close() alone leaves the thread in it
        self._server.close()


@pytest.fixture
def land(tmp_path, monkeypatch):
    """``land(url, ...)``: the result of a browser_exec call whose tab ends on ``url``."""
    runtime = tempfile.mkdtemp(prefix="bhl-", dir=socket_safe_tmpdir())
    monkeypatch.setenv("BH_RUNTIME_DIR", runtime)
    for name in ("BU_NAME", "BU_AUTOSPAWN", "BROWSER_USE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    names = {"example.com": "93.184.216.34", "intranet.example": "10.0.0.5"}

    def getaddrinfo(host, port, *args, **kwargs):
        if ":" in host:
            return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", (host, port or 0, 0, 0))]
        ip = names.get(host) or (host if host.replace(".", "").isdigit() else None)
        if ip is None:
            raise socket.gaierror(socket.EAI_NONAME, "unknown")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr("browser.supervisor.SUPERVISOR_REGISTRY.get_or_start", lambda **kw: None)
    monkeypatch.setattr(bs, "get_session_info",
                        lambda key: {"cdp_url": "ws://127.0.0.1:47000/devtools/browser/x", "features": {"local": True}})
    monkeypatch.setattr(bu_cli, "_exec_route_is_sidecar", {})
    bs_cloud.reset_caches()
    shot = tmp_path / "shot.png"
    cli = tmp_path / "browser-use"
    cli.write_text(f"#!/bin/sh\ncat > /dev/null\ntouch {shot}\necho {OUTPUT} {shot}\n", encoding="utf-8")
    cli.chmod(cli.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [str(cli)])
    daemons = {}

    def run(url, code=NO_LITERAL, *, daemon="default", **kwargs):
        if daemon not in daemons:
            path = harness_pid_file({**bu_cli._base_subprocess_env(), "BU_NAME": daemon}, ".sock")
            path.parent.mkdir(parents=True, exist_ok=True)
            daemons[daemon] = _Daemon(path)
        daemons[daemon].page_url = url
        run.owners = daemons[daemon].owners
        return json.loads(bu_cli.browser_exec(code, **kwargs))

    yield run
    for daemon in daemons.values():
        daemon.close()
    shutil.rmtree(runtime, ignore_errors=True)
    bs_cloud.reset_caches()


@pytest.fixture
def cloud(monkeypatch):
    """A cloud provider's browser; private addresses go to no local sidecar."""
    monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: object())
    monkeypatch.setattr(bs_cloud, "auto_local_for_private_urls", lambda: False)
    monkeypatch.setattr(bs, "get_session_info", lambda key: {"cdp_url": "wss://cloud.example/x"})


def _withheld(result):
    assert "already happened" in result["error"]
    assert OUTPUT not in json.dumps(result)
    assert "screenshot_path" not in result
    return True


def _returned(result):
    assert result["success"] is True, result
    assert OUTPUT in result["output"]
    return True


def test_metadata_page_is_withheld_on_the_local_browser_too(land):
    result = land(METADATA)
    assert _withheld(result)
    assert "metadata" in result["error"]


@pytest.mark.parametrize("url", [
    PRIVATE, "http://127.0.0.1:8080/", "http://[fd12::1]/", "http://intranet.example/wiki?id=PAGE_CHOSEN"])
def test_private_page_is_withheld_on_a_cloud_browser(land, cloud, url):
    result = land(url)
    assert _withheld(result)
    assert "private or internal" in result["error"]
    assert "PAGE_CHOSEN" not in result["error"]  # the page picks its own URL: only the host is named


def test_private_page_is_withheld_on_the_cloud_browser_when_the_sidecar_would_open_it(land, cloud, monkeypatch):
    """Hybrid routing sends a private address written in the code to the sidecar; this one the CLOUD browser opened."""
    monkeypatch.setattr(bs_cloud, "auto_local_for_private_urls", lambda: True)
    assert _withheld(land(PRIVATE))


def test_private_page_is_withheld_on_a_connected_browser(land, monkeypatch):
    monkeypatch.setenv("BROWSER_CDP_URL", "ws://127.0.0.1:47001/devtools/browser/y")
    assert _withheld(land(PRIVATE))


def test_blocklisted_page_is_withheld(land, monkeypatch):
    from hermes_constants import get_hermes_home

    get_hermes_home().mkdir(parents=True, exist_ok=True)
    (get_hermes_home() / "config.yaml").write_text(
        "security:\n  website_blocklist:\n    enabled: true\n    domains: [example.com]\n", encoding="utf-8")
    result = land(PUBLIC)
    assert _withheld(result)
    assert "website policy" in result["error"]


def test_a_very_long_page_url_is_still_read(land):
    assert _withheld(land(METADATA + "?" + "a" * 200_000))


def test_private_page_stays_readable_on_the_local_browser(land):
    assert _returned(land(PRIVATE))


def test_private_page_stays_readable_where_the_user_allowed_it(land, cloud, monkeypatch):
    monkeypatch.setattr(bs_cloud, "allow_private_urls", lambda: True)
    assert _returned(land(PRIVATE))


def test_private_page_stays_readable_on_the_hybrid_sidecar(land, cloud, monkeypatch):
    monkeypatch.setattr(bs_cloud, "auto_local_for_private_urls", lambda: True)
    monkeypatch.setattr(bs, "get_session_info",
                        lambda key: {"cdp_url": "ws://127.0.0.1:47000/devtools/browser/x", "features": {"local": True}})
    assert _returned(land(PRIVATE, f'goto_url("{PRIVATE}")', daemon=sidecar_daemon_name("")))


@pytest.mark.parametrize("auto_local", [True, False])
def test_local_fallback_beside_a_cloud_provider_follows_the_hybrid_setting(land, cloud, monkeypatch, auto_local):
    """The provider failed, so the call ran in a local browser: a private page is as readable as on the sidecar."""
    monkeypatch.setattr(bs_cloud, "auto_local_for_private_urls", lambda: auto_local)
    monkeypatch.setattr(bs, "get_session_info", lambda key: {
        "cdp_url": "ws://127.0.0.1:47000/devtools/browser/x", "features": {"local": True}, "fallback_from_cloud": True})
    result = land(PRIVATE)
    assert _returned(result) if auto_local else _withheld(result)
    assert "cloud_fallback" in result


@pytest.mark.parametrize("url", [
    PUBLIC,
    pytest.param("https://example.com/confirm?t=sk-" + "a1B2" * 12, id="key-shaped"),
    pytest.param("https://user@example.com/", id="userinfo"),
    pytest.param("http://[2606:4700:4700::1111]/", id="public-ipv6"),
    pytest.param("https://only-the-cloud-resolves.example/", id="no-dns-answer"),
    pytest.param(None, id="no-web-page"),
])
def test_an_ordinary_page_returns_its_output_on_a_cloud_browser(land, cloud, url):
    assert _returned(land(url))


def test_no_answer_from_the_daemon_returns_the_output(land, cloud):
    assert _returned(land(METADATA, daemon="another"))


def test_the_page_asked_about_is_the_conversations_own(land):
    land(PUBLIC, conversation="chat-1")
    land(PUBLIC, conversation="chat-2")
    assert len(set(land.owners)) == 2
