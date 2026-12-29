"""The optional-skill static file servers must refuse path traversal.

`gitnexus-explorer/scripts/proxy.mjs` (and the copy of it the skill's SKILL.md
tells the agent to write out) joined the raw request path onto the dist dir with
`path.join` (which collapses `..`) and had no confinement check;
`scrollcraft/scripts/serve.mjs` compared with a bare `startsWith(ROOT)`, so a
sibling directory sharing the root's name prefix passed. Both are exercised here
over a raw socket (the Node HTTP client would normalise `..` away).

The gitnexus proxy also forwards `/api/*` to `gitnexus serve`, which accepts
changes from any request without an `Origin` header. A request that reaches the
proxy through the tunnel must therefore only be able to read.
"""
from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.waiting import wait_until
from tests.loopback_ports import listen_port as _free_port

REPO = Path(__file__).resolve().parents[2]
GITNEXUS = REPO / "optional-skills/research/gitnexus-explorer"
PROXY = GITNEXUS / "scripts/proxy.mjs"
SERVE = REPO / "optional-skills/web-development/scrollcraft/scripts/serve.mjs"

# The servers are Node scripts; on a runner without node the Popen below raises
# FileNotFoundError instead of failing a test. Skip rather than red the job.
pytestmark = pytest.mark.skipif(
    shutil.which("node") is None, reason="node is required to run the static servers"
)


@contextmanager
def _serving(argv: list[str], cwd: Path, port: int, env: dict[str, str] | None = None) -> Iterator[None]:
    """Run a server for the block; the wait for its port sits inside the cleanup."""
    log = cwd / "server.log"
    with log.open("w", encoding="utf-8") as out:
        proc = subprocess.Popen(
            ["node", *argv], cwd=str(cwd), stdout=out, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}
        )
    try:
        wait_until(lambda: _listening(proc, port, log), timeout=20, what=f"server listening on {port}")
        yield
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def _listening(proc: subprocess.Popen, port: int, log: Path) -> bool:
    if proc.poll() is not None:
        raise AssertionError(f"server exited {proc.returncode}: {log.read_text(encoding='utf-8')}")
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1).close()
    except OSError:
        return False
    return True


def _raw_get(port: int, target: str) -> str:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(
            f"GET {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode()
        )
        data = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
    return data.decode("utf-8", "replace")


def _raw_request(port: int, method: str, target: str, host: str, headers: tuple[str, ...] = ()) -> str:
    lines = [f"{method} {target} HTTP/1.1", f"Host: {host}", "Content-Length: 0", "Connection: close", *headers]
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        data = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
    return data.decode("utf-8", "replace")


@contextmanager
def _recording_backend() -> Iterator[tuple[int, list[tuple[str, str]]]]:
    """Stand-in for `gitnexus serve`: answers every request and records it."""
    seen: list[tuple[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            seen.append((self.command, self.path))
            self.send_response(200)
            self.send_header("Content-Length", "7")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b"BACKEND")

        do_GET = do_HEAD = do_POST = do_DELETE = do_PUT = do_PATCH = _answer

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def _status(response: str) -> int:
    return int(response.split(" ", 2)[1])


def _shipped_proxy(tmp_path: Path) -> Path:
    return PROXY


def _skill_md_proxy(tmp_path: Path) -> Path:
    """Write out the proxy exactly as SKILL.md step 4 tells the agent to."""
    text = (GITNEXUS / "SKILL.md").read_text(encoding="utf-8")
    section = text.split("### 4. Create the Proxy Script", 1)[1]
    block = re.search(r"```javascript\n(.*?)```", section, re.DOTALL)
    assert block, "SKILL.md step 4 no longer has a javascript block"
    script = tmp_path / "proxy.mjs"
    script.write_text(block.group(1), encoding="utf-8")
    return script


@pytest.mark.parametrize("proxy", [_shipped_proxy, _skill_md_proxy], ids=["scripts-proxy.mjs", "SKILL.md-proxy"])
def test_gitnexus_proxy_serves_only_files_inside_dist(tmp_path, proxy):
    root = tmp_path / "dist"
    root.mkdir()
    (root / "index.html").write_text("INDEX", encoding="utf-8")
    (root / "style.css").write_text("body{}", encoding="utf-8")
    (root / "a b.css").write_text("SPACED", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("TOPSECRET", encoding="utf-8")

    port = _free_port()
    with _serving([str(proxy(tmp_path)), str(root), str(port)], tmp_path, port):
        escapes = {
            target: _raw_get(port, target)
            for target in ("/../secret.txt", "/%2e%2e/secret.txt", "/..%2fsecret.txt", "/a/../../secret.txt")
        }
        malformed = _raw_get(port, "/%E0%A4%A")
        nul = _raw_get(port, "/index.html%00.css")
        root_index = _raw_get(port, "/")
        style = _raw_get(port, "/style.css?v=1")
        spaced = _raw_get(port, "/a%20b.css")
        spa_route = _raw_get(port, "/repos/graph")

    for target, response in escapes.items():
        assert "TOPSECRET" not in response, (target, response)
        assert _status(response) == 403, (target, response)
    assert _status(malformed) == 400, malformed
    assert _status(nul) == 400, nul
    # Pin what the guard preserved: a blanket 403 would satisfy the assertions
    # above while serving nothing.
    assert _status(root_index) == 200 and "INDEX" in root_index, root_index
    assert _status(style) == 200 and "body{}" in style, style
    assert _status(spaced) == 200 and "SPACED" in spaced, spaced
    assert _status(spa_route) == 200 and "INDEX" in spa_route, spa_route


def test_scrollcraft_serve_refuses_sibling_prefix_escape(tmp_path):
    root = tmp_path / "app"
    root.mkdir()
    (root / "index.html").write_text("INDEX", encoding="utf-8")
    (root / "style.css").write_text("body{}", encoding="utf-8")
    sibling = tmp_path / "app-secret"
    sibling.mkdir()
    (sibling / "secret.txt").write_text("TOPSECRET", encoding="utf-8")

    port = _free_port()
    with _serving([str(SERVE), "--root", str(root), "--port", str(port)], tmp_path, port):
        traversal = _raw_get(port, "/../app-secret/secret.txt")
        malformed = _raw_get(port, "/%E0%A4%A")
        root_index = _raw_get(port, "/")
        style = _raw_get(port, "/style.css")

    assert "TOPSECRET" not in traversal, traversal
    assert _status(traversal) == 403, traversal
    # A malformed escape is answered, and the server is still up for the next request.
    assert _status(malformed) == 400, malformed
    assert _status(root_index) == 200 and "INDEX" in root_index, root_index
    assert _status(style) == 200 and "body{}" in style, style


@pytest.mark.platforms("posix")  # requests a POSIX absolute path under `/`
def test_scrollcraft_serve_with_filesystem_root_serves_files(tmp_path):
    """`--root /` must still serve ordinary files, not refuse every path."""
    target = tmp_path / "page.html"
    target.write_text("ROOTSERVED", encoding="utf-8")

    port = _free_port()
    with _serving([str(SERVE), "--root", "/", "--port", str(port)], tmp_path, port):
        response = _raw_get(port, target.as_posix())

    assert _status(response) == 200 and "ROOTSERVED" in response, response


@pytest.mark.platforms("posix")  # requests a POSIX absolute path under `/`
@pytest.mark.parametrize("proxy", [_shipped_proxy, _skill_md_proxy], ids=["scripts-proxy.mjs", "SKILL.md-proxy"])
def test_gitnexus_proxy_with_filesystem_root_serves_files(tmp_path, proxy):
    target = tmp_path / "page.css"
    target.write_text("ROOTSERVED", encoding="utf-8")

    port = _free_port()
    with _serving([str(proxy(tmp_path)), "/", str(port)], tmp_path, port):
        response = _raw_get(port, target.as_posix())

    assert _status(response) == 200 and "ROOTSERVED" in response, response


TUNNEL_HOST = "random-words.trycloudflare.com"


@pytest.mark.parametrize("proxy", [_shipped_proxy, _skill_md_proxy], ids=["scripts-proxy.mjs", "SKILL.md-proxy"])
def test_gitnexus_proxy_forwards_only_reads_for_tunneled_requests(tmp_path, proxy):
    root = tmp_path / "dist"
    root.mkdir()
    (root / "index.html").write_text("INDEX", encoding="utf-8")

    port = _free_port()
    local = f"127.0.0.1:{port}"
    refused = [
        ("DELETE", "/api/repo?repo=demo", TUNNEL_HOST, ()),
        ("POST", "/api/analyze", TUNNEL_HOST, ()),
        ("POST", "/api/embed", TUNNEL_HOST, ()),
        ("POST", "/api/mcp", TUNNEL_HOST, ()),
        ("POST", "/api/query/extra", TUNNEL_HOST, ()),
        ("PUT", "/api/repo", TUNNEL_HOST, ()),
        ("DELETE", "/api/analyze/job-1", f"{TUNNEL_HOST}:443", ()),
        # A loopback Host on a request that a proxy forwarded is still a tunneled request.
        ("DELETE", "/api/repo?repo=xff", local, ("X-Forwarded-For: 203.0.113.7",)),
        ("DELETE", "/api/repo?repo=cf", local, ("Cf-Connecting-Ip: 203.0.113.7",)),
        ("DELETE", "/api/repo?repo=xff-empty", local, ("X-Forwarded-For:",)),
        ("DELETE", "/api/repo?repo=cf-empty", local, ("Cf-Connecting-Ip:",)),
        ("DELETE", "/api/repo?repo=suffix", "127.0.0.1.example.com", ()),
        ("DELETE", "/api/query", TUNNEL_HOST, ()),
        ("POST", "/api/query/", TUNNEL_HOST, ()),
    ]
    forwarded = [
        ("GET", "/api/repos", TUNNEL_HOST, ()),
        ("HEAD", "/api/health", TUNNEL_HOST, ()),
        ("GET", "/api/file?repo=demo&path=a.py", TUNNEL_HOST, ()),
        ("POST", "/api/query", TUNNEL_HOST, ()),
        ("POST", "/api/search?repo=demo", TUNNEL_HOST, ()),
        # A browser or curl on this machine keeps every route.
        ("DELETE", "/api/repo?repo=local", local, ()),
        ("POST", "/api/analyze", f"LocalHost:{port}", ()),
        ("POST", "/api/embed", f"[::1]:{port}", ()),
    ]
    with _recording_backend() as (api_port, seen):
        with _serving([str(proxy(tmp_path)), str(root), str(port)], tmp_path, port, {"API_PORT": str(api_port)}):
            refused_responses = [(row, _raw_request(port, *row)) for row in refused]
            forwarded_responses = [(row, _raw_request(port, *row)) for row in forwarded]

    for row, response in refused_responses:
        assert _status(response) == 403, (row, response)
    for row, response in forwarded_responses:
        assert _status(response) == 200 and ("BACKEND" in response or row[0] == "HEAD"), (row, response)
    assert seen == [(method, target) for method, target, _host, _headers in forwarded]
