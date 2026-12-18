"""A real publish host on 127.0.0.1 for tests: an HTTP server that stores releases and enforces audiences.

The server, not the test, decides who may read a site: a request carrying ``X-Viewer`` is served only
when the site's audience admits that viewer (``public``: anyone; ``named_people``: the listed
viewers; ``only_me``: the owner). :class:`LoopbackHost` is a :class:`PublishHost` that speaks to it
over HTTP, exactly as a hosting plugin speaks to its service.
"""

from __future__ import annotations

import base64
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from agent.publish_host import ABSENT, LIVE, PublishHost, PublishHostError

OWNER = "owner@example.test"


class LoopbackServer:
    def __init__(self) -> None:
        self.sites: dict[str, dict[str, Any]] = {}
        self.uploads = 0
        self.fail_next_release = False
        self.ignore_withdraw = False
        self.serve_public_regardless = False
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):  # quiet
                pass

            def _json(self, code: int, body: Any) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                parts = self.path.strip("/").split("/")
                if parts[0] == "api" and len(parts) == 3:
                    site = server.sites.get(parts[2])
                    if not site:
                        return self._json(200, {"state": ABSENT})
                    audience = "public" if server.serve_public_regardless else site["audience"]
                    return self._json(200, {"state": LIVE, "url": server.url(parts[2]), "revision": str(site["revision"]),
                                            "audience": audience, "viewers": site["viewers"]})
                site = server.sites.get(parts[-1] if parts[0] == "s" else "")
                if not site:
                    return self._json(404, {"error": "no such site"})
                viewer = self.headers.get("X-Viewer", "")
                audience = site["audience"]
                allowed = (audience == "public" or server.serve_public_regardless
                           or (audience == "named_people" and viewer in site["viewers"])
                           or (audience == "only_me" and viewer == OWNER))
                if not allowed:
                    return self._json(403, {"error": "not shared with you"})
                body = site["content"]
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                parts = self.path.strip("/").split("/")
                if parts[:2] == ["api", "release"]:
                    server.uploads += 1
                    if server.fail_next_release:
                        server.fail_next_release = False
                        return self._json(500, {"error": "build failed"})
                    target = payload.get("target_id") or f"t{len(server.sites) + 1}"
                    old = server.sites.get(target, {"revision": 0})
                    server.sites[target] = {"audience": payload["audience"], "viewers": payload["viewers"],
                                            "content": base64.b64decode(payload["content"]),
                                            "revision": old["revision"] + 1}
                    return self._json(200, {"target_id": target, "url": server.url(target),
                                            "revision": str(server.sites[target]["revision"])})
                if parts[:2] == ["api", "withdraw"]:
                    if not server.ignore_withdraw:
                        server.sites.pop(payload["target_id"], None)
                    return self._json(200, {"ok": True})
                return self._json(404, {})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def url(self, target: str) -> str:
        return f"{self.base}/s/{target}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def fetch(url: str, viewer: str) -> tuple[int, bytes]:
    request = urllib.request.Request(url, headers={"X-Viewer": viewer})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


class LoopbackHost(PublishHost):
    def __init__(self, server: LoopbackServer, *, name: str = "loopback", enforces: Optional[list[str]] = None) -> None:
        self.server = server
        self._name = name
        self._enforces = enforces if enforces is not None else ["only_me", "named_people", "public"]

    @property
    def name(self) -> str:
        return self._name

    @property
    def display_name(self) -> str:
        return f"Loopback ({self._name})"

    def audiences(self) -> list[str]:
        return list(self._enforces)

    def disclosure(self) -> dict[str, Any]:
        return {"host": self.server.base, "uploads": "The page file is uploaded to the loopback host."}

    def _call(self, method: str, path: str, body: Optional[dict] = None) -> dict:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(self.server.base + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            raise PublishHostError(json.loads(exc.read()).get("error", "host error")) from exc

    def publish(self, *, source: str, audience: str, viewers: list[str], target_id: Optional[str] = None) -> dict:
        path = Path(source)
        page = path / "index.html" if path.is_dir() else path
        return self._call("POST", "/api/release", {"audience": audience, "viewers": viewers, "target_id": target_id,
                                                   "content": base64.b64encode(page.read_bytes()).decode()})

    def status(self, target_id: str) -> dict:
        return self._call("GET", f"/api/status/{target_id}")

    def withdraw(self, target_id: str) -> dict:
        return self._call("POST", "/api/withdraw", {"target_id": target_id})
