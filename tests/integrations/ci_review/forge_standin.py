"""Loopback GitHub/GitLab REST stand-in for the CI review publisher.

Serves only the endpoints the publisher calls, from in-memory state the test mutates:
``head`` (current head commit), ``open``, ``fork``, ``ancestry`` ("ahead"/"diverged"),
``touched`` (paths changed since the reviewed commit) and ``comments`` (id -> (author, body)).
Every write is appended to ``writes`` so a test can count them.
"""

from __future__ import annotations

import json
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class ForgeState:
    def __init__(self, forge: str, publisher: str = "github-actions[bot]"):
        self.forge, self.publisher = forge, publisher
        self.head, self.open, self.fork = "a" * 40, True, False
        self.ancestry, self.touched = "ahead", set()
        self.comments: dict[int, tuple[str, str]] = {}
        self.writes: list[tuple[str, int]] = []
        self._next = 100

    def add_comment(self, author: str, body: str) -> int:
        self._next += 1
        self.comments[self._next] = (author, body)
        return self._next


def _github(state: ForgeState, method: str, path: str, body: dict | None):
    if re.fullmatch(r"/repos/[^/]+/[^/]+/pulls/\d+", path):
        repo = "fork/repo" if state.fork else "org/repo"
        return {"state": "open" if state.open else "closed", "head": {"sha": state.head, "repo": {"full_name": repo}}}
    if re.fullmatch(r"/repos/[^/]+/[^/]+/issues/\d+/comments", path):
        if method == "POST":
            cid = state.add_comment(state.publisher, body["body"])
            state.writes.append(("create", cid))
            return {"id": cid}
        return [{"id": i, "user": {"login": a}, "body": b} for i, (a, b) in state.comments.items()]
    if m := re.fullmatch(r"/repos/[^/]+/[^/]+/issues/comments/(\d+)", path):
        cid = int(m.group(1))
        state.comments[cid] = (state.comments[cid][0], body["body"])
        state.writes.append(("update", cid))
        return {"id": cid}
    if re.fullmatch(r"/repos/[^/]+/[^/]+/compare/.+", path):
        return {"status": state.ancestry, "files": [{"filename": p} for p in sorted(state.touched)]}
    return None


def _gitlab(state: ForgeState, method: str, path: str, body: dict | None, query: dict):
    if path == "/api/v4/user":
        return {"id": 7, "username": state.publisher}
    if re.fullmatch(r"/api/v4/projects/[^/]+/merge_requests/\d+", path):
        return {"state": "opened" if state.open else "closed", "sha": state.head,
                "source_project_id": 2 if state.fork else 1, "target_project_id": 1}
    if re.fullmatch(r"/api/v4/projects/[^/]+/merge_requests/\d+/notes", path):
        if method == "POST":
            cid = state.add_comment(state.publisher, body["body"])
            state.writes.append(("create", cid))
            return {"id": cid}
        return [{"id": i, "author": {"username": a}, "body": b} for i, (a, b) in state.comments.items()]
    if m := re.fullmatch(r"/api/v4/projects/[^/]+/merge_requests/\d+/notes/(\d+)", path):
        cid = int(m.group(1))
        state.comments[cid] = (state.comments[cid][0], body["body"])
        state.writes.append(("update", cid))
        return {"id": cid}
    if path.endswith("/repository/merge_base"):
        base = query["refs[]"][0]
        return {"id": base if state.ancestry == "ahead" else "f" * 40}
    if path.endswith("/repository/compare"):
        return {"diffs": [{"new_path": p, "old_path": p} for p in sorted(state.touched)]}
    return None


class ForgeStandIn:
    def __init__(self, state: ForgeState):
        self.state = state
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _serve(self):
                parsed = urllib.parse.urlsplit(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length)) if length else None
                query = urllib.parse.parse_qs(parsed.query)
                if outer.state.forge == "github":
                    data = _github(outer.state, self.command, parsed.path, body)
                else:
                    data = _gitlab(outer.state, self.command, parsed.path, body, query)
                payload = json.dumps(data).encode()
                self.send_response(404 if data is None else 200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = do_PATCH = do_PUT = _serve

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def api_url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}" + ("/api/v4" if self.state.forge == "gitlab" else "")

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
