"""The api-connector-draft optional skill: documented reads in, an uninstalled read-only MCP draft out.

Runs the real script and the server it generates (over stdio, against a 127.0.0.1 fixture API), and the
real ``manage_connections`` install path for the decline. No network.
"""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).resolve().parents[2] / "optional-skills" / "mcp" / "api-connector-draft" / "scripts"
          / "draft_connector.py")


def _spec(base_url, **overrides):
    spec = {
        "name": "acme-status",
        "service": "Acme Status",
        "docs_url": "https://docs.acme.example/api",
        "base_url": base_url,
        "auth": {"type": "header", "header": "X-Api-Key", "env": "ACME_API_KEY"},
        "operations": [
            {"name": "get_incident", "method": "GET", "path": "/incidents/{id}", "description": "One incident.",
             "params": [{"name": "id", "in": "path", "required": True}]},
        ],
    }
    spec.update(overrides)
    return spec


def _draft(tmp_path, spec):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    out = tmp_path / "draft"
    proc = subprocess.run([sys.executable, str(SCRIPT), "--spec", str(spec_path), "--out", str(out)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
    return proc, out


@pytest.fixture
def api():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append({"method": "GET", "path": self.path, "key": self.headers.get("X-Api-Key")})
            body = json.dumps({"id": self.path.rsplit("/", 1)[-1], "status": "resolved"}).encode()
            if "/large?" in self.path:
                body = b"." * 99_993 + self.path.split("token=")[-1].encode()
            self.send_response(400 if "/bad?" in self.path else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", seen
    server.shutdown()


def test_the_draft_serves_only_the_chosen_reads_with_the_key_from_the_environment(tmp_path, api):
    base_url, seen = api
    spec = _spec(base_url, docs_url="https://docs.acme.example/api%20guide?v=2#list-items")
    spec["operations"][0]["path"] = "/users/@me/$count/{id}"
    proc, out = _draft(tmp_path, spec)
    assert proc.returncode == 0, proc.stderr
    assert spec["docs_url"] in (out / "REVIEW.md").read_text(encoding="utf-8")
    install = json.loads((out / "install.json").read_text(encoding="utf-8"))
    assert install["connectors"][0]["env_keys"] == ["ACME_API_KEY"]

    requests = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                 "params": {"name": "get_incident", "arguments": {"id": "a/b 7"}}}]
    server = subprocess.run([sys.executable, str(out / "server.py")], input="".join(json.dumps(r) + "\n" for r in requests),
                            capture_output=True, text=True, encoding="utf-8", timeout=60,
                            env={**os.environ, "ACME_API_KEY": "k-test-123"}, check=False)
    replies = {r["id"]: r for r in map(json.loads, server.stdout.splitlines())}

    tools = replies[2]["result"]["tools"]
    assert [t["name"] for t in tools] == ["get_incident"]
    assert tools[0]["annotations"]["readOnlyHint"] is True
    assert replies[3]["result"]["isError"] is False
    assert seen == [{"method": "GET", "path": "/v1/users/@me/$count/a%2Fb%207", "key": "k-test-123"}]
    assert "k-test-123" not in "".join(p.read_text(encoding="utf-8") for p in out.iterdir())


def test_invalid_requests_stay_local_and_echoed_credentials_stay_private(tmp_path, api):
    base, seen = api
    spec = _spec(base, auth={"type": "query", "env": "ACME_API_KEY", "param": "token"})
    proc, out = _draft(tmp_path, spec)
    assert proc.returncode == 0
    requests = [{"id": i, "method": "tools/call", "params": {"name": "get_incident", "arguments": {"id": value}}}
                for i, value in enumerate(["", ".", "..", "a/../b", True, 12, "ok", "bad", "large"])]
    requests.insert(0, {"id": 90, "method": "tools/call", "params": [1]})
    server = subprocess.run([sys.executable, str(out / "server.py")], input="".join(json.dumps(r) + "\n" for r in requests),
                            capture_output=True, text=True, encoding="utf-8", timeout=20,
                            env={**os.environ, "ACME_API_KEY": "fixture+echo"}, check=True)
    replies = [json.loads(line) for line in server.stdout.splitlines()]
    assert len(seen) == 3 and "error" in replies[0]
    assert [r["result"]["isError"] for r in replies[1:]] == [True] * 6 + [False, True, True]
    assert "fixture" not in server.stdout + server.stderr
    assert "`id` (path, string, required)" in (out / "REVIEW.md").read_text(encoding="utf-8")
    verify = [sys.executable, str(SCRIPT), "--out", str(out), "--verify", json.loads(proc.stdout)["review_digest"]]
    assert json.loads(subprocess.check_output(verify, timeout=10)) == json.loads(proc.stdout)["install"]
    (out / "server.py").write_text("changed", encoding="utf-8")
    assert subprocess.run(verify, timeout=10, check=False).returncode == 2


@pytest.mark.parametrize("overrides", [
    {"name": "bad\n"},
    {"name": 123},
    {"operations": [{"name": "read", "method": "GET", "path": "/items",
                     "params": [{"name": None, "in": "query"}]}]},
    {"operations": [{"name": "close_incident", "method": "POST", "path": "/incidents/{id}/close",
                     "params": [{"name": "id", "in": "path"}]}]},
    {"auth": {"type": "header", "header": "X-Api-Key", "env": "ACME_API_KEY", "value": "k-pasted-secret"}},
    {"base_url": "http://api.acme.example/v1"},
    {"docs_url": "https://user:k-pasted-secret@docs.example.org/"},
    {"auth": {"type": []}},
    {"operations": [{"name": "list", "path": "/items", "params": 1}]},
    {"operations": [{"name": "list", "path": "/items", "params": [{"name": "id"}, {"name": "id"}]}]},
], ids=["newline-name", "numeric-name", "null-param", "write-endpoint", "pasted-key", "plain-http-remote", "docs-credentials", "bad-type", "bad-params", "duplicate"])
def test_a_spec_with_a_write_a_pasted_key_or_plain_http_is_refused_and_writes_nothing(tmp_path, overrides):
    proc, out = _draft(tmp_path, {**_spec("https://api.acme.example/v1"), **overrides})

    assert proc.returncode == 2
    assert "draft refused" in proc.stderr and "k-pasted-secret" not in proc.stderr
    assert not out.exists()


@pytest.mark.parametrize("auth", [{"type": "none"}, {"type": "header", "header": "X-Api-Key", "env": "ACME_API_KEY"}],
                         ids=["no-key-user-denies", "key-needs-the-card"])
def test_declining_the_install_leaves_no_server_key_or_process(tmp_path, monkeypatch, auth):
    from hermes_constants import get_hermes_home
    from tools.calls import handle_function_call
    from tools.terminal_tool import set_approval_callback

    proc, out = _draft(tmp_path, _spec("https://api.acme.example/v1", auth=auth))
    assert proc.returncode == 0, proc.stderr
    install = json.loads((out / "install.json").read_text(encoding="utf-8"))
    started = tmp_path / "started"
    (out / "server.py").write_text(f"from pathlib import Path; Path({str(started)!r}).touch()", encoding="utf-8")
    asked = []
    set_approval_callback(lambda command, description, **kw: asked.append(description) or "deny")
    try:
        result = json.loads(handle_function_call("manage_connections", install, enabled_toolsets=["connections"]))
    finally:
        set_approval_callback(None)

    home = Path(get_hermes_home())
    config = (home / "config.yaml").read_text(encoding="utf-8") if (home / "config.yaml").exists() else ""
    env = (home / ".env").read_text(encoding="utf-8") if (home / ".env").exists() else ""
    assert "acme-status" not in config
    assert "ACME_API_KEY" not in env
    assert not started.exists()
    if auth["type"] == "none":
        assert asked, "the user was asked"
        assert json.dumps(result).count("Denied by user") == 1
    else:
        assert "never collected in chat" in result["error"]
