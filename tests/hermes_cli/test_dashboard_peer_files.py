"""``/api/peer/files``: a pass with ``agents:files`` reads and writes the agent's workspace and skills,
and nothing else of its home."""
from __future__ import annotations

import asyncio
import hashlib

import pytest

from hermes_cli import web_server
from hermes_cli.profiles import get_profile_dir
from hermes_constants import get_hermes_home
from tests.hermes_cli import test_dashboard_peer_access as peer_access

peer = peer_access.peer  # the fixture: an agent that takes passes, with a recording gateway behind it
_bearer = peer_access._bearer
PeerPassStub = peer_access.PeerPassStub

SKILL = "---\nname: greet\ndescription: Use when greeting.\n---\n\n# Greet\n\nSay hello.\n"


@pytest.fixture
def files(peer, monkeypatch):
    monkeypatch.setattr(PeerPassStub, "passes", {**PeerPassStub.passes, "pass-files": ("usr_files", ("agents:files",))})

    def call(method, path, token="pass-files", headers=None, **kwargs):
        return peer.client.request(method, f"/api/peer/files{path}", headers={**_bearer(token), **(headers or {})}, **kwargs)
    call.peer = peer
    return call


def test_a_file_round_trips_with_its_digest(files):
    data = bytes(range(256)) * 5000
    digest = hashlib.sha256(data).hexdigest()
    put = files("PUT", "/workspace/in/data.bin", content=data, headers={"X-Content-SHA256": digest})
    assert put.status_code == 200, put.text
    on_disk = get_hermes_home() / "workspace" / "in" / "data.bin"
    assert put.json() == {"path": "workspace/in/data.bin", "file": str(on_disk.resolve()), "size": len(data), "sha256": digest}
    assert on_disk.read_bytes() == data

    got = files("GET", "/workspace/in/data.bin")
    assert got.content == data and got.headers["x-content-sha256"] == digest
    part = files("GET", "/workspace/in/data.bin", headers={"Range": "bytes=10-19"})
    assert part.status_code == 206 and part.content == data[10:20]

    listed = files("GET", "?dir=workspace/in").json()["entries"]
    assert [(entry["path"], entry["size"]) for entry in listed] == [("workspace/in/data.bin", len(data))]
    assert files("DELETE", "/workspace/in/data.bin").status_code == 200
    assert files("GET", "/workspace/in/data.bin").status_code == 404
    assert files.peer.seen == []  # served here, never forwarded


def test_a_refused_upload_leaves_the_old_file_and_no_partial_one(files, monkeypatch):
    assert files("PUT", "/workspace/a.txt", content=b"old").status_code == 200
    wrong = files("PUT", "/workspace/a.txt", content=b"new", headers={"X-Content-SHA256": "0" * 64})
    assert wrong.status_code == 422
    monkeypatch.setattr(web_server, "_MANAGED_FILE_MAX_BYTES", 4)
    assert files("PUT", "/workspace/a.txt", content=b"too long").status_code == 413
    assert files("PUT", "/workspace/a.txt", content=iter([b"too ", b"long"])).status_code == 413
    workspace = get_hermes_home() / "workspace"
    assert [path.name for path in workspace.iterdir()] == ["a.txt"] and (workspace / "a.txt").read_bytes() == b"old"


@pytest.mark.parametrize("token", ["pass-message", "pass-control", "pass-dashboard"])
@pytest.mark.parametrize("method", ["GET", "PUT", "DELETE"])
def test_only_a_files_pass_reaches_files(files, method, token):
    resp = files(method, "/workspace/a.txt", token=token)
    assert resp.status_code == 403 and resp.json()["error"] == "insufficient_scope"


def test_a_files_pass_opens_nothing_else(files):
    for method, path in (("GET", "/v1/capabilities"), ("POST", "/v1/runs"), ("GET", "/api/jobs")):
        resp = files.peer.client.request(method, f"/api/peer{path}", headers=_bearer("pass-files"), json={"input": "hi"})
        assert resp.status_code == 403, (path, resp.text)
    assert files.peer.seen == []


OUTSIDE = ["/config.yaml", "/sessions/x.json", "/workspace/../config.yaml", "/workspace/%2e%2e/config.yaml",
           "/workspace/..%2Fconfig.yaml", "/workspace/out/state.db", "/workspace/link.txt", "/workspace/.env",
           "/workspace/sub/config.yaml"]


@pytest.mark.parametrize("path", OUTSIDE)
def test_no_path_leads_out_of_the_workspace_or_to_a_credential(files, path):
    home = get_hermes_home()
    (home / "workspace" / "sub").mkdir(parents=True)
    secrets = [home / "config.yaml", home / "state.db", home / "workspace" / ".env", home / "workspace" / "sub" / "config.yaml"]
    before = {}
    for secret in secrets:
        if not secret.exists():
            secret.write_text("secret", encoding="utf-8")
        before[secret] = secret.read_bytes()
    (home / "workspace" / "out").symlink_to(home)
    (home / "workspace" / "link.txt").symlink_to(home / "state.db")
    for method in ("GET", "PUT", "DELETE"):
        resp = files(method, path, content=b"x" if method == "PUT" else None)
        assert resp.status_code in {400, 403, 404}, (method, path, resp.status_code, resp.text)
    assert {secret: secret.read_bytes() for secret in secrets} == before
    names = {entry["path"] for entry in files("GET", "").json()["entries"]}
    assert names == {"workspace/sub"}


def test_a_skill_deploys_through_the_skill_writer(files):
    early = files("PUT", "/skills/greet/scripts/hi.sh", content=b"echo hi\n")
    assert early.status_code == 404, early.text
    assert files("PUT", "/skills/greet/SKILL.md", content=SKILL.encode()).status_code == 200
    assert files("PUT", "/skills/greet/scripts/hi.sh", content=b"echo hi\n").status_code == 200
    changed = SKILL.replace("Say hello.", "Wave.")
    assert files("PUT", "/skills/greet/SKILL.md", content=changed.encode()).status_code == 200
    root = get_hermes_home() / "skills" / "greet"
    assert (root / "SKILL.md").read_text(encoding="utf-8") == changed
    assert files("GET", "/skills/greet/scripts/hi.sh").content == b"echo hi\n"
    assert files("DELETE", "/skills/greet").status_code == 200 and not root.exists()


@pytest.mark.parametrize(("path", "content", "status"), [
    ("/skills/greet/SKILL.md", b"no frontmatter", 400), ("/skills/greet/SKILL.md", b"\xff\xfe", 415),
    ("/skills/.locks/SKILL.md", SKILL.encode(), 400), ("/skills/greet", SKILL.encode(), 400)])
def test_the_skill_writers_rules_hold(files, path, content, status):
    assert files("PUT", path, content=content).status_code == status
    assert not (get_hermes_home() / "skills" / "greet").exists()


def test_a_skill_path_the_disk_refuses_is_a_conflict_not_an_error(files):
    assert files("PUT", "/skills/greet/SKILL.md", content=SKILL.encode()).status_code == 200
    scripts = get_hermes_home() / "skills" / "greet" / "scripts"
    (scripts / "sub").mkdir(parents=True)
    (scripts / "sub" / "a.sh").write_text("a", encoding="utf-8")
    (scripts / "logo.bin").write_bytes(b"\xff\xfe")
    for method, path in (("PUT", "sub"), ("DELETE", "sub"), ("PUT", "sub/a.sh/b.sh"), ("PUT", "logo.bin")):
        resp = files(method, f"/skills/greet/scripts/{path}", content=b"x" if method == "PUT" else None)
        assert resp.status_code == 409, (method, path, resp.status_code, resp.text)
    assert (scripts / "sub" / "a.sh").read_text(encoding="utf-8") == "a"
    assert (scripts / "logo.bin").read_bytes() == b"\xff\xfe"


def test_without_a_profile_files_are_those_of_the_home_being_served(files, tmp_path, monkeypatch):
    """A HERMES_HOME that is no profile's directory: "the default profile" would be someone else's home."""
    other = tmp_path / "custom-home"
    other.mkdir()
    monkeypatch.setattr(peer_access.peer_routes, "get_hermes_home", lambda: other)
    assert files("PUT", "/workspace/a.txt", content=b"hi").status_code == 200
    assert (other / "workspace" / "a.txt").read_bytes() == b"hi"
    assert not (get_hermes_home() / "workspace" / "a.txt").exists()


def test_an_upload_cut_off_midway_keeps_the_old_file(files):
    assert files("PUT", "/workspace/a.txt", content=b"old").status_code == 200
    path = "/api/peer/files/workspace/a.txt"
    incoming = [{"type": "http.disconnect"}, {"type": "http.request", "body": b"new", "more_body": True}]
    sent = []

    async def receive():
        return incoming.pop() if incoming else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "PUT", "scheme": "https", "path": path, "raw_path": path.encode(), "query_string": b"",
             "root_path": "", "client": ("198.51.100.9", 40000), "server": ("agent.example.com", 443),
             "headers": [(b"host", b"agent.example.com"), (b"authorization", b"Bearer pass-files")]}
    asyncio.run(web_server.app(scope, receive, send))  # answered, not raised
    workspace = get_hermes_home() / "workspace"
    assert [entry.name for entry in workspace.iterdir()] == ["a.txt"]
    assert (workspace / "a.txt").read_bytes() == b"old"


def test_a_profile_prefix_reaches_that_profiles_files(files):
    client = files.peer.client
    put = client.put("/api/peer/p/work/files/workspace/a.txt", headers=_bearer("pass-files"), content=b"hi")
    assert put.status_code == 200, put.text
    skill = client.put("/api/peer/p/work/files/skills/greet/SKILL.md", headers=_bearer("pass-files"), content=SKILL.encode())
    assert skill.status_code == 200, skill.text
    work = get_profile_dir("work")
    assert (work / "workspace" / "a.txt").read_bytes() == b"hi" and (work / "skills" / "greet" / "SKILL.md").exists()
    assert not (get_hermes_home() / "workspace" / "a.txt").exists()
    assert client.get("/api/peer/p/nosuch/files", headers=_bearer("pass-files")).status_code == 404
