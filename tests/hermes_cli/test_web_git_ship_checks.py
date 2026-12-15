"""The Review pane's PR row reads check state through the gateway's ship-info route.

Drives the real ``gh`` binary against a stand-in GitHub API served on a unix socket (gh's own
``http_unix_socket`` config key), so the JSON fields gh emits for ``statusCheckRollup`` are the real
ones. Contract: the PR's head SHA, the checkout's HEAD and each check (with its log URL) reach the
pane; a signed-out gh and a failed lookup are distinguishable from "this branch has no PR".
"""

import http.server
import json
import shutil
import socketserver
import subprocess
import threading

import pytest

from hermes_cli import web_git

pytestmark = [
    pytest.mark.platforms("posix"),
    pytest.mark.skipif(shutil.which("gh") is None, reason="needs the GitHub CLI"),
]

_CHECKS = [
    {"__typename": "CheckRun", "name": "lint", "status": "COMPLETED", "conclusion": "SUCCESS",
     "detailsUrl": "https://github.com/o/r/actions/runs/1/job/1", "startedAt": "2026-12-14T10:00:00Z",
     "completedAt": "2026-12-14T10:05:00Z", "checkSuite": {"workflowRun": {"workflow": {"name": "CI"}}}},
    {"__typename": "StatusContext", "context": "preview", "state": "FAILURE",
     "targetUrl": "https://example.invalid/preview", "description": "", "createdAt": "2026-12-14T10:00:00Z"},
]


class _GitHub(http.server.BaseHTTPRequestHandler):
    mode = "ok"
    head = ""

    def _reply(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        code, out = 200, {"login": "rig-user"}
        if self.mode == "signed_out":
            code, out = 401, {"message": "Bad credentials"}
        elif self.path.startswith("/graphql") and self.mode == "down":
            code, out = 502, {"message": "Server Error"}
        elif self.path.startswith("/graphql"):
            pr = {"url": "https://github.com/o/r/pull/42", "state": "OPEN", "number": 42, "id": "PR_1",
                  "headRefName": "feat/clean", "headRefOid": self.head, "baseRefName": "main",
                  "isCrossRepository": False, "headRepositoryOwner": {"id": "U_1", "login": "o"},
                  "statusCheckRollup": {"nodes": [{"commit": {"statusCheckRollup": {"contexts": {
                      "nodes": _CHECKS, "pageInfo": {"hasNextPage": False, "endCursor": ""}}}}}]}}
            branch = body.get("variables", {}).get("headRefName")
            out = {"data": {"repository": {"pullRequests": {"nodes": [pr] if branch == "feat/clean" else []},
                                           "defaultBranchRef": {"name": "main"}}}}
        data = json.dumps(out).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("X-Oauth-Scopes", "repo")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = _reply

    def address_string(self):
        return "unix"

    def log_message(self, format, *args):
        pass


@pytest.fixture
def github(tmp_path, monkeypatch):
    class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
        daemon_threads = True

    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q", "-b", "feat/clean"], cwd=repo, check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "init"], cwd=repo, check=True)
    subprocess.run(["git", "remote", "add", "origin", "https://github.com/o/r.git"], cwd=repo, check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True)
    # Relative socket path: gh resolves it against its cwd (the repo), and it stays under the
    # AF_UNIX path limit however deep tmp_path is.
    monkeypatch.chdir(repo)
    (repo / ".git" / "info" / "exclude").write_text("gh.sock\n")
    server = _Server("gh.sock", type("GitHub", (_GitHub,), {"head": head.stdout.strip()}))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cfg = tmp_path / "gh"
    cfg.mkdir()
    (cfg / "config.yml").write_text("http_unix_socket: gh.sock\n")
    (cfg / "hosts.yml").write_text("github.com:\n    oauth_token: fake\n    user: rig-user\n")
    monkeypatch.setenv("GH_CONFIG_DIR", str(cfg))
    monkeypatch.setenv("GH_NO_UPDATE_NOTIFIER", "1")
    for var in ("GH_TOKEN", "GITHUB_TOKEN", "GH_HOST", "GH_REPO"):
        monkeypatch.delenv(var, raising=False)
    yield repo, server.RequestHandlerClass, head.stdout.strip()
    server.shutdown()
    server.server_close()


def test_ship_info_carries_head_sha_and_checks_with_log_links(github):
    repo, _handler, head = github

    info = web_git.review_ship_info(str(repo))

    assert info["ghReady"] is True and info["localSha"] == head
    assert info["pr"]["headSha"] == head and info["pr"]["branch"] == "feat/clean"
    assert info["pr"]["checks"] == [
        {"kind": "run", "name": "lint", "status": "COMPLETED", "conclusion": "SUCCESS", "state": "",
         "url": "https://github.com/o/r/actions/runs/1/job/1"},
        {"kind": "status", "name": "preview", "status": "", "conclusion": "", "state": "FAILURE",
         "url": "https://example.invalid/preview"},
    ]


def test_unanswered_lookups_are_not_reported_as_no_pr(github):
    repo, handler, _head = github

    handler.mode = "down"
    down = web_git.review_ship_info(str(repo))
    assert down["ghReady"] is True and down["pr"] is None and down["prLookupFailed"] is True

    handler.mode = "signed_out"
    assert web_git.review_ship_info(str(repo)) == {"ghReady": False, "pr": None}

    handler.mode = "ok"
    subprocess.run(["git", "checkout", "-q", "-b", "no-pr"], cwd=repo, check=True)
    none = web_git.review_ship_info(str(repo))
    assert none["pr"] is None and none["prLookupFailed"] is False
