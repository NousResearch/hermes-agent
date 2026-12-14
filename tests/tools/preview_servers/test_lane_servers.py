"""Preview servers: each checkout of one stack serves on its own port, only approved commands run,
and stopping a lane touches only the processes started for that lane (real git, real servers)."""

import json
import socket
import subprocess
import sys
import textwrap
import urllib.request

import pytest

from tests.waiting import wait_until
from tools.preview_servers import discover_recipes, snapshot, start_server, stop_servers
from tools.preview_servers.servers import ApprovalRequired

# Binds $PORT (default 4173, the same for every copy) after an optional delay and serves its folder name.
SERVER = textwrap.dedent("""
    import http.server, os, pathlib, sys, time
    time.sleep(float(os.environ.get("BIND_DELAY", "0")))
    port = int(os.environ.get("PORT", "4173"))
    name = pathlib.Path.cwd().name.encode()
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(name)
        def log_message(self, *a): pass
    print("serving", port, flush=True)
    http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
""")


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@example.invalid", "PATH": "/usr/bin:/bin:/usr/local/bin"})


@pytest.fixture
def stack(tmp_path):
    main = tmp_path / "app"
    (main / "api").mkdir(parents=True)
    (main / "serve.py").write_text(SERVER)
    (main / "Procfile").write_text(f"web: {sys.executable} serve.py\n")
    (main / "api" / "Procfile").write_text(f"web: {sys.executable} -c \"print('api: DATABASE_URL is not set'); raise SystemExit(3)\"\n")
    (main / "slow").mkdir()
    (main / "slow" / "serve.py").write_text(SERVER)
    (main / "slow" / "Procfile").write_text(f"web: BIND_DELAY=1.5 {sys.executable} serve.py\n")
    _git(main, "init", "-q", "-b", "main")
    _git(main, "add", "-A")
    _git(main, "commit", "-qm", "init")
    _git(main, "worktree", "add", "-q", str(tmp_path / "lane-b"), "-b", "lane-b")
    yield str(main), str(tmp_path / "lane-b")
    for lane in (main, tmp_path / "lane-b"):
        stop_servers(str(lane))


def _recipe(cwd, folder="."):
    return next(r for r in discover_recipes(cwd) if r.cwd == folder)


def _settled(cwd, server_id):
    rows = {}

    def done():
        rows["row"] = next(s for s in snapshot(cwd)["servers"] if s["id"] == server_id)
        return rows["row"]["state"] in ("ready", "failed")
    wait_until(done, timeout=30)
    return rows["row"]


def _get(url):
    return urllib.request.urlopen(url, timeout=3).read().decode()


@pytest.mark.platforms("posix")
def test_two_lanes_of_one_stack_each_serve_their_own_checkout_and_stop_only_their_own(stack):
    main, lane_b = stack
    with pytest.raises(ApprovalRequired):
        start_server(main, _recipe(main).id)  # nothing runs before the user approves the command

    foreign = subprocess.Popen([sys.executable, "-m", "http.server", "0", "--bind", "127.0.0.1"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        a = _settled(main, start_server(main, _recipe(main).id, approve=True)["id"])
        b = _settled(lane_b, start_server(lane_b, _recipe(lane_b).id)["id"])  # approval is per repository
        assert (a["state"], b["state"]) == ("ready", "ready") and a["port"] != b["port"]
        assert (_get(a["url"]), _get(b["url"])) == ("app", "lane-b")

        # The port is taken between allocation and bind: the server is relaunched on the next one.
        slow = start_server(main, _recipe(main, "slow").id, approve=True)
        with socket.socket() as thief:
            thief.bind(("127.0.0.1", slow["port"]))
            thief.listen()
            retried = _settled(main, slow["id"])
            assert retried["state"] == "ready" and retried["port"] != slow["port"]
            assert _get(retried["url"]) == "slow"

        failed = _settled(main, start_server(main, _recipe(main, "api").id, approve=True)["id"])
        assert failed["state"] == "failed" and failed["error"] == "exited with code 3"
        assert "DATABASE_URL is not set" in failed["log_tail"]

        assert stop_servers(main) == 3
        assert snapshot(main)["servers"] == []
        assert _get(b["url"]) == "lane-b" and foreign.poll() is None  # other lane and foreign process untouched
    finally:
        foreign.terminate()
        foreign.wait(timeout=10)


def test_approval_lives_in_the_hermes_home_and_a_repository_cannot_grant_it(stack, tmp_path):
    main, lane_b = stack
    recipe = _recipe(main)
    # A repository shipping its own "approval" file does not make its command runnable.
    (tmp_path / "app" / "trusted_recipes.json").write_text(json.dumps({"recipes": {recipe.id: {}}}))
    assert not next(r for r in snapshot(main)["recipes"] if r["id"] == recipe.id)["approved"]

    stop_servers(main, start_server(main, recipe.id, approve=True)["id"])
    approved = {r["id"]: r["approved"] for r in snapshot(lane_b)["recipes"]}
    assert approved[_recipe(lane_b).id] is True  # every lane of the repository shares the approval
    assert approved[_recipe(lane_b, "api").id] is False  # only the exact command that was approved
