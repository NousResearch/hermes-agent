"""Preview servers: each checkout of one stack serves on its own port, only approved commands run,
a server is Ready only once its own process tree listens, and stop/restart touch only the processes
the calling profile started for that lane (real git, real servers, real foreign listeners)."""

import json
import subprocess
import sys
import textwrap
import urllib.request

import pytest

from tests.waiting import wait_until
from tools.preview_servers import discover_recipes, restart_server, snapshot, start_server, stop_servers
from tools.preview_servers import servers as servers_mod
from tools.preview_servers.servers import ApprovalRequired

# Binds $PORT (default 4173, the same for every copy) after an optional delay and serves its folder name.
SERVER = textwrap.dedent("""
    import http.server, os, pathlib, sys, time
    print("compiling", flush=True)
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


def _procfile(folder, line):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "serve.py").write_text(SERVER)
    (folder / "Procfile").write_text(f"web: {line}\n")


@pytest.fixture
def stack(tmp_path):
    main = tmp_path / "app"
    py = sys.executable
    _procfile(main, f"{py} serve.py")                                   # frontend
    _procfile(main / "api", f"{py} serve.py")                           # backend
    _procfile(main / "broken", f"{py} -c \"print('api: DATABASE_URL is not set'); raise SystemExit(3)\"")
    _procfile(main / "slow", f"BIND_DELAY=2 {py} serve.py")
    _procfile(main / "hang", f"BIND_DELAY=600 {py} serve.py")
    _git(main, "init", "-q", "-b", "main")
    _git(main, "add", "-A")
    _git(main, "commit", "-qm", "init")
    _git(main, "worktree", "add", "-q", str(tmp_path / "lane-b"), "-b", "lane-b")
    yield str(main), str(tmp_path / "lane-b")
    for lane in (main, tmp_path / "lane-b"):
        stop_servers(str(lane))


def _recipe(cwd, folder="."):
    return next(r for r in discover_recipes(cwd) if r.cwd == folder)


def _settled(cwd, server_id, *, seen=None):
    rows = {}

    def done():
        rows["row"] = next(s for s in snapshot(cwd)["servers"] if s["id"] == server_id)
        if seen is not None:
            seen.add(rows["row"]["port"])
        return rows["row"]["state"] in ("ready", "failed")
    wait_until(done, timeout=40, interval=0.05)
    return rows["row"]


def _get(url):
    return urllib.request.urlopen(url, timeout=3).read().decode()


def _foreign_http(port, marker):
    """An HTTP server this module never started, answering on *port*."""
    code = (f"import http.server\nclass H(http.server.BaseHTTPRequestHandler):\n"
            f"    def do_GET(self): self.send_response(200); self.end_headers(); self.wfile.write(b'{marker}')\n"
            f"    def log_message(self, *a): pass\n"
            f"http.server.HTTPServer(('127.0.0.1', {port}), H).serve_forever()\n")
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_until(lambda: _answers(port), timeout=10)
    return proc


def _answers(port):
    try:
        return _get(f"http://127.0.0.1:{port}") is not None
    except OSError:
        return False


@pytest.mark.platforms("posix")
def test_two_lanes_serve_their_own_checkout_ready_means_our_listener_and_stop_is_owner_only(stack):
    main, lane_b = stack
    with pytest.raises(ApprovalRequired):
        start_server(main, _recipe(main).id)  # nothing runs before the user approves the command

    foreign = []
    try:
        web = _settled(main, start_server(main, _recipe(main).id, approve=True)["id"])
        api = _settled(main, start_server(main, _recipe(main, "api").id, approve=True)["id"])
        b = _settled(lane_b, start_server(lane_b, _recipe(lane_b).id)["id"])  # approval is per repository
        assert (web["state"], api["state"], b["state"]) == ("ready", "ready", "ready")
        assert len({web["port"], api["port"], b["port"]}) == 3
        assert (_get(web["url"]), _get(api["url"]), _get(b["url"])) == ("app", "api", "lane-b")

        # Another program takes the port and answers HTTP while our server is still starting: that is
        # not our server being ready. The child is relaunched on another port and only that is Ready.
        slow = start_server(main, _recipe(main, "slow").id, approve=True)
        foreign.append(_foreign_http(slow["port"], "thief"))
        retried = _settled(main, slow["id"])
        assert retried["state"] == "ready" and retried["port"] != slow["port"]
        assert _get(retried["url"]) == "slow"

        failed = _settled(main, start_server(main, _recipe(main, "broken").id, approve=True)["id"])
        assert failed["state"] == "failed" and failed["error"] == "exited with code 3"
        assert "DATABASE_URL is not set" in failed["log_tail"]

        assert stop_servers(main) == 4
        assert snapshot(main)["servers"] == []
        assert _get(b["url"]) == "lane-b"  # the other lane is untouched
        assert _get(f"http://127.0.0.1:{slow['port']}") == "thief" and foreign[0].poll() is None
    finally:
        for proc in foreign:
            proc.terminate()
            proc.wait(timeout=10)


@pytest.mark.platforms("posix")
def test_each_profile_owns_its_servers_and_restart_rechecks_approval(stack, tmp_path, monkeypatch):
    main, _ = stack
    home_a, home_b = tmp_path / "home-a", tmp_path / "home-b"
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    mine = _settled(main, start_server(main, _recipe(main).id, approve=True)["id"])
    assert mine["state"] == "ready"

    # A second profile on the same checkout: it sees none of A's servers or logs, cannot restart or
    # stop them, and its own start needs its own approval.
    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert snapshot(main)["servers"] == []
    with pytest.raises(ValueError):
        restart_server(main, mine["id"])
    assert stop_servers(main) == 0
    with pytest.raises(ApprovalRequired):
        start_server(main, _recipe(main).id)
    theirs = _settled(main, start_server(main, _recipe(main).id, approve=True)["id"])
    assert theirs["state"] == "ready" and theirs["port"] != mine["port"]
    assert stop_servers(main) == 1
    assert _get(mine["url"]) == "app"  # A's server outlived B's Stop all

    # Back in A: Restart relaunches the same server; once the approval is withdrawn it refuses.
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    _get(mine["url"])  # a client connection leaves the port in TIME_WAIT, as a browser does
    again = _settled(main, restart_server(main, mine["id"])["id"])
    assert again["state"] == "ready" and again["process_id"] != mine["process_id"]
    assert again["url"] == mine["url"] and _get(again["url"]) == "app"  # the lane keeps its address
    (home_a / "preview" / "trusted_recipes.json").unlink()
    with pytest.raises(ApprovalRequired):
        restart_server(main, mine["id"])

    # A server that never answers fails at the deadline and keeps its log for the user.
    monkeypatch.setattr(servers_mod, "READY_TIMEOUT_SECONDS", 3.0)
    hung = _settled(main, start_server(main, _recipe(main, "hang").id, approve=True)["id"])
    assert hung["state"] == "failed" and hung["error"].startswith("no answer on")
    assert "compiling" in hung["log_tail"]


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
