"""Preview servers: each checkout of one stack serves on its own port, only approved commands run,
a server is Ready only once its own process tree listens, and stop/restart touch only the processes
the calling profile started for that lane (real git, real servers, real foreign listeners)."""

import concurrent.futures
import json
import socket
import threading
import subprocess
import sys
import textwrap
import urllib.request

import psutil
import pytest

from terminal_backends.process_registry import process_registry
from tests.waiting import wait_until
from tools.preview_servers import discover_recipes, restart_server, snapshot, start_server, stop_servers
from tools.preview_servers import servers as servers_mod
from tools.preview_servers.servers import ApprovalRequired

# Binds $BIND_HOST:$PORT (default 127.0.0.1:4173, the same for every copy) after an optional delay and
# serves its folder name (an IPv6 BIND_HOST is IPv6-only unless V6ONLY=0). GET /close drops the listener while the process lives on. With $THIEF_PIDS
# it also starts an unrelated program (outside its process tree) answering on 127.0.0.1 at its port.
SERVER = textwrap.dedent("""
    import http.server, os, pathlib, socket, subprocess, sys, threading, time
    print("compiling", flush=True)
    time.sleep(float(os.environ.get("BIND_DELAY", "0")))
    port = int(os.environ.get("PORT", "4173"))
    name = pathlib.Path.cwd().name.encode()
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(name)
            if self.path == "/close":
                threading.Thread(target=lambda: (httpd.shutdown(), httpd.server_close()), daemon=True).start()
        def log_message(self, *a): pass
    host = os.environ.get("BIND_HOST", "127.0.0.1")
    class S(http.server.HTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        def server_bind(self):
            if ":" in host and os.environ.get("V6ONLY") != "0":  # an IPv6 wildcard that opted out of IPv4
                self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            super().server_bind()
    httpd = S((host, port), H)
    print("serving", port, flush=True)
    if os.environ.get("THIEF_PIDS"):
        subprocess.Popen([sys.executable, os.environ["THIEF"], str(port), os.environ["THIEF_PIDS"]])
    time.sleep(float(os.environ.get("ACCEPT_DELAY", "0")))
    httpd.serve_forever()
    threading.Event().wait()
""")

# Launched as `thief.py PORT PIDFILE`: restarts itself detached and exits, so the server it becomes is
# no descendant of whoever launched it, then answers "thief" on 127.0.0.1:PORT until PIDFILE.stop exists.
THIEF = textwrap.dedent("""
    import http.server, os, subprocess, sys, threading, time
    port, pids = int(sys.argv[1]), sys.argv[2]
    if len(sys.argv) == 3:
        subprocess.Popen([sys.executable, __file__, *sys.argv[1:], str(os.getpid())], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        sys.exit(0)
    while os.getppid() == int(sys.argv[3]):
        time.sleep(0.02)
    with open(pids, "a") as f:
        f.write(f"{os.getpid()}\\n")
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b"thief")
        def log_message(self, *a): pass
    httpd = http.server.HTTPServer(("127.0.0.1", port), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    while not os.path.exists(pids + ".stop"):
        time.sleep(0.1)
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
    (main / "split" / "thief.py").parent.mkdir()
    (main / "split" / "thief.py").write_text(THIEF)
    _procfile(main / "split", f"BIND_HOST=127.0.0.2 THIEF=thief.py THIEF_PIDS={tmp_path / 'thieves'} {py} serve.py")
    (main / "v6only").mkdir()
    (main / "v6only" / "thief.py").write_text(THIEF)
    _procfile(main / "v6only", f"BIND_HOST=:: THIEF=thief.py THIEF_PIDS={tmp_path / 'thieves'} {py} serve.py")
    _procfile(main / "dual", f"BIND_HOST=:: V6ONLY=0 ACCEPT_DELAY=5 {py} serve.py")
    _git(main, "init", "-q", "-b", "main")
    _git(main, "add", "-A")
    _git(main, "commit", "-qm", "init")
    _git(main, "worktree", "add", "-q", str(tmp_path / "lane-b"), "-b", "lane-b")
    yield str(main), str(tmp_path / "lane-b")
    # Every profile's servers, whichever home the test left selected.
    for owned in list(servers_mod._servers.values()):
        for server in list(owned.values()):
            process_registry.kill_process(server.process_id)
    servers_mod._servers.clear()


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


@pytest.mark.platforms("linux")  # 127.0.0.2 is bindable on Linux's loopback only
def test_ready_needs_our_listener_on_the_url_address_and_lapses_when_it_leaves(stack, tmp_path, monkeypatch):
    main, _ = stack
    monkeypatch.setattr(servers_mod, "READY_TIMEOUT_SECONDS", 8.0)

    def hidden(*_a, **_k):  # the host's socket table hides other processes' owners (as macOS does)
        raise psutil.AccessDenied()
    monkeypatch.setattr(psutil, "net_connections", hidden)
    try:
        # Our server listens on 127.0.0.2 at its port while an unrelated program answers the URL's
        # 127.0.0.1 there: the page the URL shows is not ours, so it never becomes Ready.
        split = _settled(main, start_server(main, _recipe(main, "split").id, approve=True)["id"])
        assert split["state"] == "failed"

        # An IPv6-only wildcard does not serve the IPv4 URL, where an unrelated program answers.
        v6 = _settled(main, start_server(main, _recipe(main, "v6only").id, approve=True)["id"])
        assert v6["state"] == "failed" and _get(v6["url"]) == "thief"
        # A dual-stack IPv6 wildcard does serve it: verified, it is Ready.
        starting = start_server(main, _recipe(main, "dual").id, approve=True)
        dual = _settled(main, starting["id"])
        assert dual["process_id"] == starting["process_id"]
        assert dual["state"] == "ready" and _get(dual["url"]) == "dual"

        # A Ready server whose listener goes away, while its process lives on, is no longer Ready.
        web = _settled(main, start_server(main, _recipe(main).id, approve=True)["id"])
        assert web["state"] == "ready"
        _get(web["url"] + "/close")
        wait_until(lambda: snapshot(main)["servers"][-1]["state"] == "failed", timeout=10, interval=0.05)
        lapsed = snapshot(main)["servers"][-1]
        assert lapsed["id"] == web["id"] and lapsed["exit_code"] is None
        assert lapsed["error"] == f"nothing it started listens on {web['url']} any more"

        # Stop all ends our processes and never the unrelated program on our old port.
        assert stop_servers(main) == 4
        thieves = [int(p) for p in (tmp_path / "thieves").read_text().split()]
        assert thieves and all(psutil.pid_exists(p) for p in thieves)
    finally:
        (tmp_path / "thieves.stop").touch()
        if (tmp_path / "thieves").exists():
            left = [int(p) for p in (tmp_path / "thieves").read_text().split()]
            wait_until(lambda: not any(psutil.pid_exists(p) for p in left), timeout=10)


@pytest.mark.platforms("posix")
def test_approving_a_failed_server_again_relaunches_that_server(stack, tmp_path, monkeypatch):
    main, _ = stack
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(servers_mod, "READY_TIMEOUT_SECONDS", 2.0)
    hung = _settled(main, start_server(main, _recipe(main, "hang").id, approve=True)["id"])
    assert hung["state"] == "failed"

    # Running a command whose server failed relaunches that server rather than adding a second one.
    rerun = start_server(main, _recipe(main, "hang").id, approve=True)
    assert rerun["id"] == hung["id"] and rerun["process_id"] != hung["process_id"]
    rows = [s for s in snapshot(main)["servers"] if s["recipe_id"] == hung["recipe_id"]]
    assert len(rows) == 1 and rows[0]["process_id"] == rerun["process_id"]

    # Approval withdrawn, then given again from the restart card: one operation, the same server.
    _settled(main, hung["id"])
    (tmp_path / "home" / "preview" / "trusted_recipes.json").unlink()
    with pytest.raises(ApprovalRequired):
        restart_server(main, hung["id"])
    again = restart_server(main, hung["id"], approve=True)
    assert again["id"] == hung["id"] and again["process_id"] != rerun["process_id"]
    assert [s["id"] for s in snapshot(main)["servers"]] == [hung["id"]]


@pytest.mark.platforms("posix")
def test_two_restarts_never_leave_an_untracked_replacement(stack, monkeypatch):
    main, _ = stack
    row = _settled(main, start_server(main, _recipe(main).id, approve=True)["id"])
    killed = threading.Event()
    release = threading.Event()
    kill = servers_mod._kill

    def hold_after_kill(server, source):
        result = kill(server, source)
        if not killed.is_set():
            killed.set()
            assert release.wait(12)
        return result

    monkeypatch.setattr(servers_mod, "_kill", hold_after_kill)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        first = pool.submit(restart_server, main, row["id"])
        assert killed.wait(10)
        second = pool.submit(restart_server, main, row["id"])
        try:
            concurrent.futures.wait([second], timeout=2)
        finally:
            release.set()
        ids = [future.result()["process_id"] for future in (first, second)]
    stop_servers(main)
    try:
        assert all(not (p := process_registry.get(i)) or p.exited for i in ids)
    finally:
        for i in ids:
            if (p := process_registry.get(i)) and not p.exited:
                process_registry.kill_process(i)


@pytest.mark.platforms("posix")
def test_restart_keeps_the_current_port_and_a_failed_stop_keeps_the_server(stack, tmp_path, monkeypatch):
    main, _ = stack
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    recipe = _recipe(main)
    preferred = servers_mod.lane_namespace(main, key=recipe.id).port
    with socket.socket() as occupant:  # the lane's preferred port is taken when it first starts
        occupant.bind(("127.0.0.1", preferred))
        occupant.listen()
        web = _settled(main, start_server(main, recipe.id, approve=True)["id"])
    assert web["state"] == "ready" and web["port"] != preferred
    # The occupant left: a restart still keeps the address the Browser shows, not the preferred one.
    again = _settled(main, restart_server(main, web["id"])["id"])
    assert again["state"] == "ready" and again["url"] == web["url"]

    # A shutdown that leaves the process alive keeps it listed, is not counted, and is never replaced.
    real_kill = process_registry.kill_process
    monkeypatch.setattr(process_registry, "kill_process", lambda *a, **k: {
        "status": "error", "error": "Kill incomplete: 1 process(es) still alive (1); session running"})
    with pytest.raises(RuntimeError, match="still alive"):
        stop_servers(main)
    with pytest.raises(RuntimeError, match="still alive"):
        restart_server(main, web["id"])
    [kept] = snapshot(main)["servers"]
    assert kept["process_id"] == again["process_id"] and _get(kept["url"]) == "app"
    monkeypatch.setattr(process_registry, "kill_process", real_kill)
    assert stop_servers(main) == 1 and snapshot(main)["servers"] == []
