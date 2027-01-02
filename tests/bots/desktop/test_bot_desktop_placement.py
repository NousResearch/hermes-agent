"""Bot Desktop placement: the screen (and with it computer_use and the browser) follows the terminal backend.

Two invariants, both about the boundary a sandboxed user chose:
  1. A sandbox backend that cannot host a screen never falls back to the gateway host silently; it refuses
     unless ``bot_desktop.placement: gateway`` opts in. Docker/ssh resolve to the sandbox.
  2. Every RFB byte between the pane and a sandbox-hosted Xvnc, and cua-driver's MCP stdio, go through the
     terminal backend's exec prefix, never a host socket or a host binary.
"""
from __future__ import annotations

import json
import subprocess

import pytest

from bots.desktop import placement, runtime
from terminal_backends import streams


@pytest.mark.parametrize(
    ("setting", "backend", "expected"),
    [
        ("auto", "local", placement.GATEWAY),
        ("auto", "docker", placement.TERMINAL),
        ("auto", "ssh", placement.TERMINAL),
        ("auto", "modal", placement.REFUSED),
        ("auto", "daytona", placement.REFUSED),
        ("gateway", "modal", placement.GATEWAY),
        ("gateway", "docker", placement.GATEWAY),
        ("terminal", "docker", placement.TERMINAL),
        ("terminal", "local", placement.GATEWAY),
    ],
)
def test_placement_follows_the_terminal_backend_and_refuses_unhostable_sandboxes(monkeypatch, setting, backend, expected):
    monkeypatch.setattr(placement, "_setting", lambda: setting)
    monkeypatch.setattr(placement, "_terminal_backend", lambda: backend)
    where = placement.resolve()
    assert where.where == expected
    if expected == placement.REFUSED:
        assert backend in where.reason and "placement: gateway" in where.reason


def test_refused_placement_blocks_start_and_names_the_opt_in(monkeypatch):
    monkeypatch.setattr(placement, "_setting", lambda: "auto")
    monkeypatch.setattr(placement, "_terminal_backend", lambda: "modal")
    with pytest.raises(RuntimeError, match="placement: gateway"):
        runtime.start()


class _FakeDocker:
    """Stand-in for DockerEnvironment: only what ``streams.exec_prefix`` reads."""
    _docker_exe = "docker"
    _container_id = "c0ffee"

    def get_temp_dir(self):
        return "/tmp"  # no-tmp: ok — sandbox-side path


def test_sandbox_rfb_and_cua_ride_the_exec_prefix(monkeypatch):
    env = _FakeDocker()
    monkeypatch.setattr(streams, "exec_prefix", lambda e, *, user=None, interactive=True:
                        ["docker", "exec", "-i", "-u", user, e._container_id] if user else ["docker", "exec", "-i", e._container_id])
    spawned: list[list[str]] = []

    class _P:
        stdin = stdout = None
        def kill(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kw: spawned.append(argv) or _P())
    from bots.desktop import sandbox_host
    monkeypatch.setattr(sandbox_host, "_user_for", lambda e: "pn")
    sandbox_host.open_rfb_stream(env, "p1")
    assert spawned[0][:6] == ["docker", "exec", "-i", "-u", "pn", "c0ffee"]
    assert "rfb.sock" in spawned[0][-1] and "python3" in spawned[0][-1]

    command, args = sandbox_host.cua_invocation(env, {"DISPLAY": ":20"}, ["cua-driver", "mcp", "--no-overlay"], interactive=True)
    assert command == "docker" and args[:5] == ["exec", "-i", "-u", "pn", "c0ffee"]
    assert "cua-driver mcp" in args[-1] and "export DISPLAY=:20" in args[-1]


def _sandbox_mcp_script(monkeypatch, run_in) -> str:
    """The remote script ``cua_invocation`` builds when the session launches ``cua-driver mcp --no-overlay``
    and the sandbox's ``cua-driver manifest`` probe is answered by *run_in*."""
    from bots.desktop import sandbox_host
    monkeypatch.setattr(streams, "exec_prefix", lambda e, *, user=None, interactive=True:
                        ["docker", "exec", "-i", e._container_id])
    monkeypatch.setattr(sandbox_host, "_user_for", lambda e: "pn")
    asked: list[tuple] = []

    def _run_in(env, argv, **kw):
        asked.append((list(argv), kw.get("child_env"), kw.get("user"), kw.get("timeout")))
        return run_in(argv)

    monkeypatch.setattr(streams, "run_in", _run_in)
    _command, args = sandbox_host.cua_invocation(_FakeDocker(), {"DISPLAY": ":20"},
                                                 ["cua-driver", "mcp", "--no-overlay"], interactive=True,
                                                 resolve_mcp=True)
    # Asked of the sandbox's driver once, as the server's user with the environment it gets, bounded like the
    # host probe (6 s).
    assert asked == [(["cua-driver", "manifest"], {"DISPLAY": ":20"}, "pn", 6.0)]
    return args[-1]


def _answer(stdout: bytes, returncode: int = 0):
    return lambda argv: subprocess.CompletedProcess(argv, returncode, stdout=stdout, stderr=b"")


_LEGACY_MANIFEST = json.dumps({"mcp_invocation": {"command": "/usr/local/bin/cua-driver",
                                                  "args": ["mcp", "--legacy-mcp"]}}).encode()


def test_sandbox_cua_mcp_follows_the_sandbox_drivers_manifest(monkeypatch):
    """cua-driver 0.77+ serves a packed apps/computer surface from bare ``mcp`` and the legacy per-action tools
    (whose schemas carry ``delivery_mode``) only with ``--legacy-mcp``, which its manifest names. The sandbox
    must launch what the sandbox's own driver declares, as the local path does, or every foreground rung is
    refused as ``foreground_unsupported``."""
    script = _sandbox_mcp_script(monkeypatch, _answer(_LEGACY_MANIFEST))
    assert "cua-driver mcp --legacy-mcp --no-overlay" in script


def test_sandbox_cua_mcp_does_not_repeat_a_flag_the_manifest_already_declares(monkeypatch):
    manifest = json.dumps({"mcp_invocation": {"args": ["mcp", "--legacy-mcp", "--no-overlay"]}}).encode()
    script = _sandbox_mcp_script(monkeypatch, _answer(manifest))
    assert "cua-driver mcp --legacy-mcp --no-overlay" in script and script.count("--no-overlay") == 1


def _probe_times_out(argv):
    raise subprocess.TimeoutExpired(argv, 6.0)


@pytest.mark.parametrize("run_in", [
    _answer(b"usage: cua-driver ...", returncode=64),  # an older driver without the ``manifest`` verb
    _answer(_LEGACY_MANIFEST, returncode=1),  # a failed run's stdout is not trusted, however well-formed
    _answer(b"not json"),
    _answer(json.dumps({"mcp_invocation": {"args": "mcp --legacy-mcp"}}).encode()),  # args not a list
    _answer(json.dumps({"mcp_invocation": {"args": []}}).encode()),
    _probe_times_out,
], ids=["no-manifest-verb", "nonzero-exit-with-json", "not-json", "args-not-a-list", "empty-args", "probe-timeout"])
def test_sandbox_cua_mcp_falls_back_to_bare_mcp_without_a_usable_manifest(monkeypatch, run_in):
    """A driver whose manifest is missing or unusable keeps the previous launch; a failed discovery hop never
    stops the driver from starting."""
    script = _sandbox_mcp_script(monkeypatch, run_in)
    assert "cua-driver mcp --no-overlay" in script and "--legacy-mcp" not in script


def test_sandbox_cua_one_shot_call_skips_the_manifest_probe(monkeypatch):
    """Only the ``mcp`` server launch is rewritten; a one-shot ``call`` runs as given without a probe."""
    from bots.desktop import sandbox_host
    monkeypatch.setattr(streams, "exec_prefix", lambda e, *, user=None, interactive=True:
                        ["docker", "exec", e._container_id])
    monkeypatch.setattr(sandbox_host, "_user_for", lambda e: None)
    monkeypatch.setattr(streams, "run_in", lambda *a, **k: pytest.fail("probed the manifest for a one-shot"))
    _command, args = sandbox_host.cua_invocation(_FakeDocker(), {"DISPLAY": ":20"},
                                                 ["cua-driver", "call", "screenshot"], interactive=False,
                                                 resolve_mcp=True)
    assert "cua-driver call screenshot" in args[-1]


def test_placement_checks_never_probe_the_sandbox_driver_only_the_launch_does(monkeypatch):
    """``sandbox_mcp_invocation()`` doubles as the "is the driver in the sandbox?" check on capture and input
    paths. Those checks must never run the manifest probe; only the session's real launch asks the sandbox
    driver's manifest."""
    from bots.desktop import sandbox_host
    from tools.computer_use import cua_backend as cb
    monkeypatch.setattr(runtime, "tool_placement", lambda: placement.TERMINAL)
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":20"})
    monkeypatch.setattr(runtime, "_sandbox_env", lambda *, create: _FakeDocker())
    monkeypatch.setattr(runtime, "touch_activity", lambda: None)
    monkeypatch.setattr(sandbox_host, "_user_for", lambda e: None)
    monkeypatch.setattr(streams, "exec_prefix", lambda e, *, user=None, interactive=True:
                        ["docker", "exec", "-i", e._container_id])
    probes: list[list[str]] = []
    manifest = json.dumps({"mcp_invocation": {"args": ["mcp", "--legacy-mcp"]}}).encode()

    def _run_in(env, argv, **kw):
        probes.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout=manifest, stderr=b"")

    monkeypatch.setattr(streams, "run_in", _run_in)
    for _ in range(3):
        assert cb.sandbox_mcp_invocation() is not None
    assert probes == []
    (_command, args), _client_env = cb.sandbox_mcp_invocation(launch=True)
    assert probes == [["cua-driver", "manifest"]]
    assert "cua-driver mcp --legacy-mcp --no-overlay" in args[-1]


def test_sandbox_status_offers_the_image_switch_instead_of_a_config_hint(monkeypatch):
    """A docker sandbox kept on the previous default image (no desktop stack) is the common
    upgraded-install case: the blocker becomes the switch offer and ``image_switch`` carries what
    the pane needs to approve it. Without a pending switch the plain image hint stands."""
    from hermes_cli import sandbox_image_switch as sw
    from bots.desktop import sandbox_host

    monkeypatch.setattr(placement, "_setting", lambda: "auto")
    monkeypatch.setattr(placement, "_terminal_backend", lambda: "docker")
    monkeypatch.setattr(placement, "terminal_environment", lambda *, create=True: _FakeDocker())
    monkeypatch.setattr(sandbox_host, "missing_binaries", lambda env: ["Xvnc"])
    monkeypatch.setattr(sandbox_host, "published_env", lambda env, profile: {})

    monkeypatch.setattr(sw, "pending", lambda: sw.PendingSwitch("old/base:1", "nousresearch/hermes-sandbox:desktop", ["hermes-a"]))
    st = runtime.status()
    assert st.image_switch == {"current_image": "old/base:1", "target_image": "nousresearch/hermes-sandbox:desktop", "containers": 1}
    assert "old/base:1" in st.blocker and "/root and /workspace" in st.blocker
    assert st.installed and not st.running

    monkeypatch.setattr(sw, "pending", lambda: None)
    st = runtime.status()
    assert st.image_switch is None
    assert "Xvnc" in st.blocker and "placement: gateway" in st.blocker


def test_remote_command_survives_the_ssh_remote_shell_reparse():
    """OpenSSH joins the words after the host with spaces and the remote login shell splits them again, so
    the ``bash -c <script>`` must travel as ONE quoted word there; docker/apptainer pass argv through and
    must not get that extra quoting. Both shapes are executed through a real bash the way each client's
    remote side would run them."""
    from terminal_backends.ssh import SSHEnvironment

    class _FakeSSH(SSHEnvironment):
        def __init__(self):  # no daemon, no key: only the exec prefix is exercised
            self.host, self.user, self.port = "sandbox.example", "pn", 22

        def _build_ssh_command(self, extra_args=None, send_env=()):
            return ["ssh", f"{self.user}@{self.host}"]

    argv = ["printf", "%s|%s", "hello world", "it's $HOME"]
    child_env = {"DISPLAY": ":20", "AGENT_BROWSER_ARGS": "--a=1,--b='x y'"}

    over_ssh = streams.remote_command(_FakeSSH(), argv, child_env=child_env)
    assert over_ssh[:2] == ["ssh", "pn@sandbox.example"] and len(over_ssh) == 3
    remote_word = " ".join(over_ssh[2:])  # what sshd hands the login shell
    out = subprocess.run(["bash", "-c", remote_word], capture_output=True, text=True, check=True).stdout
    assert out == "hello world|it's $HOME"
    env_out = subprocess.run(["bash", "-c", " ".join(streams.remote_command(
        _FakeSSH(), ["sh", "-c", 'printf "%s" "$AGENT_BROWSER_ARGS"'], child_env=child_env)[2:])],
        capture_output=True, text=True, check=True).stdout
    assert env_out == "--a=1,--b='x y'"

    docker_shape = streams.remote_argv(["docker", "exec", "-i", "c0ffee"], argv, env=child_env)
    assert docker_shape[:6] == ["docker", "exec", "-i", "c0ffee", "bash", "-c"] and len(docker_shape) == 7
    out = subprocess.run(["bash", "-c", docker_shape[6]], capture_output=True, text=True, check=True).stdout
    assert out == "hello world|it's $HOME"


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(runtime, "state_dir", lambda: home / "bot-desktop" / "default")
    return home


def _placed(monkeypatch, setting, backend):
    monkeypatch.setattr(placement, "_setting", lambda: setting)
    monkeypatch.setattr(placement, "_terminal_backend", lambda: backend)


def _local_sessions(monkeypatch) -> list:
    """The session layer on a local backend with an empty cache; returns the HOST Chromium launches."""
    from browser import launcher as browser_launcher, session as browser_session, session_cdp as browser_session_cdp, session_cloud as browser_session_cloud
    from browser import session_lifecycle as browser_session_lifecycle

    for name in ("_active_sessions", "_session_last_activity", "_session_owner_homes", "_cleanup_failures"):
        monkeypatch.setattr(browser_session, name, {})
    monkeypatch.setattr(browser_session_lifecycle, "start_cleanup_thread", lambda: None)
    monkeypatch.setattr(browser_session_cdp, "get_cdp_override", lambda: "")
    monkeypatch.setattr(browser_session_cloud, "get_cloud_provider", lambda: None)
    monkeypatch.setattr("browser.session_real_profile.real_profile_cdp", lambda: (None, None))
    monkeypatch.setattr("browser.lightpanda.using_lightpanda_engine", lambda: False)
    host_launches: list = []
    monkeypatch.setattr(browser_launcher, "launch_chromium",
                        lambda key, **kw: host_launches.append(key) or (None, "host Chromium must not start"))
    return host_launches


def test_terminal_placement_starts_the_sandbox_screen_instead_of_running_on_the_host(monkeypatch, isolated_home):
    """The placement boundary is policy, not liveness: with ``placement: terminal`` and the screen not yet
    up, the browser session and the CUA invocation bring the sandbox screen up (no ``auto_start`` opt-in
    needed inside the user's own sandbox) and route there. Neither hands the tool a host command."""
    from browser import session as browser_session, session_sandbox as browser_session_sandbox
    from tools.computer_use import cua_backend as cb

    host_launches = _local_sessions(monkeypatch)
    _placed(monkeypatch, "terminal", "docker")
    started: list[str] = []
    monkeypatch.setattr(runtime, "sandbox_screen_running", lambda: bool(started))
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":20", "XAUTHORITY": "/x"} if started else {})
    monkeypatch.setattr(runtime, "start", lambda **kw: started.append("started"))
    monkeypatch.setattr(runtime, "_sandbox_env", lambda *, create: _FakeDocker())
    monkeypatch.setattr(runtime, "touch_activity", lambda: None)
    monkeypatch.setattr(browser_session_sandbox, "create_sandbox_session", lambda key: {
        "session_name": "sb_1", "cdp_url": "ws://127.0.0.1:45004/devtools/browser/abc",
        "features": {"local": True, "sandbox": True}, "screen_up": bool(started)})

    info = browser_session.get_session_info("t")
    assert started == ["started"]
    assert info["features"].get("sandbox") and info["screen_up"], "the sandbox browser starts after its screen"
    assert host_launches == []

    from bots.desktop import sandbox_host
    monkeypatch.setattr(sandbox_host, "_user_for", lambda e: "pn")
    monkeypatch.setattr(streams, "exec_prefix", lambda e, *, user=None, interactive=True:
                        ["docker", "exec", "-i", "-u", user, e._container_id])
    (command, args), _client_env = cb.sandbox_mcp_invocation()
    assert command == "docker" and "cua-driver mcp" in args[-1] and "export DISPLAY=:20" in args[-1]


def test_refused_placement_never_falls_back_to_the_host(monkeypatch, isolated_home):
    from browser import session as browser_session
    from tools.computer_use import cua_backend as cb

    host_launches = _local_sessions(monkeypatch)
    _placed(monkeypatch, "auto", "modal")
    with pytest.raises(RuntimeError, match="placement: gateway"):
        browser_session.get_session_info("t")
    assert host_launches == [], "a refused placement launched the agent's browser on the gateway host"
    with pytest.raises(RuntimeError, match="placement: gateway"):
        cb.sandbox_mcp_invocation()


def test_sandbox_screen_that_cannot_come_up_is_an_error_not_a_host_browser(monkeypatch, isolated_home):
    from browser import session as browser_session

    host_launches = _local_sessions(monkeypatch)
    _placed(monkeypatch, "terminal", "docker")
    monkeypatch.setattr(runtime, "sandbox_screen_running", lambda: False)
    monkeypatch.setattr(runtime, "published_env", dict)
    monkeypatch.setattr(runtime, "_sandbox_env", lambda *, create: _FakeDocker())

    def _boom(**kw):
        raise RuntimeError("Bot Desktop needs Xvnc inside the terminal backend's sandbox")
    monkeypatch.setattr(runtime, "start", _boom)
    with pytest.raises(RuntimeError, match="Xvnc"):
        browser_session.get_session_info("t")
    assert host_launches == []


def test_start_adopting_a_screen_the_sandbox_kept_records_the_marker(monkeypatch, isolated_home):
    """Host state can vanish while the sandbox keeps its Xvnc (fresh HERMES_HOME, a stop() whose kill missed
    the launcher). start() finding the display already published must record it like a fresh launch, or
    status/thumbnail/stop never learn the screen is ours (found live against an ssh sandbox)."""
    from bots.desktop import sandbox_host

    monkeypatch.setattr(sandbox_host, "_published", lambda env, rdir: {"DISPLAY": ":20", "XAUTHORITY": f"{rdir}/Xauthority"})
    monkeypatch.setattr(sandbox_host, "_remote_dir", lambda env, profile: f"/scratch/hermes-bot-desktop/{profile}")
    env = _FakeDocker()
    assert sandbox_host.start(env, "default", geometry="1280x800")["DISPLAY"] == ":20"
    marker = json.loads(sandbox_host._marker().read_text())
    assert marker["display"] == ":20" and marker["container"] == env._container_id and marker["profile"] == "default"


def test_marker_survives_a_gateway_restart_while_the_container_lives(monkeypatch, isolated_home):
    """After a restart the process-local terminal registry is empty but the persisted container (and the
    Xvnc in it) is still running. The marker must NOT be dropped on that observation: liveness comes from
    the recorded container, stop() re-attaches to it, and only a container that is gone drops the marker."""
    from bots.desktop import sandbox_host

    _placed(monkeypatch, "terminal", "docker")
    sandbox_host._marker().parent.mkdir(parents=True)
    sandbox_host._marker().write_text('{"display": ":20", "dir": "/tmp/hermes-bot-desktop/default", "profile": "default", '
                                      '"backend": "DockerEnvironment", "container": "c0ffee", "docker": "docker"}')
    inspected: list[list[str]] = []
    alive = {"running": True}

    def _inspect(argv, **kw):
        inspected.append(argv)
        return subprocess.CompletedProcess(argv, 0 if alive["running"] else 1, "true\n" if alive["running"] else "", "")
    monkeypatch.setattr(sandbox_host.subprocess, "run", _inspect)
    sandbox_host._ALIVE_CACHE.clear()

    created: list[bool] = []

    def _env(*, create):
        created.append(create)
        return _FakeDocker() if create else None  # nothing registered in this (fresh) process
    monkeypatch.setattr(runtime, "_sandbox_env", _env)

    assert runtime.sandbox_screen_running() is True
    assert sandbox_host._marker().exists() and inspected[0][:3] == ["docker", "inspect", "-f"]

    stopped: list[object] = []
    monkeypatch.setattr(sandbox_host, "stop", lambda env, profile: stopped.append(env) or True)
    assert runtime.stop() is True
    assert isinstance(stopped[0], _FakeDocker) and created[-1] is True  # re-attached, then stopped THAT sandbox
    assert not sandbox_host._marker().exists()

    # The container was removed out from under us: the marker is stale and goes; nothing is (re)built.
    sandbox_host._marker().write_text('{"display": ":20", "backend": "DockerEnvironment", "container": "dead00", "docker": "docker"}')
    alive["running"] = False
    sandbox_host._ALIVE_CACHE.clear()
    created.clear()
    assert runtime.sandbox_screen_running() is False
    assert not sandbox_host._marker().exists() and True not in created


def test_stop_and_status_follow_the_recorded_owner_not_the_current_setting(monkeypatch, isolated_home):
    """Placement moved to ``gateway`` while a sandbox screen is still up: status keeps reporting the sandbox
    screen and stop() takes it down there, instead of both looking at the (empty) host."""
    from bots.desktop import sandbox_host

    _placed(monkeypatch, "gateway", "docker")
    sandbox_host._marker().parent.mkdir(parents=True)
    sandbox_host._marker().write_text('{"display": ":20", "backend": "DockerEnvironment", "container": "c0ffee", "docker": "docker"}')
    monkeypatch.setattr(sandbox_host, "marker_sandbox_alive", lambda marker: True)
    monkeypatch.setattr(runtime, "_sandbox_env", lambda *, create: _FakeDocker())
    monkeypatch.setattr(sandbox_host, "missing_binaries", lambda env: [])
    monkeypatch.setattr(sandbox_host, "published_env", lambda env, profile: {"DISPLAY": ":20"})

    st = runtime.status()
    assert st.running and st.display == ":20" and st.placement.startswith("terminal:")

    stopped: list[object] = []
    monkeypatch.setattr(sandbox_host, "stop", lambda env, profile: stopped.append(env) or True)
    assert runtime.stop() is True and len(stopped) == 1


def test_forward_port_carries_bytes_both_ways_through_the_exec_stream(monkeypatch):
    """The sandbox's loopback (Chromium's CDP port) is reached from the host through a local listener whose
    connections ride an exec stream running the in-sandbox relay. An empty exec prefix runs that relay
    locally, so the whole path (listener → Popen relay → TCP target → back) is real."""
    import socket
    import threading

    monkeypatch.setattr(streams, "exec_prefix", lambda env, *, user=None, interactive=True: [])
    monkeypatch.setattr(streams, "shell_joined", lambda env: False)

    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)
    target_port = srv.getsockname()[1]

    def echo_upper():
        conn, _ = srv.accept()
        with conn:
            while True:
                data = conn.recv(65536)
                if not data:
                    break
                conn.sendall(data.upper())
    threading.Thread(target=echo_upper, daemon=True).start()

    env = _FakeDocker()
    local = streams.forward_port(env, target_port)
    assert local != target_port
    assert streams.forward_port(env, target_port) == local, "one listener per (env, port)"

    with socket.create_connection(("127.0.0.1", local), timeout=10) as c:
        c.sendall(b"GET /json/version HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        c.settimeout(10)
        got = b""
        while b"\r\n\r\n" not in got:
            got += c.recv(65536)
    assert got.startswith(b"GET /JSON/VERSION HTTP/1.1")


def test_sandbox_cdp_endpoint_is_rewritten_to_the_forwarded_local_port(monkeypatch):
    """The sandbox Chromium's DevTools port is the sandbox's loopback: the session hands browser_exec the
    forwarded LOCAL port, keeping Chromium's browser id path."""
    from browser import session as browser_session
    from bots.desktop import sandbox_host

    host_launches = _local_sessions(monkeypatch)
    _placed(monkeypatch, "terminal", "docker")
    monkeypatch.setattr(runtime, "sandbox_screen_running", lambda: True)
    monkeypatch.setattr(runtime, "published_env", lambda: {"DISPLAY": ":20"})
    monkeypatch.setattr(runtime, "_sandbox_env", lambda *, create: _FakeDocker())
    monkeypatch.setattr(sandbox_host, "_user_for", lambda e: "pn")
    monkeypatch.setattr(sandbox_host, "browser_profile_dir", lambda e: "/home/pn/.hermes/bot-desktop/browser-profile")

    def run_in(env, argv, **_kw):
        out = b"9223\n/devtools/browser/abc\n" if "DevToolsActivePort" in " ".join(argv) else b""
        return subprocess.CompletedProcess(argv, 0, out, b"")
    monkeypatch.setattr(streams, "run_in", run_in)
    monkeypatch.setattr(streams, "forward_port", lambda env, port, *, remote_host="127.0.0.1", user=None: 45000 + port % 7)

    info = browser_session.get_session_info("t")
    assert info["cdp_url"] == "ws://127.0.0.1:45004/devtools/browser/abc"
    assert info["features"] == {"local": True, "sandbox": True}
    assert host_launches == []
