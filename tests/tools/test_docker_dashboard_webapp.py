"""HERMES_DASHBOARD=1 in the image: the gateway's Webapp takes the dashboard's address.

``docker/dashboard_webapp.py`` decides at container start whether the gateway can serve the Webapp at
``HERMES_DASHBOARD_HOST:HERMES_DASHBOARD_PORT`` and writes the managed overlay the gateway reads; on any
blocker the slot keeps today's ``hermes dashboard``. These tests run the module on the host; the
container behavior is covered by the image runs.

They live here, not in ``tests/docker/``, on purpose: the unit shards skip that directory (it runs only
in the image job, and is skipped without a Docker daemon), and these need neither Docker nor the image.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def helper():
    spec = importlib.util.spec_from_file_location("dashboard_webapp", REPO / "docker" / "dashboard_webapp.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "data"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    monkeypatch.setattr(SystemHost, "bundle_missing", lambda self: None)  # the image ships the bundle
    return home


def _plan(helper, home, tmp_path, **env):
    overlay = tmp_path / "etc-hermes" / "config.yaml"
    return helper.plan(overlay, {"HERMES_HOME": str(home), "HERMES_MANAGED_DIR": str(overlay.parent), **env})


def test_defaults_are_the_dashboard_defaults(helper, home, tmp_path):
    assert _plan(helper, home, tmp_path) == {"serve": "webapp", "host": "0.0.0.0", "port": 9119, "public_url": ""}


def test_host_and_port_come_from_the_dashboard_variables(helper, home, tmp_path):
    got = _plan(helper, home, tmp_path, HERMES_DASHBOARD_HOST="127.0.0.1", HERMES_DASHBOARD_PORT="9200")
    assert (got["serve"], got["host"], got["port"]) == ("webapp", "127.0.0.1", 9200)


def test_public_url_follows_the_dashboard_precedence(helper, home, tmp_path):
    got = _plan(helper, home, tmp_path, HERMES_DASHBOARD_PUBLIC_URL="https://env.example.com")
    assert got["public_url"] == "https://env.example.com"
    # The home's .env overrides the container environment, as it does for the dashboard.
    (home / ".env").write_text("HERMES_DASHBOARD_PUBLIC_URL=https://dotenv.example.com\n")
    got = _plan(helper, home, tmp_path, HERMES_DASHBOARD_PUBLIC_URL="https://env.example.com")
    assert got["public_url"] == "https://dotenv.example.com"


def test_dashboard_public_url_in_config_is_copied(helper, home, tmp_path):
    (home / "config.yaml").write_text("dashboard:\n  public_url: https://cfg.example.com/\n")
    assert _plan(helper, home, tmp_path)["public_url"] == "https://cfg.example.com"


def test_dashboard_public_url_resolves_a_variable_from_the_homes_dotenv(helper, home, tmp_path, monkeypatch):
    """`dashboard.public_url: ${VAR}` with VAR only in the home's `.env`: the old dashboard and the
    gateway load that file before they read config.yaml, so the plan must judge the config with it
    too, or the overlay drops the public address a proxied loopback bind needs."""
    import os
    monkeypatch.delenv("DASHBOARD_URL", raising=False)
    (home / "config.yaml").write_text("dashboard:\n  public_url: ${DASHBOARD_URL}\n")
    (home / ".env").write_text("DASHBOARD_URL=https://proxy.example.com\nOTHER_SECRET=s3cret\n")
    got = _plan(helper, home, tmp_path, HERMES_DASHBOARD_HOST="127.0.0.1")
    assert got == {"serve": "webapp", "host": "127.0.0.1", "port": 9119, "public_url": "https://proxy.example.com"}
    assert "s3cret" not in json.dumps(got)
    assert "DASHBOARD_URL" not in os.environ and "OTHER_SECRET" not in os.environ  # the caller's is as it was


def test_the_homes_dotenv_wins_over_the_container_environment_in_config(helper, home, tmp_path, monkeypatch):
    """The `.env` load overrides the launch environment, and the caller's value comes back after."""
    import os
    monkeypatch.setenv("DASHBOARD_URL", "https://launch.example.com")
    (home / "config.yaml").write_text("dashboard:\n  public_url: ${DASHBOARD_URL}\n")
    assert _plan(helper, home, tmp_path)["public_url"] == "https://launch.example.com"
    (home / ".env").write_text("DASHBOARD_URL=https://dotenv.example.com\n")
    assert _plan(helper, home, tmp_path)["public_url"] == "https://dotenv.example.com"
    assert os.environ["DASHBOARD_URL"] == "https://launch.example.com"


def _container_env(monkeypatch, home, overlay):
    """The planner's own process environment, as container start gives it (the plan's default)."""
    for name in ("HERMES_DASHBOARD_HOST", "HERMES_DASHBOARD_PORT", "HERMES_DASHBOARD_PUBLIC_URL",
                 "HERMES_DASHBOARD_SESSION_TOKEN", "DASHBOARD_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(overlay.parent))


def test_launch_settings_come_from_the_container_environment_not_the_dotenv(helper, home, tmp_path, monkeypatch):
    """The slot's run script and the old dashboard take the host and port from the container's
    environment only. A `.env` that also names them must not move the Webapp (to loopback, here,
    behind a published port); the `.env` is read only to resolve `${VAR}` in config.yaml."""
    overlay = tmp_path / "etc-hermes" / "config.yaml"
    _container_env(monkeypatch, home, overlay)
    (home / "config.yaml").write_text("dashboard:\n  public_url: ${DASHBOARD_URL}\n")
    (home / ".env").write_text("HERMES_DASHBOARD_HOST=127.0.0.1\nHERMES_DASHBOARD_PORT=9200\n"
                               "DASHBOARD_URL=https://proxy.example.com\n")
    got = helper.plan(overlay)
    assert got == {"serve": "webapp", "host": "0.0.0.0", "port": 9119, "public_url": "https://proxy.example.com"}
    helper.apply(overlay, tmp_path / "serve", json.dumps(got))
    assert '  host: "0.0.0.0"\n  port: 9119\n' in overlay.read_text()


def test_the_plan_only_reads_the_homes_dotenv(helper, home, tmp_path, monkeypatch, capsys):
    """Through `main`, as container start runs it: a UTF-16 `.env` (Notepad "Unicode"), which the
    gateway's loader rewrites in place, still resolves config.yaml's reference and is left byte for byte;
    its HERMES_DASHBOARD_PORT and HERMES_MANAGED_DIR move nothing."""
    overlay = tmp_path / "etc-hermes" / "config.yaml"
    overlay.parent.mkdir()
    _container_env(monkeypatch, home, overlay)
    (home / "config.yaml").write_text("dashboard:\n  public_url: ${DASHBOARD_URL}\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "config.yaml").write_text("webapp:\n  enabled: true\n  port: 9300\n")
    (home / ".env").write_bytes(("DASHBOARD_URL=https://dash.example.com\nHERMES_DASHBOARD_PORT=9200\n"
                                 f"HERMES_MANAGED_DIR={elsewhere}\n").encode("utf-16"))
    before = (home / ".env").read_bytes()
    assert helper.main(["plan", str(overlay)]) == 0
    got = json.loads(capsys.readouterr().out)
    assert (got["serve"], got.get("public_url"), got.get("port")) == ("webapp", "https://dash.example.com", 9119), got
    assert (home / ".env").read_bytes() == before


def test_a_managed_directory_named_in_the_dotenv_does_not_change_the_plan(helper, home, tmp_path, monkeypatch):
    """HERMES_MANAGED_DIR is a launch-only key: the gateway ignores it in `.env`, so must the plan."""
    import os
    overlay = tmp_path / "etc-hermes" / "config.yaml"
    _container_env(monkeypatch, home, overlay)
    elsewhere = tmp_path / "policy"
    elsewhere.mkdir()
    (home / "config.yaml").write_text("dashboard:\n  public_url: ${HERMES_MANAGED_DIR}\n")  # even when referenced
    (home / ".env").write_text(f"HERMES_MANAGED_DIR={elsewhere}\n")
    assert helper.plan(overlay)["serve"] == "webapp"
    assert os.environ["HERMES_MANAGED_DIR"] == str(overlay.parent) and list(elsewhere.iterdir()) == []


@pytest.mark.parametrize(("env", "config", "says"), [
    ({"HERMES_DASHBOARD_HOST": "dash.example.com"}, "", "HERMES_DASHBOARD_HOST=dash.example.com"),
    ({"HERMES_DASHBOARD_PORT": "http"}, "", "HERMES_DASHBOARD_PORT"),
    ({}, "webapp:\n  enabled: true\n  host: 0.0.0.0\n  port: 9120\n", "already enabled on 0.0.0.0:9120"),
    ({"HERMES_DASHBOARD_PUBLIC_URL": "https://u:p@x.example.com"}, "", "HERMES_DASHBOARD_PUBLIC_URL"),
    ({}, "webapp: [", "cannot be read or parsed"),
], ids=["hostname", "bad-port", "webapp-elsewhere", "url-with-credentials", "unreadable-config"])
def test_blockers_keep_the_dashboard(helper, home, tmp_path, env, config, says):
    if config:
        (home / "config.yaml").write_text(config)
    got = _plan(helper, home, tmp_path, **env)
    assert got["serve"] == "dashboard" and says in got["reason"], got
    assert "u:p" not in got["reason"]


def test_a_session_token_on_loopback_keeps_the_dashboard(helper, home, tmp_path):
    """The gateway's loopback Webapp refuses a provisioned HERMES_DASHBOARD_SESSION_TOKEN, which the
    dashboard accepted there; on a wildcard bind the session-token sign-in provider takes it."""
    token = {"HERMES_DASHBOARD_SESSION_TOKEN": "t" * 43}
    got = _plan(helper, home, tmp_path, HERMES_DASHBOARD_HOST="127.0.0.1", **token)
    assert got["serve"] == "dashboard" and "HERMES_DASHBOARD_SESSION_TOKEN" in got["reason"]
    (home / ".env").write_text(f"HERMES_DASHBOARD_SESSION_TOKEN={'t' * 43}\n")
    assert _plan(helper, home, tmp_path, HERMES_DASHBOARD_HOST="127.0.0.1")["serve"] == "dashboard"
    assert _plan(helper, home, tmp_path, HERMES_DASHBOARD_HOST="0.0.0.0", **token)["serve"] == "webapp"


def test_webapp_already_at_the_dashboard_address_is_kept(helper, home, tmp_path):
    (home / "config.yaml").write_text("webapp:\n  enabled: true\n  host: 0.0.0.0\n  port: 9119\n")
    assert _plan(helper, home, tmp_path)["serve"] == "webapp"


def test_a_session_token_behind_a_public_url_takes_the_webapp(helper, home, tmp_path):
    """A public URL (the dashboard's, or the user's own webapp.public_url) gates the loopback Webapp, so the
    session-token sign-in provider takes the token there."""
    token = {"HERMES_DASHBOARD_SESSION_TOKEN": "t" * 43}
    got = _plan(helper, home, tmp_path, HERMES_DASHBOARD_HOST="127.0.0.1",
                HERMES_DASHBOARD_PUBLIC_URL="https://env.example.com", **token)
    assert got["serve"] == "webapp", got
    (home / "config.yaml").write_text("webapp:\n  public_url: https://w.example.com\n")
    assert _plan(helper, home, tmp_path, HERMES_DASHBOARD_HOST="127.0.0.1", **token)["serve"] == "webapp"


@pytest.mark.parametrize(("config", "says"), [
    ("secrets:\n  vault:\n    enabled: true\n", "external secret source"),
    ("webapp:\n  public_url: ftp://w.example.com\n", "would keep the Webapp off"),
], ids=["secret-source", "bad-webapp-public-url"])
def test_backend_migration_blockers_keep_the_dashboard(helper, home, tmp_path, config, says):
    (home / "config.yaml").write_text(config)
    got = _plan(helper, home, tmp_path)
    assert got["serve"] == "dashboard" and says in got["reason"], got


def test_a_standalone_profile_keeps_the_dashboard(helper, home, tmp_path):
    profile = home / "profiles" / "coder"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("gateway:\n  standalone: true\n")
    got = _plan(helper, home, tmp_path)
    assert got["serve"] == "dashboard" and "coder" in got["reason"]


def test_an_overlay_someone_else_wrote_keeps_the_dashboard(helper, home, tmp_path):
    overlay = tmp_path / "etc-hermes" / "config.yaml"
    overlay.parent.mkdir()
    overlay.write_text("model:\n  default: x\n")
    got = helper.plan(overlay, {"HERMES_HOME": str(home), "HERMES_MANAGED_DIR": str(overlay.parent)})
    assert got["serve"] == "dashboard" and "did not write" in got["reason"]
    helper.remove(overlay)
    assert overlay.exists()


def test_apply_writes_an_overlay_the_gateway_reads(helper, home, tmp_path, monkeypatch):
    overlay, decision = tmp_path / "etc-hermes" / "config.yaml", tmp_path / "run" / "serve"
    line = helper.apply(overlay, decision, json.dumps(
        {"serve": "webapp", "host": "0.0.0.0", "port": 9119, "public_url": "https://h.example.com"}))
    assert "serves the Webapp at 0.0.0.0:9119" in line
    assert decision.read_text() == "webapp\n"
    from hermes_cli.config import read_user_config_raw
    assert read_user_config_raw(overlay) == {"webapp": {
        "enabled": True, "host": "0.0.0.0", "port": 9119, "public_url": "https://h.example.com"}}
    assert oct(overlay.stat().st_mode & 0o777) == "0o644"

    # The gateway's own reader, with the overlay as the managed scope: on at the dashboard's address,
    # and the user's config.yaml on the volume is untouched.
    from gateway.webapp_listener import webapp_settings
    from hermes_cli import managed_scope
    (home / "config.yaml").write_text("model:\n  default: m\n")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(overlay.parent))
    managed_scope.invalidate_managed_cache()
    try:
        settings = webapp_settings(home)
    finally:
        managed_scope.invalidate_managed_cache()
    assert (settings.enabled, settings.host, settings.port, settings.public_url) == (
        True, "0.0.0.0", 9119, "https://h.example.com")
    assert (home / "config.yaml").read_text() == "model:\n  default: m\n"

    helper.remove(overlay)
    assert not overlay.exists()


@pytest.mark.parametrize("plan_text", [
    json.dumps({"serve": "dashboard", "reason": "because"}),
    "not json",
    json.dumps({"serve": "webapp", "host": "evil\nmodel: x", "port": 9119}),
    json.dumps({"serve": "webapp", "host": "0.0.0.0", "port": True}),
    json.dumps({"serve": "webapp", "host": "0.0.0.0", "port": 9119, "public_url": "https://a\"\nb"}),
], ids=["blocked", "garbage", "host-injection", "bool-port", "url-injection"])
def test_apply_writes_nothing_without_a_clean_webapp_plan(helper, tmp_path, plan_text):
    overlay, decision = tmp_path / "etc-hermes" / "config.yaml", tmp_path / "run" / "serve"
    line = helper.apply(overlay, decision, plan_text)
    assert not overlay.exists()
    assert decision.read_text() == "dashboard\n"
    assert "starting `hermes dashboard` as before" in line


def test_apply_takes_the_overlay_back_when_the_outcome_cannot_be_recorded(helper, tmp_path, monkeypatch, capsys):
    """The slot starts `hermes dashboard` unless the decision file says ``webapp``. An overlay left
    behind a failed decision write would have the gateway bind the same address as that dashboard."""
    import io
    import sys
    overlay, run_dir = tmp_path / "etc-hermes" / "config.yaml", tmp_path / "run"
    run_dir.write_text("")  # a file where the decision's directory should be: the write fails
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"serve": "webapp", "host": "0.0.0.0", "port": 9119})))
    assert helper.main(["apply", str(overlay), str(run_dir / "serve")]) == 1
    assert not overlay.exists()
    err = capsys.readouterr().err
    assert "starting `hermes dashboard` as before" in err and "serves the Webapp" not in err


def test_a_managed_directory_elsewhere_keeps_the_dashboard(helper, home, tmp_path):
    """The gateway reads its managed config from HERMES_MANAGED_DIR: an overlay written anywhere else
    is never read, so the address would stay dark; nothing is written into the operator's directory."""
    policy = tmp_path / "policy"
    policy.mkdir()
    got = helper.plan(tmp_path / "etc-hermes" / "config.yaml",
                      {"HERMES_HOME": str(home), "HERMES_MANAGED_DIR": str(policy)})
    assert got["serve"] == "dashboard" and str(policy) in got["reason"], got
    assert list(policy.iterdir()) == []


@pytest.mark.parametrize(("config", "says"), [
    ("webapp:\n  enabled: false\n", "webapp.enabled: false"),
    ("webapp:\n  enabled: false\n  host: 127.0.0.1\n  port: 9180\n", "webapp.enabled: false"),
    ("webapp:\n  host: 127.0.0.1\n", "webapp.host: 127.0.0.1"),
    ("webapp:\n  port: 9180\n", "webapp.port: 9180"),
], ids=["off", "off-with-address", "host-only", "port-only"])
def test_what_the_user_wrote_in_webapp_wins(helper, home, tmp_path, config, says):
    (home / "config.yaml").write_text(config)
    got = _plan(helper, home, tmp_path)
    assert got["serve"] == "dashboard" and says in got["reason"], got


def test_matching_explicit_webapp_values_are_kept(helper, home, tmp_path):
    (home / "config.yaml").write_text("webapp:\n  host: 0.0.0.0\n  port: 9119\n  public_url: https://h.example.com\n")
    assert _plan(helper, home, tmp_path)["serve"] == "webapp"


def _state(home, **data):
    (home / "gateway_state.json").write_text(json.dumps(data))


def test_a_gateway_the_slot_started_leaves_no_run_intent(helper, home):
    """The slot starts the gateway without the operator's `gateway start`; the gateway's own
    `gateway_state: running` (kept on a signal stop) must not boot it once HERMES_DASHBOARD is gone."""
    from hermes_cli.container_boot import reconcile_profile_gateways
    helper.mark_slot_started(home)
    _state(home, gateway_state="running")
    helper.forget_slot_start(home)
    assert json.loads((home / "gateway_state.json").read_text())["gateway_state"] == "stopped"
    actions = reconcile_profile_gateways(hermes_home=home, scandir=home / "sv",
                                         container_argv=["sleep", "infinity"], dry_run=True)
    assert actions[0].action == "registered"
    assert not helper.slot_marker(home).exists()


def test_operator_intent_after_a_slot_start_is_kept(helper, home):
    helper.mark_slot_started(home)
    _state(home, gateway_state="running", desired_state="running")
    helper.forget_slot_start(home)
    assert json.loads((home / "gateway_state.json").read_text()) == {
        "gateway_state": "running", "desired_state": "running"}
    assert not helper.slot_marker(home).exists()


def test_without_a_slot_start_the_state_is_untouched(helper, home):
    _state(home, gateway_state="running")
    helper.forget_slot_start(home)
    assert json.loads((home / "gateway_state.json").read_text()) == {"gateway_state": "running"}


@pytest.mark.parametrize(("host", "public_url", "hint"), [
    ("127.0.0.1", "", True), ("localhost", "", True), ("0.0.0.0", "", False),
    ("127.0.0.1", "https://h.example.com", False)])
def test_a_loopback_webapp_tells_how_to_sign_in(helper, tmp_path, host, public_url, hint):
    """The old loopback dashboard page carried its browser credential; the Webapp's does not."""
    line = helper.apply(tmp_path / "etc-hermes" / "config.yaml", tmp_path / "serve", json.dumps(
        {"serve": "webapp", "host": host, "port": 9119, "public_url": public_url}))
    assert ("hermes webapp --no-open" in line) is hint


def test_serving_needs_an_answer_other_than_the_startup_503(helper):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    code = {"value": 503}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(code["value"])
            self.end_headers()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert helper.serving("127.0.0.1", port) is False  # gateway still starting
        code["value"] = 401
        assert helper.serving("0.0.0.0", port) is True  # a gated answer is an answer
        code["value"] = 200
        assert helper.serving("127.0.0.1", port) is True
    finally:
        server.shutdown()
        server.server_close()
    assert helper.serving("127.0.0.1", port) is False  # nothing answers


def _s6(monkeypatch, svstat):
    """Stand-in s6 tools: ``s6-svstat`` answers from *svstat* (``(returncode, stdout)``; the last one
    repeats), ``s6-svc`` succeeds. Returns the commands run and the sleeps taken."""
    import subprocess
    import time
    calls, sleeps, answers = [], [], list(svstat)

    def run(argv, **_kwargs):
        calls.append(f"{Path(argv[0]).name} {argv[1]}")
        code, out = (answers.pop(0) if len(answers) > 1 else answers[0]) if "s6-svstat" in argv[0] else (0, "")
        return subprocess.CompletedProcess(argv, code, out, "s6: supervisor not listening" if code else "")

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(time, "sleep", sleeps.append)
    return calls, sleeps


def test_start_gateway_waits_for_the_slots_supervisor(helper, home, tmp_path, monkeypatch):
    """The scan that supervises the gateway's slot has no readiness notification, so the dashboard
    slot can get here before s6-supervise listens: s6-svstat fails then, and so would s6-svc -u."""
    calls, sleeps = _s6(monkeypatch, [(1, ""), (1, ""), (0, "false\n")])
    assert helper.start_gateway(home, tmp_path / "gateway-default") == "was started"
    assert calls == ["s6-svstat -o", "s6-svstat -o", "s6-svstat -o", "s6-svc -u"]
    assert len(sleeps) == 2 and helper.slot_marker(home).exists()


def test_start_gateway_gives_up_on_a_supervisor_that_never_listens(helper, home, tmp_path, monkeypatch):
    """The wait is bounded; the start is then tried once anyway and its outcome reported."""
    calls, sleeps = _s6(monkeypatch, [(1, "")])
    helper.start_gateway(home, tmp_path / "gateway-default")
    assert calls == ["s6-svstat -o"] * helper.SUPERVISOR_CHECKS + ["s6-svc -u"]
    assert len(sleeps) == helper.SUPERVISOR_CHECKS - 1 and sum(sleeps) <= 15


def test_start_gateway_leaves_a_started_slot_alone(helper, home, tmp_path, monkeypatch):
    calls, sleeps = _s6(monkeypatch, [(0, "true\n")])
    assert helper.start_gateway(home, tmp_path / "gateway-default") == "was already started"
    assert (calls, sleeps) == (["s6-svstat -o"], []) and not helper.slot_marker(home).exists()


@pytest.mark.parametrize("opt_out", ["", "1"], ids=["supervised", "HERMES_GATEWAY_NO_SUPERVISE"])
def test_a_foreground_gateway_gets_the_webapp_too(helper, home, tmp_path, monkeypatch, opt_out):
    """A gateway the container's command runs in the foreground reads the overlay like a supervised
    one (container start writes it before the command runs), so the launch mode does not change the
    plan; the slot then waits for that gateway instead of starting one (see the run script's tests)."""
    monkeypatch.setenv("HERMES_GATEWAY_NO_SUPERVISE", opt_out)
    assert _plan(helper, home, tmp_path, HERMES_GATEWAY_NO_SUPERVISE=opt_out)["serve"] == "webapp"


def test_main_runs_the_named_step_and_refuses_anything_else(helper, tmp_path, capsys):
    overlay = tmp_path / "config.yaml"
    overlay.write_text(helper.HEADER + "webapp:\n  enabled: true\n")
    assert helper.main(["remove", str(overlay), "ignored"]) == 0 and not overlay.exists()
    assert helper.main(["port-free", "127.0.0.1"]) == 2  # an argument short
    assert helper.main(["nope", "x", "y"]) == 2
    assert helper.main([]) == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "usage: dashboard_webapp.py remove OVERLAY | plan OVERLAY | apply OVERLAY DECISION | forget HOME | "
        "start-gateway HOME SERVICE | port-free HOST PORT | serving HOST PORT")


def test_serving_asks_the_address_not_a_proxy(tmp_path):
    """The slot runs the check in the container's environment: an http_proxy there must not answer for the
    gateway (its 502 would pass for a gateway still answering 503 gateway_not_ready)."""
    import os
    import subprocess
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    def answering(code):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(code)
                self.end_headers()

            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    gateway, proxy = answering(503), answering(502)
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    try:
        ran = subprocess.run(
            [sys.executable, "-I", str(REPO / "docker" / "dashboard_webapp.py"), "serving", "127.0.0.1",
             str(gateway.server_address[1])],
            env={**env, "http_proxy": f"http://127.0.0.1:{proxy.server_address[1]}"}, timeout=30, check=False)
    finally:
        for server in (gateway, proxy):
            server.shutdown()
            server.server_close()
    assert ran.returncode == 1  # still starting: not serving
