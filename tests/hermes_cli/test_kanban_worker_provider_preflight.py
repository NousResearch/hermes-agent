"""A provider misconfiguration in ONE profile's files refuses that profile's dispatch, naming the
profile, the variable and the file — instead of reaching the fleet as a bare 401 from every worker.

Regression for 2026-11-30: ``OLLAMA_BASE_URL`` was absent from two profiles' ``.env``, so the runtime
used the registry's public ``https://ollama.com/v1`` override with a local daemon's key. Every card on
those profiles blocked for weeks with ``last_failure_error`` = "Ollama Cloud rejected your API key",
which named neither the profile, the variable, nor the file. Three independent faults are covered here:
the absent base-URL variable, a model id the endpoint does not serve, and a model store that cannot be
read (``/api/tags`` 500 while ``/api/ps`` 200).
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

STORE_ERROR = ("mkdir C:\\Users\\paulf\\.ollama\\models: Cannot create a file when that file already exists.: "
               "ensure path elements are traversable")


class _FakeOllama:
    """A stand-in Ollama daemon answering the two native endpoints the preflight reads."""

    def __init__(self, *, models=("bge-m3:latest",), tags_status=200, tags_body=b"", ps_status=200):
        self.models = list(models)
        self.tags_status = tags_status
        self.tags_body = tags_body
        self.ps_status = ps_status

    def handler(self):
        daemon = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.rstrip("/") == "/api/tags":
                    if daemon.tags_status != 200:
                        return self._send(daemon.tags_status, daemon.tags_body)
                    return self._send(200, json.dumps({"models": [{"name": m} for m in daemon.models]}).encode())
                if self.path.rstrip("/") == "/api/ps":
                    return self._send(daemon.ps_status, b'{"models": []}')
                self._send(404, b"not found")

            def _send(self, status, body):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):  # keep the test output clean
                pass

        return Handler


@pytest.fixture
def ollama():
    """``(daemon, base_url)``: a live loopback server the profile's ``OLLAMA_BASE_URL`` can name."""
    daemon = _FakeOllama()
    server = ThreadingHTTPServer(("127.0.0.1", 0), daemon.handler())
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield daemon, f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


@pytest.fixture
def fleet(tmp_path, monkeypatch):
    """One assignee profile under a throwaway home, plus the argv the dispatcher would have spawned."""
    from hermes_cli import kanban_db as kb, kanban_db_dispatch as dispatch

    root = tmp_path / ".hermes"
    profile = root / "profiles" / "worker"
    profile.mkdir(parents=True)
    (root / "config.yaml").write_text("model:\n  default: launch-model\n", encoding="utf-8")
    (profile / ".env").write_text("", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(root))
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.setattr(dispatch, "_memory_pressure_level", lambda: "normal")
    monkeypatch.setattr(dispatch, "_restart_safe_worker_argv", lambda task, command: command)
    spawned = []
    monkeypatch.setattr("subprocess.Popen", lambda command, **kw: spawned.append(command) or SimpleNamespace(
        pid=424242, poll=lambda: None))  # the reaper polls parked procs: "still running"
    kb.create_board("work")
    yield profile, spawned
    dispatch._live_worker_procs.clear()  # a fake proc from one test must not be reaped by the next tick


def _dispatch(profile, config_yaml, *, env=None):
    """Run one dispatcher tick for a fresh card; ``env`` replaces the profile's own ``.env``."""
    from hermes_cli import kanban_db as kb, kanban_db_dispatch as dispatch
    from hermes_cli.kanban_db_connect import connect_closing

    (profile / "config.yaml").write_text(config_yaml, encoding="utf-8")
    if env is not None:
        (profile / ".env").write_text(env, encoding="utf-8")
    with connect_closing(board="work") as conn:
        task_id = kb.create_task(conn, title="needs a provider", assignee="worker", board="work")
        result = dispatch.dispatch_once(conn, board="work")
        return task_id, result, kb.get_task(conn, task_id), kb.list_events(conn, task_id), kb.list_runs(conn, task_id)


OLLAMA_CLOUD = "model:\n  default: deepseek-v4.1-flash:cloud\n  api_mode: chat_completions\n  provider: ollama-cloud\n"


def test_a_profile_without_the_providers_base_url_variable_is_refused_before_spawn(fleet):
    """The exact 2026-11-30 fault: ``OLLAMA_BASE_URL`` absent, so the public override wins and the
    local daemon's key is rejected as a bad API key. The refusal must name all three."""
    from hermes_cli import kanban as cli

    profile, spawned = fleet
    task_id, result, task, events, runs = _dispatch(profile, OLLAMA_CLOUD, env="OLLAMA_API_KEY=fixture-key\n")
    assert not spawned and not result.spawned
    assert task.status == "ready" and task.worker_pid is None
    error = task.last_failure_error or ""
    assert "Provider preflight failed: profile 'worker' (base_url_unstated)" in error
    assert "OLLAMA_BASE_URL" in error            # the variable
    assert str(profile) in error and ".env" in error   # the file
    assert "https://ollama.com/v1" in error      # where it would have gone instead
    assert any(e.kind == "spawn_failed" and "OLLAMA_BASE_URL" in e.payload["error"] for e in events)
    assert len(runs) == 1 and runs[0].outcome == "spawn_failed"
    assert "OLLAMA_BASE_URL" in cli.run_slash(f"--board work log {task_id}")


def test_the_refusal_survives_the_dispatchers_error_cap_with_its_remedy(tmp_path):
    """``_record_task_failure`` stores 500 characters: the profile, the variable and the file have to
    fit, or the board shows a truncated sentence that names nothing (the failure mode being fixed)."""
    from hermes_cli.kanban_worker_preflight import provider_refusal

    home = tmp_path / "profiles" / "sentinel"
    home.mkdir(parents=True)
    (home / ".env").write_text("OLLAMA_API_KEY=fixture-key\n", encoding="utf-8")
    message = provider_refusal("sentinel", str(home), {
        "model": {"default": "deepseek-v4.1-flash:cloud", "provider": "ollama-cloud"}})
    assert message and len(message) + 60 <= 500   # 60 ≈ the appended unblock command
    assert "OLLAMA_BASE_URL=<endpoint>" in message and str(home / ".env") in message


def test_a_model_the_endpoint_does_not_serve_is_refused_naming_the_config_file(fleet, ollama):
    """Fault 2: a corrupted tag. The endpoint answered and does not serve it, so the refusal is certain."""
    daemon, base_url = ollama
    daemon.models = ["bge-m3:latest", "deepseek-v4.1-flash:cloud"]
    profile, spawned = fleet
    _task_id, result, task, _, runs = _dispatch(
        profile, "model:\n  default: deepseek-v4.1-flash:1017\n  provider: ollama-cloud\n",
        env=f"OLLAMA_API_KEY=fixture-key\nOLLAMA_BASE_URL={base_url}\n")
    assert not spawned and not result.spawned
    error = task.last_failure_error or ""
    assert "(model_not_at_endpoint)" in error
    assert "deepseek-v4.1-flash:1017" in error          # the field's value
    assert str(profile) in error and "config.yaml" in error   # the file to edit
    assert base_url in error
    assert len(runs) == 1 and runs[0].outcome == "spawn_failed"


def test_a_broken_model_store_is_a_store_failure_not_a_rejected_model(fleet, ollama):
    """Fault 3: ``/api/tags`` 500 while ``/api/ps`` 200. It must not read as a model or key rejection."""
    daemon, base_url = ollama
    daemon.tags_status, daemon.tags_body = 500, STORE_ERROR.encode()
    profile, spawned = fleet
    _, result, task, _, runs = _dispatch(
        profile, OLLAMA_CLOUD, env=f"OLLAMA_API_KEY=fixture-key\nOLLAMA_BASE_URL={base_url}\n")
    assert not spawned and not result.spawned
    error = task.last_failure_error or ""
    assert "(store_failed)" in error
    assert "store path" in error and "mkdir" in error
    assert "not a rejected model or key" in error
    assert len(runs) == 1 and runs[0].outcome == "spawn_failed"


def test_a_daemon_that_cannot_be_reached_is_left_to_the_turn(fleet):
    """A daemon that is simply down is not a configuration fault: the preflight must not invent one."""
    profile, spawned = fleet
    task_id, result, task, _, _ = _dispatch(
        profile, OLLAMA_CLOUD, env="OLLAMA_API_KEY=fixture-key\nOLLAMA_BASE_URL=http://127.0.0.1:9/v1\n")
    assert len(spawned) == 1 and result.spawned[0][0] == task_id
    assert task.status == "running"


def test_a_cloud_proxied_model_is_never_judged_against_the_daemons_own_listing(fleet, ollama):
    """A ``:cloud`` id is proxied to Ollama Cloud and has no local blob, so the daemon's ``/api/tags``
    never lists it. Judging it there would refuse every working profile on this fleet."""
    daemon, base_url = ollama
    daemon.models = ["bge-m3:latest"]
    profile, spawned = fleet
    task_id, result, task, _, _ = _dispatch(
        profile, OLLAMA_CLOUD, env=f"OLLAMA_API_KEY=fixture-key\nOLLAMA_BASE_URL={base_url}\n")
    assert len(spawned) == 1 and result.spawned[0][0] == task_id
    assert task.status == "running"


def test_a_public_providers_optional_base_url_override_is_not_required(tmp_path):
    """``OPENAI_BASE_URL`` is a genuine override, not a requirement: refusing its absence would stop
    profiles that work. Its declared key variable IS required, and that refusal names it."""
    from hermes_cli.kanban_worker_preflight import provider_refusal

    home = tmp_path / "profiles" / "worker"
    home.mkdir(parents=True, exist_ok=True)
    config = {"model": {"default": "gpt-5.2", "provider": "openai-api"}}
    (home / ".env").write_text("", encoding="utf-8")
    missing = provider_refusal("worker", str(home), config)
    assert missing.startswith("Provider preflight failed: profile 'worker' (key_env_missing)")
    assert "OPENAI_API_KEY" in missing and str(home / ".env") in missing
    (home / ".env").write_text("OPENAI_API_KEY=fixture-key\n", encoding="utf-8")
    from agent.secret_scope import invalidate_env_file_cache

    invalidate_env_file_cache(home / ".env")
    assert provider_refusal("worker", str(home), config) == ""


def test_the_probe_separates_a_dead_server_from_a_broken_store(ollama):
    """``probe_endpoint`` is the one place that decides; both halves of the signature are covered, and
    a closed port is ``unreachable`` rather than a fault."""
    from hermes_cli.kanban_worker_preflight import probe_endpoint

    daemon, base_url = ollama
    daemon.models = ["bge-m3:latest"]
    assert probe_endpoint(base_url).status == "ok"
    assert probe_endpoint(base_url).models == ("bge-m3:latest",)
    daemon.tags_status, daemon.tags_body = 500, STORE_ERROR.encode()
    broken = probe_endpoint(base_url)
    assert broken.status == "store_failed" and "traversable" in broken.detail
    # A plain server error with the aliveness probe also failing is NOT the store signature.
    daemon.tags_status, daemon.tags_body, daemon.ps_status = 500, b"internal error", 503
    assert probe_endpoint(base_url).status == "unreachable"
    daemon.tags_status, daemon.ps_status = 404, 200   # an OpenAI-compatible server: no native listing
    assert probe_endpoint(base_url).status == "not_native"
    assert probe_endpoint("http://127.0.0.1:9/v1").status == "unreachable"


def test_a_custom_endpoint_the_preflight_cannot_read_is_not_refused(tmp_path):
    """A server the probe cannot read has no say: the preflight leaves its model set to the turn."""
    from hermes_cli.kanban_worker_preflight import provider_refusal

    home = tmp_path / "profiles" / "worker"
    home.mkdir(parents=True, exist_ok=True)
    (home / ".env").write_text("CUSTOM_BASE_URL=http://127.0.0.1:9/v1\n", encoding="utf-8")
    assert provider_refusal("worker", str(home), {"model": {"provider": "custom"}}) == ""


# -- The fleet sweep ---------------------------------------------------------


def _fleet_home(tmp_path, monkeypatch, profiles):
    """``{name: .env text}`` under a throwaway home; every profile runs ``OLLAMA_CLOUD``."""
    from agent.secret_scope import invalidate_env_file_cache

    root = tmp_path / ".hermes"
    (root / "profiles").mkdir(parents=True)
    (root / "config.yaml").write_text("model:\n  default: launch-model\n", encoding="utf-8")
    for name, dotenv in profiles.items():
        home = root / "profiles" / name
        home.mkdir()
        (home / "config.yaml").write_text(OLLAMA_CLOUD, encoding="utf-8")
        (home / ".env").write_text(dotenv, encoding="utf-8")
        invalidate_env_file_cache(home / ".env")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    return root


def test_a_fleet_run_judges_each_profile_by_its_own_env(tmp_path, monkeypatch):
    """A working sibling must never answer for a broken profile. The dispatcher may fall back to the
    assignee's bound scope (it entered it); a fleet sweep entered nobody's, so only each ``.env``
    counts. Reading the running profile's environment here would hide exactly tonight's fault — the
    gateway process had ``OLLAMA_BASE_URL`` set for the profiles that worked."""
    from hermes_cli.kanban_worker_preflight import fleet_preflight

    root = _fleet_home(tmp_path, monkeypatch, {
        "good": "OLLAMA_API_KEY=fixture-key\nOLLAMA_BASE_URL=http://127.0.0.1:9/v1\n",
        "broken": "OLLAMA_API_KEY=fixture-key\n",
    })
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9/v1")   # what a healthy process carries

    report = fleet_preflight(["good", "broken"])

    assert report.checked == ("good",)
    assert [f.profile for f in report.faults] == ["broken"]
    message = report.faults[0].message
    assert "(base_url_unstated)" in message
    assert "OLLAMA_BASE_URL" in message and str(root / "profiles" / "broken" / ".env") in message


def test_the_fleet_preflight_covers_every_live_profile(tmp_path, monkeypatch):
    """No profile list given means every live profile: the sweep is what makes one broken ``.env``
    visible before it blocks 55 cards, so dropping a profile from it would recreate the silence."""
    from hermes_cli.kanban_worker_preflight import fleet_preflight

    _fleet_home(tmp_path, monkeypatch, {
        "alpha": "OLLAMA_API_KEY=fixture-key\nOLLAMA_BASE_URL=http://127.0.0.1:9/v1\n",
        "beta": "OLLAMA_API_KEY=fixture-key\n",
        "gamma": "OLLAMA_API_KEY=fixture-key\nOLLAMA_BASE_URL=http://127.0.0.1:9/v1\n",
    })

    report = fleet_preflight()

    assert "beta" in [f.profile for f in report.faults]
    assert {"alpha", "gamma"} <= set(report.checked)


def test_the_preflight_command_exits_nonzero_and_names_the_profile(tmp_path, monkeypatch, capsys):
    """The operator surface: a non-zero exit and one line per fault, so a watchdog can page on it."""
    from hermes_cli import kanban as cli

    _fleet_home(tmp_path, monkeypatch, {"broken": "OLLAMA_API_KEY=fixture-key\n"})

    assert cli._cmd_preflight(SimpleNamespace(profiles=["broken"], json=False)) == 1
    captured = capsys.readouterr()
    assert "FAIL broken:" in captured.err and "OLLAMA_BASE_URL" in captured.err

    assert cli._cmd_preflight(SimpleNamespace(profiles=["broken"], json=True)) == 1
    assert '"ok": false' in capsys.readouterr().out

