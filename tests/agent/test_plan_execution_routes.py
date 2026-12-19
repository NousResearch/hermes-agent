"""/execute destinations: a preset owns its credentials and model, and URL secrets never reach the UI or disk."""

from types import SimpleNamespace

from agent.plan_execution import ExecuteContext, get_hermes_home, run_execute_command
from agent.subagents.config import _resolve_child_runtime
from agent.subagents.routes import route_for_config

PLAN = "# Greeting\n\n1. Add greet() to app.py\n2. Test greet() returns 'hi'\n"
PLANNER = SimpleNamespace(model="planner-model", provider="openrouter", base_url="https://planner.example/v1",
                          api_key="planner-secret", api_mode="chat_completions", acp_args=[])


def _ctx(tmp_path, executors, spawn_result=None):
    plans = tmp_path / ".hermes" / "plans"
    plans.mkdir(parents=True, exist_ok=True)
    (plans / "greet.md").write_text(PLAN, encoding="utf-8")
    calls = []

    def spawn(**kwargs):
        calls.append(kwargs)
        return spawn_result or {"status": "dispatched", "delegation_id": "d-1"}

    ctx = ExecuteContext(session_id="s1", cwd=tmp_path, config={"delegation": {"executors": executors}},
                         planner_route={"provider": "openrouter", "model": "planner-model"},
                         spawn=spawn, lookup=lambda _id: None)
    return ctx, calls


def _child_runtime(credentials_cfg):
    """The child the real spawn path would build from the route /execute hands delegate_task."""
    route = route_for_config(credentials_cfg, PLANNER)
    creds = route.creds
    return _resolve_child_runtime(
        PLANNER, {}, PLANNER.api_key, model=creds["model"], override_provider=creds["provider"],
        override_base_url=creds["base_url"], override_api_key=creds["api_key"], override_api_mode=creds["api_mode"],
        override_acp_command=None, override_acp_args=None, routing_cfg=route.routing_cfg)


def test_custom_destination_runs_only_on_its_own_key_and_model(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    for preset in ({"base_url": "http://127.0.0.1:9/v1", "model": "exec-model"},
                   {"provider": "custom", "base_url": "http://127.0.0.1:9/v1", "model": "exec-model"},
                   {"base_url": "http://127.0.0.1:9/v1", "api_key": "exec-key"},
                   {"base_url": "file:///etc/passwd", "api_key": "exec-key", "model": "exec-model"}):
        ctx, calls = _ctx(tmp_path, {"local": preset})
        reply = run_execute_command(ctx, "--with local")
        assert "Proposed" not in reply and "planner-secret" not in reply, (preset, reply)
        run_execute_command(ctx, "accept")
        assert not calls, (preset, _child_runtime(calls[0]["credentials_cfg"])["api_key"])

    ctx, calls = _ctx(tmp_path, {"local": {"base_url": "http://127.0.0.1:9/v1", "api_key": "exec-key",
                                           "model": "exec-model"}})
    assert "Proposed" in run_execute_command(ctx, "--with local")
    assert "started" in run_execute_command(ctx, "accept")
    child = _child_runtime(calls[0]["credentials_cfg"])
    assert (child["base_url"], child["api_key"], child["model"]) == ("http://127.0.0.1:9/v1", "exec-key", "exec-model")
    assert child["fallback_model"] in (None, [])


def test_url_secrets_stay_out_of_replies_and_records(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    preset = {"base_url": "https://user:hunter2@exec.example/v1?token=tok123", "api_key": "exec-key",
              "model": "exec-model"}
    ctx, calls = _ctx(tmp_path, {"remote": preset},
                      spawn_result={"error": "connection refused: https://user:hunter2@exec.example/v1?token=tok123"})
    replies = [run_execute_command(ctx, "--with remote"), run_execute_command(ctx, "accept"),
               run_execute_command(ctx, "status")]
    stored = "".join(p.read_text(encoding="utf-8") for p in (get_hermes_home() / "plan_executions").glob("*.json"))
    for text in replies + [stored]:
        assert "hunter2" not in text and "tok123" not in text and "exec-key" not in text, text
    assert "exec.example" in replies[0]
    # The destination is still bound: a different host after the proposal is refused.
    run_execute_command(ctx, "--with remote")
    preset["base_url"] = "https://user:hunter2@other.example/v1?token=tok123"
    assert "changed" in run_execute_command(ctx, "accept")
    assert len(calls) == 1


def test_verbs_take_no_arguments(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    ctx, calls = _ctx(tmp_path, {"fast": {"base_url": "http://127.0.0.1:9/v1", "api_key": "k", "model": "m"}})
    run_execute_command(ctx, "--with fast")
    for text in ("accept now", "reject please", "status --all", "accept --with other"):
        assert "Usage" in run_execute_command(ctx, text), text
    assert not calls
    assert "State: proposed" in run_execute_command(ctx, "status")
