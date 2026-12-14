"""Plugins can tell which cron execution they run inside (#130722)."""
import json
import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.fixtures.child_env import hermes_child_env

_PLUGIN = '''
import dataclasses, json, os
from pathlib import Path

CTX = None

def _record(**kwargs):
    ident = CTX.current_cron_execution()
    out = Path(os.environ["HERMES_HOME"]) / "seen.json"
    out.write_text(json.dumps({"tool": kwargs.get("tool_name"),
                               "identity": dataclasses.asdict(ident) if ident else None}))

def register(ctx):
    global CTX
    CTX = ctx
    ctx.register_hook("pre_tool_call", _record)
'''

_TICK = '''
import json, sys
from cron import scheduler, scheduler_authority
from cron.executions import list_executions
from tests.cron.conftest import owner_execution_runner
# Cron executes inside the profile's owner; run the owner's execution seam in-process.
scheduler_authority.run_canonical_job = owner_execution_runner()
from hermes_cli.plugins import get_plugin_manager
scheduler.tick(verbose=False, sync=True)
ctx = get_plugin_manager()._plugins["cron-identity-probe"].module.CTX
print(json.dumps({"outside": ctx.current_cron_execution(), "profile": ctx.profile_name,
                  "executions": list_executions(job_id="probe")}, default=str))
'''


def test_tool_hook_in_a_ticked_job_sees_its_execution_and_none_outside(tmp_path):
    from hermes_time import now

    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "cron-identity-probe"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: cron-identity-probe\nversion: 0.0.1\n")
    (plugin_dir / "__init__.py").write_text(_PLUGIN)
    note = home / "note.txt"
    with FakeLLMServer([ToolCall("read_file", {"path": str(note)}), Text("done")]) as srv:
        write_hermes_home(home, srv.base_url,
                          extra_config="plugins:\n  enabled: [cron-identity-probe]\n")
        note.write_text("hello\n")
        (home / "cron").mkdir()
        (home / "cron" / "jobs.json").write_text(json.dumps({"jobs": [{
            "id": "probe", "name": "identity probe", "prompt": "read the note",
            "schedule": {"kind": "interval", "minutes": 240},
            "next_run_at": (now() - timedelta(minutes=1)).isoformat(),
            "enabled": True, "state": "scheduled", "deliver": "local",
            "repeat": {"times": None, "completed": 0}}]}))
        env = hermes_child_env(lambda k: not k.startswith(("HERMES_", "_HERMES_")) and not k.endswith(("_API_KEY", "_TOKEN")))
        env.update(HERMES_HOME=str(home), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        result = subprocess.run([sys.executable, "-c", _TICK], env=env, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout.strip().splitlines()[-1])
    seen = json.loads((home / "seen.json").read_text())
    (execution,) = report["executions"]

    assert seen["tool"] == "read_file"
    ident = seen["identity"]
    assert ident is not None, "pre_tool_call fired inside a cron run saw no cron identity"
    assert ident.keys() == {
        "job_id", "job_name", "execution_id", "source", "scheduled_instant", "started_at", "profile",
    }
    assert ident["job_id"] == "probe"
    assert ident["job_name"] == "identity probe"
    assert ident["execution_id"] == execution["id"]
    assert ident["source"] == execution["source"] == "builtin"
    assert ident["scheduled_instant"] == execution["scheduled_instant"] is not None
    assert ident["started_at"] == execution["started_at"]
    assert ident["profile"] == report["profile"]
    assert report["outside"] is None


_SPEND_PLUGIN = '''
import json, os, threading
from pathlib import Path

CTX = None
_LOCK = threading.Lock()

def _attribute(*, request, next_call, session_id="", **kw):
    run, origin = CTX.current_cron_execution(), CTX.initiating_cron_execution()
    row = {"session_id": session_id, "child": CTX.in_delegated_child(),
           "current_job": run.job_id if run else None,
           "origin_job": origin.job_id if origin else None,
           "origin_execution": origin.execution_id if origin else None,
           "origin_session": CTX.initiating_session_id()}
    with _LOCK, (Path(os.environ["HERMES_HOME"]) / "calls.jsonl").open("a") as out:
        out.write(json.dumps(row) + "\\n")
    return next_call(request)

def register(ctx):
    global CTX
    CTX = ctx
    ctx.register_middleware("llm_execution", _attribute)
'''


def test_a_cron_jobs_subagent_calls_are_attributed_to_the_job_that_started_them(tmp_path):
    """A budget plugin must charge a job's subagents to that job (one ceiling per run), while
    ``current_cron_execution()`` stays ``None`` for them (they are not the scheduled run)."""
    from hermes_time import now

    home = tmp_path / "home"
    plugin_dir = home / "plugins" / "spend-probe"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: spend-probe\nversion: 0.0.1\n")
    (plugin_dir / "__init__.py").write_text(_SPEND_PLUGIN)
    tasks = {"tasks": [{"goal": "Summarize the overnight alerts"}, {"goal": "Summarize the calendar for today"}]}
    with FakeLLMServer([ToolCall("delegate_task", tasks), Text("one"), Text("two"), Text("done")]) as srv:
        write_hermes_home(home, srv.base_url, extra_config="plugins:\n  enabled: [spend-probe]\n")
        (home / "cron").mkdir()
        (home / "cron" / "jobs.json").write_text(json.dumps({"jobs": [{
            "id": "brief", "name": "morning brief", "prompt": "delegate two tasks",
            "schedule": {"kind": "interval", "minutes": 240},
            "next_run_at": (now() - timedelta(minutes=1)).isoformat(), "enabled_toolsets": ["delegation"],
            "enabled": True, "state": "scheduled", "deliver": "local",
            "repeat": {"times": None, "completed": 0}}]}))
        env = hermes_child_env(lambda k: not k.startswith(("HERMES_", "_HERMES_")) and not k.endswith(("_API_KEY", "_TOKEN")))
        env.update(HERMES_HOME=str(home), PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        result = subprocess.run([sys.executable, "-c", _TICK.replace('"cron-identity-probe"', '"spend-probe"').replace(
            'job_id="probe"', 'job_id="brief"')], env=env, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=240, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    (execution,) = json.loads(result.stdout.strip().splitlines()[-1])["executions"]
    calls = [json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()]
    parent = [c for c in calls if not c["child"]]
    children = [c for c in calls if c["child"]]

    assert len(children) == 2, calls
    assert {c["session_id"] for c in children}.isdisjoint({c["session_id"] for c in parent})
    assert all(c["current_job"] is None for c in children), "a subagent must not read as the scheduled run"
    assert {(c["origin_job"], c["origin_execution"]) for c in calls} == {("brief", execution["id"])}
    assert {c["origin_session"] for c in calls} == {parent[0]["session_id"]}


def test_identity_is_scoped_and_not_inherited_by_delegated_children():
    from agent.delegation_context import delegated_child_context
    from cron.execution_identity import (
        _current_cron_execution_job, current_cron_execution, enter_cron_execution,
        exit_cron_execution,
    )

    record = {"source": "builtin", "scheduled_instant": None, "started_at": "2026-10-04T00:00:00"}
    assert current_cron_execution() is None
    assert _current_cron_execution_job() is None
    token = enter_cron_execution({"id": "j", "name": "J"}, "exec-1", record)
    try:
        identity = current_cron_execution()
        assert identity is not None and identity.execution_id == "exec-1"
        delivery_job = _current_cron_execution_job()
        assert delivery_job == {"id": "j", "name": "J"}
        with delegated_child_context("child"):
            assert current_cron_execution() is None
            assert _current_cron_execution_job() is None
        assert current_cron_execution() is identity
        assert _current_cron_execution_job() is delivery_job
    finally:
        exit_cron_execution(token)
    assert current_cron_execution() is None
    assert _current_cron_execution_job() is None


def test_firing_job_uses_the_delivery_resolvers_snapshot(monkeypatch):
    from cron import scheduler_delivery
    from cron.execution_identity import (
        _current_cron_execution_job, enter_cron_execution, exit_cron_execution,
    )

    snapshot = {"id": "j", "name": "J", "deliver": "local"}
    monkeypatch.setattr(scheduler_delivery, "_snapshot_delivery_job", lambda job: snapshot)
    token = enter_cron_execution({"id": "j", "name": "J"}, "exec-1", {})
    try:
        assert _current_cron_execution_job() is snapshot
    finally:
        exit_cron_execution(token)


def test_firing_job_snapshot_preserves_normal_routing_without_failure_delivery():
    from cron.execution_identity import (
        _current_cron_execution_job, enter_cron_execution, exit_cron_execution,
    )
    from cron.scheduler_delivery import _resolve_delivery_targets

    job = {
        "id": "j", "deliver": ["origin"], "failure_deliver": "local",
        "origin": {"platform": "telegram", "chat_id": "42", "thread_id": "7"},
    }
    expected = _resolve_delivery_targets(job, for_failure=False)
    assert expected and expected[0]["chat_id"] == "42"
    assert _resolve_delivery_targets(job, for_failure=True) == []
    token = enter_cron_execution(job, "exec-1", {})
    try:
        job["deliver"].clear()
        job["origin"]["chat_id"] = "99"
        snapshot = _current_cron_execution_job()
        assert snapshot is not None and "failure_deliver" not in snapshot
        assert _resolve_delivery_targets(snapshot, for_failure=False) == expected
    finally:
        exit_cron_execution(token)
