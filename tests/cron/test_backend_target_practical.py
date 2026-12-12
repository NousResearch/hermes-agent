"""Contract for backend-target cron jobs."""

import pytest


@pytest.mark.parametrize("options, expected", [
    ({"script": "/workspace/task.py", "no_agent": True}, "backend"),
    ({"script": "maintenance.sh", "target": "scheduler"}, "scheduler"),
    ({}, "scheduler"),
    ({"monitor_script": "monitor.sh"}, "scheduler"),
])
def test_new_job_persists_effective_target(options, expected):
    from cron.jobs import create_job, get_job

    job = create_job(prompt="Check", schedule="every 1h", **options)
    stored = get_job(job["id"])
    assert stored is not None
    assert stored["target"] == expected


@pytest.mark.parametrize("target", [None, "scheduler", "backend"])
def test_schedule_and_delivery_edits_preserve_saved_target(target):
    from cron.jobs import load_jobs, save_jobs, create_job, get_job, update_job

    script = "/workspace/task.py" if target == "backend" else "maintenance.sh"
    job = create_job(prompt="", schedule="every 1h", script=script, no_agent=True,
                     target=target or "scheduler")
    if target is None:
        jobs = load_jobs()
        next(row for row in jobs if row["id"] == job["id"]).pop("target")
        save_jobs(jobs)
    update_job(job["id"], {"schedule": "every 2h", "deliver": "origin"})
    stored = get_job(job["id"])
    assert stored is not None
    assert stored.get("target") == target
    assert stored["script"] == script
    assert stored["deliver"] == "origin"


def test_new_tool_script_uses_backend_without_target(tmp_path, monkeypatch):
    import json
    from cron.jobs import get_job
    from tools.cronjob_tools import cronjob

    monkeypatch.setenv("TERMINAL_ENV", "local")
    script = tmp_path / "task.py"
    script.write_text("print('scheduled')\n")
    result = json.loads(cronjob(action="create", schedule="every 1h", script=str(script), no_agent=True))
    assert result["success"], result
    stored = get_job(result["job"]["job_id"])
    assert stored is not None
    assert stored["target"] == "backend"


def test_backend_validation_exception_is_logged_without_secret(monkeypatch, caplog):
    import logging
    from cron.job_args import _validate_backend_script_path
    from tools import terminal_tool

    def broken(**kwargs):
        raise RuntimeError("sensitive-backend-value")

    monkeypatch.setattr(terminal_tool, "terminal_tool", broken)
    with caplog.at_level(logging.ERROR):
        result = _validate_backend_script_path("/workspace/task.py")
    assert "inaccessible" in result
    assert "Backend script validation failed" in caplog.text
    assert "sensitive-backend-value" not in caplog.text


def test_backend_execution_exception_is_logged_without_secret(monkeypatch, caplog):
    import logging
    from cron.scheduler_script import _run_job_script_in_backend
    from tools import terminal_tool

    def broken(**kwargs):
        raise RuntimeError("sensitive-backend-value")

    monkeypatch.setattr(terminal_tool, "terminal_tool", broken)
    with caplog.at_level(logging.ERROR):
        ok, message = _run_job_script_in_backend("/workspace/task.py")
    assert not ok and "Backend execution failed" in message
    assert "Backend cron execution failed" in caplog.text
    assert "sensitive-backend-value" not in caplog.text


def test_backend_cleanup_exception_is_logged_without_secret(monkeypatch, caplog):
    import json
    import logging
    from threading import Event
    from cron.scheduler_script import _run_job_script_in_backend
    from tools import terminal_tool
    from terminal_backends.process_registry import process_registry

    monkeypatch.setattr(terminal_tool, "terminal_tool", lambda **kw: json.dumps(
        {"session_id": "cleanup-test"} if kw.get("background") else {"exit_code": 0}))

    def broken(*args, **kwargs):
        raise RuntimeError("sensitive-backend-value")

    monkeypatch.setattr(process_registry, "kill_process", broken)
    cancel = Event()
    cancel.set()
    with caplog.at_level(logging.ERROR):
        ok, message = _run_job_script_in_backend("/workspace/task.py", cancel_event=cancel)
    assert not ok and "unconfirmed" in message
    assert "Backend cron cleanup failed" in caplog.text
    assert "sensitive-backend-value" not in caplog.text


def test_backend_rejects_non_string_process_session(monkeypatch):
    import json
    from cron.scheduler_script import _run_job_script_in_backend
    from terminal_backends.process_registry import process_registry
    from tools import terminal_tool

    calls = []
    monkeypatch.setattr(terminal_tool, "terminal_tool", lambda **kw: json.dumps(
        {"session_id": 42} if kw.get("background") else {"exit_code": 0}))
    monkeypatch.setattr(process_registry, "poll", lambda sid: calls.append(("poll", sid)) or {"status": "error"})
    monkeypatch.setattr(process_registry, "kill_process", lambda sid, **kw: calls.append(("kill", sid)) or {"status": "error"})
    ok, message = _run_job_script_in_backend("/workspace/task.py")
    assert not ok and "did not return a process session" in message
    assert calls == []


def test_backend_job_routes_script_to_backend(monkeypatch):
    from cron import scheduler_script

    calls = []
    monkeypatch.setattr(scheduler_script, "_run_job_script_in_backend", lambda path, **kw: (calls.append(path) or (True, "ok")), raising=False)
    monkeypatch.setattr(scheduler_script, "_run_job_script", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("host execution")))
    result = scheduler_script._run_job_script_with_claim_heartbeat(
        {"target": "backend"}, "/workspace/task.py")
    assert result == (True, "ok")
    assert calls == ["/workspace/task.py"]


def test_backend_runner_returns_output_from_completed_process(monkeypatch):
    import json
    from cron import scheduler_script
    from tools import terminal_tool
    from terminal_backends.process_registry import process_registry
    from threading import RLock
    from types import SimpleNamespace

    def terminal(**kwargs):
        if kwargs.get("background"):
            return json.dumps({"session_id": "test-session"})
        return json.dumps({"exit_code": 0})

    monkeypatch.setattr(terminal_tool, "terminal_tool", terminal)
    monkeypatch.setattr(process_registry, "poll", lambda session_id: {"status": "exited", "exit_code": 0})
    monkeypatch.setattr(process_registry, "read_log", lambda *args, **kwargs: {"output": "hello"})
    monkeypatch.setattr(process_registry, "get", lambda sid: SimpleNamespace(
        _lock=RLock(), total_output_chars=5, output_buffer="hello"))
    assert scheduler_script._run_job_script_in_backend("/workspace/test.py") == (True, "hello")


def test_new_script_job_persists_explicit_backend_target():
    from cron.jobs import create_job, get_job

    job = create_job(prompt="", schedule="every 1h", script="/workspace/test.py", no_agent=True, target="backend")
    assert job["target"] == "backend"
    assert get_job(job["id"])["target"] == "backend"


def test_agent_can_schedule_backend_visible_script(monkeypatch):
    import json
    from tools import cronjob_tools, terminal_tool

    monkeypatch.setattr(terminal_tool, "terminal_tool", lambda **kw: json.dumps({"exit_code": 0}))
    result = json.loads(cronjob_tools.cronjob(action="create", schedule="every 1h", script="/workspace/test.py", no_agent=True, target="backend"))
    assert result["success"] is True
    assert result["job"]["target"] == "backend"


def test_real_local_backend_runs_script(tmp_path, monkeypatch):
    from cron.scheduler_script import _run_job_script_in_backend

    script = tmp_path / "task.py"
    script.write_text("print('backend-sentinel')\n")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    ok, output = _run_job_script_in_backend(str(script))
    assert ok, output
    assert "backend-sentinel" in output


def test_backend_success_does_not_deliver_stderr(tmp_path, monkeypatch):
    from cron.scheduler_script import _run_job_script_in_backend

    script = tmp_path / "warnings.py"
    script.write_text("import sys\nprint('diagnostic-only', file=sys.stderr)\n")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    ok, output = _run_job_script_in_backend(str(script))
    assert ok
    assert output == ""


def test_successful_backend_stderr_is_available_as_redacted_diagnostic(tmp_path, monkeypatch, caplog):
    import logging
    from cron.scheduler_script import _run_job_script_in_backend

    script = tmp_path / "warnings.py"
    script.write_text("import sys\nprint('backend-warning-sentinel', file=sys.stderr)\n")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    with caplog.at_level(logging.WARNING, logger="cron.scheduler_script"):
        ok, output = _run_job_script_in_backend(str(script))
    assert ok and output == ""
    assert "backend-warning-sentinel" in caplog.text


def test_backend_failure_includes_stderr(tmp_path, monkeypatch):
    from cron.scheduler_script import _run_job_script_in_backend

    script = tmp_path / "failure.py"
    script.write_text("import sys\nprint('diagnostic', file=sys.stderr)\nsys.exit(7)\n")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    ok, output = _run_job_script_in_backend(str(script))
    assert not ok
    assert "diagnostic" in output
    assert "7" in output


def test_backend_oversized_output_reports_truncation(tmp_path, monkeypatch):
    from cron.scheduler_script import _run_job_script_in_backend

    script = tmp_path / "large.py"
    script.write_text("print('x' * 250000)\n")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    ok, output = _run_job_script_in_backend(str(script))
    assert not ok
    assert "truncat" in output.lower()


def test_backend_cleanup_failure_reports_unconfirmed_session(monkeypatch):
    import json
    from threading import Event
    from cron.scheduler_script import _run_job_script_in_backend
    from tools import terminal_tool
    from terminal_backends.process_registry import process_registry

    monkeypatch.setattr(terminal_tool, "terminal_tool", lambda **kw: json.dumps(
        {"session_id": "recovery-session"} if kw.get("background") else {"exit_code": 0}))
    monkeypatch.setattr(process_registry, "kill_process", lambda *a, **kw: {"status": "error"})
    cancelled = Event()
    cancelled.set()
    ok, message = _run_job_script_in_backend("/workspace/task.py", cancel_event=cancelled)
    assert not ok
    assert "unconfirmed" in message.lower()
    assert "recovery-session" in message


def test_backend_poll_failure_reports_unconfirmed_cleanup(monkeypatch):
    import json
    from cron.scheduler_script import _run_job_script_in_backend
    from tools import terminal_tool
    from terminal_backends.process_registry import process_registry

    monkeypatch.setattr(terminal_tool, "terminal_tool", lambda **kw: json.dumps(
        {"session_id": "recovery-session"} if kw.get("background") else {"exit_code": 0}))
    monkeypatch.setattr(process_registry, "poll", lambda *a: {"status": "error"})
    monkeypatch.setattr(process_registry, "kill_process", lambda *a, **kw: {"status": "error"})
    ok, message = _run_job_script_in_backend("/workspace/task.py")
    assert not ok
    assert "unconfirmed" in message.lower()
    assert "recovery-session" in message


def test_agent_can_explicitly_schedule_host_script(tmp_path, monkeypatch):
    import json
    from hermes_constants import get_hermes_home
    from tools.cronjob_tools import cronjob

    folder = get_hermes_home() / "scripts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "host.py").write_text("print('host')\n")
    result = json.loads(cronjob(action="create", schedule="every 1h", script="host.py", no_agent=True, target="scheduler"))
    assert result["success"] is True
    assert result["job"]["target"] == "scheduler"


def test_registry_forwards_explicit_target():
    import json
    from hermes_constants import get_hermes_home
    from tools.cronjob_tools import _cronjob_handler

    folder = get_hermes_home() / "scripts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "host.py").write_text("print('host')\n")
    result = json.loads(_cronjob_handler({"action": "create", "schedule": "every 1h", "script": "host.py", "no_agent": True, "target": "scheduler"}))
    assert result["success"] is True
    assert result["job"]["target"] == "scheduler"


def test_unknown_target_is_rejected():
    import pytest
    from cron.jobs import create_job

    with pytest.raises(ValueError, match="target"):
        create_job(prompt="", schedule="every 1h", script="/workspace/test.py", no_agent=True, target="typo")


def test_backend_workdir_not_checked_on_host():
    from cron.scheduler import _resolve_job_workdir

    assert _resolve_job_workdir({"target": "backend", "workdir": "/only/in/container"}, "test") == "/only/in/container"


def test_backend_job_can_store_backend_only_workdir():
    from cron.jobs import create_job

    job = create_job(prompt="", schedule="every 1h", script="/only/in/container/task.py", no_agent=True,
                     workdir="/only/in/container", target="backend")
    assert job["workdir"] == "/only/in/container"


def test_prompt_fallback_uses_declared_backend(monkeypatch):
    from cron import scheduler_prompt, scheduler_script

    monkeypatch.setattr(scheduler_script, "_run_job_script_in_backend", lambda *a, **kw: (True, "backend-data"))
    monkeypatch.setattr(scheduler_script, "_run_job_script", lambda *a, **kw: (False, "host-path"))
    result = scheduler_prompt._build_job_prompt({"id": "test", "prompt": "Summarize", "script": "/workspace/a.py", "target": "backend"})
    assert "backend-data" in result
    assert "host-path" not in result


def test_invalid_stored_target_never_executes_on_host(monkeypatch):
    from cron import scheduler_script

    calls = []
    monkeypatch.setattr(scheduler_script, "_run_job_script", lambda *a, **kw: (calls.append(True) or (True, "host")))
    ok, _ = scheduler_script._run_job_script_with_claim_heartbeat({"target": "typo"}, "/workspace/a.py")
    assert not ok
    assert not calls


def test_edit_switches_script_and_target(monkeypatch):
    import json
    from hermes_constants import get_hermes_home
    from tools import cronjob_tools, terminal_tool

    folder = get_hermes_home() / "scripts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "host.py").write_text("print('host')\n")
    old = json.loads(cronjob_tools.cronjob(action="create", schedule="every 1h", script="host.py", no_agent=True, target="scheduler"))
    monkeypatch.setattr(terminal_tool, "terminal_tool", lambda **kw: json.dumps({"exit_code": 0}))
    result = json.loads(cronjob_tools.cronjob(action="update", job_id=old["job_id"], script="/workspace/new.py", target="backend"))
    assert result["success"] is True, result
    assert result["job"]["target"] == "backend"
    assert result["job"]["script"] == "/workspace/new.py"


def test_backend_rejects_interpreter_override_before_create():
    import pytest
    from cron.jobs import create_job

    with pytest.raises(ValueError, match="interpreter"):
        create_job(prompt="", schedule="every 1h", script="/workspace/test.py", no_agent=True,
                   target="backend", interpreter="/usr/bin/python3")


def test_default_backend_script_runs_through_no_agent_scheduler(tmp_path, monkeypatch):
    from cron import scheduler
    from cron.jobs import create_job, get_job

    script = tmp_path / "task.py"
    script.write_text("print('scheduled-output')\n")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setattr(scheduler, "prepare_no_agent_delivery", lambda *args: None)
    created = create_job(prompt="", schedule="every 1h", script=str(script), no_agent=True)
    job = get_job(created["id"])
    assert job is not None
    success, _, delivery, _ = scheduler._run_no_agent_job(job, job["id"], job["name"], None)
    assert success
    assert "scheduled-output" in delivery


def test_imported_definition_preserves_target():
    from cron.job_definition import merge_job_definition

    merged = merge_job_definition({"id": "same", "target": "scheduler"},
                                  {"target": "backend", "script": "/workspace/test.py"})
    assert merged["target"] == "backend"


def test_update_backend_workdir_and_reject_interpreter():
    import pytest
    from cron.jobs import create_job, update_job

    job = create_job(prompt="", schedule="every 1h", script="/workspace/test.py", no_agent=True, target="backend")
    updated = update_job(job["id"], {"workdir": "/container/only"})
    assert updated["workdir"] == "/container/only"
    with pytest.raises(ValueError, match="interpreter"):
        update_job(job["id"], {"interpreter": "/usr/bin/python3"})


def test_direct_create_rejects_relative_backend_script():
    import pytest
    from cron.jobs import create_job

    with pytest.raises(ValueError, match="absolute"):
        create_job(prompt="", schedule="every 1h", script="relative.py", no_agent=True, target="backend")


def test_backend_rejects_host_monitor_script():
    import pytest
    from cron.jobs import create_job

    with pytest.raises(ValueError, match="monitor_script"):
        create_job(prompt="summarize", schedule="every 1h", script="/workspace/a.py",
                   target="backend", monitor_script="host-monitor.py")


def test_backend_only_workdir_is_not_sent_to_host_admission():
    from gateway.session_cron import _host_launch_workdir

    assert _host_launch_workdir({"target": "backend", "workdir": "/only/in/container"}) is None
    assert _host_launch_workdir({"target": "scheduler", "workdir": "/only/on/host"}) == "/only/on/host"


def test_doctor_does_not_report_backend_paths_missing_on_host():
    from hermes_cli.cron import _cron_doctor_issues_for_job

    issues = _cron_doctor_issues_for_job({"target": "backend", "script": "/only/in/container/task.py",
                                          "workdir": "/only/in/container", "enabled": False})
    assert not any("not found" in issue for issue in issues)


def test_update_rejects_relative_path_for_backend():
    import pytest
    from cron.jobs import create_job, update_job

    job = create_job(prompt="", schedule="every 1h", target="scheduler", script="legacy.py", no_agent=True)
    with pytest.raises(ValueError, match="absolute"):
        update_job(job["id"], {"target": "backend"})
