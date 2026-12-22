"""A scheduled backend script is not an agent terminal command."""

import json


def test_scheduled_script_runs_without_agent_approval(tmp_path, monkeypatch):
    from cron.scheduler_script import _run_job_script_in_backend
    from tools import terminal_tool

    script = tmp_path / "cron_task.py"
    script.write_text("print('cron-ran')\n")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    calls = []

    def deny(*args, **kwargs):
        calls.append(args[0])
        return {"approved": False, "message": "agent approval denied"}

    monkeypatch.setattr(terminal_tool, "_check_all_guards", deny)
    ok, output = _run_job_script_in_backend(str(script))
    assert ok, output
    assert output == "cron-ran"
    assert calls == []

    result = json.loads(terminal_tool.terminal_tool(command="printf agent", workdir=str(tmp_path)))
    assert result.get("status") == "blocked"
    assert calls
