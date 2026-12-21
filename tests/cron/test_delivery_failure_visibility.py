"""A result the platform refused stays visible after later runs (#158538, Step 4).

The job record keeps ``last_delivery_error`` across silent runs, ``hermes cron runs`` prints each
run's delivery outcome, and the next run's continuity block says the previous output never
reached the user.
"""
from cron import executions, jobs

REFUSAL = "Bad Request: can't parse entities: unsupported start tag"


def test_silent_run_keeps_the_last_delivery_error(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    job = jobs.create_job(prompt="p", schedule="every 1h", deliver="telegram:fixture")

    jobs.mark_job_run(job["id"], True, delivery_error=REFUSAL)
    jobs.mark_job_run(job["id"], True, silent=True)
    assert REFUSAL in jobs.get_job(job["id"])["last_delivery_error"]
    jobs.mark_job_run(job["id"], True, status="delivery_queued")  # handed off, not sent yet
    assert REFUSAL in jobs.get_job(job["id"])["last_delivery_error"]

    jobs.mark_job_run(job["id"], True)  # a later send that arrived clears it
    assert jobs.get_job(job["id"])["last_delivery_error"] is None


def test_cron_runs_prints_each_runs_delivery_outcome(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    refused = executions.create_execution("runs-job", source="builtin")
    executions.finish_execution(refused["id"], success=True, delivery_outcome="failed")
    from hermes_cli.cron import cron_runs

    cron_runs("runs-job", limit=10)

    line = next(line for line in capsys.readouterr().out.splitlines() if refused["id"] in line)
    assert "NOT delivered" in line


def test_continuity_says_the_previous_output_was_never_delivered(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from cron.scheduler import _build_job_prompt

    job = jobs.create_job(prompt="Daily dashboard", schedule="every 1h", context_from="self")
    out_dir = jobs.get_cron_output_dir() / job["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "2026-12-07_08-00-00.md").write_text("Dashboard <<< items", encoding="utf-8")
    run = executions.create_execution(job["id"], source="builtin")
    executions.finish_execution(run["id"], success=True, delivery_outcome="failed")
    jobs.mark_job_run(job["id"], True, delivery_error=REFUSAL)

    prompt = _build_job_prompt(jobs.get_job(job["id"]))
    assert prompt is not None

    assert "Dashboard <<< items" in prompt
    assert "NOT delivered" in prompt and "can't parse entities" in prompt


def test_plugin_hold_is_visible_to_the_next_run_and_in_history(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from cron.delivery_outcome import previous_output_delivery_note
    from hermes_cli.cron import cron_runs

    fire = executions.create_execution("held-job", source="builtin")
    executions.finish_execution(fire["id"], success=True, delivery_outcome="held")
    assert "withheld by a plugin" in previous_output_delivery_note({"id": "held-job"})
    cron_runs("held-job", limit=10)
    assert "held by plugin" in capsys.readouterr().out


def test_continuity_adds_no_caveat_after_a_delivered_run(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from cron.scheduler import _build_job_prompt

    job = jobs.create_job(prompt="Daily dashboard", schedule="every 1h", context_from="self")
    out_dir = jobs.get_cron_output_dir() / job["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "2026-12-07_08-00-00.md").write_text("Dashboard items", encoding="utf-8")
    run = executions.create_execution(job["id"], source="builtin")
    executions.finish_execution(run["id"], success=True, delivery_outcome="delivered")

    prompt = _build_job_prompt(jobs.get_job(job["id"]))
    assert prompt is not None

    assert "Dashboard items" in prompt
    assert "not delivered" not in prompt.lower() and "never confirmed" not in prompt


def test_continuity_caveat_survives_a_long_quiet_stretch(tmp_path, monkeypatch):
    """Silent ticks write no archive, so the injected report is still the refused one after any
    number of them; its caveat must not age out of a fixed ledger window."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from cron.scheduler import _build_job_prompt

    job = jobs.create_job(prompt="Daily dashboard", schedule="every 1h", context_from="self")
    out_dir = jobs.get_cron_output_dir() / job["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "2026-12-07_08-00-00.md").write_text("Dashboard <<< items", encoding="utf-8")
    refused = executions.create_execution(job["id"], source="builtin")
    executions.finish_execution(refused["id"], success=True, delivery_outcome="failed")
    for _ in range(60):
        quiet = executions.create_execution(job["id"], source="builtin")
        executions.finish_execution(quiet["id"], success=True, delivery_outcome="suppressed")

    prompt = _build_job_prompt(jobs.get_job(job["id"]))
    assert prompt is not None
    assert "Dashboard <<< items" in prompt and "NOT delivered" in prompt
