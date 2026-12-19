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


# --- #168142: a stale delivery error must not keep health surfaces red -------------------------
# The field stays sticky (continuity + `cron list` history); health surfaces only report it while
# no later run has superseded it.

def _silent_after_refusal(tmp_path, monkeypatch, *, ticks=4):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    job = jobs.create_job(prompt="watch", schedule="every 30m", deliver="discord:1234567890")
    jobs.mark_job_run(job["id"], True, delivery_error=REFUSAL)
    for _ in range(ticks):
        jobs.mark_job_run(job["id"], True, silent=True)
    return jobs.get_job(job["id"])


def test_doctor_and_list_drop_a_delivery_error_after_silent_ok_runs(tmp_path, monkeypatch):
    from hermes_cli.cron import _cron_doctor_issues_for_job, _job_warnings

    record = _silent_after_refusal(tmp_path, monkeypatch)

    assert record["last_status"] == "ok" and record["last_run_silent"] is True
    assert REFUSAL in record["last_delivery_error"]  # still sticky on the record
    assert not any("not delivered" in i for i in _cron_doctor_issues_for_job(record))
    assert not any("not delivered" in w for w in _job_warnings(record))


def test_doctor_reports_a_fresh_failure_and_goes_quiet_on_the_next_silent_tick(tmp_path, monkeypatch):
    from hermes_cli.cron import _cron_doctor_issues_for_job

    record = _silent_after_refusal(tmp_path, monkeypatch, ticks=1)
    jobs.mark_job_run(record["id"], True, delivery_error="second outage")
    fresh = jobs.get_job(record["id"])
    assert fresh["last_status"] == "delivery_failed"
    assert any("second outage" in i for i in _cron_doctor_issues_for_job(fresh))

    jobs.mark_job_run(record["id"], True, silent=True)
    assert not any("not delivered" in i for i in _cron_doctor_issues_for_job(jobs.get_job(record["id"])))


def test_doctor_keeps_a_delivery_error_while_the_send_is_only_queued(tmp_path, monkeypatch):
    from hermes_cli.cron import _cron_doctor_issues_for_job

    record = _silent_after_refusal(tmp_path, monkeypatch, ticks=0)
    jobs.mark_job_run(record["id"], True, status="delivery_queued")
    queued = jobs.get_job(record["id"])
    assert any("not delivered" in i for i in _cron_doctor_issues_for_job(queued))
    # A record with a non-"ok" status (e.g. a run that errored after the refusal) stays reported.
    assert any("not delivered" in i for i in _cron_doctor_issues_for_job(dict(queued, last_status="error")))


def test_stale_error_stays_in_the_continuity_caveat(tmp_path, monkeypatch):
    """Health surfaces ignore the stale error; the continuity caveat must keep reading it."""
    from cron import delivery_outcome

    record = _silent_after_refusal(tmp_path, monkeypatch)
    assert delivery_outcome.delivery_error_is_current(record) is False
    assert delivery_outcome.delivery_error_is_current({"last_delivery_error": REFUSAL}) is True  # no status
    monkeypatch.setattr(delivery_outcome, "_last_message_outcome", lambda _id: "failed")
    assert "unsupported start tag" in delivery_outcome.previous_output_delivery_note(record)


def test_manual_run_summary_ignores_a_stale_delivery_error(tmp_path, monkeypatch):
    from tools.cronjob_tools import _manual_run_delivery_note

    record = _silent_after_refusal(tmp_path, monkeypatch)
    assert "FAILED" not in _manual_run_delivery_note("discord:1234567890", record)
    failed = dict(record, last_status="delivery_failed")
    assert "delivery FAILED" in _manual_run_delivery_note("discord:1234567890", failed)


def test_silent_manual_run_after_prior_error_does_not_claim_delivery(tmp_path, monkeypatch):
    from tools.cronjob_tools import _manual_run_delivery_note

    record = _silent_after_refusal(tmp_path, monkeypatch)
    record["last_run_silent"] = True
    note = _manual_run_delivery_note("discord:1234567890", record)
    assert "FAILED" not in note
    assert "delivered there" not in note
    assert "silent" in note and "nothing was delivered" in note
    # A non-silent ok run still reports the legacy delivered wording.
    assert "delivered there by the job itself" in _manual_run_delivery_note(
        "discord:1234567890", dict(record, last_run_silent=False))
