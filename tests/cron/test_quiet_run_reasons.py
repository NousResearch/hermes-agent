"""`hermes cron runs` says why a successful run sent nothing, from its saved local output (#158538)."""
from datetime import UTC, datetime, timedelta

import pytest

from cron import executions, jobs
from cron.scheduler_prompt import run_doc_quiet_reason


def _agent_doc(response: str) -> str:
    return f"# Cron Job: watch\n\n**Job ID:** abc\n\n## Prompt\n\nCheck it.\n\n## Response\n\n{response}\n"


@pytest.mark.parametrize("doc, reason", [
    (_agent_doc("[SILENT]"), "agent replied [SILENT]"),
    (_agent_doc("`[SLENT]`"), "agent replied [SILENT]"),
    (_agent_doc("[SILENT] Nothing new since 09:00."), "agent replied [SILENT]: Nothing new since 09:00."),
    (_agent_doc("All 4 builds green.\n[SILENT]"), "agent replied [SILENT]: All 4 builds green."),
    (_agent_doc("Expected [SILENT] but the disk is 91% full"), None),
    (_agent_doc("Disk is 91% full"), None),
    ("# Cron Job: w\n**Mode:** monitor\n**Status:** no_change (agent run suppressed)\n",
     "monitor source unchanged since the last check"),
    ("# Cron Job: w\n**Mode:** no_agent (script)\n**Status:** silent (wakeAgent=false)\n",
     "script gate returned wakeAgent=false"),
    ("# Cron Job: w\n\nScript gate returned `wakeAgent=false` — agent skipped.\n",
     "script gate returned wakeAgent=false"),
    # An error document's own status decides, even when its body quotes a silent status line.
    ("# Cron Job: w\n**Status:** script failed\n\n**Status:** silent (empty output)\n", None),
    ("# Cron Job: w\n**Mode:** no_agent (script)\n\n---\n\n**Status:** silent payload text\n", None),
])
def test_quiet_reason_follows_the_delivery_silence_rule(doc, reason):
    assert run_doc_quiet_reason(doc) == reason


def test_cron_runs_prints_why_each_quiet_run_stayed_quiet(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    clock = [datetime(2026, 12, 7, 8, 0, 0, tzinfo=UTC)]

    def tick():
        clock[0] += timedelta(seconds=7)
        return clock[0]
    monkeypatch.setattr(executions, "_hermes_now", tick)
    monkeypatch.setattr(jobs, "_hermes_now", tick)
    monkeypatch.setattr("hermes_time.get_timezone", lambda: UTC)

    def run(doc, *, success=True, outcome="suppressed"):
        row = executions.create_execution("quietjob", source="builtin")
        jobs.save_job_output("quietjob", doc)
        executions.finish_execution(row["id"], success=success, delivery_outcome=outcome,
                                    error=None if success else "script exited 3")
        return row["id"]

    unchanged = run("# Cron Job: w\n**Mode:** monitor\n**Status:** no_change (agent run suppressed)\n")
    noted = run(_agent_doc("[SILENT]\nNo new releases since the last check."))
    loud = run(_agent_doc("Release 2.1 is out."), outcome="delivered")
    failed = run("# Cron Job: w\n**Status:** silent (empty output)\n", success=False, outcome="failed")
    from hermes_cli.cron import cron_runs

    cron_runs("quietjob", limit=10)

    out = capsys.readouterr().out.splitlines()
    detail = {line.split()[0]: out[i + 1].strip() if i + 1 < len(out) else ""
              for i, line in enumerate(out) if line and not line.startswith(" ")}
    assert detail[unchanged] == "quiet: monitor source unchanged since the last check"
    assert detail[noted] == "quiet: agent replied [SILENT]: No new releases since the last check."
    assert not detail[loud].startswith("quiet:")
    assert detail[failed] == "script exited 3"
    assert sum("quiet:" in line for line in out) == 2
