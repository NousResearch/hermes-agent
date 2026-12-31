"""The same job contract controls prompt guidance and final-result acceptance."""

from unittest.mock import patch

import pytest

from cron import executions, jobs, monitor, scheduler as sched
from cron.scheduler_prompt import _build_job_prompt
from cron.scheduler_turn_verdict import forbidden_final_response


def test_job_forbidden_silence_removes_suppression_guidance():
    watcher = {"prompt": "Check for updates"}
    required = {**watcher, "forbidden_final_responses": ["[SILENT]"]}
    watcher_prompt = _build_job_prompt(watcher)
    required_prompt = _build_job_prompt(required)
    assert "[SILENT]" in watcher_prompt
    assert "[SILENT]" not in required_prompt
    assert "requires a useful user-facing final response" in required_prompt
    assert "[CRON_FAILURE]" in required_prompt
    assert "NEVER create or update a cron job" in required_prompt
    assert watcher["prompt"] in required_prompt
    # A different forbidden token leaves the hint unchanged, even across a minute boundary.
    custom = _build_job_prompt({**watcher, "forbidden_final_responses": ["DEBUG"]})
    assert custom.partition("[CURRENT RUN TIME:")[0] == watcher_prompt.partition("[CURRENT RUN TIME:")[0]


@pytest.fixture
def home(tmp_path, monkeypatch, cron_owner):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(sched, "_launch_external_cron_worker", lambda job: False)
    (tmp_path / "scripts").mkdir()
    return tmp_path


@pytest.mark.parametrize("gate", ["wake", "empty", "monitor", "script-only"])
def test_scheduler_silence_stays_successful(home, gate):
    script = home / "scripts" / "check.py"
    script.write_text({"monitor": 'print("steady")', "empty": ""}.get(gate, 'print(\'{"wakeAgent": false}\')'))
    options = {"monitor_script": script.name} if gate == "monitor" else {"script": script.name}
    job = jobs.create_job("Prepare a result", "every 1h", no_agent=gate == "script-only",
                          forbidden_final_responses=["[SILENT]"], **options)
    if gate == "monitor":
        assert monitor.check_monitor(job).changed
        job = jobs.get_job(job["id"])

    with patch.object(sched, "_construct_cron_agent") as agent, patch.object(sched, "_deliver_result") as send:
        assert sched.run_one_job(job)
    agent.assert_not_called()
    send.assert_not_called()
    saved = jobs.get_job(job["id"])
    assert saved["last_status"] == "ok" and saved["last_run_silent"]
    row = executions.get_execution(job["execution_id"])
    assert (row["status"], row["delivery_outcome"], row["error"]) == ("completed", "suppressed", None)


@pytest.mark.parametrize("answer", ["silent", "NO_REPLY", "NO REPLY", "[SILENT]\nNothing new"])
def test_forbidden_silence_uses_the_canonical_protocol_matcher(answer):
    job = {"forbidden_final_responses": ["[SILENT]"]}
    assert forbidden_final_response(job, answer)
    assert not forbidden_final_response({}, answer)
    assert not forbidden_final_response(job, "The log contains [SILENT], but the task is ready.")


@pytest.mark.parametrize(("token", "answer", "forbidden"), [
    ("[SILENT]", "[SILENT]", True),
    ("DEBUG", " DEBUG\n", True),
    ("DEBUG", "debug", False),
    ("DEBUG", "DEBUG mode is off", False),
])
def test_raw_agent_reply_before_fallback_notice(home, token, answer, forbidden):
    job = jobs.create_job("Prepare a result", "every 1h", deliver="telegram:123",
                          forbidden_final_responses=[token])
    setup = sched._CronAgentSetup(model="secondary", fallback_notice="Switched to secondary.")
    with patch.object(sched, "_resolve_cron_agent_setup", return_value=setup), \
         patch.object(sched, "_construct_cron_agent") as agent, \
         patch("cron.delivery_queue.enqueue") as enqueue:
        agent.return_value.run_conversation.return_value = {"final_response": answer}
        assert sched.run_one_job(job)
    agent.return_value.run_conversation.assert_called_once()
    saved = jobs.get_job(job["id"])
    row = executions.get_execution(job["execution_id"])
    if forbidden:
        enqueue.assert_called_once()
        assert enqueue.call_args.kwargs.get("for_failure") is True
        delivered_text = enqueue.call_args.args[2]
        assert "forbidden_final_response" in delivered_text
        assert "sign-in" not in delivered_text.lower()
        if token == "DEBUG":
            assert "\nDEBUG\n" not in delivered_text and delivered_text.strip() != "DEBUG"
        assert saved["last_status"] == "forbidden_final_response"
        assert saved["failure_streak"] == 1
        assert row["status"] == "failed"
        assert "forbidden_final_response" in row["error"]
        assert row["error"] == saved["last_error"]
        assert enqueue.call_args.args[0] == job["execution_id"]
    else:
        enqueue.assert_called_once()
        assert enqueue.call_args.args[2] == f"Switched to secondary.\n\n{answer}"
        assert row["status"] == "completed"


def test_forbidden_final_response_preserves_context_from_and_uses_failure_deliver(home):
    source = jobs.create_job(
        "Check status", "every 1h", deliver="telegram:123", failure_deliver="telegram:999",
        forbidden_final_responses=["DEBUG"],
    )
    downstream = jobs.create_job("Summarize", "every 1h", context_from=source["id"])
    with patch.object(sched, "_resolve_cron_agent_setup", return_value=sched._CronAgentSetup(model="primary")), \
         patch.object(sched, "_construct_cron_agent") as agent, \
         patch("cron.delivery_queue.enqueue") as enqueue:
        agent.return_value.run_conversation.return_value = {"final_response": "LAST VALID REPORT"}
        assert sched.run_one_job(source)
        source_after_ok = jobs.get_job(source["id"])
        agent.return_value.run_conversation.return_value = {"final_response": "DEBUG"}
        assert sched.run_one_job(source_after_ok)
    assert enqueue.call_count == 2
    assert enqueue.call_args_list[0].kwargs.get("for_failure", False) is False
    assert enqueue.call_args_list[1].kwargs.get("for_failure") is True
    assert "forbidden_final_response" in enqueue.call_args_list[1].args[2]
    assert "DEBUG" not in enqueue.call_args_list[1].args[2]
    assert "sign-in" not in enqueue.call_args_list[1].args[2].lower()

    from cron.incidents import list_incidents
    incidents = [i for i in list_incidents() if i["job_id"] == source["id"]]
    assert len(incidents) == 1
    assert "forbidden_final_response" in incidents[0]["error"]

    self_prompt = _build_job_prompt({**jobs.get_job(source["id"]), "context_from": "self"})
    downstream_prompt = _build_job_prompt(downstream)
    for built in (self_prompt, downstream_prompt):
        assert "LAST VALID REPORT" in built
        assert "DEBUG" not in built
