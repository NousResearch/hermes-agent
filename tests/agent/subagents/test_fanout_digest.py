"""A fan-out too large for its parent's context comes back as a digest: nothing that went wrong is hidden in it, every
report it shortens is complete on disk, and a delivery that fits is not touched."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.completion_notices.rendering import format_process_notification
from agent.subagents.background import completion_event

ERROR = "HTTP 500: overloaded, request id req_{:032x}"


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))


def _good(i, size=4000):
    return {"task_index": i, "status": "completed", "exit_reason": "completed", "duration_seconds": 3.0,
            "summary": f"START-{i} " + "finding. " * (size // 9) + f" END-{i}"}


def _mixed():
    """30 good reports, then one child of each way to go wrong, one error shared by five."""
    bad = [
        *({"status": "failed", "exit_reason": "error", "summary": "", "error": ERROR.format(n)} for n in range(5)),
        {"status": "failed", "exit_reason": "error", "summary": "", "error": "HTTP 401: key revoked"},
        {"status": "failed", "exit_reason": "completed", "summary": "", "error": "Subagent did not produce a response."},
        {"status": "interrupted", "exit_reason": "interrupted", "summary": "half of it", "error": "Stopped by the user"},
        {"status": "completed", "exit_reason": "max_iterations", "truncated": True, "summary": "ran out"},
        {"status": "completed", "exit_reason": "completed", "summary": "prose", "schema_valid": False,
         "schema_errors": ["'verdict' is a required property"]},
        {"status": "completed", "exit_reason": "completed", "summary": "All tests pass.", "checks": {
            "runs": [{"command": "pytest tests/x.py", "exit_code": 1, "passed": False, "result": "2 failed"}],
            "files_changed": []}},
    ]
    return [_good(i) for i in range(30)] + [{"task_index": 30 + n, **entry} for n, entry in enumerate(bad)]


def _event(results, budget, deleg="deleg_x"):
    record = {"delegation_id": deleg, "is_batch": True, "goals": [f"GOAL-{i}." for i in range(len(results))]}
    return completion_event(record, {"results": results, "context_budget_chars": budget}, "completed")[0]


def test_large_delivery_names_every_problem_and_keeps_every_report_on_disk():
    results = _mixed()
    evt = _event(results, 40_000)
    text = format_process_notification(evt)

    assert len(text) < 40_000
    assert all(f"GOAL-{i}." in text for i in range(len(results)))
    assert text.index("NEEDS ATTENTION") < text.index("FINISHED (30)")
    assert "died, 5 times with the same error" in text and "HTTP 401: key revoked" in text  # one outage, one other error
    for fact in ("Died: 6", "Ended without an answer: 1", "Stopped before it finished: 1", "Hit its step limit: 1",
                 "Output does not match its schema: 1", "Says it is done, but its last check failed: 1",
                 "'verdict' is a required property", "`pytest tests/x.py` exited 1"):
        assert fact in text
    saved = [Path(line.rsplit("full report: ", 1)[1]) for line in text.splitlines() if "full report: " in line]
    assert [path.read_text(encoding="utf-8") for path in saved] == [results[i]["summary"] for i in range(30)]
    assert evt["results"][0]["summary"] == results[0]["summary"]  # the stored outcome keeps what it always had


@pytest.mark.parametrize("budget, results", [
    (10_000_000, _mixed()),  # fits
    (None, _mixed()),  # the parent's context is unknown
    (60_000, [_good(0, 50_000), _good(1, 50_000)]),  # two long reports: trimming each keeps more than a digest
])
def test_delivery_that_needs_no_digest_is_unchanged(budget, results):
    evt = _event(results, budget)
    plain = {k: v for k, v in evt.items() if k != "context_budget_chars"}
    assert "digest" not in evt
    assert format_process_notification(evt) == format_process_notification(plain)
    assert results[0]["summary"] in format_process_notification(evt)


def test_report_that_cannot_be_saved_stays_in_the_message(monkeypatch):
    monkeypatch.setattr("agent.subagents.results._spill_summary_to_file", lambda *a, **k: None)
    results = _mixed()
    text = format_process_notification(_event(results, 40_000))
    assert all(f"END-{i}" in text for i in range(30))


def test_units_joined_into_one_message_share_one_digest():
    """delegation.independent_completions: 30 small results that pile up behind a busy parent arrive as one message."""
    from agent.completion_notices.digest import joined_blocks
    events = [_event([_good(0)], 40_000, deleg=f"deleg_{n}") for n in range(30)]
    other = {"type": "completion", "session_id": "proc_1"}
    blocks = joined_blocks([*((e, format_process_notification(e)) for e in events), (other, "PROCESS EXITED")])
    assert len(blocks) == 2 and blocks[1] == "PROCESS EXITED"
    assert len(blocks[0]) < 40_000
    assert all(f"Task 1 of deleg_{n} " in blocks[0] for n in range(30))
    few = [(e, format_process_notification(e)) for e in events[:3]]
    assert joined_blocks(few) == [text for _e, text in few]


def test_joined_call_returns_the_digest_with_a_status_row_per_task():
    from agent.completion_notices.digest import joined_result
    results = _mixed()
    combined = {"results": results, "total_duration_seconds": 9.0, "delegation_id": "deleg_s"}
    out = joined_result(combined, [f"GOAL-{i}." for i in range(len(results))], 40_000, "deleg_s")
    assert len(json.dumps(out)) < 50_000
    assert [(r["task_index"], r["status"]) for r in out["results"]] == [(r["task_index"], r["status"]) for r in results]
    assert "died, 5 times with the same error" in out["digest"] and out["delegation_id"] == "deleg_s"


def test_child_that_gave_up_on_empty_replies_is_not_reported_as_completed():
    """The loop puts a notice for a user ("No reply: ...") where the answer would be; that is no answer."""
    from agent.subagents.child_run import _build_result_entry, _SchemaOutcome
    from agent.turn_explainers import TurnExplainersMixin
    notice = TurnExplainersMixin._format_turn_completion_explanation("empty_response_exhausted", None, model="m")
    turn = {"final_response": notice, "completed": True, "turn_exit_reason": "empty_response_exhausted", "messages": []}
    child = SimpleNamespace(model="m")
    entry = _build_result_entry(child, turn, 0, 1.0, _SchemaOutcome(None, None, [], 0))
    assert entry["status"] == "failed" and not entry["summary"] and entry["error"]
