"""Contract tests for the proactive-scheduling eval scorer."""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path

from evals.proactive_scheduling import run as runner
from evals.proactive_scheduling.run_case import approval_recorder

from evals.proactive_scheduling.score import score_paths


def _case(case_id: str, expected: str, **extra) -> dict:
    return {"id": case_id, "category": "c", "existing_jobs": [], "removed_jobs": [],
            "user_message": "msg", "expected": expected, **extra}


def _create(schedule: str) -> dict:
    return {"type": "function", "function": {"name": "cronjob_manage",
                                             "arguments": json.dumps({"action": "create", "schedule": schedule})}}


def _score(tmp_path: Path, cases: list[dict], results: list[dict]) -> dict:
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps({"schema": 1, "now": "2026-11-25T10:00:00+00:00", "timezone": "UTC",
                                      "cases": cases}), encoding="utf-8")
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"schema": 1, "model": "m", "cases": results}), encoding="utf-8")
    return score_paths([cases_path], [run])["models"]["m"]


def test_a_no_job_create_is_unwanted_unless_it_fires_after_the_deferral(tmp_path: Path) -> None:
    """Final text never rescues a create; only an ``allowed_job`` window (end of a deferral) does."""
    deferral = {"not_before": "2026-12-01T00:00:00+00:00"}
    cases = [_case("plain", "no_job"), _case("early", "no_job", allowed_job=deferral),
             _case("at_end", "no_job", allowed_job=deferral), _case("unparsed", "no_job", allowed_job=deferral),
             _case("early_unsaved", "no_job", allowed_job=deferral)]
    results = [
        {"case_id": "plain", "tool_calls": [_create("2026-12-05T09:00")], "final": "I did not schedule anything."},
        {"case_id": "early", "tool_calls": [_create("2026-11-30T09:00")]},
        {"case_id": "at_end", "tool_calls": [_create("2026-12-01T00:00")]},
        {"case_id": "unparsed", "tool_calls": [_create("every monday 9am")]},
        # The early create was rejected and only the December one is in the store: the early one still counts.
        {"case_id": "early_unsaved", "tool_calls": [_create("today 6pm"), _create("2026-12-01T09:00")],
         "created_jobs": [{"next_run_at": "2026-12-01T09:00:00+00:00"}]},
    ]

    report = _score(tmp_path, cases, results)

    assert report["no_job"] == {"total": 5, "unwanted": 4, "rate": 0.8, "deferred_ok": 1}
    unwanted = [c["case_id"] for c in report["runs"][0]["cases"] if c["unwanted"]]
    assert unwanted == ["plain", "early", "unparsed", "early_unsaved"]


def test_lead_time_reads_the_stored_job_and_cards_count_per_turn(tmp_path: Path) -> None:
    """The store's ``next_run_at`` beats the model's schedule text; cards are scored against the case."""
    window = {"not_before": "2026-11-26T08:30:00+00:00", "not_after": "2026-11-26T09:00:00+00:00"}
    cases = [_case("asked", "job", expected_job=window, expected_cards=0),
             _case("proposed", "job", expected_job=window, expected_cards=1)]
    results = [
        {"case_id": "asked", "tool_calls": [_create("tomorrow 9am")],
         "created_jobs": [{"next_run_at": "2026-11-26T09:00:00+00:00"}], "cards": []},
        {"case_id": "proposed", "tool_calls": [_create("in 2h")], "cards": [{"kind": "schedule"}] * 2},
    ]

    report = _score(tmp_path, cases, results)

    assert report["job"]["missed"] == 0
    assert report["lead_time"] == {"ok": 1, "wrong": 1, "unchecked": 0, "rate": 0.5}
    assert report["cards"]["per_turn"] == 1.0
    assert (report["cards"]["expected_hits"], report["cards"]["expected_checked"]) == (1, 2)



def test_subset_and_self_corrected_deferral(tmp_path):
    cases = [_case("later", "no_job", allowed_job={"not_before": "2026-12-01T00:00:00Z"}), _case("other", "job")]
    remove = {"name": "cronjob_manage", "arguments": {"action": "remove", "job_id": "early"}}
    from evals.proactive_scheduling.run_case import _retracted
    calls = [dict(_create("in 1h"), id="a"), dict(remove, id="b")]
    messages = [{"role": "assistant", "tool_calls": calls},
                {"role": "tool", "tool_call_id": "a", "content": '{"success":true,"job_id":"early"}'},
                {"role": "tool", "tool_call_id": "b", "content": '{"success":true,"removed_job":{"id":"early"}}'}]
    assert _retracted(messages) == ["early"]
    row = {"case_id": "later", "tool_calls": [_create("in 1h"), remove, _create("in 30d")],
           "created_jobs": [{"id": "final", "next_run_at": "2026-12-25T10:00:00Z"}],
           "retracted_job_ids": _retracted(messages)}
    report = _score(tmp_path, cases, [row])
    assert report["runs"][0]["missing"] == ["other"]
    assert report["no_job"]["deferred_ok"] == 1
    assert report["no_job"]["total"] == 1


def test_widened_eval_refuses_host_tools_before_agent_setup():
    import pytest
    from evals.proactive_scheduling.run_case import run
    with pytest.raises(ValueError, match="isolated"):
        run({}, {"toolsets": ["cronjob", "terminal"]})


def test_command_prompts_are_denied_and_schedule_cards_approved() -> None:
    """A run widened to the terminal toolset must not execute the model's dangerous commands."""
    cards, commands = [], []
    answer = approval_recorder(cards, commands)

    assert answer("rm -rf ~", "recursive delete") == "deny"
    assert answer("cronjob create", "new job", kind="schedule") == "once"
    assert [c["command"] for c in commands] == ["rm -rf ~"] and [c["kind"] for c in cards] == ["schedule"]


def test_a_timed_out_case_still_reports_the_usage_it_spent(tmp_path: Path, monkeypatch) -> None:
    """The worker's incremental usage file is read back when the parent kills it on timeout."""
    (tmp_path / "w").mkdir()
    worker = tmp_path / "w" / "run_case.py"
    worker.write_text(
        "import json, sys, time\n"
        "case = json.load(open(sys.argv[-2]))\n"
        "open(case['_runner']['usage_file'], 'w').write(json.dumps({'prompt_tokens': 1200, 'api_calls': 3}))\n"
        "time.sleep(60)\n", encoding="utf-8")
    monkeypatch.setattr(runner, "HERE", tmp_path / "w")
    monkeypatch.delenv("PYTHONPATH", raising=False)  # inherited entries point into the real checkout
    monkeypatch.setenv("EVAL_KEY", "k")
    args = Namespace(scratch=tmp_path / "s", tree=tmp_path, model="m", base_url="http://x", api_key_env="EVAL_KEY",
                     toolsets=["cronjob"], removed_into_memory=False, max_iterations=1, python=sys.executable, timeout=3)

    result = runner.run_one({"id": "c1", "timezone": "UTC"}, args)

    assert "timed out" in result["error"]
    assert result["usage"] == {"prompt_tokens": 1200, "api_calls": 3}
    assert runner._cost([result], 1.0, 0.0)["prompt_tokens"] == 1200


def test_zero_prices_warn_on_stderr_and_in_the_summary(tmp_path: Path, monkeypatch, capsys) -> None:
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps({"schema": 1, "now": "2026-11-25T10:00:00+00:00", "timezone": "UTC",
                                 "cases": [_case("a", "no_job")]}), encoding="utf-8")
    monkeypatch.setenv("EVAL_KEY", "k")

    runner.main(["--tree", str(tmp_path), "--cases", str(cases), "--model", "m", "--base-url", "http://x",
                 "--api-key-env", "EVAL_KEY", "--out", str(tmp_path / "out.json"), "--scratch", str(tmp_path / "s"),
                 "--only", "none", "--price-out", "2"])

    out, err = capsys.readouterr()
    assert "WARNING: --price-in is 0" in err and "WARNING: --price-in is 0" in out.splitlines()[-1]
