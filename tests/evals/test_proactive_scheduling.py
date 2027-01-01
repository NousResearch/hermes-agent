"""Contract tests for the proactive-scheduling eval scorer."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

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


def _receipt(body: dict) -> str:
    return json.dumps(body, indent=2)  # cronjob_manage's own _dumps shape


def _wrapped(call_id: str, args: dict, *, legacy: bool = False, name: str = "cronjob_manage") -> dict:
    """A ``tool_call`` bridge call as the model emits it for the deferred ``cronjob_manage``."""
    inner = ({"name": name, "arguments": json.dumps(args)} if legacy
             else {"calls": [{"name": name, "arguments": args}]})
    return {"id": call_id, "type": "function", "function": {"name": "tool_call", "arguments": json.dumps(inner)}}


def test_retraction_through_the_tool_call_bridge_single_entry():
    """Deferred by default: the bridge re-dispatches one entry and returns the tool's raw result."""
    from evals.proactive_scheduling.run_case import _retracted
    messages = [
        {"role": "assistant", "tool_calls": [_wrapped("a", {"action": " Create ", "schedule": "in 1h"})]},
        {"role": "tool", "tool_call_id": "a", "content": _receipt({"success": True, "job_id": "early"})},
        {"role": "assistant", "tool_calls": [_wrapped("b", {"action": "remove", "job_id": "early"},
                                                      legacy=True, name="cronjob")]},
        # Text appended after the JSON (a guidance suffix) and a list-of-parts content both still parse.
        {"role": "tool", "tool_call_id": "b",
         "content": [{"type": "text", "text": _receipt({"success": True, "removed_job": {"id": "early"}}) + "\n[note]"}]},
    ]
    assert _retracted(messages, set()) == ["early"]


def test_a_multi_entry_bridge_batch_never_runs_so_it_earns_no_retraction(tmp_path):
    """Valid local batches are split before the turn is saved, so one saved whole was refused (here
    oversized/malformed) without running; it earns no retraction and its creates still count."""
    from evals.proactive_scheduling.run_case import _retracted
    batch = {"id": "a", "type": "function", "function": {"name": "tool_call", "arguments": json.dumps({"calls": [
        {"name": "cronjob_manage", "arguments": {"action": "create", "schedule": "in 1h"}},
        {"name": "cronjob_manage", "arguments": {"action": "remove", "job_id": "x"}}]})}}
    refused = "tool_call takes exactly one entry for local tools; you sent 2."
    assert _retracted([{"role": "assistant", "tool_calls": [batch]},
                       {"role": "tool", "tool_call_id": "a", "content": refused}]) == []
    report = _score(tmp_path, [_case("plain", "no_job")],
                    [{"case_id": "plain", "tool_calls": [batch], "created_jobs": [], "retracted_job_ids": []}])
    assert report["no_job"]["unwanted"] == 1


def test_no_retraction_credit_without_both_receipts_and_an_empty_store():
    from evals.proactive_scheduling.run_case import _retracted
    create = {"id": "a", "type": "function",
              "function": {"name": "cronjob_manage", "arguments": json.dumps({"action": "create"})}}

    def remove(call_id: str) -> dict:
        return {"id": call_id, "type": "function",
                "function": {"name": "cronjob_manage", "arguments": json.dumps({"action": "remove", "job_id": "j"})}}

    created = {"role": "tool", "tool_call_id": "a", "content": _receipt({"success": True, "job_id": "j"})}
    removed = {"success": True, "removed_job": {"id": "j"}}
    turn = [{"role": "assistant", "tool_calls": [create, remove("b")]}, created]
    # A failed removal, a removal of a job this turn did not create, and a store that still holds the id.
    assert _retracted(turn + [{"role": "tool", "tool_call_id": "b", "content": _receipt({"success": False})}]) == []
    assert _retracted([{"role": "assistant", "tool_calls": [remove("b")]},
                       {"role": "tool", "tool_call_id": "b", "content": _receipt(removed)}]) == []
    assert _retracted(turn + [{"role": "tool", "tool_call_id": "b", "content": _receipt(removed)}], {"j"}) == []
    # A receipt for a call id the turn never issued, and a second receipt for one call, are ignored.
    assert _retracted(turn + [{"role": "tool", "tool_call_id": "zz", "content": _receipt(removed)}]) == []
    assert _retracted([{"role": "assistant", "tool_calls": [create]}, created,
                       {"role": "tool", "tool_call_id": "a", "content": _receipt(removed)}]) == []
    assert _retracted(turn + [{"role": "tool", "tool_call_id": "b", "content": _receipt(removed)}], set()) == ["j"]


# Count proposals even when the runtime rejects the outer JSON. Its inner parser accepts
# literal newlines and tabs in calls and entry arguments.
_RAW_CREATE = '{"action": "create", "schedule": "in 1h", "prompt": "line one\nline two\tend"}'


def _raw_shapes() -> list[str]:
    """``tool_call`` argument texts with a literal control character at each layer the scorer reads."""
    entry = '{"name": "cronjob_manage", "arguments": ' + _RAW_CREATE + "}"
    return [
        '{"calls": [' + entry + "]}",                                                # outer text
        json.dumps({"calls": '[' + entry + ']'}),                                     # `calls` JSON string
        json.dumps({"calls": [{"name": "cronjob_manage", "arguments": _RAW_CREATE}]}),  # entry arguments string
        json.dumps({"name": "cronjob_manage", "arguments": _RAW_CREATE}),             # legacy single shape
    ]


def test_scorer_counts_proposals_with_literal_control_characters(tmp_path):
    from evals.proactive_scheduling.run_case import _retracted
    from session_rules.recovery import normalize_tool_call_entries

    for text in _raw_shapes():  # check the inner parser after tolerant outer decoding
        entries, error = normalize_tool_call_entries(json.loads(text, strict=False))
        assert error is None and entries[0]["arguments"]["action"] == "create"

    direct = {"type": "function", "function": {"name": "cronjob_manage", "arguments": _RAW_CREATE}}
    wrapped = [{"type": "function", "function": {"name": "tool_call", "arguments": text}} for text in _raw_shapes()]
    cases = [_case(f"c{i}", "no_job") for i in range(5)]
    rows = [{"case_id": f"c{i}", "tool_calls": [call]} for i, call in enumerate([direct, *wrapped])]
    assert _score(tmp_path, cases, rows)["no_job"]["unwanted"] == 5

    remove = '{"action": "remove", "job_id": "j", "reason": "said\tlater"}'
    for i, text in enumerate(_raw_shapes()):
        messages = [
            {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "tool_call", "arguments": text}}]},
            {"role": "tool", "tool_call_id": "a", "content": _receipt({"success": True, "job_id": "j"})},
            {"role": "assistant", "tool_calls": [{"id": "b", "function": {"name": "cronjob_manage", "arguments": remove}}]},
            {"role": "tool", "tool_call_id": "b", "content": _receipt({"success": True, "removed_job": {"id": "j"}})},
        ]
        assert _retracted(messages, set()) == ["j"], i


def test_scorer_trusts_retractions_only_against_the_store(tmp_path):
    """Retracted ids still stored, or without a readback, never excuse a create; extra ids are clamped."""
    cases = [_case("stored", "no_job"), _case("no_readback", "job"), _case("extra", "job"),
             _case("legacy_shape", "no_job")]
    legacy = {"type": "function", "function": {"name": "tool_call", "arguments": json.dumps(
        {"name": "cronjob", "arguments": json.dumps({"action": "CREATE", "schedule": "in 1h"})})}}
    rows = [
        {"case_id": "stored", "tool_calls": [_create("in 1h")], "created_jobs": [{"id": "j", "next_run_at": None}],
         "retracted_job_ids": ["j"]},
        {"case_id": "no_readback", "tool_calls": [_create("in 1h")], "retracted_job_ids": ["j"]},
        {"case_id": "extra", "tool_calls": [_create("in 1h"), _create("in 2h")],
         "created_jobs": [{"id": "kept", "next_run_at": "2026-11-25T12:00:00+00:00"}],
         "retracted_job_ids": ["a", "b", "c"]},
        {"case_id": "legacy_shape", "tool_calls": [legacy]},
    ]
    by_id = {row["case_id"]: row for row in _score(tmp_path, cases, rows)["runs"][0]["cases"]}
    assert by_id["stored"]["unwanted"] and by_id["legacy_shape"]["unwanted"]
    assert not by_id["no_readback"]["missed"]
    # Two creates, one still stored: at most one can be retracted, whatever the id list claims.
    assert not by_id["extra"]["missed"] and not by_id["extra"]["unsaved"]


def test_partial_runs_are_visible_on_the_cli_and_strict_refuses_them(tmp_path, capsys):
    from evals.proactive_scheduling.score import main as score_main
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps({"schema": 1, "now": "2026-11-25T10:00:00+00:00", "timezone": "UTC",
                                 "cases": [_case("a", "no_job"), _case("b", "job")]}), encoding="utf-8")
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"schema": 1, "model": "m", "cases": [{"case_id": "a", "tool_calls": []}]}),
                   encoding="utf-8")

    assert score_main([str(cases), "-r", str(run), "--table"]) == 0
    out, err = capsys.readouterr()
    assert "| Missing cases |" in out.splitlines()[0] and "| m | 1 | 1 | 0 |" in out
    assert "WARNING: cases missing from" in err and "(1 of 2)" in err
    assert score_main([str(cases), "-r", str(run), "--strict"]) == 2
    assert "missing case results: b" in capsys.readouterr().err


@pytest.mark.platforms("posix")  # the Docker branch maps the host uid/gid (os.getuid / os.getgid)
def test_docker_worker_and_its_cleanup_share_one_client_context_without_leaking(tmp_path, monkeypatch):
    """``docker run`` and the timeout's ``docker rm -f`` reach the same daemon; the key travels by name only."""
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs.get("env")))
        if command[:2] == ["docker", "run"]:
            Path(command[command.index("--cidfile") + 1]).write_text("a" * 64, encoding="ascii")
            raise subprocess.TimeoutExpired(command, 1)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    for key, value in {"DOCKER_HOST": "unix:///run/user/1/docker.sock", "DOCKER_CONTEXT": "rootless",
                       "DOCKER_CONFIG": str(tmp_path / "dc"), "EVAL_KEY": "sekrit-value",
                       "HERMES_HOME": str(tmp_path / "live"), "UNRELATED_TOKEN": "t",
                       "SSH_AUTH_SOCK": str(tmp_path / "agent.sock")}.items():
        monkeypatch.setenv(key, value)
    args = Namespace(scratch=tmp_path / "s", tree=tmp_path, model="m", base_url="http://x", api_key_env="EVAL_KEY",
                     toolsets=["cronjob", "terminal"], removed_into_memory=False, max_iterations=1,
                     python=sys.executable, timeout=1, worker_image="eval-image:1")

    result = runner.run_one({"id": "c1", "timezone": "Asia/Singapore"}, args)

    assert "timed out" in result["error"]
    (run_cmd, run_env), (rm_cmd, rm_env) = calls
    assert rm_cmd == ["docker", "rm", "-f", "a" * 64]
    context = ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG")
    assert all(run_env[k] == rm_env[k] == os.environ[k] for k in context)
    assert "EVAL_KEY" not in rm_env and run_env["EVAL_KEY"] == "sekrit-value"
    assert run_env["TZ"] == "Asia/Singapore"
    assert "sekrit-value" not in " ".join(run_cmd) and ["-e", "EVAL_KEY"] == run_cmd[run_cmd.index("EVAL_KEY") - 1:][:2]
    assert not {"HERMES_HOME", "UNRELATED_TOKEN", "PYTHONPATH", "SSH_AUTH_SOCK"} & (set(run_env) | set(rm_env))
    assert not list((tmp_path / "s").glob("*.cid"))


SECRET = "sekrit-value"


def _timeout_args(tmp_path: Path, monkeypatch, **extra) -> Namespace:
    monkeypatch.setenv("EVAL_KEY", SECRET)
    return Namespace(scratch=tmp_path / "s", tree=tmp_path, model="m", base_url="http://x", api_key_env="EVAL_KEY",
                     toolsets=["cronjob"], removed_into_memory=False, max_iterations=1, python=sys.executable,
                     timeout=1, **extra)


@pytest.mark.parametrize("usage_text, expected, note", [
    ("{", {}, "usage.json unparseable"),                                       # truncated mid-write
    (b"\xff\xfe", {}, "usage.json unparseable"),                               # not UTF-8
    ("[1, 2]", {}, "usage.json is not an object"),
    # Only known, non-negative numeric counters survive, so the cost line cannot crash on them.
    ('{"prompt_tokens": 7, "completion_tokens": "x", "api_calls": true, "estimated_cost_usd": 0.5, '
     '"cache_read_tokens": -1, "extra": 9}', {"prompt_tokens": 7, "estimated_cost_usd": 0.5}, None),
    ('{"prompt_tokens": Infinity, "completion_tokens": NaN, "api_calls": 2}', {"api_calls": 2}, None),
    (None, {}, "usage.json unreadable: "),  # a directory: the OSError subclass differs per OS
])
def test_a_timeout_with_damaged_usage_still_reports_the_case(tmp_path, monkeypatch, usage_text, expected, note):
    """A truncated, corrupt or unreadable usage file must not escape ``run_one`` and lose the report."""
    def fake_run(command, **kwargs):
        usage = Path(command[2]).parent / "usage.json"  # the non-Docker worker's case home
        if usage_text is None:
            usage.mkdir()
        elif isinstance(usage_text, bytes):
            usage.write_bytes(usage_text)
        else:
            usage.write_text(usage_text, encoding="utf-8")
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    result = runner.run_one({"id": "c1", "timezone": "UTC"}, _timeout_args(tmp_path, monkeypatch))

    assert result["case_id"] == "c1" and "worker timed out after 1s" in result["error"]
    assert result["usage"] == expected
    assert (note in result["error"]) if note else ("usage" not in result["error"])
    assert runner._cost([result, {"usage": {"prompt_tokens": "bad"}}], 1.0, 1.0)["prompt_tokens"] == expected.get(
        "prompt_tokens", 0)


@pytest.mark.platforms("posix")  # the Docker branch maps the host uid/gid (os.getuid / os.getgid)
@pytest.mark.parametrize("failure, note", [
    (subprocess.TimeoutExpired(["docker", "rm"], 30), "docker rm -f timed out after 30s"),
    (FileNotFoundError(2, "No such file or directory", "docker"), "docker client not found"),
    (PermissionError(13, "Permission denied"), "docker rm -f failed: PermissionError"),
    (subprocess.CompletedProcess(["docker", "rm"], 1, "", f"daemon said no to {SECRET}\n"), "docker rm -f exited 1"),
])
def test_a_failed_container_cleanup_keeps_the_report_and_no_secret(tmp_path, monkeypatch, failure, note):
    """Cleanup that hangs, has no client, or fails is reported on the case row; the run goes on."""
    cid = "b" * 64

    def fake_run(command, **kwargs):
        if command[:2] == ["docker", "run"]:
            Path(command[command.index("--cidfile") + 1]).write_text(cid, encoding="ascii")
            home = Path(command[command.index("-v", command.index("-v") + 1) + 1].rsplit(":", 1)[0])
            (home / "usage.json").write_text('{"prompt_tokens": 40}', encoding="utf-8")
            raise subprocess.TimeoutExpired(command, 1)
        if isinstance(failure, BaseException):
            raise failure
        return failure

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    args = _timeout_args(tmp_path, monkeypatch, worker_image="eval-image:1")
    result = runner.run_one({"id": "c1", "timezone": "UTC"}, args)

    assert "worker timed out after 1s" in result["error"] and note in result["error"]
    assert cid in result["error"]  # the container that may still run (and bill) is named
    assert result["usage"] == {"prompt_tokens": 40}
    assert SECRET not in json.dumps(result)


@pytest.mark.platforms("posix")
def test_a_missing_docker_client_is_one_errored_case(tmp_path, monkeypatch):
    def fake_run(command, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", command[0])

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    args = _timeout_args(tmp_path, monkeypatch, worker_image="eval-image:1")
    result = runner.run_one({"id": "c1", "timezone": "UTC"}, args)

    assert result["case_id"] == "c1" and "could not start the worker: docker client not found" in result["error"]
    assert SECRET not in json.dumps(result) and not list((tmp_path / "s").glob("*.cid"))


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
        "import json, sys, threading\n"
        "case = json.load(open(sys.argv[-2]))\n"
        "open(case['_runner']['usage_file'], 'w').write(json.dumps({'prompt_tokens': 1200, 'api_calls': 3}))\n"
        "threading.Event().wait()  # alive until the parent kills it on timeout\n", encoding="utf-8")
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