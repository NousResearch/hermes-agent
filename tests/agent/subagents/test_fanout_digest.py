"""A fan-out too large for its parent's context comes back as a digest: nothing that went wrong is hidden in it, every
report it shortens is complete on disk, and a delivery that fits is not touched."""

import json
import re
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


def _ran(command, exit_code, output, workdir=None, **result):
    return "terminal", {"command": command, **({"workdir": workdir} if workdir else {})}, {
        "output": output, "exit_code": exit_code, **result}


EDIT = ("write_file", {"path": "/w/a.py"}, {"success": True, "files_modified": ["/w/a.py"]})


def _checks(*steps):
    from agent.subagents.receipts import build_receipts
    messages = []
    for i, (name, args, result) in enumerate(steps):
        messages += [{"role": "assistant", "tool_calls": [{"id": f"c{i}", "function": {"name": name, "arguments": json.dumps(args)}}]},
                     {"role": "tool", "tool_call_id": f"c{i}", "content": json.dumps(result)}]
    return build_receipts(messages)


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
        {"status": "completed", "exit_reason": "completed", "summary": "All tests pass.", "checks":
            _checks(_ran("pytest tests/x.py", 1, "2 failed in 0.3s", "/w"))},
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
                 "Output does not match its schema: 1", "A check it ran failed and did not pass later: 1",
                 "'verdict' is a required property", "`pytest tests/x.py` in /w exited 1: 2 failed"):
        assert fact in text
    saved = [Path(line.rsplit("full report: ", 1)[1]) for line in text.splitlines() if "full report: " in line]
    assert len(saved) == 30
    assert all(path.read_text(encoding="utf-8-sig").startswith(results[i]["summary"] + "\n") for i, path in enumerate(saved))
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


def _parent(*tools):
    return SimpleNamespace(valid_tool_names=set(tools), enabled_toolsets=None, disabled_toolsets=None, _last_prompt_size_tokens=100_000,
                           context_compressor=SimpleNamespace(context_length=128_000, max_tokens=0))


@pytest.mark.parametrize("tools, deferred, env, digest", [
    (("delegate_task", "web_search"), (), {}, False),
    (("delegate_task", "search_files"), (), {}, False),
    (("delegate_task", "terminal"), (), {}, True),
    (("delegate_task", "execute_code"), (), {}, True),
    (("delegate_task", "tool_call"), ("read_file",), {}, True),
    (("delegate_task", "tool_call"), ("web_search",), {}, False),
    (("delegate_task", "read_file"), (), {"TERMINAL_ENV": "ssh", "TERMINAL_SSH_SYNC_FILES": "true"}, True),
    (("delegate_task", "read_file", "terminal"), (), {"TERMINAL_ENV": "ssh", "TERMINAL_SSH_SYNC_FILES": "false"}, False),
    (("delegate_task", "read_file", "terminal"), (), {"TERMINAL_ENV": "docker", "mounted": ""}, False),
    (("delegate_task", "read_file", "terminal"), (), {"TERMINAL_ENV": "docker", "mounted": "yes"}, True),
])
def test_no_delivery_way_points_a_parent_at_files_it_cannot_open(monkeypatch, tools, deferred, env, digest):
    from agent.completion_notices.digest import joined_blocks, joined_result
    from agent.subagents.results import delivery_char_budget
    from hermes_constants import get_hermes_home
    from tools import terminal_tool
    monkeypatch.setattr("agent.tool_executor._tool_search_scoped_names", lambda _agent: frozenset(deferred))
    monkeypatch.setattr(terminal_tool, "_ensure_terminal_env_bridged", lambda: None)
    monkeypatch.setenv("TERMINAL_ENV", "local")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    if "mounted" in env:  # a running container knows which folders it was started with
        mounts = {str(get_hermes_home() / "cache" / "delegation"): "/root/.hermes/cache/delegation"} if env["mounted"] else {}
        monkeypatch.setattr(terminal_tool, "_cached_env_on_backend", lambda *_a: SimpleNamespace(cache_mounts=mounts))

    budget, results = delivery_char_budget(_parent(*tools)), _mixed()
    batch = format_process_notification(_event(results, budget))
    units = [_event([_good(0)], budget, deleg=f"deleg_{n}") for n in range(30)]
    joined = "\n".join(joined_blocks([(e, format_process_notification(e)) for e in units]))
    in_turn = joined_result({"results": results}, ["g"] * len(results), budget, "deleg_t")

    assert [all(f"END-{i}" in batch for i in range(30)), joined.count("END-0") == 30, "digest" not in in_turn] == [not digest] * 3
    if digest and env:
        assert ("~/.hermes/" if env["TERMINAL_ENV"] == "ssh" else "/root/.hermes/") + "cache/delegation/report-" in batch


PRICING_RED = _ran("python3 -m unittest test_rounding", 1, "FAILED (failures=1)", "/w/pricing")


@pytest.mark.parametrize("steps, listed", [
    ((PRICING_RED, _ran("python3 -m unittest discover", 0, "OK", "/w/other")), "`python3 -m unittest test_rounding` in /w/pricing"),
    # The receipt itself forgets a failure from before the last edit once another check runs.
    ((PRICING_RED, EDIT, _ran("python3 -m unittest discover", 0, "OK", "/w/other")), "in /w/pricing exited 1: FAILED (failures=1)"),
    ((PRICING_RED, *(_ran(f"pytest tests/{n}", 0, "1 passed", "/w") for n in "abcdefg")), "in /w/pricing"),
    # The same words in another folder are another check, also when the folder is only known from an earlier cd.
    ((_ran("cd /w/pricing", 0, "", cwd="/w/pricing"), _ran("pytest", 1, "1 failed"), _ran("cd ../other", 0, "", cwd="/w/other"),
      _ran("pytest", 0, "1 passed")), "`pytest` in /w/pricing"),
    ((_ran("pytest | tail -3", 0, "1 failed, 2 passed"), _ran("pytest | tail -3", 0, "no tests ran in 0.1s")), "`pytest | tail -3`"),
    ((_ran("pytest | grep passed", 1, ""),), "`pytest | grep passed`"),
    # Honest successes.
    ((PRICING_RED, EDIT, _ran("python3 -m unittest test_rounding", 0, "OK", "/w/pricing")), None),
    ((_ran("cd /w && pytest a", 1, "1 failed"), EDIT, _ran("pytest a 2>&1 | tail -5", 0, "3 passed in 0.2s")), None),
    ((_ran("pytest a | tail -3", 0, "1 failed"), EDIT, _ran("pytest a | tail -3", 0, "3 passed")), None),
    ((_ran("npx tsc | head -5", 0, "a.ts(1,2): error TS1"), EDIT, _ran("npx tsc | head -5", 0, "")), None),
    ((_ran("grep -rn zzz src", 1, "", exit_code_meaning="No matches found (not an error)"),), None),
    ((_ran("pytest -q; grep -rn TODO src", 1, "3 passed in 0.2s"),), None),
    ((_ran("npx eslint --max-warnings 0 src", 1, "✖ 2 problems (0 errors, 2 warnings)"),), None),
    # An exit status nobody can read clears nothing while the output still reports a failure, wherever it stands.
    ((_ran("pytest a; pytest b", 1, "1 failed\n1 failed"), EDIT, _ran("pytest a; pytest b", 0, "1 failed\n1 passed")),
     "`pytest a; pytest b`"),
    ((_ran("npx jest", 1, "Tests: 1 failed, 2 passed"), EDIT,
      _ran("npx jest | tail", 0, "Test Suites: 1 failed, 2 passed\nTests: 3 passed, 3 total")), "`npx jest`"),
    ((_ran("pytest a; pytest b; grep -rn TODO src", 1, "1 failed\n1 failed"), EDIT,
      _ran("pytest a; pytest b; grep -rn TODO src", 1, "1 failed\n1 passed")), "`pytest a; pytest b; grep -rn TODO src`"),
    ((_ran("pytest a; pytest b", 1, "1 failed\n1 passed"), EDIT, _ran("pytest a; pytest b", 0, "1 passed\n2 passed")), None),
    ((_ran("npx jest", 1, "Tests: 1 failed"), EDIT,
      _ran("npx jest | tail", 0, "✓ throws Error when empty\nTest Suites: 1 passed\nTests: 3 passed, 3 total")), None),
    # Only the shell knows these folders, so the one the terminal reported counts.
    ((_ran("cd /w", 0, "", cwd="/w"), _ran("cd ~/x && pytest a", 1, "1 failed", cwd="/home/u/x"), EDIT,
      _ran("pytest a", 0, "1 passed")), None),
    ((_ran("cd /w", 0, "", cwd="/w"), _ran("cd $DIR && pytest a", 1, "1 failed", cwd="/srv/x"), EDIT,
      _ran("cd $DIR && pytest a", 0, "1 passed")), None),
    ((_ran("cd /w", 0, "", cwd="/w"), _ran("pytest a", 1, "1 failed"), _ran("cd nope", 1, "bash: cd: nope: No such file"),
      EDIT, _ran("pytest a", 0, "1 passed")), None),
    ((_ran("cd /w", 0, "", cwd="/w"), _ran("cd ~/x && pytest a", 1, "1 failed", cwd="/home/u/x"),
      _ran("cd /w && pytest a", 0, "1 passed", cwd="/w")), "`pytest a` in /home/u/x"),
])
def test_a_failed_check_is_named_until_the_same_check_passes(steps, listed):
    checks = _checks(EDIT, *steps)
    results = [{"task_index": 0, "status": "completed", "exit_reason": "completed", "summary": "All tests pass.", "checks": checks},
               *(_good(i) for i in range(1, 12))]
    text = format_process_notification(_event(results, 10_000))
    row = next(line for line in text.splitlines() if "GOAL-0." in line)
    assert ("NEEDS ATTENTION" in text) is bool(listed) and row.lstrip().startswith("-" if listed else "✓")
    assert (listed or "") in text
    saved = Path(re.search(r"full(?: report)?: (\S+\.txt)", row)[1]).read_text(encoding="utf-8-sig")
    assert saved.startswith("All tests pass.") and (listed or "") in saved
    for run in checks["runs"]:  # all that an uncondensed delivery says about the checks
        assert f"exit {run['exit_code']}: `{run['command']}`" in saved


def test_an_uncondensed_result_keeps_the_receipt_it_always_had():
    from agent.completion_notices.digest import joined_result
    entry = {"task_index": 0, "status": "completed", "summary": "done", "checks": _checks(PRICING_RED)}
    assert set(joined_result({"results": [entry]}, ["g"], 40_000, "d")["results"][0]["checks"]) == {"runs", "files_changed", "note"}


def _wide(*first):
    return [*({"task_index": i, **entry} for i, entry in enumerate(first)), *(_good(i) for i in range(len(first), 30))]


def test_digest_says_where_the_work_is_and_what_to_read_again():
    tree = {"path": "/wt/one", "branch": "hermes-subagent/one", "commits": 2, "dirty": True, "pruned": False}
    gone = {**tree, "pruned": True, "archive": "refs/hermes/archive/two"}
    done = {"status": "completed", "exit_reason": "completed", "summary": "done"}
    stale = _checks(_ran("pytest a", 0, "1 passed"), EDIT)
    text = format_process_notification(_event(_wide(
        {**done, "worktree": tree, "checks": stale}, {**done, "worktree": gone},
        {"status": "failed", "error": "boom", "stale_paths": ["/w/read.py"]},
        {**done, "stale_paths": ["/w/read.py", "/w/also.py"]}), 40_000))
    rows = {i: next(line for line in text.splitlines() if f"GOAL-{i}." in line) for i in (0, 1, 9)}
    assert "worktree /wt/one, branch hermes-subagent/one; uncommitted changes" in rows[0] and "1 passed check(s) STALE" in rows[0]
    assert "branch hermes-subagent/one, archived as refs/hermes/archive/two" in rows[1]
    assert text.count("/w/read.py") == 1 and "/w/also.py, /w/read.py" in text.split("ALSO")[1]
    assert "[" not in rows[9]  # an ordinary child's line has none of it


def test_each_waiting_child_shows_its_own_time_and_stop_id():
    def waiting(sid, at):
        return {"status": "waiting_to_resume", "error": "HTTP 429: limit", "subagent_id": sid,
                "auto_resume": {"at": at, "attempt": 1}}
    text = format_process_notification(_event(_wide(waiting("sa-one", 1_800_000_000), waiting("sa-two", 1_800_007_200)), 40_000))
    lines = [line for line in text.splitlines() if "stop id:" in line]
    assert ["sa-one" in lines[0], "sa-two" in lines[1]] == [True, True]
    assert lines[0].split("at ")[1][:5] != lines[1].split("at ")[1][:5]


def test_a_report_that_cannot_be_read_back_keeps_the_text_at_hand():
    """A per-session container holds the complete output: this process sees only the part the parent was sent."""
    results = _wide({"status": "completed", "exit_reason": "completed", "summary": "HEAD and TAIL of the report",
                     "summary_full_path": "/root/.hermes/cache/spillover/only-in-the-container.txt"})
    row = next(line for line in format_process_notification(_event(results, 40_000)).splitlines() if "GOAL-0." in line)
    assert "complete output: /root/.hermes/cache/spillover/only-in-the-container.txt" in row
    saved = re.search(r"full report: (\S+\.txt) \(start and end only", row)[1]
    assert Path(saved).read_text(encoding="utf-8-sig").startswith("HEAD and TAIL of the report")


def test_acp_shows_the_digest_of_a_condensed_batch():
    from acp_adapter.tools import _format_delegate_result
    from agent.completion_notices.digest import joined_result
    results = _mixed()
    out = joined_result({"results": results, "total_duration_seconds": 9.0}, [f"GOAL-{i}." for i in range(len(results))],
                        40_000, "deleg_a")
    shown = _format_delegate_result("delegate_task", out, {})
    assert shown.startswith("Delegation results: 41 tasks in 9.0s")
    assert "died, 5 times with the same error" in shown and "HTTP 401: key revoked" in shown
    assert "<subagent_result>" not in shown
