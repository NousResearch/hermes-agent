"""A parent is told what its subagent's checks actually returned, so it does not have to run them again.

Invariant: a check is reported ``passed`` only when the shell proves that check's own exit status, and ``current``
only when nothing was edited after it. Anything else (a pipe or ``|| true`` hiding the status, a later edit, a result
that can no longer be read) must reach the parent as failed, unverified or stale, never as a pass to rely on.
"""
import json
import ntpath
from types import SimpleNamespace

import pytest

from agent.completion_notices.rendering import _format_async_delegation
from agent.subagents import receipts
from agent.subagents.child_run import _SchemaOutcome, _build_result_entry
from agent.subagents.receipts import build_receipts, mark_shared_workspace


def _transcript(*steps):
    out = []
    for i, (name, args, payload) in enumerate(steps):
        out.append({"role": "assistant", "tool_calls": [{"id": f"c{i}", "function": {"name": name, "arguments": json.dumps(args)}}]})
        out.append({"role": "tool", "tool_call_id": f"c{i}", "content": payload if isinstance(payload, str) else json.dumps(payload)})
    return out


def _term(command, exit_code, output):
    return ("terminal", {"command": command}, {"exit_code": exit_code, "output": output})


EDIT = ("patch", {"path": "/w/repo/a.py"}, {"success": True, "files_modified": ["/w/repo/a.py"]})
GREEN = _term("cd /w/repo && python -m pytest tests/a -q", 0, "....\n3 passed in 0.3s")


def test_the_parent_receives_the_childs_own_check_results_through_the_result_entry_and_the_notice():
    red = _term("cd /w/repo && python -m pytest tests/a -q", 1, "1 failed, 2 passed in 0.3s")
    result = {"final_response": "All tests pass.", "completed": True, "api_calls": 4,
              "messages": _transcript(EDIT, red, EDIT, GREEN, _term("git status --short", 0, " M a.py"))}
    child = SimpleNamespace(model="m", session_estimated_cost_usd=0.0, session_cost_status="unknown",
                            session_prompt_tokens=1, session_completion_tokens=1, _delegate_role="leaf")

    entry = _build_result_entry(child, result, 0, 1.0, _SchemaOutcome(None, None, [], 0))

    # The red run of the same command is superseded by the green one after the second edit; git status is no check.
    assert [(r["command"], r["cwd"], r["passed"], r["current"], r["result"]) for r in entry["checks"]["runs"]] == [
        ("python -m pytest tests/a -q", "/w/repo", True, True, "3 passed in 0.3s")]
    assert entry["checks"]["files_changed"] == ["/w/repo/a.py"]
    notice = _format_async_delegation({"delegation_id": "d1", "is_batch": True, "goals": ["fix a"],
                                       "results": [{**entry, "task_index": 0}]})
    assert "[passed, current] exit 0: `python -m pytest tests/a -q` (in /w/repo) -> 3 passed in 0.3s" in notice

    # Two subagents in one workspace: neither check judged the files as both left them, whatever the transcripts
    # show (a read-only sibling, one that timed out, one whose edits were compacted away all look the same).
    isolated = {**entry, "task_index": 2, "worktree": {"path": "/wt"}, "checks": build_receipts(_transcript(EDIT, GREEN))}
    for sibling in ({"task_index": 1, "status": "completed", "summary": "read only"}, {"task_index": 1, "status": "timeout"}):
        batch = [{**entry, "task_index": 0, "checks": build_receipts(_transcript(EDIT, GREEN))}, sibling, isolated]
        mark_shared_workspace(batch)
        assert [r["current"] for r in batch[0]["checks"]["runs"]] == [False]
        assert [r["current"] for r in isolated["checks"]["runs"]] == [True]  # its own worktree
    assert "STALE (other subagents worked in the same workspace)" in _format_async_delegation(
        {"delegation_id": "d1", "is_batch": True, "goals": ["a", "b", "c"], "results": batch})
    alone = [{**entry, "checks": build_receipts(_transcript(EDIT, GREEN))}, isolated]
    mark_shared_workspace(alone)
    assert [r["current"] for r in alone[0]["checks"]["runs"]] == [True]  # the only one in the shared workspace


@pytest.mark.parametrize("steps, verdict", [
    # The shell reports the LAST command of a pipe or list, so exit 0 says nothing about the check itself.
    ([_term("pytest tests/a | tail -3", 0, "3 passed in 1s")], (None, True)),
    ([_term("pytest tests/a || true", 0, "3 passed in 1s")], (None, True)),
    ([_term("pytest tests/a; pytest tests/b", 0, "3 passed in 1s")], (None, True)),
    ([_term("go test ./... 2>&1 | tail -5", 0, "FAIL")], (False, True)),
    ([_term("pytest tests/a && ruff check .", 0, "All checks passed!")], (True, True)),
    ([GREEN, EDIT], (True, False)),  # edited after the last run: the returned files are unchecked
    ([GREEN, ("patch", {"path": "/w/repo/a.py"}, "[Old tool output cleared to save context space]")], (True, False)),
    ([GREEN, ("patch", {"path": "/w/repo/a.py"}, {"success": False, "error": "no match"})], (True, True)),
    # A newer run whose result was compacted away replaces the older pass instead of hiding behind it.
    ([_term("pytest -q", 0, "3 passed"), ("terminal", {"command": "pytest -q"}, "[tool] pytest -q (9,412 chars)")], (None, True)),
    # Guard notes ride after the JSON; a failed or no-change patch is not an edit, an unanswered one may be.
    ([GREEN, ("patch", {"path": "/w/repo/a.py"}, '{"success": false, "error": "no match"}\n\n[Tool loop warning: 3 failures]')], (True, True)),
    ([GREEN, ("patch", {"path": "/w/repo/a.py"}, {"success": True, "no_change": True, "files_modified": []})], (True, True)),
    ([_term("uv run pytest -q", 0, "3 passed")], (True, True)),
    ([_term("bash scripts/run_tests.sh tests/a", 0, "3 passed")], (True, True)),
    # What execute_code or a nested subagent wrote is not in this transcript, so a check before it is stale.
    ([GREEN, ("execute_code", {"code": "patch('a.py', 'x', 'y')"}, {"status": "success"})], (True, False)),
    # Told to ignore failures or to rewrite files, a runner's exit 0 proves nothing; python must be RUNNING pytest.
    ([_term("ruff check --exit-zero --quiet .", 0, "")], (None, True)),
    ([_term("make -i test", 0, "5 passed")], (None, True)),
    ([_term("PYTEST_ADDOPTS=--co pytest", 0, "3 tests collected")], (None, True)),
    ([_term("python script.py -m pytest", 0, "ok")], None),
    ([_term("ruff format .", 0, "3 files reformatted")], None),
    ([_term("uv run --with pytest python scripts/gen.py", 0, "generated 3 files")], None),
    # A command that only mentions a runner is not a check at all.
    *(([_term(c, 0, "ok")], None) for c in ("pip install pytest", "grep -rn pytest pyproject.toml", "cat scripts/run_tests.sh",
                                            "git log --grep jest", "pytest --version", "pytest --collect-only -q")),
])
def test_only_a_check_whose_own_status_the_shell_proves_on_the_final_files_is_passed_and_current(steps, verdict):
    runs = (build_receipts(_transcript(*steps)) or {"runs": []})["runs"]
    assert [(r["passed"], r["current"]) for r in runs] == ([verdict] if verdict else [])


def test_no_way_of_joining_a_red_check_to_a_harmless_command_reads_as_a_pass():
    """Generated corpus, both directions: exit 0 proves a pass only for checks joined by ``&&``. Every other joiner
    (and a newline is one) exits 0 on a red check, so none of them may yield passed; the plain shapes must."""
    checks = ("pytest -q", "go test ./...", "npx tsc --noEmit", "cargo build", "python -m unittest", "npm run test:unit")
    trailers = ("true", "echo done", "tail -3", "tee log", "echo exit: $?")
    for check in checks:
        for trailer in trailers:
            for joiner in (";", " ; ", "\n", " | ", " || ", " |& ", " & "):
                for command in (f"{check}{joiner}{trailer}", f"cd /w/repo && {check}{joiner}{trailer}"):
                    runs = (build_receipts(_transcript(_term(command, 0, "done"))) or {"runs": []})["runs"]
                    assert all(r["passed"] is not True for r in runs), command
        for comment in ("  # don't cache\necho done  # that's it", " # see C:\\\necho done"):  # a quote or backslash in a comment
            runs = (build_receipts(_transcript(_term(check + comment, 0, "done"))) or {"runs": []})["runs"]
            assert all(r["passed"] is not True for r in runs), check + comment
        for proven in (check, f"cd /w/repo && {check}", f"{check} 2>&1", f"{check} && ruff check ."):
            assert [r["passed"] for r in build_receipts(_transcript(_term(proven, 0, "done")))["runs"]] == [True], proven
    # A provider id repeated inside one response: each result answers its own call, in order.
    twice = [{"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "terminal", "arguments": json.dumps({"command": c})}}
                                                   for c in ("pytest tests/ok", "pytest tests/broken")]},
             {"role": "tool", "tool_call_id": "c", "content": json.dumps({"exit_code": 0, "output": "3 passed"})},
             {"role": "tool", "tool_call_id": "c", "content": json.dumps({"exit_code": 1, "output": "1 failed"})}]
    assert [(r["command"], r["passed"]) for r in build_receipts(twice)["runs"]] == [("pytest tests/ok", True), ("pytest tests/broken", False)]
    # A call left unanswered never takes a later turn's result for the same reused id.
    reused = [{"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "terminal", "arguments": json.dumps({"command": "pytest tests/a"})}}]},
              *_transcript(("terminal", {"command": "ls tests/a"}, {"exit_code": 0, "output": "a.py"}))]
    reused[1]["tool_calls"][0]["id"] = reused[2]["tool_call_id"] = "c"
    assert build_receipts(reused) is None
    # An earlier run replayed by action='continue' judged files someone else may have changed since.
    replayed = _transcript(GREEN) + [{"role": "user", "content": "one more thing"}]
    assert [r["current"] for r in build_receipts(replayed, since=len(replayed) - 1)["runs"]] == [False]


def test_edits_on_two_windows_drives_keep_the_failed_check(monkeypatch):
    # ntpath has no common path for two drives; the receipt must still reach the parent, with full paths.
    monkeypatch.setattr(receipts, "os", SimpleNamespace(path=ntpath, sep="\\"))
    files = ["D:\\repo\\a.py", "C:\\Temp\\probe.py"]
    edits = [("write_file", {"path": f}, {"success": True, "files_modified": [f]}) for f in files]
    result = {"final_response": "All tests pass.", "completed": True, "api_calls": 3,
              "messages": _transcript(*edits, _term("pytest tests/a -q", 1, "1 failed in 0.3s"))}
    child = SimpleNamespace(model="m", session_estimated_cost_usd=0.0, session_cost_status="unknown",
                            session_prompt_tokens=1, session_completion_tokens=1, _delegate_role="leaf")

    checks = _build_result_entry(child, result, 0, 1.0, _SchemaOutcome(None, None, [], 0))["checks"]

    assert [(r["passed"], r["current"]) for r in checks["runs"]] == [(False, True)]
    assert checks["files_changed"] == files
