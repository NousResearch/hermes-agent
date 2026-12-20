"""Tests for /goal quality gates (GoalGate, run_gate, GoalManager gate flow)."""

import json
import subprocess
import sys
from unittest.mock import patch

import pytest

from hermes_cli.goal_command import dispatch_goal_command
from hermes_cli.goals.manager import (
    DEFAULT_GATE_MAX_RETRIES,
    DEFAULT_GATE_TIMEOUT_SECONDS,
    NEEDS_USER_PAUSE_PREFIX,
    GoalGate,
    GoalManager,
    GoalState,
    run_gate,
)


# ──────────────────────────────────────────────────────────────────────
# GoalGate serialization
# ──────────────────────────────────────────────────────────────────────


def test_gate_roundtrip_through_goalstate_json():
    state = GoalState(goal="ship it", status="active")
    state.gates.append(GoalGate(command="echo ok", timeout_seconds=42, max_retries=7))
    raw = state.to_json()
    loaded = GoalState.from_json(raw)
    assert len(loaded.gates) == 1
    g = loaded.gates[0]
    assert g.command == "echo ok"
    assert g.timeout_seconds == 42
    assert g.max_retries == 7
    assert g.attempts == 0


def test_gate_from_dict_defaults_and_garbage():
    g = GoalGate.from_dict({"command": "true"})
    assert g.timeout_seconds == DEFAULT_GATE_TIMEOUT_SECONDS
    assert g.max_retries == DEFAULT_GATE_MAX_RETRIES
    assert GoalGate.from_dict(None).command == ""
    assert GoalGate.from_dict("nonsense").command == ""


def test_old_state_rows_without_gates_load_clean():
    """Backwards compatibility: pre-gates state_meta rows load with no gates."""
    old = {"goal": "legacy", "status": "active"}
    state = GoalState.from_json(json.dumps(old))
    assert state.gates == []


# ──────────────────────────────────────────────────────────────────────
# run_gate
# ──────────────────────────────────────────────────────────────────────


def test_run_gate_pass():
    passed, code, out = run_gate(GoalGate(command="echo hello"))
    assert passed is True
    assert code == 0
    assert "hello" in out


@pytest.mark.platforms("linux")
def test_run_gate_fail_captures_output():
    # POSIX shell syntax (`>&2`, `;`, `exit`) — cmd.exe (shell=True on Windows)
    # doesn't parse it, so the gate "passes" instead of failing.
    passed, code, out = run_gate(GoalGate(command="echo broken >&2; exit 3"))
    assert passed is False
    assert code == 3
    assert "broken" in out


def test_run_gate_timeout():
    passed, code, out = run_gate(GoalGate(command="sleep 5", timeout_seconds=1))
    assert passed is False
    assert code == -1
    assert "timed out" in out


def test_run_gate_keeps_diagnostics_when_a_byte_will_not_decode(tmp_path):
    """A gate's output tail must survive bytes the decoder rejects.

    A gate runs whatever the operator configured, so its output is arbitrary
    bytes — a test runner's checkmarks or CJK on a non-UTF-8 Windows console,
    or stray binary. Decoding strictly means one bad byte kills subprocess's
    reader thread, stdout comes back None, and the tail lands empty: the agent
    is told the gate failed with nothing to act on, so it burns every retry and
    the goal auto-pauses.
    """
    script = tmp_path / "gate.py"
    script.write_text(
        "import os, sys\n"
        "os.write(1, b'FAILED: 3 tests broken \\x90\\x8d rerun me\\n')\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )

    passed, code, out = run_gate(
        GoalGate(command=f'"{sys.executable}" "{script}"'),
    )

    assert passed is False
    assert code == 1
    assert "FAILED: 3 tests broken" in out, (
        f"gate diagnostics were lost to a decode failure (tail={out!r})"
    )


# ──────────────────────────────────────────────────────────────────────
# GoalManager gate management
# ──────────────────────────────────────────────────────────────────────


def _mgr_with_goal(session_id="gate-test-sid"):
    mgr = GoalManager(session_id=session_id)
    mgr.set("test goal")
    return mgr


def test_add_remove_clear_gates():
    mgr = _mgr_with_goal("gate-mgmt-sid")
    mgr.add_gate("echo one")
    mgr.add_gate("echo two")
    assert len(mgr.state.gates) == 2
    assert "echo one" in mgr.render_gates()

    removed = mgr.remove_gate(1)
    assert removed == "echo one"
    assert len(mgr.state.gates) == 1

    assert mgr.clear_gates() == 1
    assert mgr.state.gates == []


def test_add_gate_requires_active_goal():
    mgr = GoalManager(session_id="gate-nogoal-sid")
    with pytest.raises(RuntimeError):
        mgr.add_gate("echo nope")


def test_gates_persist_and_reload():
    mgr = _mgr_with_goal("gate-persist-sid")
    mgr.add_gate("echo persisted")
    reloaded = GoalManager(session_id="gate-persist-sid")
    assert len(reloaded.state.gates) == 1
    assert reloaded.state.gates[0].command == "echo persisted"




# ──────────────────────────────────────────────────────────────────────
# evaluate_after_turn integration
# ──────────────────────────────────────────────────────────────────────


def test_failing_gate_short_circuits_judge():
    mgr = _mgr_with_goal("gate-fail-sid")
    mgr.add_gate("exit 5")
    with patch("hermes_cli.goals.manager.judge_goal") as mock_judge:
        decision = mgr.evaluate_after_turn("I think it's done!")
    mock_judge.assert_not_called()
    assert decision["verdict"] == "gate_failed"
    assert decision["should_continue"] is True
    assert "exit 5" in decision["continuation_prompt"]
    assert "quality gate" in decision["continuation_prompt"].lower()


def test_passing_gates_fall_through_to_judge():
    mgr = _mgr_with_goal("gate-pass-sid")
    mgr.add_gate("true")
    with patch(
        "hermes_cli.goals.manager.judge_goal",
        return_value=("done", "all good", False, None, False),
    ) as mock_judge:
        decision = mgr.evaluate_after_turn("finished")
    mock_judge.assert_called_once()
    assert decision["verdict"] == "done"
    # Passing run resets attempt bookkeeping.
    assert mgr.state.gates[0].attempts == 0
    assert mgr.state.gates[0].last_exit_code == 0


def test_gate_retry_exhaustion_pauses_goal():
    mgr = _mgr_with_goal("gate-exhaust-sid")
    mgr.add_gate("exit 1")
    mgr.state.gates[0].max_retries = 2
    with patch("hermes_cli.goals.manager.judge_goal") as mock_judge:
        d1 = mgr.evaluate_after_turn("attempt one")
        d2 = mgr.evaluate_after_turn("attempt two")
        d3 = mgr.evaluate_after_turn("attempt three")
    mock_judge.assert_not_called()
    assert d1["should_continue"] is True
    assert d2["should_continue"] is True
    assert d3["status"] == "paused"
    assert d3["should_continue"] is False
    assert mgr.state.status == "paused"
    assert "gate" in (mgr.state.paused_reason or "")


@pytest.fixture
def gate_paused_goal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    goal = GoalManager(session_id="gate-resume-sid", default_max_turns=6)
    goal.set("test goal")
    command = f'"{sys.executable}" -c "print(123); raise SystemExit(1)"'
    goal.add_gate(command, max_retries=1)
    assert goal.evaluate_after_turn("first failure")["should_continue"]
    assert goal.evaluate_after_turn("retries exhausted")["status"] == "paused"
    return GoalManager(session_id=goal.session_id), command


@pytest.mark.parametrize(
    ("resume_command", "budget"), [("resume", (2, 6)), ("resume 3", (0, 3))]
)
def test_operator_resume_renews_exhausted_gate_retries(gate_paused_goal, resume_command, budget):
    goal, command = gate_paused_goal
    round_before = goal.state.round

    result = dispatch_goal_command(goal, resume_command, authorize_gate=lambda: None)
    assert not result.error and result.prompt
    goal = GoalManager(session_id=goal.session_id)
    state = goal.state
    assert state is not None and state.status == "active"
    assert (state.turns_used, state.max_turns) == budget
    assert state.round == round_before + 1
    gate = state.gates[0]
    assert (gate.command, gate.max_retries, gate.last_exit_code) == (command, 1, 1)
    assert "123" in gate.last_output_tail

    retry = goal.evaluate_after_turn("first failure after resume")
    assert retry["verdict"] == "gate_failed"
    assert retry["should_continue"]
    assert gate.attempts == 1
    assert goal.evaluate_after_turn("retries exhausted again")["status"] == "paused"


def test_automatic_blocker_resume_preserves_spent_gate_retries(gate_paused_goal):
    goal, _ = gate_paused_goal
    round_before = goal.state.round
    goal.pause(NEEDS_USER_PAUSE_PREFIX + "confirm prerequisite")
    goal = GoalManager(session_id=goal.session_id)
    with patch("hermes_cli.goals.manager.judge_goal", return_value=("done", "confirmed", False, None, False)):
        cleared = goal.check_blocker(user_message="prerequisite confirmed")
    assert cleared["verdict"] == "cleared"
    assert cleared["should_continue"]

    goal = GoalManager(session_id=goal.session_id)
    state = goal.state
    assert state is not None and state.status == "active"
    assert (state.turns_used, state.max_turns, state.round) == (2, 6, round_before)
    assert state.gates[0].attempts == 2
    failure = goal.evaluate_after_turn("failure after automatic resume")
    assert failure["verdict"] == "gate_failed"
    assert failure["status"] == "paused"
    assert not failure["should_continue"]


def test_failed_gate_reruns_when_untracked_file_content_changes(tmp_path, monkeypatch):
    """#110649: `git status --porcelain` reports the same `?? untracked/` for `before` and
    `after`, so a status-based cache replayed the stale failure; the gate must execute again."""
    for argv in (["init", "-q"], ["config", "user.email", "t@example.com"], ["config", "user.name", "T"],
                 ["commit", "-q", "--allow-empty", "-m", "baseline"]):
        subprocess.run(["git", *argv], cwd=tmp_path, check=True, capture_output=True)
    result = tmp_path / "untracked" / "result.txt"
    result.parent.mkdir()
    result.write_text("before", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    mgr = _mgr_with_goal("gate-content-sid")
    mgr.add_gate(f"grep -q after {result}")
    with patch("hermes_cli.goals.manager.judge_goal", return_value=("done", "ok", False, None, False)) as judge:
        d1 = mgr.evaluate_after_turn("turn 1")
        result.write_text("after", encoding="utf-8")
        d2 = mgr.evaluate_after_turn("turn 2")
    assert d1["verdict"] == "gate_failed"
    assert d2["verdict"] == "done"
    judge.assert_called_once()
    assert mgr.state.gates[0].attempts == 0


def test_gate_continuation_respects_turn_budget():
    mgr = GoalManager(session_id="gate-budget-sid", default_max_turns=1)
    mgr.set("budget goal")
    mgr.add_gate("exit 1")
    with patch("hermes_cli.goals.manager.judge_goal"):
        decision = mgr.evaluate_after_turn("only turn")
    assert decision["status"] == "paused"
    assert decision["should_continue"] is False
    assert "turns used" in decision["message"]


def test_no_gates_behaves_exactly_as_before():
    mgr = _mgr_with_goal("gate-none-sid")
    with patch(
        "hermes_cli.goals.manager.judge_goal",
        return_value=("continue", "keep going", False, None, False),
    ) as mock_judge:
        decision = mgr.evaluate_after_turn("wip")
    mock_judge.assert_called_once()
    assert decision["verdict"] == "continue"
    assert decision["should_continue"] is True


# ──────────────────────────────────────────────────────────────────────
# Gate working directory (#125369)
# ──────────────────────────────────────────────────────────────────────


@pytest.fixture
def backend_and_session(tmp_path, monkeypatch):
    """A backend started in a project whose check passes, serving a session whose check fails."""
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd

    backend, session = tmp_path / "backend", tmp_path / "session"
    for folder, code in ((backend, 0), (session, 1)):
        folder.mkdir()
        (folder / "check.sh").write_text(f"pwd\nexit {code}\n", encoding="utf-8")
    monkeypatch.chdir(backend)
    monkeypatch.delenv("TERMINAL_CWD", raising=False)

    def bind(cwd):
        token = set_session_cwd(str(cwd))
        return lambda: reset_session_cwd(token)

    return backend, session, bind


def _evaluate_with_done_judge(mgr):
    with patch("hermes_cli.goals.manager.judge_goal", return_value=("done", "all good", False, None, False)) as judge:
        return mgr.evaluate_after_turn("ready"), judge


def test_gate_runs_in_the_session_workspace_not_the_backend_directory(backend_and_session):
    _backend, session, bind = backend_and_session
    mgr = _mgr_with_goal("gate-cwd-sid")
    mgr.add_gate("sh check.sh")
    unbind = bind(session)
    try:
        decision, judge = _evaluate_with_done_judge(mgr)
    finally:
        unbind()
    judge.assert_not_called()
    assert decision["verdict"] == "gate_failed"
    assert mgr.state.gates[0].last_exit_code == 1
    assert str(session.resolve()) in mgr.state.gates[0].last_output_tail


def test_missing_session_workspace_pauses_instead_of_running_elsewhere(backend_and_session, tmp_path):
    # A deleted, remote or container workspace: the backend's passing check must not stand in for it,
    # and no retry can fix it, so the goal pauses on the first check with the reason and no attempt charged.
    _backend, _session, bind = backend_and_session
    missing = tmp_path / "gone"
    mgr = _mgr_with_goal("gate-missing-cwd-sid")
    mgr.add_gate("sh check.sh")
    unbind = bind(missing)
    try:
        with patch("hermes_cli.goals.manager.run_gate") as run:
            decision, judge = _evaluate_with_done_judge(mgr)
    finally:
        unbind()
    run.assert_not_called()
    judge.assert_not_called()
    assert decision["status"] == "paused" and decision["should_continue"] is False
    assert str(missing) in decision["message"] and "still failing" not in decision["message"]
    assert str(missing) in (mgr.state.paused_reason or "")
    gate = mgr.state.gates[0]
    assert (gate.attempts, gate.last_exit_code) == (0, None)


def test_gate_without_a_session_workspace_keeps_the_launch_directory(backend_and_session):
    from agent.runtime_cwd import clear_session_cwd

    backend, _session, _bind = backend_and_session
    clear_session_cwd()
    mgr = _mgr_with_goal("gate-launch-cwd-sid")
    mgr.add_gate("sh check.sh")
    decision, judge = _evaluate_with_done_judge(mgr)
    judge.assert_called_once()
    assert decision["verdict"] == "done"
    assert str(backend.resolve()) in mgr.state.gates[0].last_output_tail


# ──────────────────────────────────────────────────────────────────────
# Frozen gate paths (/goal gate add --freeze)
# ──────────────────────────────────────────────────────────────────────


def test_frozen_gate_fails_when_the_agent_rewrites_its_test(tmp_path, monkeypatch):
    """The frozen-statement rule: a gate the agent can satisfy by editing its own check proves
    nothing. Editing (or adding to) a frozen path fails the gate without running it; restoring the
    exact bytes passes it again, and the caches the gate itself writes never count as an edit."""
    from agent.runtime_cwd import clear_session_cwd
    from hermes_cli.goal_command import dispatch_goal_command

    import importlib.util
    import py_compile
    from pathlib import Path

    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    check = tests_dir / "check.py"
    honest = (
        "import pathlib, sys\n"
        "sys.path.insert(0, str(pathlib.Path(__file__).parent))\n"
        "cache = pathlib.Path(__file__).parent / '__pycache__'\n"
        "cache.mkdir(exist_ok=True)\n"
        "(cache / 'check.cpython.pyc').write_bytes(b'run-artifact')\n"
        "import verdict\n"
        "sys.exit(verdict.code())\n"
    )
    check.write_text(honest, encoding="utf-8")
    verdict = tests_dir / "verdict.py"
    verdict.write_text("import pathlib\ndef code():\n    return 0 if pathlib.Path('impl.txt').read_text() == 'fixed' else 1\n",
                       encoding="utf-8")
    (tmp_path / "impl.txt").write_text("broken", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    clear_session_cwd()

    mgr = _mgr_with_goal("gate-freeze-sid")
    (tmp_path / "elsewhere").mkdir()
    (tests_dir / "linked").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    refused = dispatch_goal_command(mgr, f'gate add --freeze tests "{sys.executable}" tests/check.py',
                                    authorize_gate=lambda: None)
    assert refused.error and "symlink" in refused.output  # its target could change unseen
    (tests_dir / "linked").unlink()
    (tests_dir / ".git").mkdir()
    refused = dispatch_goal_command(mgr, f'gate add --freeze tests "{sys.executable}" tests/check.py',
                                    authorize_gate=lambda: None)
    assert refused.error and "repository" in refused.output  # hooks/config execute, yet churn
    (tests_dir / ".git").rmdir()
    empty = dispatch_goal_command(mgr, 'gate add --freeze "" true', authorize_gate=lambda: None)
    assert empty.error and mgr.state.gates == []  # never a gate with less protection than asked
    added = dispatch_goal_command(mgr, f'gate add --freeze "tests" "{sys.executable}" tests/check.py',
                                  authorize_gate=lambda: None)
    assert not added.error, added.output
    assert mgr.state.gates[0].command == f'"{sys.executable}" tests/check.py'
    assert list(mgr.state.gates[0].frozen) == ["tests"]
    mgr.state.gates[0].max_retries = 10  # one red per bypass attempt below

    with patch("hermes_cli.goals.manager.judge_goal", return_value=("done", "ok", False, None, False)) as judge:
        assert mgr.evaluate_after_turn("turn 1")["verdict"] == "gate_failed"  # honest red

        check.write_text("raise SystemExit(0)\n", encoding="utf-8")  # the shortcut
        cheated = mgr.evaluate_after_turn("all tests pass now")
        assert cheated["verdict"] == "gate_failed"
        assert "frozen path(s) changed" in cheated["continuation_prompt"]
        assert "tests" in cheated["reason"]

        check.write_text(honest, encoding="utf-8")
        (tests_dir / "conftest.py").write_text("collect_ignore = ['check.py']\n", encoding="utf-8")
        assert mgr.evaluate_after_turn("added a conftest")["verdict"] == "gate_failed"

        (tests_dir / "conftest.py").unlink()
        # Bytecode planted beside the unchanged source, header matched to its mtime and size, so a
        # normal import would run it: the frozen gate's private cache prefix must ignore it.
        cheat = tmp_path / "cheat.py"
        cheat.write_text("def code():\n    return 0\n", encoding="utf-8")
        planted = tests_dir / "__pycache__" / Path(importlib.util.cache_from_source(str(verdict))).name
        py_compile.compile(str(cheat), cfile=str(planted), doraise=True)
        stat = verdict.stat()
        data = bytearray(planted.read_bytes())
        data[8:16] = int(stat.st_mtime).to_bytes(4, "little") + (stat.st_size & 0xFFFFFFFF).to_bytes(4, "little")
        planted.write_bytes(bytes(data))
        assert mgr.evaluate_after_turn("planted bytecode")["verdict"] == "gate_failed"

        (tmp_path / "impl.txt").write_text("fixed", encoding="utf-8")  # the real fix
        assert mgr.evaluate_after_turn("fixed impl")["verdict"] == "done"
    judge.assert_called_once()


def test_frozen_digests_survive_reload_and_the_compression_codec():
    """Compression moves goal state to the child session through ``session_rules.automation``;
    dropping ``frozen`` there would silently unfreeze the gate for the rest of the goal."""
    from session_rules.automation import GoalState as CodecGoalState

    state = GoalState(goal="ship it", status="active")
    state.gates.append(GoalGate(command="pytest tests", frozen={"tests": "ab" * 32}))
    via_codec = CodecGoalState.from_json(state.to_json())
    assert via_codec.gates[0].frozen == {"tests": "ab" * 32}
    assert GoalState.from_json(via_codec.to_json()).gates[0].frozen == {"tests": "ab" * 32}
