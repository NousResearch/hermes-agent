"""Tests for hermes_cli/goals.py — persistent cross-turn goals."""

from __future__ import annotations

import json
import time
from unittest.mock import patch, MagicMock

import pytest
from tests.fixtures.storage_holder import raw_holder


# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so state_meta writes don't clobber the real one."""
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    # Bust the goal-module's DB cache for each test so it re-resolves HERMES_HOME.
    from hermes_cli.goals import manager as goals
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


# ──────────────────────────────────────────────────────────────────────
# _parse_judge_response
# ──────────────────────────────────────────────────────────────────────


class TestParseJudgeResponse:
    def test_clean_json_done(self):
        from hermes_cli.goals.manager import _parse_judge_response

        verdict, reason, _pf, wait = _parse_judge_response('{"done": true, "reason": "all good"}')
        assert verdict == "done"
        assert reason == "all good"
        assert wait is None




    def test_wait_verdict_with_pid(self):
        """The judge never parks the goal on a process (pid or registry session): continue."""
        from hermes_cli.goals.manager import _parse_judge_response

        for raw in ('{"verdict": "wait", "wait_on_pid": 4242, "reason": "CI running"}',
                    '{"verdict": "wait", "wait_on_session": "proc_1", "reason": "CI running"}'):
            v, reason, pf, wait = _parse_judge_response(raw)
            assert v == "continue"
            assert pf is False
            assert wait is None
            assert reason.startswith("CI running")




# ──────────────────────────────────────────────────────────────────────
# judge_goal — fail-open semantics
# ──────────────────────────────────────────────────────────────────────


class TestJudgeGoal:


    def test_api_error_continues(self):
        """Judge exception → fail-open continue (don't wedge progress on judge bugs)."""
        from hermes_cli.goals import manager as goals
        with patch(
            "agent.auxiliary_client.call_llm",
            side_effect=RuntimeError("boom"),
        ):
            verdict, reason, _, _wd, _tf = goals.judge_goal("goal", "response")
        assert verdict == "continue"
        assert "judge error" in reason.lower()

    def test_judge_says_done(self):
        from hermes_cli.goals import manager as goals
        with patch(
            "agent.auxiliary_client.call_llm",
            return_value=MagicMock(
                choices=[MagicMock(message=MagicMock(content='{"done": true, "reason": "achieved"}'))]
            ),
        ):
            verdict, reason, _, _wd, _tf = goals.judge_goal("goal", "agent response")
        assert verdict == "done"
        assert reason == "achieved"



# ──────────────────────────────────────────────────────────────────────
# GoalManager lifecycle + persistence
# ──────────────────────────────────────────────────────────────────────


class TestGoalManager:

    def test_set_then_status(self, hermes_home):
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id="test-sid-2", default_max_turns=5)
        state = mgr.set("port the thing")
        assert state.goal == "port the thing"
        assert state.status == "active"
        assert state.max_turns == 5
        assert state.turns_used == 0
        assert mgr.is_active()
        assert "active" in mgr.status_line().lower()
        assert "port the thing" in mgr.status_line()








    def test_continuation_prompt_shape(self, hermes_home):
        """The continuation prompt must include the goal text verbatim —
        and must be safe to inject as a user-role message (prompt-cache
        invariants: no system-prompt mutation)."""
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id="cont-sid")
        mgr.set("port goal command to hermes")
        prompt = mgr.next_continuation_prompt()
        assert prompt is not None
        assert "port goal command to hermes" in prompt
        assert prompt.strip()  # non-empty


# ──────────────────────────────────────────────────────────────────────
# Smoke: CommandDef is wired
# ──────────────────────────────────────────────────────────────────────






# ──────────────────────────────────────────────────────────────────────
# Auto-pause on consecutive judge parse failures
# ──────────────────────────────────────────────────────────────────────


class TestJudgeParseFailureAutoPause:
    """Regression: weak judge models (e.g. deepseek-v4-flash) that return
    empty strings or non-JSON prose must auto-pause the loop after N turns
    instead of burning the whole turn budget."""




    def test_api_error_does_not_count_as_parse_failure(self):
        """Transient network/API errors must not trip the auto-pause guard."""
        from hermes_cli.goals import manager as goals
        with patch(
            "agent.auxiliary_client.call_llm",
            side_effect=RuntimeError("connection reset"),
        ):
            verdict, _, parse_failed, _wd, transport_failed = goals.judge_goal(
                "goal", "response"
            )
        assert verdict == "continue"
        assert parse_failed is False
        assert transport_failed is True


    def test_auto_pause_after_three_consecutive_parse_failures(self, hermes_home):
        """N=3 consecutive parse failures → auto-pause with config pointer."""
        from hermes_cli.goals import manager as goals
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id="parse-fail-sid-1", default_max_turns=20)
        mgr.set("do a thing")

        with patch.object(
            goals, "judge_goal", return_value=("continue", "judge returned empty response", True, None, False)
        ):
            d1 = mgr.evaluate_after_turn("step 1")
            assert d1["should_continue"] is True
            assert mgr.state.consecutive_parse_failures == 1

            d2 = mgr.evaluate_after_turn("step 2")
            assert d2["should_continue"] is True
            assert mgr.state.consecutive_parse_failures == 2

            d3 = mgr.evaluate_after_turn("step 3")
            assert d3["should_continue"] is False
            assert d3["status"] == "paused"
            assert mgr.state.consecutive_parse_failures == 3





# ──────────────────────────────────────────────────────────────────────
# /subgoal — user-added criteria
# ──────────────────────────────────────────────────────────────────────


class TestGoalStateSubgoalsBackcompat:
    def test_old_state_meta_row_loads_without_subgoals(self):
        """A goal serialized BEFORE the subgoals field existed must
        round-trip with an empty list, not crash."""
        from hermes_cli.goals import GoalState

        legacy = json.dumps({
            "goal": "do a thing",
            "status": "active",
            "turns_used": 2,
            "max_turns": 20,
            "created_at": 1.0,
            "last_turn_at": 2.0,
            "consecutive_parse_failures": 0,
        })
        state = GoalState.from_json(legacy)
        assert state.goal == "do a thing"
        assert state.subgoals == []


class TestMigrateGoalToSession:
    """migrate_goal_to_session carries a /goal from a parent session to its
    compression continuation child (#33618). load_goal does a flat
    per-session lookup with no lineage walk, so without migration an active
    goal silently dies when compression rotates session_id."""

    def test_migrates_active_goal_to_child(self, hermes_home):
        from hermes_cli.goals import save_goal, load_goal, migrate_goal_to_session, GoalState
        save_goal("parent-sid", GoalState(goal="ship the feature"))
        assert migrate_goal_to_session("parent-sid", "child-sid", reason="compression") is True
        child = load_goal("child-sid")
        assert child is not None and child.goal == "ship the feature"
        # Parent row archived (cleared) so only the child is active.
        parent = load_goal("parent-sid")
        assert parent is not None and parent.status == "cleared"


    def test_does_not_clobber_existing_child_goal(self, hermes_home):
        from hermes_cli.goals import save_goal, load_goal, migrate_goal_to_session, GoalState
        save_goal("p3", GoalState(goal="parent goal"))
        save_goal("c3", GoalState(goal="child already has one"))
        assert migrate_goal_to_session("p3", "c3") is False
        assert load_goal("c3").goal == "child already has one"


class TestSessionDbCacheAfterProfileDelete:
    """``hermes profile delete`` force-closes every registry handle under the profile home
    (``close_all_under``) and rmtrees it; recreating the same name in the long-lived dashboard
    process must not keep persisting goals into the torn-down handle."""

    def test_delete_then_recreate_gets_a_live_store(self, hermes_home):
        import shutil

        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        from persistence_assembly import close_stores_under
        from hermes_cli.goals.manager import GoalState, _get_session_db, load_goal, save_goal

        profile = hermes_home / "profiles" / "p1"
        profile.mkdir(parents=True)
        token = set_hermes_home_override(profile)
        try:
            save_goal("s1", GoalState(goal="before delete"))
            stale = raw_holder(_get_session_db())
            assert close_stores_under(profile) == 1
            shutil.rmtree(profile)
            profile.mkdir(parents=True)

            save_goal("s2", GoalState(goal="after recreate"))

            assert raw_holder(_get_session_db()) is not stale
            assert (profile / "state.db").exists()
            assert load_goal("s2").goal == "after recreate"
        finally:
            reset_hermes_home_override(token)
            close_stores_under(profile)


class TestGoalManagerSubgoals:
    def test_add_subgoal(self, hermes_home):
        from hermes_cli.goals import GoalManager
        mgr = GoalManager(session_id="sub-add")
        mgr.set("main goal")
        text = mgr.add_subgoal("  use bullet points  ")
        assert text == "use bullet points"
        assert mgr.state.subgoals == ["use bullet points"]


    def test_remove_subgoal_out_of_range(self, hermes_home):
        import pytest
        from hermes_cli.goals import GoalManager
        mgr = GoalManager(session_id="sub-oob")
        mgr.set("g")
        mgr.add_subgoal("only")
        with pytest.raises(IndexError):
            mgr.remove_subgoal(5)
        with pytest.raises(IndexError):
            mgr.remove_subgoal(0)


class TestJudgeGoalWithSubgoals:
    def test_judge_uses_subgoals_template_when_provided(self, hermes_home):
        """judge_goal switches templates when subgoals is non-empty.

        We don't actually call the model — we patch the aux client to
        capture the prompt that would be sent.
        """
        from unittest.mock import patch
        from hermes_cli.goals import manager as goals
        captured = {}

        class _FakeMsg:
            content = '{"done": true, "reason": "all done"}'
        class _FakeChoice:
            message = _FakeMsg()
        class _FakeResp:
            choices = [_FakeChoice()]
        def _fake_call_llm(**kwargs):
            captured.update(kwargs)
            return _FakeResp()

        with patch("agent.auxiliary_client.call_llm", side_effect=_fake_call_llm):
            verdict, _reason, _parse_failed, _wd, _tf = goals.judge_goal(
                "ship the feature",
                "ok shipped",
                subgoals=["write tests", "update docs"],
            )

        # The aux client was called with a prompt that includes the subgoals.
        sent_messages = captured.get("messages") or []
        user_msg = next((m["content"] for m in sent_messages if m["role"] == "user"), "")
        assert "Additional criteria" in user_msg
        assert "1. write tests" in user_msg
        assert "2. update docs" in user_msg
        assert verdict == "done"

    def test_judge_uses_original_template_when_no_subgoals(self, hermes_home):
        from unittest.mock import patch
        from hermes_cli.goals import manager as goals
        captured = {}

        class _FakeMsg:
            content = '{"done": true, "reason": "ok"}'
        class _FakeChoice:
            message = _FakeMsg()
        class _FakeResp:
            choices = [_FakeChoice()]
        def _fake_call_llm(**kwargs):
            captured.update(kwargs)
            return _FakeResp()

        with patch("agent.auxiliary_client.call_llm", side_effect=_fake_call_llm):
            goals.judge_goal("ship it", "done", subgoals=None)

        sent_messages = captured.get("messages") or []
        user_msg = next((m["content"] for m in sent_messages if m["role"] == "user"), "")
        assert "Additional criteria" not in user_msg
        assert "ship it" in user_msg




# ──────────────────────────────────────────────────────────────────────
# Wait barrier — parking the goal loop on a background process
# ──────────────────────────────────────────────────────────────────────


class TestWaitBarrier:
    """The /goal wait barrier parks the loop on a live PID and resumes when
    the process exits, without burning turns or calling the judge."""

    @staticmethod
    def _spawn_sleeper():
        """Start a short-lived child process; return its Popen handle."""
        import subprocess
        import sys
        return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])

    @staticmethod
    def _dead_pid():
        """A PID that is essentially guaranteed not to be running."""
        return 2_000_000_000


    def test_parked_on_live_pid_does_not_continue_or_judge(self, hermes_home):
        from hermes_cli.goals import manager as goals
        from hermes_cli.goals import GoalManager

        proc = self._spawn_sleeper()
        try:
            mgr = GoalManager(session_id="wb-live")
            mgr.set("ship it", max_turns=5)
            mgr.wait_on(proc.pid, reason="CI green")
            assert mgr.is_waiting() is True

            # The judge must NOT be called while parked, and no turn is burned.
            judge = MagicMock(return_value=("continue", "x", False, None, False))
            with patch.object(goals, "judge_goal", judge):
                decision = mgr.evaluate_after_turn("still waiting on CI")

            judge.assert_not_called()
            assert decision["verdict"] == "waiting"
            assert decision["should_continue"] is False
            assert decision["continuation_prompt"] is None
            assert mgr.state.turns_used == 0  # no turn consumed while parked
            assert "CI green" in decision["message"]
            assert mgr.state.status == "active"  # still active, just parked
        finally:
            proc.terminate()
            proc.wait(timeout=10)

    def test_wait_on_rejects_a_pid_not_alive_on_this_host(self, hermes_home, monkeypatch):
        """Regression for #110826: do not persist a barrier for remote/dead PIDs."""
        from hermes_cli.goals import manager as goals
        from hermes_cli.goals import GoalManager

        monkeypatch.setattr(goals, "_pid_alive", lambda pid: False)
        mgr = GoalManager(session_id="wb-dead")
        mgr.set("ship it")

        with pytest.raises(ValueError, match="not alive on this host"):
            mgr.wait_on(4242, reason="remote CI")

        assert mgr.state.waiting_on_pid is None


    def test_stop_waiting_clears_barrier(self, hermes_home):
        from hermes_cli.goals import GoalManager

        proc = self._spawn_sleeper()
        try:
            mgr = GoalManager(session_id="wb-stop")
            mgr.set("g")
            mgr.wait_on(proc.pid)
            assert mgr.is_waiting() is True
            assert mgr.stop_waiting() is True
            assert mgr.state.waiting_on_pid is None
            assert mgr.is_waiting() is False
            assert mgr.stop_waiting() is False  # idempotent
        finally:
            proc.terminate()
            proc.wait(timeout=10)

    def test_barrier_on_a_process_that_never_exits_expires(self, hermes_home):
        """A poller that outlives the work parked one run for 3h22m; a live barrier ages out."""
        from hermes_cli.goals import manager as goals
        from hermes_cli.goals import GoalManager

        proc = self._spawn_sleeper()
        try:
            mgr = GoalManager(session_id="wb-expire")
            mgr.set("g")
            mgr.wait_on(proc.pid, reason="poller")
            assert mgr.is_waiting() is True
            mgr.state.waiting_since = time.time() - goals._MAX_BARRIER_WAIT_S - 1
            mgr._save()
            assert mgr.is_waiting() is False
            assert mgr.state.waiting_on_pid is None
        finally:
            proc.terminate()
            proc.wait(timeout=10)


class TestGatherBackgroundProcessesOwnership:
    def test_only_the_owning_sessions_processes_are_seen(self, monkeypatch):
        """The registry task_id collapses to one container key for every agent in the process, so a
        fan-out parent's judge must filter by owner; otherwise a grandchild's poller parks the goal."""
        from hermes_cli.goals import manager as goals
        class _Reg:
            def list_sessions(self, task_id=None, session_key=None):
                return [
                    {"session_id": "proc_mine", "status": "running", "owner_task_id": "root-sid", "task_id": "default"},
                    {"session_id": "proc_child", "status": "running", "owner_task_id": "sa-1-abc", "task_id": "default"},
                    {"session_id": "proc_done", "status": "exited", "owner_task_id": "root-sid", "task_id": "default"},
                ]

        import terminal_backends.process_registry as pr
        monkeypatch.setattr(pr, "process_registry", _Reg())
        assert [p["session_id"] for p in goals.gather_background_processes()] == ["proc_mine", "proc_child"]
        assert [p["session_id"] for p in goals.gather_background_processes(owner_task_id="root-sid")] == ["proc_mine"]



# ──────────────────────────────────────────────────────────────────────
# Judge-driven auto-wait — the judge parks the loop on its own
# ──────────────────────────────────────────────────────────────────────


class TestJudgeDrivenWait:
    """The judge returns a `wait` verdict (given live background-process
    context) and the loop parks automatically — no manual /goal wait."""

    @staticmethod
    def _spawn_sleeper():
        import subprocess, sys
        return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])

    def test_judge_wait_on_dead_pid_continues_instead_of_parking(self, hermes_home):
        """#110826: a judge ``wait_on_pid`` naming a pid this host cannot observe (remote, or
        already exited) must not park — the barrier would lift and re-park every turn."""
        from hermes_cli.goals import manager as goals
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id="jw-dead-pid", default_max_turns=10)
        mgr.set("ship the PR")
        with patch.object(goals, "_pid_alive", return_value=False), patch.object(
            goals, "judge_goal",
            return_value=("wait", "remote job still running", False, {"pid": 4242}, False),
        ):
            decision = mgr.evaluate_after_turn("Started the job over ssh (pid 4242).")
        assert decision["verdict"] == "continue"
        assert decision["should_continue"] is True
        assert mgr.state.waiting_on_pid is None
        assert mgr.is_waiting() is False

    def test_judge_wait_on_pid_dying_between_check_and_park_continues(self, hermes_home):
        """The pid may exit between the judge path's liveness probe and ``wait_on``'s own
        re-check; that race must land on the same continue decision, not raise out of
        ``evaluate_after_turn`` (callers swallow the error and the continuation is lost)."""
        from hermes_cli.goals import manager as goals
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id="jw-toctou-pid", default_max_turns=10)
        mgr.set("ship the PR")
        with patch.object(goals, "_pid_alive", return_value=True), patch.object(
            GoalManager, "wait_on", side_effect=ValueError("pid is not alive on this host"),
        ), patch.object(
            goals, "judge_goal",
            return_value=("wait", "job still running", False, {"pid": 4242}, False),
        ):
            decision = mgr.evaluate_after_turn("Started the job (pid 4242).")
        assert decision["verdict"] == "continue"
        assert decision["should_continue"] is True
        assert mgr.state.waiting_on_pid is None
        assert mgr.is_waiting() is False

    def test_judge_wait_pid_parks_loop(self, hermes_home):
        """Background processes never park /goal implicitly; only an explicit wait_on does."""
        from hermes_cli.goals import manager as goals
        from hermes_cli.goals import GoalManager

        proc = self._spawn_sleeper()
        try:
            mgr = GoalManager(session_id="jw-pid", default_max_turns=10)
            mgr.set("ship the PR")
            bg = [{"pid": proc.pid, "command": "wait_for_pr_green.sh", "status": "running", "uptime_seconds": 12}]
            # A live process plus a judge naming it is NOT a wait: the loop continues.
            with patch.object(
                goals, "judge_goal",
                return_value=("wait", "CI watcher still running", False, {"pid": proc.pid}, False),
            ):
                decision = mgr.evaluate_after_turn("Pushed the PR, watching CI.", background_processes=bg)
            assert decision["verdict"] == "continue"
            assert decision["should_continue"] is True
            assert mgr.state.waiting_on_pid is None

            # The user's explicit /goal wait <pid> still parks.
            mgr.wait_on(proc.pid, reason="user asked to wait for CI")
            assert decision["continuation_prompt"]
            assert mgr.state.waiting_on_pid == proc.pid
            assert mgr.is_waiting() is True

            # Next turn while still parked: judge must NOT be called again.
            judge = MagicMock()
            with patch.object(goals, "judge_goal", judge):
                d2 = mgr.evaluate_after_turn("still going")
            judge.assert_not_called()
            assert d2["verdict"] == "waiting"
            assert d2["should_continue"] is False
        finally:
            proc.terminate()
            proc.wait(timeout=10)


    def test_time_barrier_clears_after_deadline(self, hermes_home):
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id="jw-deadline")
        mgr.set("g")
        mgr.wait_for_seconds(120, reason="backoff")
        assert mgr.is_waiting() is True
        # Force the deadline into the past → barrier auto-clears.
        mgr.state.waiting_until = time.time() - 1
        assert mgr.is_waiting() is False
        assert mgr.state.waiting_until == 0.0

    def test_continue_verdict_still_continues_with_background(self, hermes_home):
        """A running process present but judge says continue → normal loop."""
        from hermes_cli.goals import manager as goals
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id="jw-cont", default_max_turns=10)
        mgr.set("do work")
        with patch.object(
            goals, "judge_goal",
            return_value=("continue", "more to do", False, None, False),
        ):
            decision = mgr.evaluate_after_turn(
                "made progress",
                background_processes=[{"pid": 999999, "command": "x", "status": "running"}],
            )
        assert decision["verdict"] == "continue"
        assert decision["should_continue"] is True
        assert mgr.state.waiting_on_pid is None


# ──────────────────────────────────────────────────────────────────────
# Session/trigger barrier — wait on a process's OWN trigger, not just exit
# ──────────────────────────────────────────────────────────────────────


class TestSessionTriggerBarrier:
    """The session barrier (wait_on_session) releases when a process's own
    trigger fires — a watch_patterns match mid-run (process may never exit)
    OR exit — not only on PID exit. CI-safe: uses synthetic registry session
    objects, no real child processes."""

    @staticmethod
    def _inject(sid, *, watch_patterns=None, exited=False):
        import time as _t
        from terminal_backends.process_registry import process_registry, ProcessSession
        s = ProcessSession(id=sid, command="watcher.sh", task_id="t",
                           session_key="", cwd="/tmp", started_at=_t.time())
        if watch_patterns:
            s.watch_patterns = list(watch_patterns)
        s.exited = exited
        if exited:
            process_registry._finished[sid] = s
        else:
            process_registry._running[sid] = s
        return s, process_registry


    def test_registry_releases_on_watch_match_while_alive(self, hermes_home):
        s, reg = self._inject("proc_t2", watch_patterns=["READY"])
        assert reg.is_session_waiting("proc_t2") is True
        s._watch_hits = 1  # what _check_watch_patterns sets on a match
        # Released even though the process is STILL running (never exited).
        assert s.exited is False
        assert reg.is_session_waiting("proc_t2") is False


    def test_wait_on_session_validation(self, hermes_home):
        from hermes_cli.goals import GoalManager
        mgr = GoalManager(session_id="st-val")
        # No active goal → RuntimeError
        try:
            mgr.wait_on_session("proc_x")
            assert False, "expected RuntimeError"
        except RuntimeError:
            pass
        mgr.set("g")
        try:
            mgr.wait_on_session("")
            assert False, "expected ValueError"
        except ValueError:
            pass




# ──────────────────────────────────────────────────────────────────────
# Completion contract (Codex-inspired structured goals)
# ──────────────────────────────────────────────────────────────────────


class TestParseContract:


    def test_inline_fields_parsed(self):
        from hermes_cli.goals import parse_contract

        text = (
            "Migrate auth to JWT\n"
            "verify: the auth test suite passes\n"
            "constraints: keep the /login response shape unchanged\n"
            "boundaries: only touch services/auth and its tests\n"
            "stop when: a schema change needs product sign-off"
        )
        headline, contract = parse_contract(text)
        assert headline == "Migrate auth to JWT"
        assert contract.verification == "the auth test suite passes"
        assert contract.constraints == "keep the /login response shape unchanged"
        assert contract.boundaries == "only touch services/auth and its tests"
        assert contract.stop_when == "a schema change needs product sign-off"
        assert not contract.is_empty()

    def test_alias_variants(self):
        from hermes_cli.goals import parse_contract

        _, c = parse_contract("Goal\nverified by: tests green\npreserve: public API")
        assert c.verification == "tests green"
        assert c.constraints == "public API"


class TestGoalContractSerialization:
    def test_roundtrip_with_contract(self):
        from hermes_cli.goals import GoalState, GoalContract

        state = GoalState(
            goal="ship it",
            contract=GoalContract(
                verification="pytest passes",
                constraints="don't break the API",
            ),
        )
        restored = GoalState.from_json(state.to_json())
        assert restored.goal == "ship it"
        assert restored.contract.verification == "pytest passes"
        assert restored.contract.constraints == "don't break the API"
        assert restored.has_contract()

    def test_old_row_without_contract_loads_clean(self):
        # A state_meta row written before this feature has no "contract" key.
        from hermes_cli.goals import GoalState

        legacy = '{"goal": "old goal", "status": "active", "turns_used": 2}'
        state = GoalState.from_json(legacy)
        assert state.goal == "old goal"
        assert state.turns_used == 2
        assert state.contract.is_empty()
        assert not state.has_contract()

    def test_render_block_omits_empty_fields(self):
        from hermes_cli.goals import GoalContract

        block = GoalContract(outcome="X", verification="Y").render_block()
        assert "Outcome: X" in block
        assert "Verification: Y" in block
        assert "Constraints" not in block


class TestGoalManagerContract:



    def test_set_contract_after_the_fact(self, hermes_home):
        from hermes_cli.goals import GoalManager, GoalContract

        mgr = GoalManager(session_id="c-after")
        mgr.set("ship it")
        assert not mgr.has_contract()
        mgr.set_contract(GoalContract(verification="x"))
        assert mgr.has_contract()
        # Survives reload.
        from hermes_cli.goals import GoalManager as GM2
        assert GM2(session_id="c-after").has_contract()

    def test_persistence_roundtrip(self, hermes_home):
        from hermes_cli.goals import GoalManager, GoalContract

        GoalManager(session_id="c-persist").set(
            "ship it", contract=GoalContract(outcome="O", verification="V")
        )
        reloaded = GoalManager(session_id="c-persist")
        assert reloaded.state.contract.outcome == "O"
        assert reloaded.state.contract.verification == "V"


class TestJudgeWithContract:
    def _fake_call_llm(self, captured, content='{"done": false, "reason": "more"}'):
        """judge_goal routes through call_llm (#35566) — capture its kwargs."""
        class _FakeMsg:
            pass
        _FakeMsg.content = content
        class _FakeChoice:
            message = _FakeMsg()
        class _FakeResp:
            choices = [_FakeChoice()]

        def _fake(**kwargs):
            captured.update(kwargs)
            return _FakeResp()
        return _fake

    def test_judge_uses_contract_template(self, hermes_home):
        from unittest.mock import patch
        from hermes_cli.goals import manager as goals
        from hermes_cli.goals import GoalContract

        captured = {}
        with patch("agent.auxiliary_client.call_llm",
                   side_effect=self._fake_call_llm(captured)):
            goals.judge_goal(
                "ship it", "I think it's done",
                contract=GoalContract(verification="pytest -q passes"),
            )
        user_msg = next(
            (m["content"] for m in (captured.get("messages") or []) if m["role"] == "user"), ""
        )
        assert "completion contract" in user_msg.lower()
        assert "pytest -q passes" in user_msg


class TestDraftContract:
    def test_draft_parses_json(self, hermes_home):
        from unittest.mock import patch
        from hermes_cli.goals import manager as goals
        class _FakeMsg:
            content = (
                '{"outcome": "auth on JWT", "verification": "auth suite green", '
                '"constraints": "no API change", "boundaries": "services/auth", '
                '"stop_when": "schema change needed"}'
            )
        class _FakeChoice:
            message = _FakeMsg()
        class _FakeResp:
            choices = [_FakeChoice()]
        with patch("agent.auxiliary_client.call_llm",
                   return_value=_FakeResp()):
            contract = goals.draft_contract("Migrate auth to JWT")
        assert contract is not None
        assert contract.outcome == "auth on JWT"
        assert contract.verification == "auth suite green"
        assert not contract.is_empty()


    def test_draft_returns_none_when_no_client(self, hermes_home):
        from unittest.mock import patch
        from hermes_cli.goals import manager as goals
        with patch("agent.auxiliary_client.call_llm",
                   side_effect=RuntimeError("No LLM provider configured")):
            assert goals.draft_contract("anything") is None


# ──────────────────────────────────────────────────────────────────────
# Compose: completion contract + wait barrier in one judge call
# ──────────────────────────────────────────────────────────────────────


class TestContractAndBackgroundCompose:
    """A contract goal reaches the judge with its contract block, and no background-process
    context or process-wait branch: processes are never a /goal input."""

    def _capture_call_llm(self, captured, content='{"verdict": "wait", "wait_on_pid": 4242, "reason": "CI still running"}'):
        """judge_goal routes through call_llm (#35566) — capture its kwargs."""
        class _FakeMsg:
            pass
        _FakeMsg.content = content
        class _FakeChoice:
            message = _FakeMsg()
        class _FakeResp:
            choices = [_FakeChoice()]

        def _fake(**kwargs):
            captured.update(kwargs)
            return _FakeResp()
        return _fake

    def test_judge_prompt_carries_contract_and_background(self, hermes_home):
        from unittest.mock import patch
        from hermes_cli.goals import manager as goals
        from hermes_cli.goals import GoalContract

        captured = {}
        with patch("agent.auxiliary_client.call_llm",
                   side_effect=self._capture_call_llm(captured)):
            verdict, _reason, _parse_failed, wait_directive, _tf = goals.judge_goal(
                "ship the PR",
                "I pushed and started the CI watcher; waiting on it now.",
                contract=GoalContract(verification="PR CI goes green"),
            )
        messages = captured.get("messages") or []
        user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
        assert "completion contract" in user_msg.lower()
        assert "PR CI goes green" in user_msg
        everything = " ".join(str(m["content"]) for m in messages)
        assert "wait_on_pid" not in everything and "wait_on_session" not in everything
        # A process wait the judge invents anyway is refused.
        assert verdict == "continue" and wait_directive is None


class TestBlockedVerdict:
    """#100954: a genuinely unachievable goal must be refused, not completed."""

    def test_parse_judge_response_accepts_blocked(self):
        from hermes_cli.goals.manager import _parse_judge_response

        verdict, reason, parse_failed, _wd = _parse_judge_response(
            '{"verdict": "blocked", "reason": "the repo was deleted"}'
        )
        assert verdict == "blocked"
        assert reason == "the repo was deleted"
        assert parse_failed is False

    def test_blocked_verdict_pauses_goal_instead_of_done(self, hermes_home):
        from unittest.mock import patch
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id="blocked-sid")
        mgr.set("delete a repository that does not exist")
        with patch(
            "hermes_cli.goals.manager.judge_goal",
            return_value=("blocked", "the repo does not exist", False, None, False),
        ):
            decision = mgr.evaluate_after_turn(
                "The repo cannot be deleted: it does not exist."
            )

        assert decision["verdict"] == "blocked"
        assert decision["status"] == "paused"
        assert decision["should_continue"] is False
        assert "unachievable" in decision["message"].lower()
        assert mgr.state is not None
        assert mgr.state.status == "paused"
        assert "unachievable" in (mgr.state.paused_reason or "").lower()

    def test_needs_user_pause_resumes_once_a_reply_clears_the_blocker(self, hermes_home):
        """A goal paused because it needs the user re-checks its blocker on each reply and resumes by
        itself (budget kept) once a check finds it cleared; an unachievable pause never re-checks."""
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id="needs-user-sid")
        mgr.set("drive the three chat apps over VNC")
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("needs_user", "sign in over VNC first", False, None, False)):
            mgr.evaluate_after_turn("I need you to sign in to ChatGPT over VNC first.")
        assert mgr.state.status == "paused"
        assert "waiting on you" in mgr.status_line()

        replies = [("continue", "the user has not signed in yet"), ("done", "the user says they signed in")]
        with patch("hermes_cli.goals.manager.judge_goal", side_effect=[(v, r, False, None, False) for v, r in replies]):
            first = GoalManager(session_id="needs-user-sid").evaluate_after_turn("Okay, waiting for you.")
            mgr = GoalManager(session_id="needs-user-sid")   # a restart between replies keeps the count
            second = mgr.evaluate_after_turn("Thanks, I'll continue now that you're signed in.")
        assert first["should_continue"] is False and first["message"] == ""
        assert second["should_continue"] is True and second["continuation_prompt"]
        assert second["message"] == "▶ Blocker cleared, resuming the goal."
        assert mgr.state.status == "active" and mgr.state.turns_used == 1

        blocked = GoalManager(session_id="unachievable-sid")
        blocked.set("delete a repository that does not exist")
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("blocked", "the repo does not exist", False, None, False)):
            blocked.evaluate_after_turn("The repo cannot be deleted: it does not exist.")
        with patch("hermes_cli.goals.manager.judge_goal") as judge:
            decision = blocked.evaluate_after_turn("Please try again.")
        judge.assert_not_called()
        assert decision["should_continue"] is False and blocked.state.status == "paused"

    @staticmethod
    def _paused_on_user(sid):
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id=sid)
        mgr.set("drive the three chat apps over VNC")
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("needs_user", "sign in to ChatGPT over VNC", False, None, False)):
            mgr.evaluate_after_turn("I need you to sign in to ChatGPT over VNC first.")
        return mgr

    def test_idle_verify_turn_resumes_the_goal_when_it_reports_the_blocker_cleared(self, hermes_home):
        """Where idle re-checks exist (classic CLI) they are real checks: a short goal turn that
        verifies the blocker, judged from its report. A reply's miss there costs no check."""
        mgr = self._paused_on_user("verify-sid")
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("continue", "not signed in yet", False, None, False)):
            mgr.evaluate_after_turn("Okay, waiting.", count_reply_misses=False)
        assert mgr.state.blocker_checks == 0

        mgr.state.next_blocker_check_at = 1.0          # the first re-check delay has passed
        start = mgr.start_blocker_verify()
        assert start["should_continue"] is True
        assert "sign in to ChatGPT over VNC" in start["continuation_prompt"]
        assert "Take no other action" in start["continuation_prompt"]
        assert not mgr.blocker_check_due()             # one verify turn at a time

        with patch("hermes_cli.goals.manager.judge_goal", return_value=("done", "the sign-in succeeds", False, None, False)) as judge:
            decision = mgr.evaluate_after_turn("I checked: the ChatGPT sign-in succeeds now.", count_reply_misses=False)
        assert "the ChatGPT sign-in succeeds now" in judge.call_args.args[1]
        assert decision["should_continue"] is True and decision["message"] == "▶ Blocker cleared, resuming the goal."
        assert mgr.state.status == "active" and mgr.state.turns_used == 2   # the verify turn spent budget

    def test_three_failed_idle_verify_turns_hold_the_goal(self, hermes_home):
        """Automatic checks are bounded: the third failed verify turn turns the pause into a plain hold
        (no further verify turn, status names /goal resume), and the count survives a restart."""
        from hermes_cli.goals import GoalManager

        mgr = self._paused_on_user("held-sid")
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("continue", "still signed out", False, None, False)) as judge:
            for _ in range(3):
                mgr = GoalManager(session_id="held-sid")
                mgr.state.next_blocker_check_at = 1.0
                assert mgr.start_blocker_verify()["should_continue"] is True
                decision = mgr.evaluate_after_turn("I checked: still signed out.", count_reply_misses=False)
        assert judge.call_count == 3
        assert "holds until /goal resume" in decision["message"]
        mgr.state.next_blocker_check_at = 1.0
        assert mgr.start_blocker_verify()["should_continue"] is False
        assert mgr.state.status == "paused" and mgr.state.turns_used == 4
        line = GoalManager(session_id="held-sid").status_line()
        assert "/goal resume to continue" in line and "waiting on you" not in line

    def test_a_verify_turn_that_never_reports_is_a_failed_check_and_the_next_is_scheduled(self, hermes_home):
        """A failed or interrupted verify turn (or one a restart lost) must not wedge the checks: the
        surface's abandon, or the turn's deadline passing, counts one failed check and re-arms the next."""
        from hermes_cli.goals.manager import GoalManager

        mgr = self._paused_on_user("lost-verify-sid")
        mgr.state.next_blocker_check_at = 1.0
        assert mgr.start_blocker_verify()["should_continue"] is True
        mgr.abandon_blocker_verify()                     # the CLI saw the verify turn fail
        mgr = GoalManager(session_id="lost-verify-sid")
        assert mgr.state.blocker_checks == 1 and not mgr.state.blocker_verify_pending
        assert mgr.state.next_blocker_check_at > 0 and mgr.awaiting_user()

        mgr.state.next_blocker_check_at = 1.0
        assert mgr.start_blocker_verify()["should_continue"] is True
        mgr = GoalManager(session_id="lost-verify-sid")  # restart: the verify turn never reported
        mgr.state.next_blocker_check_at = 1.0           # ... and its deadline passed
        with patch("hermes_cli.goals.manager.judge_goal") as judge:
            missed = mgr.start_blocker_verify()
        judge.assert_not_called()
        assert missed["should_continue"] is False
        mgr = GoalManager(session_id="lost-verify-sid")
        assert mgr.state.blocker_checks == 2 and mgr.state.next_blocker_check_at > time.time()

    def test_a_cleared_verify_turn_on_the_last_turn_of_budget_does_not_overrun_it(self, hermes_home):
        from hermes_cli.goals.manager import GoalManager

        mgr = GoalManager(session_id="budget-verify-sid")
        mgr.set("drive the three chat apps over VNC", max_turns=2)
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("needs_user", "sign in", False, None, False)):
            mgr.evaluate_after_turn("Please sign in over VNC.")
        mgr.state.next_blocker_check_at = 1.0
        assert mgr.start_blocker_verify()["should_continue"] is True       # turn 2 of 2
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("done", "signed in", False, None, False)):
            decision = mgr.evaluate_after_turn("I checked: the sign-in succeeds.", count_reply_misses=False)
        assert decision["should_continue"] is False and not decision["continuation_prompt"]
        assert mgr.state.status == "paused" and mgr.state.turns_used == 2

    @pytest.mark.parametrize("other_writer", ["pause", "clear", "replace"])
    def test_a_blocker_check_never_overwrites_a_goal_changed_while_it_ran(self, hermes_home, other_writer):
        """Another viewer pausing, clearing or replacing the goal while the check's judge waits wins: the
        stale result is not saved and no continuation is queued."""
        from hermes_cli.goals.manager import GoalManager, load_goal

        mgr = self._paused_on_user("stale-check-sid")

        def judge_while_another_viewer_acts(*_a, **_k):
            other = GoalManager(session_id="stale-check-sid")
            {"pause": lambda: other.pause(reason="user-paused"), "clear": other.clear,
             "replace": lambda: other.set("a different goal")}[other_writer]()
            return ("done", "signed in", False, None, False)

        with patch("hermes_cli.goals.manager.judge_goal", side_effect=judge_while_another_viewer_acts):
            decision = mgr.evaluate_after_turn("I signed in.")
        assert decision["should_continue"] is False and not decision["continuation_prompt"]
        stored = load_goal("stale-check-sid")
        expected = {"pause": ("paused", "user-paused"), "clear": ("cleared", stored.goal),
                    "replace": ("active", "a different goal")}[other_writer]
        assert (stored.status, stored.paused_reason if other_writer == "pause" else stored.goal) == expected

    @pytest.mark.parametrize(("parse_failed", "transport_failed", "reason"), [
        (False, True, "judge error: TimeoutError"),
        (True, False, "judge returned empty response"),
        (True, False, "judge reply was not JSON: 'oops'"),
    ])
    def test_a_judge_failure_is_not_counted_as_a_blocker_miss(self, hermes_home, parse_failed, transport_failed, reason):
        """Regression for #171756: a judge that did not answer must not turn three replies into a hold."""
        from hermes_cli.goals import GoalManager

        sid = f"judge-fail-{parse_failed}-{transport_failed}"
        mgr = self._paused_on_user(sid)
        with patch("hermes_cli.goals.manager.judge_goal",
                   return_value=("continue", reason, parse_failed, None, transport_failed)):
            decisions = [mgr.evaluate_after_turn("Done, I approved it.") for _ in range(3)]
        assert all(d["should_continue"] is False for d in decisions)
        assert all("did not count" in d["message"] for d in decisions)
        stored = GoalManager(session_id=sid).state
        assert stored.status == "paused" and mgr.awaiting_user()
        assert stored.blocker_checks == 0 and stored.next_blocker_check_at > 0

    def test_a_verify_turn_judge_failure_is_not_counted_as_a_miss(self, hermes_home):
        from hermes_cli.goals import GoalManager

        mgr = self._paused_on_user("verify-judge-fail-sid")
        mgr.state.next_blocker_check_at = 1.0
        assert mgr.start_blocker_verify()["should_continue"] is True
        with patch("hermes_cli.goals.manager.judge_goal",
                   return_value=("continue", "judge error: TimeoutError", False, None, True)):
            decision = mgr.evaluate_after_turn("I checked: still not signed in.")
        assert decision["should_continue"] is False and "did not count" in decision["message"]
        assert mgr.state.blocker_checks == 0 and not mgr.state.blocker_verify_pending
        assert mgr.state.turns_used == 2 and mgr.awaiting_user()
        assert GoalManager(session_id="verify-judge-fail-sid").state.blocker_checks == 0

    def test_auxiliary_client_import_failure_is_a_transport_failure(self, hermes_home):
        import sys
        from hermes_cli.goals import manager as goals

        with patch.dict(sys.modules, {"agent.auxiliary_client": None}):
            verdict, _reason, parse_failed, _wait, transport_failed = goals.judge_goal("goal", "response")
        assert (verdict, parse_failed, transport_failed) == ("continue", False, True)

    def test_three_real_blocker_misses_still_hold_the_goal(self, hermes_home):
        """Control for #171756: genuine not-cleared verdicts still count and hold after three."""
        from hermes_cli.goals import GoalManager

        sid = "hold-control-sid"
        mgr = self._paused_on_user(sid)
        with patch("hermes_cli.goals.manager.judge_goal",
                   return_value=("continue", "the user has not answered yet", False, None, False)) as judge:
            first = mgr.evaluate_after_turn("Still waiting for you.")
            second = mgr.evaluate_after_turn("Still waiting for you.")
            third = mgr.evaluate_after_turn("Still waiting for you.")
        assert judge.call_count == 3
        assert first["should_continue"] is False and second["should_continue"] is False
        assert mgr.state.blocker_checks == 3 and not mgr.awaiting_user()
        assert "still blocked after 3 checks" in (mgr.state.paused_reason or "")
        assert "holds until /goal resume" in third["message"]
        with patch("hermes_cli.goals.manager.judge_goal") as judge:
            again = GoalManager(session_id=sid).evaluate_after_turn("I did it now.")
        judge.assert_not_called()
        assert again["status"] == "paused" and again["should_continue"] is False

    def test_real_continue_still_continues_an_active_goal(self, hermes_home):
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id="real-continue-sid")
        mgr.set("ship the fix")
        with patch("hermes_cli.goals.manager.judge_goal",
                   return_value=("continue", "tests still failing", False, None, False)):
            decision = mgr.evaluate_after_turn("Halfway there.")
        assert decision["should_continue"] is True and decision["verdict"] == "continue"
        assert mgr.state.status == "active" and mgr.state.turns_used == 1

    def test_approval_tap_is_evidence_for_the_blocker_check(self, hermes_home):
        """Regression for #171756: an approval tap settles the wait without a user message, yet the
        blocker judge must see it and the strict goal prompt must not reject a plain approval."""
        from approval import context as approval_context
        from approval.human_input_hooks import human_input_request
        from hermes_cli.goals import GoalManager

        sid = "approval-evidence-sid"
        mgr = self._paused_on_user(sid)
        tokens = approval_context.set_current_observability_context(session_id=sid)
        try:
            with human_input_request("approval", prompt="deploy --prod", session_key="telegram:42") as human:
                human.outcome = "once"
        finally:
            approval_context.reset_current_observability_context(tokens)
        seen = {}

        def judge(goal, evidence, **kwargs):
            seen.update(goal=goal, evidence=evidence, **kwargs)
            return ("done", "the user approved the deploy", False, None, False)

        with patch("hermes_cli.goals.manager.judge_goal", side_effect=judge):
            decision = mgr.evaluate_after_turn("The deploy was approved and finished.")
        assert "User approved an action" in seen["evidence"]
        assert "deploy --prod" in seen["evidence"]
        assert seen["blocker_check"] is True
        assert decision["verdict"] == "cleared" and decision["should_continue"] is True
        assert mgr.state.status == "active"

    def test_approval_evidence_survives_a_judge_failure_then_clears(self, hermes_home):
        from approval import context as approval_context
        from approval.human_input_hooks import human_input_request
        from hermes_cli.goals import GoalManager

        sid = "approval-survives-failure-sid"
        mgr = self._paused_on_user(sid)
        tokens = approval_context.set_current_observability_context(session_id=sid)
        try:
            with human_input_request("approval", prompt="deploy --prod", session_key="telegram:42") as human:
                human.outcome = "session"
        finally:
            approval_context.reset_current_observability_context(tokens)
        with patch("hermes_cli.goals.manager.judge_goal",
                   return_value=("continue", "judge error: TimeoutError", False, None, True)):
            failed = mgr.evaluate_after_turn("Deploy approved.")
        assert failed["should_continue"] is False and mgr.state.blocker_checks == 0
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("done", "approved", False, None, False)) as judge:
            cleared = mgr.evaluate_after_turn("Deploy approved.")
        assert "User approved an action" in judge.call_args.args[1]
        assert cleared["should_continue"] is True and mgr.state.status == "active"

    def test_resume_resets_judge_failure_streaks(self, hermes_home):
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id="resume-streaks-sid")
        mgr.set("ship it")
        with patch("hermes_cli.goals.manager.judge_goal",
                   return_value=("continue", "judge error: TimeoutError", False, None, True)):
            mgr.evaluate_after_turn("working")
        assert mgr.state.consecutive_transport_failures == 1
        mgr.state.consecutive_parse_failures = 2
        mgr.pause(reason="judge API unreachable")
        mgr.resume()
        assert mgr.state.consecutive_transport_failures == 0
        assert mgr.state.consecutive_parse_failures == 0

    def test_judge_goal_uses_the_blocker_prompt_for_blocker_checks(self, hermes_home):
        from hermes_cli.goals import manager as goals

        captured = {}

        def fake_llm(**kwargs):
            captured.update(kwargs)
            return MagicMock(choices=[MagicMock(message=MagicMock(
                content='{"verdict": "done", "reason": "approved"}'))])

        with patch("agent.auxiliary_client.call_llm", side_effect=fake_llm):
            verdict, reason, parse_failed, wait_directive, transport_failed = goals.judge_goal(
                "question", "User approved the deploy.", blocker_check=True)
        assert captured["messages"][0]["content"] == goals.BLOCKER_JUDGE_SYSTEM_PROMPT
        assert goals.BLOCKER_JUDGE_SYSTEM_PROMPT != goals.JUDGE_SYSTEM_PROMPT
        assert "User approved the deploy." in captured["messages"][1]["content"]
        assert (verdict, reason, parse_failed, wait_directive, transport_failed) == (
            "done", "approved", False, None, False)

    def test_approval_before_the_pause_is_not_blocker_evidence(self, hermes_home):
        from approval import context as approval_context
        from approval.human_input_hooks import human_input_request

        sid = "stale-approval-sid"
        tokens = approval_context.set_current_observability_context(session_id=sid)
        try:
            with human_input_request("approval", prompt="older command", session_key="telegram:42") as human:
                human.outcome = "once"
        finally:
            approval_context.reset_current_observability_context(tokens)
        mgr = self._paused_on_user(sid)
        with patch("hermes_cli.goals.manager.judge_goal",
                   return_value=("continue", "not cleared", False, None, False)) as judge:
            mgr.evaluate_after_turn("Not yet.")
        assert "older command" not in judge.call_args.args[1]

    def test_judge_paused_goal_status_says_how_to_resume_before_the_reason(self, hermes_home):
        """A judge pause holds until /goal resume (a later user message never re-judges a paused
        goal), so the persistent status line must name the command — ahead of the judge's reason,
        which runs long and is the part a width-truncated dock row cuts off."""
        from hermes_cli.goals import GoalManager

        mgr = GoalManager(session_id="blocked-status-sid")
        mgr.set("drive the three chat apps over VNC")
        long_reason = "The agent can't continue until the user signs into ChatGPT over VNC. " * 4
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("blocked", long_reason, False, None, False)):
            mgr.evaluate_after_turn("I need you to sign in first.")
        # The user's next turn does not resume or re-judge it.
        with patch("hermes_cli.goals.manager.judge_goal") as judge:
            mgr.evaluate_after_turn("Signed in, all good now.")
        judge.assert_not_called()
        assert mgr.state is not None and mgr.state.status == "paused"

        line = mgr.status_line()
        assert "/goal resume" in line
        assert line.index("/goal resume") < line.index(long_reason.strip()[:30])


def test_goal_session_db_is_the_registry_shared_handle(hermes_home):
    """GoalManager must borrow the process-wide registry store for ``state.db`` rather than
    opening its own: a second writer per profile carries its own token-writer thread and
    close-time checkpoint beside the gateway's handle (the #90837 corruption shape)."""
    from hermes_cli.goals import manager as goals
    from persistence.sqlite import _registry as registry

    db = goals._get_session_db()
    assert db is not None
    try:
        assert any(shared is raw_holder(db) for shared in registry.live_shared_session_dbs())
        assert goals._get_session_db() is db
    finally:
        goals._DB_CACHE.clear()
        db.close()


def test_judged_save_loses_to_a_goal_replaced_after_its_identity_read(hermes_home, monkeypatch):
    """A ``/goal <new>`` committed between the judge's identity read and its write keeps its row:
    the judged save is one compare-and-set, so the stale verdict writes nothing and is superseded."""
    from hermes_cli.goals import manager as goals
    from persistence.sqlite.housekeeping.state_meta import SQLiteStateMetaRepository

    sid = "judge-write-race"
    mgr = goals.GoalManager(session_id=sid)
    mgr.set("old objective")
    armed = []
    real_get = SQLiteStateMetaRepository.get

    def get(self, key):
        raw = real_get(self, key)
        if armed:  # the guard just read the old row: the replacement commits before the verdict write
            armed.clear()
            goals.GoalManager(session_id=sid).set("new objective")
        return raw

    def judge(*_args, **_kwargs):
        armed.append(True)
        return "done", "old goal finished", False, None, False

    monkeypatch.setattr(SQLiteStateMetaRepository, "get", get)
    monkeypatch.setattr(goals, "judge_goal", judge)
    with mgr.unless_replaced():
        mgr.evaluate_after_turn("finished the old work")
    stored = goals.load_goal(sid)
    assert (stored.goal, stored.status, stored.turns_used, mgr.superseded) == ("new objective", "active", 0, True)
