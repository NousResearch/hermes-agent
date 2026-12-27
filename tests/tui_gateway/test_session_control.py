"""Behavioral contract tests for Desktop session-control JSON-RPC methods."""

from __future__ import annotations

import importlib
import json
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture()
def hermes_home(tmp_path, monkeypatch):
    """Give the persisted control managers an isolated database for every test."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.goals import manager as goals
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


@pytest.fixture()
def server(hermes_home, monkeypatch):
    with patch.dict(
        "sys.modules",
        {
            "hermes_cli.env_loader": MagicMock(),
            "hermes_cli.banner": MagicMock(),
        },
    ):
        mod = importlib.import_module("tui_gateway.server")
    monkeypatch.setattr(mod, "_hermes_home", hermes_home)
    monkeypatch.setattr(mod, "_cfg_cache", None)
    monkeypatch.setattr(mod, "_cfg_sig", None)
    monkeypatch.setattr(mod, "_cfg_path", None)
    yield mod
    mod._sessions.clear()
    __import__("tui_gateway.server_requests", fromlist=["x"]).reset_for_tests()


@pytest.fixture()
def session(server):
    sid = f"sid-control-{uuid.uuid4().hex}"
    key = f"control-{uuid.uuid4().hex}"
    entry = {
        "session_key": key,
        "history": [],
        "history_lock": threading.Lock(),
        "history_version": 0,
        "running": False,
        "attached_images": [],
        "cols": 120,
        "agent": None,
        "created_at": time.time(),
    }
    server._sessions[sid] = entry
    yield sid, key, entry
    from hermes_cli.goals import GoalManager
    from hermes_cli.heartbeat import HeartbeatManager
    from hermes_cli.loops import LoopManager

    GoalManager(key).clear()
    LoopManager(key).clear()
    HeartbeatManager(key).clear()


def _call(server, method, *, rid=91, **params):
    return server._methods[method](rid, params)


def _control(server, sid):
    return _call(server, "session.control.read", session_id=sid)["result"]["control"]


def _error(response):
    assert "error" in response
    return response["error"]


def _observe_dispatch(server, monkeypatch):
    calls = []
    original = server._methods["command.dispatch"]

    def observe(rid, params):
        calls.append((rid, dict(params)))
        return original(rid, params)

    monkeypatch.setitem(server._methods, "command.dispatch", observe)
    return calls


def _forbid_dispatch(server, monkeypatch):
    def forbidden(_rid, _params):
        raise AssertionError("manager-only action must not call command.dispatch")

    monkeypatch.setitem(server._methods, "command.dispatch", forbidden)


def _save_goal(key, **overrides):
    from hermes_cli.goals import GoalState, save_goal

    fields = {
        "goal": "Finish the desktop control card",
        "status": "active",
        "turns_used": 3,
        "max_turns": 12,
        "created_at": 100.0,
        "last_turn_at": 200.0,
    }
    fields.update(overrides)
    state = GoalState(**fields)
    save_goal(key, state)
    return state


def _save_loop(key, **overrides):
    from hermes_cli.loops import LoopState, save_loop

    fields = {
        "prompt": "Check the deployment",
        "status": "active",
        "mode": "interval",
        "interval_seconds": 300,
        "current_delay": 300,
        "created_at": 100.0,
        "next_due_at": 400.0,
    }
    fields.update(overrides)
    state = LoopState(**fields)
    save_loop(key, state)
    return state


def _save_heartbeat(key, **overrides):
    from hermes_cli.heartbeat import HeartbeatState, save_heartbeat

    fields = {
        "prompt": "Check the deployment",
        "interval_seconds": 600,
        "status": "active",
        "created_at": 100.0,
        "last_fired_at": 150.0,
        "fire_count": 2,
    }
    fields.update(overrides)
    state = HeartbeatState(**fields)
    save_heartbeat(key, state)
    return state


class TestStructuredRead:
    def test_methods_are_registered_and_empty_snapshot_is_stable(self, server, session):
        sid, _, _ = session
        first = _control(server, sid)
        second = _control(server, sid)
        assert first == second
        assert first == {
            "goal": None,
            "loop": None,
            "heartbeat": None,
            "revision": "",
            "updated_at": 0,
        }

    def test_goal_contract_subgoals_and_gates_are_structured_and_sanitized(self, server, session):
        from hermes_cli.goals import GoalContract, GoalGate

        sid, key, _ = session
        contract = GoalContract(outcome="Card is correct", verification="Run focused tests")
        _save_goal(
            key,
            contract=contract,
            subgoals=["Keep command routing narrow", "Document event hydration seam"],
            gates=[GoalGate(
                command="scripts/run_tests.sh tests/tui_gateway/test_session_control.py",
                timeout_seconds=90,
                max_retries=2,
                attempts=1,
                last_exit_code=1,
                last_output_tail="private output must stay private",
            )],
        )

        goal = _control(server, sid)["goal"]
        assert goal["title"] == "Finish the desktop control card"
        assert goal["contract"] == contract.to_dict()
        assert goal["subgoals"] == ["Keep command routing narrow", "Document event hydration seam"]
        assert goal["gates"] == [{
            "command": "scripts/run_tests.sh tests/tui_gateway/test_session_control.py",
            "timeout_seconds": 90,
            "max_retries": 2,
            "attempts": 1,
            "last_exit_code": 1,
        }]
        serialized = json.dumps(goal)
        for forbidden in (
            "last_output_tail", "private output",
            "route", "session_id", "credential", "api_key",
        ):
            assert forbidden not in serialized

    @pytest.mark.parametrize(
        ("kind", "setup"),
        [
            ("goal", lambda key: _save_goal(key)),
            ("loop", lambda key: _save_loop(key)),
            ("heartbeat", lambda key: _save_heartbeat(key)),
        ],
    )
    def test_revision_is_stable_then_changes_for_each_visible_control(self, server, session, kind, setup):
        sid, key, _ = session
        setup(key)
        before = _control(server, sid)
        assert isinstance(before["revision"], str) and before["revision"]
        assert before == _control(server, sid)

        if kind == "goal":
            _save_goal(key, goal="A visible replacement goal")
        elif kind == "loop":
            _save_loop(key, prompt="A visibly changed loop prompt")
        else:
            _save_heartbeat(key, prompt="A visibly changed heartbeat prompt")

        assert _control(server, sid)["revision"] != before["revision"]

class TestDispatcherBackedMutations:
    def test_a_goal_waiting_on_the_user_reads_with_a_verdict_every_desktop_accepts(self, server, session):
        """Desktop's snapshot parser rejects an unknown ``last_verdict`` and with it the whole update; a
        needs-user pause goes out as a block, its waiting-on-you state in ``paused_reason``."""
        from hermes_cli.goals import GoalManager

        sid, key, _ = session
        mgr = GoalManager(key)
        mgr.set("drive the chat apps over VNC")
        with patch("hermes_cli.goals.manager.judge_goal", return_value=("needs_user", "sign in over VNC", False, None, False)):
            mgr.evaluate_after_turn("Please sign in over VNC first.")

        goal = _control(server, sid)["goal"]
        assert goal["last_verdict"] in {"blocked", "continue", "done", "skipped", "wait"}  # Desktop's GOAL_VERDICTS
        assert goal["status"] == "paused" and goal["paused_reason"].startswith("waiting on you: ")

    def test_goal_pause_resume_clear_mutate_real_persisted_state(self, server, session):
        sid, key, _ = session
        _save_goal(key, status="active", turns_used=8)

        paused = _call(server, "session.control", session_id=sid, action="goal.pause")
        assert paused["result"]["control"]["goal"]["status"] == "paused"

        resumed = _call(server, "session.control", session_id=sid, action="goal.resume")
        assert resumed["result"]["dispatch"]["type"] == "send"
        assert resumed["result"]["dispatch"]["message"]
        assert resumed["result"]["dispatch"]["notice"]
        assert resumed["result"]["dispatch"]["display"] == "/goal resume"
        assert resumed["result"]["control"]["goal"]["status"] == "active"

        cleared = _call(server, "session.control", session_id=sid, action="goal.clear")
        assert cleared["result"]["control"]["goal"] is None

    def test_local_resume_follows_only_the_same_goal_and_round(self, server, session):
        from hermes_cli.goals import GoalManager

        sid, key, entry = session
        manager = GoalManager(key)
        manager.set("before")
        manager.pause()
        reply = _call(server, "session.control", session_id=sid, action="goal.resume")["result"]
        original, token = reply["dispatch"]["message"], reply["goal_resume"]
        manager.refresh()
        manager.edit("edited", expected_title="before")
        assert server._resolved_resume_text(entry, original, token) == manager.next_continuation_prompt()
        assert server._resolved_resume_text(entry, original + " mine", token) == original + " mine"
        other = GoalManager("other")
        other.set("unrelated")
        assert server._resolved_resume_text({"session_key": "other"}, original, token) is None
        assert server._resolved_resume_text({"session_key": "other"}, original, None) == original
        manager.resume()
        assert server._resolved_resume_text(entry, original, token) is None

    @pytest.mark.parametrize("action", ["pause", "clear", "done", "resume"])
    def test_stale_local_resume_settles_without_a_turn(self, server, session, action):
        from hermes_cli.goals import GoalManager
        from hermes_cli.goal_command import resume_token

        sid, key, entry = session
        manager = GoalManager(key)
        manager.set("before")
        manager.resume()
        original = manager.next_continuation_prompt()
        token = resume_token(manager.state, original)
        if action == "done":
            manager.mark_done("finished")
        else:
            getattr(manager, action)()
        assert server._resolved_resume_text(entry, original + " mine", token) == original + " mine"
        assert server._resolved_resume_text(entry, "mine " + original, token) == "mine " + original
        assert server._resolved_resume_text(entry, "@file:notes\n\n" + original, token) == "@file:notes"
        assert server._resolved_resume_text(entry, original, token, media=True) == "What's in this attachment?"
        reply = _call(server, "prompt.submit", session_id=sid, text=original, goal_resume=token)
        assert reply["result"] == {"status": "cancelled"}
        assert not entry.get("running")

    def test_edit_changes_only_goal_text_and_next_prompt(self, server, session):
        from hermes_cli.goals import GoalManager

        sid, key, _ = session
        original = _save_goal(key, subgoals=["Keep this criterion"])
        text = "Check the deployment\nReport any failures"
        args = {"text": text, "expected_title": original.goal}
        edited = _call(server, "session.control", session_id=sid, action="goal.edit", args=args)
        assert edited["result"]["dispatch"]["type"] == "exec"
        assert edited["result"]["control"]["goal"]["title"] == text
        assert _error(_call(server, "session.control", session_id=sid, action="goal.edit", args=args))["code"] == 4004
        manager = GoalManager(key)
        from gateway.run_goals import goal_round_key
        original.edited_round_key = goal_round_key(original)
        original.goal = text
        assert manager.state == original
        assert text in manager.next_continuation_prompt()
        manager.pause()
        args = {"text": "Paused revision", "expected_title": text}
        paused = _call(server, "session.control", session_id=sid, action="goal.edit", args=args)
        assert paused["result"]["control"]["goal"]["status"] == "paused"
        GoalManager(key).mark_done("finished")
        args["expected_title"] = args["text"]
        assert _error(_call(server, "session.control", session_id=sid, action="goal.edit", args=args))["code"] == 4004

    @pytest.mark.platforms("posix")
    def test_edit_during_gate_keeps_diagnostics_and_continues_once(self, server, session, tmp_path):
        import shlex
        import sys
        from hermes_cli.goals import GoalManager

        _, key, entry = session
        manager = GoalManager(key)
        manager.set("original")
        # Another writer changes the objective while this real gate is running.
        script = tmp_path / "concurrent_edit.py"
        script.write_text(
            f"import sys; sys.path[:0] = {sys.path!r}\n"
            "from hermes_cli.goals import GoalManager\n"
            f"GoalManager({key!r}).edit('revised', expected_title='original')\n"
            "print('missing row')\nraise SystemExit(1)\n", encoding="utf-8")
        manager.add_gate(shlex.join([sys.executable, str(script)]))
        prompt = server._goal_followup_after_turn("edit", entry, {"completed": True}, "complete", "work")
        assert prompt and "Goal: revised" in prompt and "missing row" in prompt
        assert GoalManager(key).state.turns_used == 1

    def test_loop_pause_resume_stop_mutate_real_persisted_state(self, server, session):
        sid, key, _ = session
        _save_loop(key)

        paused = _call(server, "session.control", session_id=sid, action="loop.pause")
        assert paused["result"]["control"]["loop"]["status"] == "paused"

        resumed = _call(server, "session.control", session_id=sid, action="loop.resume")
        assert resumed["result"]["control"]["loop"]["status"] == "active"

        stopped = _call(server, "session.control", session_id=sid, action="loop.stop")
        assert stopped["result"]["control"]["loop"] is None


class TestManagerOnlyMutations:
    def test_subgoal_add_remove_clear_are_real_one_based_mutations_without_dispatch(self, server, session, monkeypatch):
        from hermes_cli.goals import load_goal

        sid, key, _ = session
        _save_goal(key, subgoals=["First criterion"])
        _forbid_dispatch(server, monkeypatch)

        added = _call(server, "session.control", session_id=sid, action="subgoal.add", args={"text": "Second criterion"})
        assert "error" not in added
        assert load_goal(key).subgoals == ["First criterion", "Second criterion"]

        removed = _call(server, "session.control", session_id=sid, action="subgoal.remove", args={"index": 1})
        assert "error" not in removed
        assert load_goal(key).subgoals == ["Second criterion"]

        cleared = _call(server, "session.control", session_id=sid, action="subgoal.clear")
        assert "error" not in cleared
        assert load_goal(key).subgoals == []

    def test_subgoal_add_refuses_a_goal_replaced_since_the_dialog_opened(self, server, session, monkeypatch):
        """A card's Add criterion names the goal it was opened against; a replaced goal gets nothing."""
        from hermes_cli.goals import load_goal

        sid, key, _ = session
        _save_goal(key, goal="Replacement goal", subgoals=["Kept"])
        _forbid_dispatch(server, monkeypatch)

        stale = {"text": "For the old goal", "expected_title": "Finish the desktop control card"}
        assert "error" in _call(server, "session.control", session_id=sid, action="subgoal.add", args=stale)
        assert load_goal(key).subgoals == ["Kept"]

        current = {"text": "For this goal", "expected_title": "Replacement goal"}
        assert "error" not in _call(server, "session.control", session_id=sid, action="subgoal.add", args=current)
        assert load_goal(key).subgoals == ["Kept", "For this goal"]

    def test_goal_round_refuses_a_same_title_replacement_and_older_clients_still_work(self, server, session, monkeypatch):
        """``expected_created_at`` tells a same-text replacement apart; clients without it are unchanged."""
        from hermes_cli.goals import load_goal

        sid, key, _ = session
        _save_goal(key, goal="Ship it", subgoals=[])
        _forbid_dispatch(server, monkeypatch)
        created = load_goal(key).created_at

        stale = {"text": "late", "expected_title": "Ship it", "expected_created_at": created - 1}
        assert "error" in _call(server, "session.control", session_id=sid, action="subgoal.add", args=stale)
        assert "error" in _call(server, "session.control", session_id=sid, action="goal.edit",
                                args={**stale, "text": "Ship it again"})
        assert load_goal(key).subgoals == [] and load_goal(key).goal == "Ship it"

        # Through real dispatch (contract admission included), not only the handler table.
        def wire(action, args):
            frame = {"jsonrpc": "2.0", "id": 7, "method": "session.control",
                     "params": {"session_id": sid, "action": action, "args": args}}
            return server.dispatch(frame)

        same = {"text": "now", "expected_title": "Ship it", "expected_created_at": created}
        assert "error" not in wire("subgoal.add", same)
        assert "error" not in wire("goal.edit", {**same, "text": "Ship it"})
        assert wire("subgoal.add", {**same, "expected_created_by": 1})["error"]["code"] == 4000
        older = {"text": "older client", "expected_title": "Ship it"}
        assert "error" not in _call(server, "session.control", session_id=sid, action="subgoal.add", args=older)
        assert load_goal(key).subgoals == ["now", "older client"] and load_goal(key).created_at == created

    def test_subgoal_requires_a_goal_and_valid_arguments_without_dispatch(self, server, session, monkeypatch):
        sid, key, _ = session
        _forbid_dispatch(server, monkeypatch)
        assert _error(_call(server, "session.control", session_id=sid, action="subgoal.add", args={"text": "criterion"}))["code"] == 4004

        _save_goal(key, subgoals=["Only criterion"])
        for args in (
            {"text": "   "},
            {"index": "1"},
            {"index": 1.5},
            {"index": True},
            {"index": 0},
            {"index": 2},
        ):
            action = "subgoal.add" if "text" in args else "subgoal.remove"
            assert _error(_call(server, "session.control", session_id=sid, action=action, args=args))["code"] == 4004

    def test_goal_unwait_clears_the_real_barrier_through_shared_command(self, server, session):
        from hermes_cli.goals import GoalManager

        sid, key, _ = session
        _save_goal(key)
        GoalManager(key).wait_for_seconds(60, reason="backoff")

        response = _call(server, "session.control", session_id=sid, action="goal.unwait")
        assert "error" not in response
        assert GoalManager(key).state.waiting_until == 0.0

    def test_heartbeat_pause_resume_clear_and_no_heartbeat_messages_do_not_dispatch(self, server, session, monkeypatch):
        sid, key, _ = session
        _forbid_dispatch(server, monkeypatch)
        for action in ("heartbeat.pause", "heartbeat.resume", "heartbeat.clear"):
            empty = _call(server, "session.control", session_id=sid, action=action)
            assert "error" not in empty and empty["result"]["control"]["heartbeat"] is None

        _save_heartbeat(key, status="active", last_fired_at=1.0)
        paused = _call(server, "session.control", session_id=sid, action="heartbeat.pause")
        assert paused["result"]["control"]["heartbeat"]["status"] == "paused"

        resumed = _call(server, "session.control", session_id=sid, action="heartbeat.resume")
        assert resumed["result"]["control"]["heartbeat"]["last_fired_at"] > 1.0

        cleared = _call(server, "session.control", session_id=sid, action="heartbeat.clear")
        assert cleared["result"]["control"]["heartbeat"] is None


class TestErrorsAndEvents:
    @pytest.mark.parametrize(
        ("action", "args"),
        [
            ("", {}),
            ("not.allowed", {}),
            ("goal.gate.add", {"command": "echo should-not-run"}),
            ("subgoal.add", []),
        ],
    )
    def test_invalid_actions_and_malformed_args_return_4004_without_dispatch(self, server, session, monkeypatch, action, args):
        sid, _, _ = session
        _forbid_dispatch(server, monkeypatch)
        assert _error(_call(server, "session.control", session_id=sid, action=action, args=args))["code"] == 4004

    def test_unknown_session_returns_4001(self, server):
        assert _error(_call(server, "session.control", session_id="gone", action="goal.pause"))["code"] == 4001
        assert _error(_call(server, "session.control.read", session_id="gone"))["code"] == 4001

    def test_dispatch_error_emits_no_update(self, server, session, monkeypatch):
        sid, key, _ = session
        _save_goal(key)
        emitted = []
        monkeypatch.setattr(server, "_emit", lambda *event: emitted.append(event))
        monkeypatch.setitem(server._methods, "command.dispatch", lambda rid, params: server._err(rid, 4018, "dispatch failed"))

        response = _call(server, "session.control", session_id=sid, action="goal.pause")
        assert _error(response)["code"] == 4018
        assert emitted == []

    def test_adapter_error_becomes_4004_and_emits_no_update(self, server, session, monkeypatch):
        from hermes_cli.goals import GoalManager

        sid, key, _ = session
        _save_goal(key)
        emitted = []
        monkeypatch.setattr(server, "_emit", lambda *event: emitted.append(event))
        monkeypatch.setattr(GoalManager, "add_subgoal", lambda self, text: (_ for _ in ()).throw(RuntimeError("blocked")))

        response = _call(server, "session.control", session_id=sid, action="subgoal.add", args={"text": "criterion"})
        assert _error(response)["code"] == 4004
        assert emitted == []


class TestUpdatePublication:
    """The Desktop card repaints from ``session.control.update``; every path that mutates control state must
    publish it exactly once, and the read after a turn must reflect the post-turn hooks."""

    def _capture(self, server, monkeypatch):
        emitted = []
        monkeypatch.setattr(server, "_emit", lambda event, event_sid, payload=None: emitted.append((event, event_sid, payload)))
        return emitted

    def test_control_action_publishes_exactly_one_update_matching_the_response(self, server, session, monkeypatch):
        sid, key, _ = session
        _save_goal(key)
        emitted = self._capture(server, monkeypatch)
        response = _call(server, "session.control", session_id=sid, action="goal.pause")
        updates = [e for e in emitted if e[0] == "session.control.update"]
        assert updates == [("session.control.update", sid, {"control": response["result"]["control"]})]

    def test_a_tool_completion_racing_a_user_change_never_publishes_the_older_snapshot(self, server, session, monkeypatch):
        """The tool-completion republish runs on the agent thread: if it read the goal just before the user
        added a criterion, that older snapshot must not be emitted after the user's (Ink/Desktop keep the last)."""
        sid, key, entry = session
        _save_goal(key)
        server._publish_session_control_snapshot(sid, entry)
        emitted = self._capture(server, monkeypatch)
        read, release, real_snapshot = threading.Event(), threading.Event(), server._snapshot_control

        def snapshot_then_stall(session_key):  # scheduling only: the tool thread stalls after its read
            control = real_snapshot(session_key)
            if threading.current_thread().name == "tool":
                read.set()
                release.wait(5)
            return control
        monkeypatch.setattr(server, "_snapshot_control", snapshot_then_stall)
        tool = threading.Thread(name="tool", target=server._on_tool_complete,
                                args=(sid, "call", "terminal", {"command": "true"}, '{"exit_code": 0}'))
        tool.start()
        assert read.wait(5)
        user = threading.Thread(target=_call, args=(server, "session.control"),
                                kwargs={"session_id": sid, "action": "subgoal.add", "args": {"text": "newer criterion"}})
        user.start()
        user.join(0.5)
        release.set()
        tool.join(5)
        user.join(5)
        updates = [payload["control"]["goal"]["subgoals"] for event, _sid, payload in emitted
                   if event == "session.control.update"]
        assert updates[-1] == ["newer criterion"]

    def test_a_stalled_client_write_never_delays_another_sessions_publish(self, server, session, monkeypatch):
        """Ordering is per session: while one session's socket write stalls (up to the transport's write
        timeout), an unrelated session's control update and tool completions still go out."""
        sid, key, entry = session
        _save_goal(key)
        other_sid, other_key = f"sid-control-{uuid.uuid4().hex}", f"control-{uuid.uuid4().hex}"
        other = {**entry, "session_key": other_key, "history_lock": threading.Lock()}
        server._sessions[other_sid] = other
        _save_goal(other_key)
        stalled, release, emitted = threading.Event(), threading.Event(), []

        def emit(event, event_sid, payload=None):
            if event_sid == sid:
                stalled.set()
                release.wait(5)
            emitted.append(event_sid)
        monkeypatch.setattr(server, "_emit", emit)
        slow = threading.Thread(target=server._publish_session_control_snapshot, args=(sid, entry))
        slow.start()
        try:
            assert stalled.wait(5)
            fast = threading.Thread(target=server._publish_session_control_snapshot, args=(other_sid, other))
            fast.start()
            fast.join(2)  # >= 2 s per tests/AGENTS.md; below the stalled writer's 5 s wait
            assert not fast.is_alive(), "another session's stalled write blocked this publish"
            assert emitted == [other_sid]
        finally:
            release.set()
            slow.join(5)
            server._sessions.pop(other_sid, None)
            from hermes_cli.goals import GoalManager
            GoalManager(other_key).clear()

    @pytest.mark.parametrize("name,arg", [("goal", "pause"), ("loop", "pause")])
    def test_typed_slash_via_command_dispatch_publishes_the_new_state(self, server, session, monkeypatch, name, arg):
        """/goal and /loop never reach the slash worker (``_PENDING_INPUT_COMMANDS``) — the built-in path must
        publish too, or the structured card stays stale until the next turn."""
        sid, key, _ = session
        if name == "goal":
            _save_goal(key)
        else:
            from hermes_cli.loops import LoopManager

            LoopManager(key).set("poll CI", interval_seconds=300)
        emitted = self._capture(server, monkeypatch)
        response = _call(server, "command.dispatch", session_id=sid, name=name, arg=arg)
        assert "result" in response
        updates = [e for e in emitted if e[0] == "session.control.update"]
        assert len(updates) == 1 and updates[0][1] == sid
        assert updates[0][2]["control"][name]["status"] == "paused"

    def test_unknown_dispatch_publishes_nothing(self, server, session, monkeypatch):
        sid, _, _ = session
        emitted = self._capture(server, monkeypatch)
        assert "error" in _call(server, "command.dispatch", session_id=sid, name="definitely-not-a-command", arg="")
        assert [e for e in emitted if e[0] == "session.control.update"] == []

    def test_real_turn_publishes_after_the_goal_judge_ran(self, server, session, monkeypatch, tmp_path):
        """``message.complete`` precedes the post-turn goal judge, so a client refresh keyed on that event reads
        the pre-judge turn count. A real ``_run_prompt_submit`` turn (inline thread, stub agent) must publish the
        snapshot AFTER the judge with the incremented count."""
        sid, key, entry = session
        _save_goal(key, turns_used=3)
        emitted = self._capture(server, monkeypatch)

        class _InlineThread:
            def __init__(self, target=None, daemon=None, args=(), kwargs=None, name=None):
                self._t, self._a, self._k = target, args, kwargs or {}

            def start(self):
                self._t(*self._a, **self._k)

            def is_alive(self):
                return False

            def join(self, timeout=None):
                return None

        for name, value in {
            "_wire_callbacks": lambda sid_: None, "_sync_agent_model_with_config": lambda sid_, s: None,
            "_session_cwd": lambda s: str(tmp_path), "_register_session_cwd": lambda s: None,
            "_tts_stream_begin": lambda: None, "_sync_session_key_after_compress": lambda *a, **k: None,
            "_get_usage": lambda agent: {}, "_hermes_home": tmp_path,
        }.items():
            monkeypatch.setattr(server, name, value)
        monkeypatch.setattr(server.threading, "Thread", _InlineThread)
        # Deterministic judge: the model-graded verdict is not under test, the ordering is.
        from hermes_cli.goals import GoalManager

        def judge(self, raw, **kwargs):
            from hermes_cli.goals import save_goal

            self.state.turns_used += 1
            save_goal(self.session_id, self.state)
            return {"should_continue": False, "message": ""}

        monkeypatch.setattr(GoalManager, "evaluate_after_turn", judge)
        entry.update({"image_counter": 0, "slash_worker": None, "show_reasoning": False, "tool_progress_mode": "all",
                      "inflight_turn": None, "running": True,
                      "agent": SimpleNamespace(session_id=key, clear_interrupt=lambda: None,
                                               run_conversation=lambda message, **kw: {"final_response": "done"})})

        assert server._run_prompt_submit("rid", sid, entry, "work on it")

        order = [e[0] for e in emitted]
        assert "message.complete" in order and "session.control.update" in order
        assert order.index("message.complete") < order.index("session.control.update")
        assert emitted[order.index("session.control.update")][2]["control"]["goal"]["turns_used"] == 4
