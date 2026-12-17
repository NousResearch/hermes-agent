"""Bounded peer wakes: siblings ask a finished reviewer follow-ups through their owner.

Real peer activity: the asking children call ``delegate_task(action='ask_peer')`` from inside their own runs; registry,
durable ledger, owner continue, dispatch and completion delivery are the real ones. Only the model is scripted.
"""

import json
import sqlite3
import threading
import weakref
from unittest.mock import patch

import hermes_yaml as yaml
import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.tools.test_delegate_continue import (  # _empty_completion_queue: the autouse fixture drains completions
    _completion, _empty_completion_queue, _parent, _ScriptedModel, _spawn, _write_profile,
)
from tests.tools.test_delegate_resumable import _db_rows
from tests.waiting import wait_until


def test_peer_actions_only_advertised_for_nested_delegation():
    from hermes_constants import get_hermes_home
    from tools.delegate_task_tool import DELEGATE_TASK_SCHEMA, _build_dynamic_schema_overrides, oneshot_delegate_function

    path = get_hermes_home() / "config.yaml"
    default = DELEGATE_TASK_SCHEMA["parameters"]["properties"]["action"]
    for depth, enabled in [(1, True), (2, True), (2, False)]:
        path.write_text(yaml.safe_dump({"delegation": {"max_spawn_depth": depth, "orchestrator_enabled": enabled}}),
                        encoding="utf-8")
        schema = _build_dynamic_schema_overrides()
        action = schema["parameters"]["properties"]["action"]
        if depth >= 2 and enabled:
            assert {"ask_peer", "approve_peer"} <= set(action["enum"])
            assert "ask_peer" in action["description"]
        else:
            assert action == default
        assert "action" not in oneshot_delegate_function(schema)["parameters"]["properties"]
    assert "ask_peer" not in default["enum"]


class _PeerModel(_ScriptedModel):
    """Children whose goal holds ``ask:<n>`` wait for ``go`` and then ask the reviewer question ``n`` (with ``hold``
    they then keep running until ``release``); a turn ``stoppable`` waits for ``stop_go`` and reports interrupted
    once its owner stopped it."""

    def __init__(self):
        super().__init__()
        self.go, self.stop_go, self.release = threading.Event(), threading.Event(), threading.Event()
        self.target, self.asks, self.children = None, [], []

    def __call__(self, **kw):
        child = super().__call__(**kw)
        self.children.append(child)
        inner = child.run_conversation.side_effect

        def run_conversation(user_message, conversation_history=None, **rest):
            from agent.subagents.spawn import delegate_task
            if "ask:" in user_message:
                assert self.go.wait(10)
            if "stoppable" in user_message:
                assert self.stop_go.wait(10)
            if "ask:" in user_message:
                question = "question " + user_message.rsplit("ask:", 1)[1].split()[0]
                self.asks.append(json.loads(delegate_task(action="ask_peer", subagent_id=self.target,
                                                          message=question, parent_agent=child)))
                if "hold" in user_message:
                    assert self.release.wait(15)
            if "stoppable" in user_message and getattr(child, "_delegate_stop_requested", False) is True:
                inner(user_message, conversation_history, **rest)  # its partial turn is saved, as a real child's is
                return {"final_response": "", "interrupted": True, "completed": False, "api_calls": 1}
            return inner(user_message, conversation_history, **rest)

        child.run_conversation.side_effect = run_conversation
        return child


def _config(home, **peer_wake):
    (home / "config.yaml").write_text(yaml.safe_dump({"delegation": {"peer_wake": peer_wake}}), encoding="utf-8")


def _dispatch(parent, *goals):
    from agent.subagents.spawn import delegate_task
    out = json.loads(delegate_task(tasks=[{"goal": g} for g in goals], background=True, parent_agent=parent))
    assert out["status"] == "dispatched", out
    return out["subagent_ids"], out["delegation_id"]


def _ask_both(parent, model, reviewer):
    from agent.subagents.spawn import delegate_task
    model.target = reviewer
    from agent.subagents.registry import _active_subagents
    (a, b), deleg = _dispatch(parent, "peer ask:1", "peer ask:2")
    wait_until(lambda: a in _active_subagents and b in _active_subagents, what="both askers running")
    approved = json.loads(delegate_task(action="approve_peer", subagent_id=reviewer, message=f"{a}, {b}",
                                        parent_agent=parent))
    assert approved.get("status") == "approved", approved
    model.go.set()
    _completion(deleg)
    return a, b


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), "1e30"])
def test_unrepresentable_wake_settings_do_not_strand_a_timer(bad):
    from agent.subagents.peer_wake import _settings
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_constants import get_hermes_home
    _config(get_hermes_home(), coalesce_seconds=bad, max_hops=float("inf"))
    assert _settings() == DEFAULT_CONFIG["delegation"]["peer_wake"]


@pytest.mark.parametrize("limit", ["max_hops", "max_wakes_per_target"])
def test_zero_limit_refuses_before_the_first_wake(limit):
    from hermes_constants import get_hermes_home
    _config(get_hermes_home(), **{limit: 0})
    model, parent = _PeerModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        (reviewer,), first = _dispatch(parent, "review the parser")
        _completion(first)
        _ask_both(parent, model, reviewer)
    assert len(model.asks) == 2 and all(limit in ask["error"] for ask in model.asks)
    assert len(model.turns) == 3


@pytest.mark.parametrize("stop", ["target", "session", "shutdown"])
def test_queued_peer_wake_is_cancelled_before_the_timer_fires(stop):
    from agent.subagents.background import interrupt_all, interrupt_for_session
    from agent.subagents.peer_wake import flush_peer_wake, peer_wake_receipts
    from agent.subagents.spawn import delegate_task
    from hermes_constants import get_hermes_home
    _config(get_hermes_home(), coalesce_seconds=60)
    model, parent = _PeerModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        (reviewer,), first = _dispatch(parent, "review the parser")
        _completion(first)
        _ask_both(parent, model, reviewer)
        assert interrupt_for_session(parent_session_id="another-chat") == 0
        if stop == "target":
            reply = json.loads(delegate_task(action="stop", subagent_id=reviewer, parent_agent=parent))
            assert reply.get("status") == "dismissed", reply
        elif stop == "session":
            assert interrupt_for_session(parent_session_id=parent.session_id) == 1
        else:
            assert interrupt_all() == 1
        assert flush_peer_wake(parent, reviewer) is None
        receipt, = peer_wake_receipts(parent)
        assert receipt["status"] == "refused" and receipt["receipt_id"] == model.asks[0]["receipt_id"]
        assert len(model.turns) == 3


def test_invalid_peer_in_a_group_grants_no_partial_permission():
    from agent.subagents.spawn import delegate_task
    model, parent = _PeerModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        (model.target,), first = _dispatch(parent, "review the parser")
        _completion(first)
        from agent.subagents.registry import _active_subagents
        (asker,), batch = _dispatch(parent, "peer ask:1")
        try:
            wait_until(lambda: asker in _active_subagents, what="asker running")
            decision = json.loads(delegate_task(action="approve_peer", subagent_id=model.target,
                                                message=f"{asker}, unknown", parent_agent=parent))
            assert "error" in decision
        finally:
            model.go.set()
        _completion(batch)
    assert "not approved" in model.asks[0]["error"]


def test_two_peers_asking_an_idle_reviewer_get_one_follow_up_with_both_questions():
    from hermes_constants import get_hermes_home
    _config(get_hermes_home(), coalesce_seconds=1.0)
    model, parent = _PeerModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        (reviewer,), first = _dispatch(parent, "review the parser")
        _completion(first)
        a, b = _ask_both(parent, model, reviewer)
        assert sorted(x["status"] for x in model.asks) == ["queued", "queued"], model.asks
        wait_until(lambda: len(model.turns) == 4, what="the reviewer's follow-up turn")
        wait_until(lambda: _db_rows(parent)[reviewer][0] == "completed", what="the follow-up's finish")

    from agent.subagents.peer_budget import used
    wait_until(lambda: used(parent, reviewer) == 1, what="one durable charge for both questions")
    follow_ups = [t for t in model.turns if t["session_id"] == model.turns[0]["session_id"]][1:]
    assert len(follow_ups) == 1, [t["message"] for t in follow_ups]
    text = follow_ups[0]["message"]
    assert "question 1" in text and "question 2" in text and a in text and b in text
    assert follow_ups[0]["history"][0]["content"].endswith("review the parser")  # its own conversation resumed
    # The woken reviewer is one hop down the chain: with the default max_hops=1 it cannot wake anyone itself.
    assert model.builds[-1]["session_id"] == model.turns[0]["session_id"]


@pytest.mark.parametrize("closed", ["stopped", "expired"])
def test_a_stopped_or_expired_reviewer_stays_closed(closed):
    from agent.subagents.spawn import delegate_task
    from hermes_constants import get_hermes_home
    _config(get_hermes_home(), coalesce_seconds=0.2)
    model, parent = _PeerModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        if closed == "stopped":
            (reviewer,), first = _dispatch(parent, "stoppable review")
            from agent.subagents.registry import _active_subagents
            wait_until(lambda: reviewer in _active_subagents, what="the reviewer running")
            stopped = json.loads(delegate_task(action="stop", subagent_id=reviewer, parent_agent=parent))
            assert stopped.get("status") == "interrupt_requested", stopped
            model.stop_go.set()
            _completion(first)
        else:
            (reviewer,), first = _dispatch(parent, "review the parser")
            _completion(first)
            conn = sqlite3.connect(get_hermes_home() / "state.db")  # health: allow HX015 -- test ages the record
            with conn:  # its retention window is over
                conn.execute("UPDATE resumable_subagents SET expires_at=1 WHERE subagent_id=?", (reviewer,))
            conn.close()
        turns_before = len(model.turns)
        _ask_both(parent, model, reviewer)
    assert [x.get("status") for x in model.asks] == [None, None], model.asks
    assert all(("stopped" in x["error"]) if closed == "stopped" else ("no longer retained" in x["error"])
               for x in model.asks), model.asks
    reviewer_turns = [t for t in model.turns[turns_before:] if "question" in t["message"]]
    assert reviewer_turns == []


def test_a_stop_landing_while_asks_wait_refuses_the_wake_and_tells_every_asker():
    """The owner continues and stops the reviewer after both asks were queued: the drain wakes nothing, each asker
    still running is steered the refusal, and the owner's list carries the receipt."""
    from agent.subagents.continuation import continue_subagent
    from agent.subagents.registry import _active_subagents
    from agent.subagents.spawn import delegate_task
    from hermes_constants import get_hermes_home
    _config(get_hermes_home(), coalesce_seconds=3.0)
    model, parent = _PeerModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        (reviewer,), first = _dispatch(parent, "review the parser")
        _completion(first)
        model.target = reviewer
        (a, b), deleg = _dispatch(parent, "peer ask:1 hold", "peer ask:2 hold")
        wait_until(lambda: a in _active_subagents and b in _active_subagents, what="both askers running")
        approved = json.loads(delegate_task(action="approve_peer", subagent_id=reviewer, message=f"{a},{b}",
                                            parent_agent=parent))
        assert approved.get("status") == "approved", approved
        model.go.set()
        wait_until(lambda: len(model.asks) == 2, what="both asks queued")
        assert {x["status"] for x in model.asks} == {"queued"} and len({x["receipt_id"] for x in model.asks}) == 1
        owner_run = json.loads(continue_subagent(reviewer, "stoppable owner follow-up", parent, background=True))
        assert owner_run.get("status") == "dispatched", owner_run
        wait_until(lambda: reviewer in _active_subagents, what="the owner's continue running")
        stopped = json.loads(delegate_task(action="stop", subagent_id=reviewer, parent_agent=parent))
        assert stopped.get("status") == "interrupt_requested", stopped
        model.stop_go.set()
        _completion(owner_run["delegation_id"])
        assert _db_rows(parent)[reviewer][0] == "stopped"
        wait_until(lambda: "peer_wake_receipts" in json.loads(delegate_task(action="list", parent_agent=parent)),
                   what="the drain's receipt", timeout=10)
        receipt, = json.loads(delegate_task(action="list", parent_agent=parent))["peer_wake_receipts"]
        model.release.set()
        _completion(deleg)
    assert receipt["status"] == "refused" and "stopped" in receipt["reason"], receipt
    assert receipt["receipt_id"] == model.asks[0]["receipt_id"] and sorted(receipt["askers_told"]) == sorted([a, b])
    told = [c for c in model.children if any(receipt["receipt_id"] in str(call) for call in c.steer.call_args_list)]
    assert len(told) == 2, "each running asker is steered the refusal"
    assert [t for t in model.turns if "question" in t["message"]] == []  # the reviewer never ran a peer turn
    assert _db_rows(parent)[reviewer][0] == "stopped"


def test_the_durable_claim_refuses_a_peer_wake_of_a_stopped_child_the_owner_can_still_continue():
    """The authority boundary itself: with every earlier check passed (or raced past), a peer wake claims only a
    ``completed`` row in the ledger's guarded UPDATE; the owner's own continue of the same stopped child works."""
    from agent.subagents.continuation import continue_subagent
    from agent.subagents.registry import _active_subagents
    from agent.subagents.spawn import delegate_task
    model, parent = _PeerModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        (reviewer,), first = _dispatch(parent, "stoppable review")
        wait_until(lambda: reviewer in _active_subagents, what="the reviewer running")
        assert json.loads(delegate_task(action="stop", subagent_id=reviewer, parent_agent=parent)).get(
            "status") == "interrupt_requested"
        model.stop_go.set()
        _completion(first)
        assert _db_rows(parent)[reviewer][0] == "stopped"
        peer = json.loads(continue_subagent(reviewer, "question 1", parent, background=True, peer_hops=1,
                                            only="completed"))
        assert "stopped, not completed" in peer.get("error", ""), peer
        assert _db_rows(parent)[reviewer][0] == "stopped"  # refused before the claim moved the row
        owner = json.loads(continue_subagent(reviewer, "owner question", parent, background=True))
        assert owner.get("status") == "dispatched", owner
        _completion(owner["delegation_id"])
    assert [t["message"] for t in model.turns if "question" in t["message"]] == ["owner question"]


@pytest.mark.live_system_guard_bypass  # its HOME is the test's own tmp dir: the "real" Hermes root is temporary
@pytest.mark.parametrize("budget", [0, 1])
def test_profile_routed_askers_get_the_owners_limits_and_the_wake_runs_as_the_owner(tmp_path, monkeypatch, budget):
    """Askers running as another profile: the OWNER's wake budget binds them (0 refuses), and the drain dispatches
    in the owner's profile, so with a budget the owner's reviewer wakes in the owner's home, not the askers'."""
    from agent.subagents.routes import _route_to_task_route
    launch = tmp_path / "os-home" / ".hermes"
    coder = launch / "profiles" / "coder"
    _write_profile(launch, host="launch.invalid", model="launch-model", key="launch-key")
    _write_profile(coder, host="coder.invalid", model="coder-model", key="coder-key")
    cfg = yaml.safe_load((launch / "config.yaml").read_text(encoding="utf-8"))
    cfg["delegation"] = {"peer_wake": {"max_wakes_per_target": budget, "coalesce_seconds": 60}}
    (launch / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("PROFILE_KEY", "launch-key")

    model = _PeerModel()
    parent = _parent(db=open_persistence(profile_scope(home=tmp_path / "parent-db")))
    with patch("run_agent.AIAgent", side_effect=model):
        (reviewer,), first = _dispatch(parent, "review the parser")
        _completion(first)
        route = _route_to_task_route({"profile": "coder", "label": "coder"}, parent, {})
        with patch("agent.subagents.routes.resolve_task_routes", return_value=([route, route], None)):
            _ask_both(parent, model, reviewer)
        assert {t["home"] for t in model.turns[1:3]} == {str(coder)}  # the askers really ran as the other profile
        if budget:
            # Fire the actual bound callback on a fresh thread only after both routed asks arrive.
            # Otherwise the first timer can expire while the second profile is still loading.
            from agent.subagents.peer_wake import _state
            timer = _state(parent).inboxes[reviewer].timer
            assert timer is not None
            timer.cancel()
            timer.join(5)
            worker = threading.Thread(target=timer.function, args=timer.args, kwargs=timer.kwargs)
            worker.start()
            worker.join(10)
            assert not worker.is_alive()
            wait_until(lambda: any("question" in t["message"] for t in model.turns), what="the reviewer's wake")
            wait_until(lambda: _db_rows(parent)[reviewer][0] == "completed", what="the wake's finish")
    woken = [t for t in model.turns if "question" in t["message"]]
    if budget:
        assert [x["status"] for x in model.asks] == ["queued", "queued"], model.asks
        assert [t["home"] for t in woken] == [str(launch)], woken
    else:
        assert all("max_wakes_per_target" in x["error"] for x in model.asks), model.asks
        assert woken == []


@pytest.mark.parametrize("side", ["target", "requester"])
def test_a_grandchild_is_never_its_grandparents_peer(side):
    """Only the owner's IMMEDIATE children can be on an edge: a grandchild (live descendant or retained ancestor
    owner) is refused as target and as requester, and no partial edge is granted; two own children are approved."""
    from agent.subagents.peer_wake import _state
    from agent.subagents.spawn import delegate_task
    model, root = _ScriptedModel(), _parent("root-sess")
    middle = _parent("middle-sess", db=root._session_db)
    middle._delegate_parent_ref = weakref.ref(root)
    with patch("run_agent.AIAgent", side_effect=model):
        own, _ = _spawn(root, "own work")
        sibling, _ = _spawn(root, "sibling work")
        grandchild, _ = _spawn(middle, "grandchild work")
    target, requester = (grandchild, own) if side == "target" else (own, grandchild)
    refused = json.loads(delegate_task(action="approve_peer", subagent_id=target, message=f"{sibling}, {requester}",
                                       parent_agent=root))
    assert f"Subagent '{grandchild}' is not a child" in refused["error"], refused
    assert not _state(root).edges
    approved = json.loads(delegate_task(action="approve_peer", subagent_id=own, message=sibling, parent_agent=root))
    assert approved.get("status") == "approved", approved
