"""An approval prompt raised by a subagent names that subagent; the name is display only."""

import threading
from types import SimpleNamespace

import pytest

from agent.delegation_context import delegated_child_context
from agent.subagents import registry
from approval import gate, gateway_wait
from approval.requester import LABEL_MAX
from gateway.session_pending_controls import PendingControls
from tests.waiting import wait_until

SESSION = "approval-requester"
CARD = {"command": "rm -rf build", "description": "recursive delete", "pattern_key": "rm", "pattern_keys": ["rm"]}


@pytest.fixture(autouse=True)
def children(monkeypatch):
    gate._gateway_queues.clear()
    monkeypatch.setattr(gateway_wait._ctx, "_fire_approval_hook", lambda name, **kw: None)
    records = {}
    monkeypatch.setattr(registry, "_active_subagents", records)
    yield lambda **goals: records.update({sid: {"goal": goal} for sid, goal in goals.items()})
    gate._gateway_queues.clear()


def _ask(shown, *scopes):
    """One prompt raised inside nested children *scopes* (none = the main agent)."""
    if scopes:
        with delegated_child_context(subagent_id=scopes[0]):
            return _ask(shown, *scopes[1:])
    return gateway_wait._await_gateway_decision(SESSION, shown.append, dict(CARD))


def _answered_by_notifier(*scopes):
    shown = []

    class Answer(list):
        def append(self, data):
            shown.append(data)
            gate.resolve_gateway_approval(SESSION, "once")

    assert _ask(Answer(), *scopes)["choice"] == "once"
    return shown[0]


def test_the_child_that_asked_is_named_and_the_main_agent_prompt_is_unchanged(children):
    secret = "ghp_" + "X" * 36
    children(outer="Plan the release", inner="Audit files", messy=f"line one\n```\n$ rm -rf / {secret} " + "x" * 200)
    main = _answered_by_notifier()
    assert set(main) == set(CARD) | {"request_id", "timeout_s"}
    assert _answered_by_notifier("outer", "inner")["requested_by"] == "Audit files"
    messy = _answered_by_notifier("messy")
    label = messy.pop("requested_by")
    assert label.startswith("line one ''' $ rm -rf /") and len(label) <= LABEL_MAX
    assert "\n" not in label and secret not in label
    assert {k: messy[k] for k in CARD} == CARD


def test_a_shared_prompt_counts_the_other_askers(children, monkeypatch):
    children(a="Audit files", b="Clean build output")
    shown, results, joined = [], [], []
    follow = gateway_wait._await_coalesced_leader
    monkeypatch.setattr(gateway_wait, "_await_coalesced_leader", lambda *a: joined.append(a) or follow(*a))
    controls = PendingControls(SimpleNamespace(lock=threading.RLock(), publish=lambda *a, **kw: None))
    threads = [threading.Thread(target=lambda s=s: results.append(_ask(shown, s)), daemon=True) for s in ("a", "b", "b")]
    threads[0].start()
    wait_until(lambda: len(shown) == 1, what="the first prompt")
    assert "requested_by_more" not in controls.register("s", SESSION, 1, shown[0])
    for thread in threads[1:]:
        thread.start()
    wait_until(lambda: len(joined) == 2, what="both calls of the other child to join")
    (pending,) = controls.snapshot("s", 1)  # what a reconnecting viewer draws
    gate.resolve_gateway_approval(SESSION, "deny")
    for thread in threads:
        thread.join(10)
    assert (pending["requested_by"], pending["requested_by_more"]) == ("Audit files", 1)  # b's two calls are one asker
    assert len(shown) == 1 and [r["choice"] for r in results] == ["deny"] * 3  # still one card, one answer


def test_a_worker_names_the_subagent_only_to_a_gateway_that_reads_it():
    """After an update without a gateway restart, the old gateway refuses an approval frame with unknown fields."""
    from agent.managed_worker import WorkerControls
    frames = []
    for takes_requester in (False, True):
        controls = WorkerControls.__new__(WorkerControls)  # no reader thread: only the outbound frame is under test
        controls.channel = SimpleNamespace(send=lambda kind, data=None, **kw: data and frames.append(data))
        controls.route, controls.takes_requester = SESSION, takes_requester
        controls.approval({**CARD, "request_id": "r1", "requested_by": "Audit files", "requested_by_more": 1})
    assert [(f.get("requested_by"), f.get("requested_by_more")) for f in frames] == [(None, None), ("Audit files", 1)]
