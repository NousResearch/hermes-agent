"""A group stop also covers the group's children that still wait for a background slot."""

import json
import threading
from types import SimpleNamespace
from unittest.mock import patch

from agent.subagents import background
from tests.tools.test_delegate_continue import _completion, _parent, _ScriptedModel
from tests.waiting import wait_until


class _HeldUntilStopped(_ScriptedModel):
    """The first child works until it is stopped; its stop returns only once its slot was handed on."""

    def __call__(self, **kw):
        child, stopped = super().__call__(**kw), threading.Event()
        if len(self.builds) == 1:
            finish = child.run_conversation.side_effect

            def run(*args, **kwargs):
                result = finish(*args, **kwargs)
                assert stopped.wait(60)
                return {**result, "interrupted": True}

            def stop(*_a, **_k):
                stopped.set()
                wait_until(lambda: background.active_count() == 0 or len(self.turns) > 1, what="the slot to be handed on")
                return True
            child.run_conversation.side_effect = run
            child.hard_interrupt.side_effect = child.interrupt.side_effect = stop
        return child


def test_stopping_a_group_never_lets_its_waiting_children_start(monkeypatch):
    from agent.subagents.spawn import delegate_task

    monkeypatch.setattr("agent.subagents.batch._get_max_async_children", lambda: 1)
    monkeypatch.setattr("agent.subagents.batch.delivery_char_budget", lambda _parent: 20_000)
    ids = iter(("00000001", "00000002"))  # the running call comes first in the group's order
    monkeypatch.setattr("agent.subagents.live_log.uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=next(ids))))
    model, parent = _HeldUntilStopped(), _parent()

    def delegate(**kw):
        return json.loads(delegate_task(parent_agent=parent, **kw))
    with patch("run_agent.AIAgent", side_effect=model):
        running = delegate(tasks=[{"goal": "first", "group": "alpha"}], background=True)
        wait_until(lambda: len(model.turns) == 1, what="the running child")
        waiting = delegate(tasks=[{"goal": f"write module {i}", "group": "alpha"} for i in range(2)], background=True)
        assert waiting.get("queued") is True, waiting
        listed = delegate(action="list", subagent_id="alpha")["subagents"]
        assert [(row["state"], row["silent_seconds"]) for row in listed if row["status"] == "queued"] == [("queued", None)] * 2
        reply = delegate(action="stop", subagent_id="alpha")
        never_ran = _completion(waiting["delegation_id"])
    assert {child["subagent_id"]: child["outcome"] for child in reply["children"]} == {
        running["subagent_ids"][0]: "interrupt_requested", **dict.fromkeys(waiting["subagent_ids"], "will_not_start")}
    assert len(model.turns) == 1
    assert [entry["not_started"] for entry in never_ran["results"]] == [True, True]
    assert never_ran["context_budget_chars"] == 20_000  # so a large one is condensed like any other result
