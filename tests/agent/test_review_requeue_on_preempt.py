"""A review preempted by a live turn is requeued, not dropped — on every endpoint.

The requeue used to be gated on ``_review_should_defer``, which only answers "does this fork
decode on the managed local server". On a cloud endpoint that read False, so every review the
next user prompt cancelled was simply lost: a fast back-and-forth conversation could go a whole
day without one review finishing, and self-improvement silently stopped happening.
"""
import threading
from types import SimpleNamespace

import pytest

import run_agent
from agent import review_idle_queue


class _Queue:
    def __init__(self):
        self.items = []

    def enqueue(self, agent, key, kwargs):
        self.items.append((key, kwargs))


@pytest.fixture()
def queue(monkeypatch):
    q = _Queue()
    monkeypatch.setattr(review_idle_queue, "QUEUE", q)
    return q


def _agent():
    return SimpleNamespace(session_id="s-cloud", _REVIEW_REQUEUE_MAX_ATTEMPTS=3)


def _run(preempted=True):
    run = SimpleNamespace(cancel_requested=threading.Event())
    if preempted:
        run.cancel_requested.set()
    return run


def _call(agent, run, kwargs):
    run_agent.AIAgent._maybe_requeue_preempted_review(agent, run, kwargs)


def test_preempted_cloud_review_is_requeued(queue):
    _call(_agent(), _run(), {"messages_snapshot": [], "review_memory": False,
                             "review_skills": False, "focus": None, "explicit": False,
                             "task_cfg": {"defer": "auto"}, "_requeue_attempts": 1})
    assert len(queue.items) == 1
    key, kwargs = queue.items[0]
    assert key == "s-cloud"
    assert kwargs["_requeue_attempts"] == 1


def test_defer_never_keeps_the_old_drop(queue):
    _call(_agent(), _run(), {"focus": None, "explicit": False,
                             "task_cfg": {"defer": "never"}})
    assert queue.items == []


def test_completed_review_is_not_requeued(queue):
    _call(_agent(), _run(preempted=False), {"focus": None, "explicit": False,
                                            "task_cfg": {"defer": "auto"}})
    assert queue.items == []


def test_requeue_cap_drops_after_max_attempts(queue):
    _call(_agent(), _run(), {"focus": None, "explicit": False,
                             "task_cfg": {"defer": "auto"}, "_requeue_attempts": 4})
    assert queue.items == []
