"""The managed-worker review drain.

The drain has to mean the review *finished*, not "its request phase returned":
`request_done` is published before the completion log and the summary are
written, so the thread handle is what the wait joins.
"""

from __future__ import annotations

import threading
import time

from agent import background_review as br


class _Agent:
    """The two attributes the drain reads, nothing else."""

    _background_review_thread = None
    _background_review_run = None


def test_wait_joins_the_review_thread():
    agent = _Agent()
    finished = threading.Event()

    def work():
        time.sleep(0.05)
        finished.set()

    agent._background_review_thread = threading.Thread(target=work, daemon=True)
    agent._background_review_thread.start()

    assert br.wait_for_managed_worker_review(agent, timeout_s=5) is True
    assert finished.is_set(), "the drain returned before the review thread finished"


def test_wait_reports_a_review_that_outlives_the_timeout():
    agent = _Agent()
    release = threading.Event()
    agent._background_review_thread = threading.Thread(target=release.wait, daemon=True)
    agent._background_review_thread.start()
    try:
        assert br.wait_for_managed_worker_review(agent, timeout_s=0.05) is False
    finally:
        release.set()
        agent._background_review_thread.join(5)


def test_wait_is_a_no_op_when_nothing_is_in_flight():
    assert br.wait_for_managed_worker_review(_Agent(), timeout_s=0.01) is True
