"""Connect-level send failures must not burn the 12-strike drop counter.

A downed messaging host (connect refused/reset, DNS down) retried at the
notifier's 5s cadence burns a subscription to 12 strikes in about an hour
and permanently drops it, even though the chat is perfectly alive. A
connect-level failure is an infra outage, not sub rot: rewind, never
increment, never drop. A dead chat (adapter-reported failure, other
errors) still drops at the limit.
"""
import asyncio

from gateway import kanban_watchers_notifier as kwn
from gateway.kanban_watchers_notifier import MAX_SEND_FAILURES, _KanbanNotification


class FakeRunner:
    def __init__(self):
        self.rewinds = 0
        self.unsubs = 0

    def _kanban_rewind(self, *args, **kwargs):
        self.rewinds += 1

    def _kanban_unsub(self, *args, **kwargs):
        self.unsubs += 1


def _notification(fail_counts, task_id="t_x"):
    runner = FakeRunner()
    d = {
        "sub": {"task_id": task_id, "platform": "matrix", "chat_id": "!c:org",
                "thread_id": None, "notifier_profile": "default", "delivery_mode": "notify"},
        "task": None,
        "cursor": 7,
        "events": [],
    }
    n = _KanbanNotification(runner, d, platform_cls=None, sub_fail_counts=fail_counts)
    return runner, n


def _deliver(n, exc):
    asyncio.run(n.delivery_failed(
        "kanban notifier: send to %s failed (%d/%d): %s", (n.task_id,),
        "kanban notifier: dropping subscription %s on %s after %d consecutive send failures",
        exc, True))


def test_is_connect_failure_classifies_transport_outages():
    assert kwn._is_connect_failure(ConnectionError("Cannot connect to host homeserver.example:8448"))
    assert kwn._is_connect_failure(OSError("Connection refused"))
    assert kwn._is_connect_failure(RuntimeError("send failed: [Errno -3] Temporary failure in name resolution"))
    assert kwn._is_connect_failure(Exception("Connection timed out waiting for homeserver"))


def test_is_connect_failure_rejects_chat_level_rot():
    assert not kwn._is_connect_failure(RuntimeError("adapter send() reported failure: forbidden"))
    assert not kwn._is_connect_failure(RuntimeError("M_FORBIDDEN: not in room"))


def test_connect_failure_never_increments_or_drops():
    counts = {}
    runner, n = _notification(counts)
    for _ in range(50):  # far past MAX_SEND_FAILURES
        _deliver(n, ConnectionError("Cannot connect to host homeserver.example:8448"))
    assert counts == {}
    assert runner.unsubs == 0
    assert runner.rewinds == 50


def test_chat_level_failure_still_increments_and_drops():
    counts = {}
    runner, n = _notification(counts)
    for i in range(MAX_SEND_FAILURES - 1):  # the 12th strike drops, so only 11 stay here
        _deliver(n, RuntimeError("adapter send() reported failure: forbidden"))
        assert counts[n.sub_key] == i + 1
        assert runner.unsubs == 0
    assert not runner.unsubs
    _deliver(n, RuntimeError("adapter send() reported failure: forbidden"))
    assert runner.unsubs == 1  # dropped at the limit, as before
    assert not counts


def test_outage_warned_set_cleared_on_success():
    counts = {}
    _runner, n = _notification(counts)
    _deliver(n, ConnectionError("Cannot connect to host"))
    assert n.sub_key in kwn._CONNECT_OUTAGE_WARNED
    n.clear_failures()
    assert n.sub_key not in kwn._CONNECT_OUTAGE_WARNED
