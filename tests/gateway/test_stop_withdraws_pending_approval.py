"""``/stop`` and ``/new`` withdraw the turn's pending approval before they are acknowledged. The blocked
worker reads its interrupt only about once a second, so an answer landing first would run the stopped
action. Job suggestions with their own transport, other chats and saved grants are not the turn's."""
import threading

import pytest

from approval import gate
from approval.gateway_wait import _ApprovalEntry
from approval.notify_lease import NotifyLease
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.run import GatewayRunner
from gateway.session import SessionSource

KEY, OTHER = "agent:main:telegram:dm:c1", "agent:main:telegram:dm:c2"


@pytest.fixture(autouse=True)
def _clean():
    gate._gateway_queues.clear()
    yield
    gate._gateway_queues.clear()
    gate.clear_session(KEY)


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["stop_command", "new_command"])
async def test_an_answer_after_the_stop_cannot_run_the_stopped_action(reason):
    runner = GatewayRunner(config=GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="x")}))
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", user_id="u1", user_name="t")
    asked, card, got = threading.Event(), {}, {}

    def notify(data):
        card.update(data)
        asked.set()

    worker = threading.Thread(daemon=True, target=lambda: got.update(
        gate._await_gateway_decision(KEY, notify, {"command": "rm -rf build", "pattern_key": "rm"})))
    worker.start()
    assert asked.wait(10)
    job, other = (_ApprovalEntry({"command": name}) for name in ("job", "other"))
    job.owner = NotifyLease(KEY, lambda data: None)
    with gate._lock:
        gate._gateway_queues[KEY].append(job)
        gate._gateway_queues[OTHER] = [other]
    gate.approve_session(KEY, "saved")

    await runner._interrupt_and_clear_session(KEY, source, interrupt_reason="Stop requested", invalidation_reason=reason)

    assert gate.resolve_gateway_approval(KEY, "session", request_id=card["request_id"]) == 0
    worker.join(10)
    assert got["choice"] is None and got["cancelled"] == "Stop requested"  # withdrawn, not a user deny
    assert not job.event.is_set() and not other.event.is_set()
    assert gate.resolve_gateway_approval(KEY, "once", request_id=job.data["request_id"]) == 1
    assert gate.is_approved(KEY, "saved")


def test_a_stop_beside_a_job_suggestion_makes_an_unnamed_approve_ask():
    from approval.schedule_card import typed_answer_targets
    from gateway.run_turn_followup_ack import _withdraw_abandoned_prompts

    command = _ApprovalEntry({"command": "rm -rf build"})
    job = _ApprovalEntry({"command": "job", "kind": "schedule", "pattern_key": "cron_create"})
    job.owner = NotifyLease(KEY, lambda data: None)  # a suggestion card keeps its own transport
    with gate._lock:
        gate._gateway_queues[KEY] = [command, job]
    _withdraw_abandoned_prompts(KEY, "Stop requested")

    assert command.cancelled == "Stop requested"
    assert typed_answer_targets(KEY, target=None, resolve_all=False) is None  # the person may have meant the command
    assert typed_answer_targets(KEY, target=None, resolve_all=False, approve=False) == [job.data["request_id"]]
    assert typed_answer_targets(KEY, target="jobs", resolve_all=False) == [job.data["request_id"]]
