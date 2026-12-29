"""``pre_outbound_send_policy`` on cron delivery: asked per platform target before either send lane.

Driven through ``_deliver_result`` with a real plugin loaded by discovery; only the two outermost
sinks (the live gateway router and the standalone platform sender) are stubbed.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Future
from unittest.mock import MagicMock, patch

from cron.scheduler import _deliver_result
from gateway.config import Platform, PlatformConfig
from tests.gateway.outbound.outbound_policy_guard import install_guard

BLOCKED = "blocked by policy: not an approved destination"


def _deliver(job, content="Nightly report: 3 done.", *, live=False, for_failure=False):
    """``(error, live_sends, standalone_sends)`` for one delivery; each send is ``(chat_id, text)``."""
    live_sends: list = []
    standalone_sends: list = []
    config = MagicMock()
    config.platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True)}
    config.get_home_channel = lambda _platform: None
    router = MagicMock()

    async def deliver_to_platform(target, text, metadata, transport=None):
        live_sends.append((str(target.chat_id), text))
        return {"success": True, "message_id": 1}

    router._deliver_to_platform = deliver_to_platform

    async def send_to_platform(platform, pconfig, chat_id, text, **kwargs):
        standalone_sends.append((str(chat_id), text))
        return {"success": True}

    def run_on_loop(coro, _loop):
        future: Future = Future()
        future.set_result(asyncio.run(coro))
        return future

    loop = MagicMock()
    loop.is_running.return_value = True
    lanes = {"adapters": {Platform.TELEGRAM: MagicMock()}, "loop": loop} if live else {}
    with patch("gateway.config.load_gateway_config", return_value=config), \
         patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}), \
         patch("cron.scheduler_delivery._record_delivery_verification"), \
         patch("gateway.delivery.DeliveryRouter", return_value=router), \
         patch("gateway.outbound.send._send_to_platform", send_to_platform), \
         patch("asyncio.run_coroutine_threadsafe", side_effect=run_on_loop), \
         patch("gateway.warning_notifications.warning_notifications_enabled", return_value=True), \
         patch("sys.is_finalizing", return_value=False):
        error = _deliver_result(job, content, for_failure=for_failure, **lanes)
    return error, live_sends, standalone_sends


def _job(deliver="telegram:111"):
    return {"id": "nightly", "name": "Nightly", "deliver": deliver}


def test_without_a_policy_plugin_both_lanes_deliver_as_before():
    assert _deliver(_job()) == (None, [], [("111", "Nightly report: 3 done.")])
    assert _deliver(_job(), live=True) == (None, [("111", "Nightly report: 3 done.")], [])


def test_an_allowing_policy_sees_the_target_and_text_and_the_result_is_delivered():
    guard = install_guard("allow")

    error, _live, standalone = _deliver(_job("telegram:111:9"))

    assert error is None and standalone == [("111", "Nightly report: 3 done.")]
    (asked,) = guard.asked
    assert {key: asked[key] for key in ("source", "platform", "chat_id", "thread_id", "text", "media_paths", "job_id")} == {
        "source": "cron", "platform": "telegram", "chat_id": "111", "thread_id": "9",
        "text": "Nightly report: 3 done.", "media_paths": [], "job_id": "nightly"}


def test_a_block_is_final_without_a_gateway_no_standalone_send():
    install_guard("block")

    error, live, standalone = _deliver(_job())

    assert (live, standalone) == ([], [])
    assert error == f"delivery to telegram:111 {BLOCKED}"


def test_a_block_is_final_in_the_gateway_neither_the_live_nor_the_standalone_lane_sends():
    install_guard("block")

    error, live, standalone = _deliver(_job(), live=True)

    assert (live, standalone) == ([], [])
    assert error == f"delivery to telegram:111 {BLOCKED}"


def test_a_block_of_one_target_leaves_the_other_targets_delivered():
    install_guard("block-chat:111")

    error, _live, standalone = _deliver(_job("telegram:111,telegram:222"))

    assert standalone == [("222", "Nightly report: 3 done.")]
    assert error == f"delivery to telegram:111 {BLOCKED}"


def test_a_policy_that_raises_blocks_the_delivery():
    install_guard("raise")

    error, live, standalone = _deliver(_job(), live=True)

    assert (live, standalone) == ([], [])
    assert error.startswith("delivery to telegram:111 blocked by policy: ") and "RuntimeError" in error


def test_a_cancelled_policy_call_blocks_its_target_and_the_other_targets_are_still_delivered():
    install_guard("cancel-chat:111")

    error, _live, standalone = _deliver(_job("telegram:111,telegram:222"))

    assert standalone == [("222", "Nightly report: 3 done.")]
    assert error == ("delivery to telegram:111 blocked by policy: "
                     "pre_outbound_send_policy could not be evaluated: CancelledError")


def test_a_failure_notice_is_asked_like_any_other_delivery():
    guard = install_guard("block")

    error, _live, standalone = _deliver(
        dict(_job(), failure_deliver="telegram:999"), "Nightly failed: exit 1", for_failure=True)

    assert standalone == [] and error == f"delivery to telegram:999 {BLOCKED}"
    assert [(asked["chat_id"], asked["text"]) for asked in guard.asked] == [("999", "Nightly failed: exit 1")]
