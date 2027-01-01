"""Live-adapter delivery confirmation for cron (#77763).

A ``no_agent`` job fired, the scheduler logged
``delivered to telegram:<chat> via live adapter``, and the user received
nothing — no message row, no delivery obligation. The log line was not
evidence of a send:

* the silence-narration filter returns ``{"success": True, "delivered": False}``
  (a successful *drop*), and the normalization block read only ``success``;
* an empty payload skipped the send entirely and still fell into the
  "delivered" branch;
* the log line named the chat but not the lane, so a wrong-thread delivery and
  a phantom one look identical after the fact.

These tests pin the confirmation contract: positive evidence, honest logging,
and fail-closed on nothing-to-send.
"""

import asyncio
import logging
import time
from concurrent.futures import Future
from unittest.mock import MagicMock, patch

import pytest

from cron import scheduler_delivery as sched_delivery
from cron.scheduler import _deliver_result
from cron.scheduler_delivery import _confirm_adapter_delivery
from gateway.config import Platform, PlatformConfig


# ---------------------------------------------------------------------------
# _confirm_adapter_delivery: the contract in isolation
# ---------------------------------------------------------------------------

class _SendResult:
    """Minimal stand-in for an adapter SendResult."""

    def __init__(self, success=True, message_id=None, raw_response=None, **extra):
        self.success = success
        self.message_id = message_id
        self.raw_response = raw_response
        for key, value in extra.items():
            setattr(self, key, value)


class TestConfirmAdapterDelivery:
    def test_none_is_not_delivered(self):
        assert _confirm_adapter_delivery(None, "j1") is False

    def test_missing_success_is_not_delivered(self):
        assert _confirm_adapter_delivery(object(), "j1") is False
        assert _confirm_adapter_delivery({"message_id": 7}, "j1") is False

    def test_explicit_failure_is_not_delivered(self):
        assert _confirm_adapter_delivery(_SendResult(success=False), "j1") is False
        assert _confirm_adapter_delivery({"success": False}, "j1") is False

    def test_positive_evidence_is_delivered_without_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger="cron.scheduler"):
            assert _confirm_adapter_delivery(_SendResult(message_id=1234), "j1") is True
        assert "UNVERIFIED" not in caplog.text

    def test_raw_response_alone_counts_as_evidence(self, caplog):
        with caplog.at_level(logging.WARNING, logger="cron.scheduler"):
            result = _SendResult(raw_response={"ok": True})
            assert _confirm_adapter_delivery(result, "j1") is True
        assert "UNVERIFIED" not in caplog.text

    def test_evidence_free_success_is_accepted_but_warned(self, caplog):
        """Not proof of failure either — accept it, but say so in the log."""
        with caplog.at_level(logging.WARNING, logger="cron.scheduler"):
            assert _confirm_adapter_delivery(_SendResult(), "92e639af907f") is True
        assert "UNVERIFIED" in caplog.text
        assert "92e639af907f" in caplog.text



# ---------------------------------------------------------------------------
# _deliver_result: the live lane end to end
# ---------------------------------------------------------------------------

CHAT_ID = "-1001234567890"


def _job(thread_id=None):
    origin = {"platform": "telegram", "chat_id": CHAT_ID}
    if thread_id is not None:
        origin["thread_id"] = thread_id
    return {
        "id": "92e639af907f",
        "name": "Ghost Delivery",
        "deliver": "origin",
        "origin": origin,
    }


def _gateway_config(relay=False):
    config = MagicMock()
    platforms = {Platform.TELEGRAM: PlatformConfig(enabled=True)}
    if relay:
        platforms[Platform.RELAY] = PlatformConfig(enabled=True)
    config.platforms = platforms
    config.get_home_channel = lambda p: None
    return config


def _adapters(relay=False):
    adapter = MagicMock()
    if relay:
        adapter.fronts_platform = lambda p: p == Platform.TELEGRAM
        return {Platform.RELAY: adapter}
    return {Platform.TELEGRAM: adapter}


RECORDED_VERIFICATION = []


def _record_verification(job, unverified_targets):
    RECORDED_VERIFICATION.append((job["id"], list(unverified_targets)))


def _run(job, content, send_result, relay=False, standalone_result=None, cron_cfg=None, for_failure=False):
    """Drive ``_deliver_result`` over the live lane with a stubbed router.

    Returns ``(error, router_calls, standalone_calls)``. ``cron_cfg`` extends
    the ``cron:`` section handed to the scheduler (default: unwrapped output).
    """
    loop = MagicMock()
    loop.is_running.return_value = True

    def fake_run_coro(coro, _loop):
        future = Future()
        try:
            future.set_result(asyncio.run(coro))
        except BaseException as e:
            future.set_exception(e)
        return future

    router_calls = []
    standalone_calls = []
    RECORDED_VERIFICATION.clear()

    router = MagicMock()

    async def _deliver_to_platform(target, text, metadata, transport=None):
        router_calls.append({"target": target, "text": text, "metadata": metadata})
        return send_result

    router._deliver_to_platform = _deliver_to_platform

    async def _fake_send_to_platform(platform, pconfig, chat_id, text, **kwargs):
        standalone_calls.append({"chat_id": chat_id, "text": text, "kwargs": kwargs})
        return standalone_result if standalone_result is not None else {}

    with patch("gateway.config.load_gateway_config", return_value=_gateway_config(relay)), \
         patch("cron.scheduler.load_config",
               return_value={"cron": {"wrap_response": False, **(cron_cfg or {})}}), \
         patch("cron.scheduler_delivery._record_delivery_verification", side_effect=_record_verification), \
         patch("gateway.delivery.DeliveryRouter", return_value=router), \
         patch("gateway.outbound.send._send_to_platform", _fake_send_to_platform), \
         patch("asyncio.run_coroutine_threadsafe", side_effect=fake_run_coro):
        error = _deliver_result(job, content, adapters=_adapters(relay), loop=loop, for_failure=for_failure)
    return error, router_calls, standalone_calls


class TestFilteredResultIsNotDelivered:
    FILTERED = {"success": True, "filtered": "silence_narration", "delivered": False}

    def test_filtered_dict_does_not_log_a_live_delivery(self, caplog):
        with caplog.at_level(logging.INFO, logger="cron.scheduler"):
            _, router_calls, standalone_calls = _run(_job(), "...", self.FILTERED)

        assert len(router_calls) == 1                     # the live send was attempted
        assert "via live adapter" not in caplog.text      # but never claimed as delivered
        assert len(standalone_calls) == 1                 # fell back instead of lying

    def test_filtered_dict_fails_closed_on_the_relay_lane(self):
        """Relay owns the destination, so there is no fallback — report it."""
        error, _, standalone_calls = _run(_job(), "...", self.FILTERED, relay=True)

        assert error is not None
        assert "unconfirmed result" in error
        assert "silence_narration" in error  # names the filter, not "unknown"
        assert standalone_calls == []

    def test_confirmed_send_result_still_delivers(self, caplog):
        with caplog.at_level(logging.INFO, logger="cron.scheduler"):
            error, router_calls, standalone_calls = _run(
                _job(), "Nightly report.", _SendResult(message_id=1234),
            )

        assert error is None
        assert len(router_calls) == 1
        assert standalone_calls == []
        assert "via live adapter" in caplog.text


class TestEmptyPayloadFailsClosed:

    def test_empty_payload_never_reaches_the_standalone_sender(self, caplog):
        """The native fallback must not re-open the hole the live lane closed.

        Telegram's adapter returns ``SendResult(success=True)`` for empty
        content without an API call, so an unguarded fallback would log a
        standalone "delivered" for the same phantom payload (#77763).
        """
        with caplog.at_level(logging.INFO, logger="cron.scheduler"):
            error, router_calls, standalone_calls = _run(
                _job(), "   ", _SendResult(message_id=1),
            )

        assert router_calls == []
        assert standalone_calls == []  # _send_to_platform never called
        assert error is not None
        assert "standalone send skipped (empty text and no media)" in error
        assert "delivered to" not in caplog.text

    def test_empty_payload_is_reported_on_the_relay_lane(self):
        error, router_calls, _ = _run(_job(), "", _SendResult(message_id=1), relay=True)

        assert router_calls == []
        assert error is not None
        assert "live adapter send skipped (empty text and no media)" in error




class TestLiveDeliveryIsAFinalNotification:
    """Cron output is a final user-visible delivery, not a progress send.

    Telegram's adapter defaults to ``_notifications_mode = "important"`` and
    sends with ``disable_notification=True`` unless ``metadata["notify"]`` is
    set — so a cron brief without the marker lands silently, which users
    report as "never delivered" (#77763 thread, #58258 typing bubble). The
    marker must ride both the text route and the media route, in every
    Telegram routing mode.
    """

    def test_forum_topic_route_keeps_thread_and_notify(self):
        _, router_calls, _ = _run(
            _job(thread_id="99"), "Nightly report.", _SendResult(message_id=1),
        )
        metadata = router_calls[0]["metadata"]
        assert metadata["thread_id"] == "99"
        assert metadata["notify"] is True

    def test_media_route_metadata_carries_notify(self, tmp_path):
        media = tmp_path / "report.png"
        media.write_bytes(b"\x89PNG\r\n\x1a\n")
        sent = []

        def fake_send_media(adapter, chat_id, media_files, metadata, loop, job, platform=None,
                            force_document=False):
            sent.append({"media": list(media_files), "metadata": metadata})
            return []

        with patch("cron.scheduler_delivery._send_media_via_adapter", side_effect=fake_send_media), \
             patch("gateway.platforms.base.BasePlatformAdapter.filter_media_delivery_paths",
                   side_effect=lambda files: files):
            error, router_calls, _ = _run(
                _job(), f"Nightly report.\nMEDIA:{media}", _SendResult(message_id=1),
            )

        assert error is None
        assert len(router_calls) == 1
        assert len(sent) == 1
        assert sent[0]["metadata"]["notify"] is True


class TestNotifyIsConfigurable:
    """``cron.delivery.notify`` (config.yaml) gates the notify marker.

    The current behaviour (push notification) stays the default; only an
    explicit ``false`` restores silent deliveries. The knob rides both the
    text route and the media route so the two never disagree.
    """


    def test_explicit_false_disables_notify_on_text_route(self):
        _, router_calls, _ = _run(
            _job(thread_id="99"), "Nightly report.", _SendResult(message_id=1),
            cron_cfg={"delivery": {"notify": False}},
        )
        metadata = router_calls[0]["metadata"]
        assert metadata["notify"] is False
        assert metadata["thread_id"] == "99"  # routing untouched

    def test_explicit_false_disables_notify_on_media_route(self, tmp_path):
        media = tmp_path / "report.png"
        media.write_bytes(b"\x89PNG\r\n\x1a\n")
        sent = []

        def fake_send_media(adapter, chat_id, media_files, metadata, loop, job, platform=None,
                            force_document=False):
            sent.append(metadata)
            return []

        with patch("cron.scheduler_delivery._send_media_via_adapter", side_effect=fake_send_media), \
             patch("gateway.platforms.base.BasePlatformAdapter.filter_media_delivery_paths",
                   side_effect=lambda files: files):
            _run(
                _job(), f"Nightly report.\nMEDIA:{media}", _SendResult(message_id=1),
                cron_cfg={"delivery": {"notify": False}},
            )
        assert sent[0]["notify"] is False

    @pytest.mark.parametrize("cron_cfg", [
        {"delivery": None},            # `delivery:` with no body parses to null
        {"delivery": "yes"},           # malformed scalar
        {"delivery": {"notify": None}},  # `notify:` with no value
    ])
    def test_malformed_section_keeps_the_default(self, cron_cfg):
        _, router_calls, _ = _run(_job(), "Nightly report.", _SendResult(message_id=1), cron_cfg=cron_cfg)
        assert router_calls[0]["metadata"]["notify"] is True



class TestUnverifiedDeliveryIsRecordedOnTheJob:
    """An evidence-free ack is accepted, but the state must reach the job
    record (and from there ``hermes cron list`` / ``cron doctor``), not only a
    WARNING log line."""

    def test_evidence_free_ack_records_the_target(self):
        error, _, _ = _run(_job(), "Nightly report.", _SendResult())
        assert error is None
        assert RECORDED_VERIFICATION == [("92e639af907f", [f"telegram:{CHAT_ID}"])]

    def test_positive_evidence_clears_the_marker(self):
        error, _, _ = _run(_job(), "Nightly report.", _SendResult(message_id=1234))
        assert error is None
        assert RECORDED_VERIFICATION == [("92e639af907f", [])]


    def test_recorder_clears_a_stale_marker(self):
        with patch("cron.jobs.update_job") as update_job:
            sched_delivery._record_delivery_verification({"id": "j1", "last_delivery_unverified": ["slack:C1"]}, [])
            update_job.assert_called_once_with("j1", {"last_delivery_unverified": None})





class TestStandaloneSendIsBounded:
    """The standalone fallback lane must not wait on its send unbounded (#115469).

    ``_send_to_platform``'s gateway-loop dispatch awaits with a deliberate no-timeout shield
    whose comment assumes an outer ``run_async`` bound — but this lane's outer runner is a bare
    ``asyncio.run``, so a mid-reconnect transport pinned the run (and the restart drain behind
    it) for hours while the job's script had finished in seconds.
    """

    @staticmethod
    def _deliver_standalone(sender, cron_cfg):
        """Drive the production entry point with no live adapters (the standalone lane)."""
        with patch("gateway.config.load_gateway_config", return_value=_gateway_config()), \
             patch("cron.scheduler.load_config",
                   return_value={"cron": {"wrap_response": False, **cron_cfg}}), \
             patch("cron.scheduler_delivery._record_delivery_verification"), \
             patch("gateway.outbound.send._send_to_platform", sender):
            return _deliver_result(_job(), "Nightly report.")

    def test_hung_send_is_released_at_the_configured_bound(self, caplog):
        async def _hang(*_args, **_kwargs):
            await asyncio.Event().wait()  # transport mid-reconnect: the send never resolves

        with caplog.at_level(logging.INFO, logger="cron.scheduler"):
            started = time.monotonic()
            error = self._deliver_standalone(_hang, {"standalone_send_timeout_seconds": 1})

        assert time.monotonic() - started < 30  # released at the bound, not never
        assert error is not None
        assert "timed out after 1s" in error
        assert "in flight" in error  # an un-cancelled shielded send may still land
        assert "via live adapter" not in caplog.text and "delivered to" not in caplog.text

    def test_a_slow_media_upload_that_lands_is_reported_delivered(self, tmp_path, caplog):
        """The bound grows with the attachment the way the gateway's upload deadline does: a platform
        answers only once the file arrived, so a fixed cap reported a delivered file as failed."""
        media = tmp_path / "export.pdf"
        with open(media, "wb") as f:
            f.truncate(1024 * 1024)  # 8 s at the 128 KiB/s floor rate: the bound becomes 1 + 12 s

        async def _slow_upload(*_args, **_kwargs):
            await asyncio.sleep(2)  # health: allow HX013 -- an upload outlasting the configured bound IS the case
            return {"success": True, "message_id": 7}

        with patch("gateway.platforms.base.BasePlatformAdapter.filter_media_delivery_paths",
                   side_effect=lambda files, **_kw: files), \
             patch("gateway.config.load_gateway_config", return_value=_gateway_config()), \
             patch("cron.scheduler.load_config", return_value={
                 "cron": {"wrap_response": False, "standalone_send_timeout_seconds": 1}}), \
             patch("cron.scheduler_delivery._record_delivery_verification"), \
             patch("gateway.outbound.send._send_to_platform", _slow_upload), \
             caplog.at_level(logging.INFO, logger="cron.scheduler"):
            error = _deliver_result(_job(), f"Nightly report.\nMEDIA:{media}")

        assert error is None
        assert f"delivered to telegram:{CHAT_ID}" in caplog.text

    def test_a_timely_send_is_unaffected(self, caplog):
        async def _ok(*_args, **_kwargs):
            return {"success": True, "message_id": 7}

        with caplog.at_level(logging.INFO, logger="cron.scheduler"):
            error = self._deliver_standalone(_ok, {})

        assert error is None
        assert f"delivered to telegram:{CHAT_ID}" in caplog.text


@pytest.mark.parametrize("cron_cfg,expected", [(None, True), ({"delivery": {"notify": False}}, False)])
def test_standalone_fallback_carries_the_cron_notify_choice(cron_cfg, expected):
    """The live lane sends ``metadata["notify"] = cron.delivery.notify``; the standalone fallback
    must pass the same choice, or a brief that buzzes in-process lands silently out of process."""
    _, _, standalone_calls = _run(_job(), "Nightly report.", {"success": True, "filtered": "x", "delivered": False},
                                  cron_cfg=cron_cfg)

    assert [call["kwargs"]["notify"] for call in standalone_calls] == [expected]


class TestDeadOriginThreadForgotten:
    """#170778: a Telegram DM topic the adapter reports gone is dropped from the origin so the
    next fire delivers to the chat instead of re-adopting the dead topic."""

    def test_thread_fallback_clears_the_origin_thread(self):
        job = _job("631677")
        result = _SendResult(message_id=1234, raw_response={
            "thread_fallback": True, "requested_thread_id": "631677"})
        with patch("cron.jobs.get_job", return_value={"id": job["id"], "origin": dict(job["origin"])}), \
                patch("cron.jobs.update_job") as update_job:
            error, router_calls, _ = _run(job, "Nightly report.", result)
        assert error is not None and "was not found" in error
        assert len(router_calls) == 1
        assert "thread_id" not in job["origin"]
        update_job.assert_called_once_with(job["id"], {"origin": job["origin"]})

    def test_fallback_for_another_lane_keeps_the_origin_thread(self):
        job = _job("631677")
        result = _SendResult(message_id=1234, raw_response={
            "thread_fallback": True, "requested_thread_id": "999"})
        with patch("cron.jobs.update_job") as update_job:
            error, _, _ = _run(job, "Nightly report.", result)
        assert error is not None and "was not found" in error
        assert job["origin"]["thread_id"] == "631677"
        update_job.assert_not_called()

    def test_same_topic_number_on_another_chat_keeps_the_origin_thread(self):
        job = {**_job("17"), "deliver": "telegram:-1009999999999:17"}
        result = _SendResult(message_id=1234, raw_response={
            "thread_fallback": True, "requested_thread_id": "17"})
        with patch("cron.jobs.update_job") as update_job:
            error, _, _ = _run(job, "Nightly report.", result)
        assert error is not None and "was not found" in error
        assert job["origin"]["thread_id"] == "17"
        update_job.assert_not_called()

    def test_standalone_thread_fallback_clears_the_origin_thread(self):
        """The out-of-process lane reports the dead-topic fallback too: its success result clears
        the origin thread and records the 'was not found' delivery error, like the live lane."""
        job = _job("631677")
        live_result = _SendResult(success=False, error="live adapter unavailable")
        standalone = {"success": True, "message_id": 9,
                      "thread_fallback": True, "requested_thread_id": 631677}
        with patch("cron.jobs.get_job", return_value={"id": job["id"], "origin": dict(job["origin"])}), \
                patch("cron.jobs.update_job") as update_job:
            error, router_calls, standalone_calls = _run(
                job, "Nightly report.", live_result, standalone_result=standalone)
        assert len(router_calls) == 1 and len(standalone_calls) == 1
        assert error is not None and "was not found" in error
        assert "thread_id" not in job["origin"]
        update_job.assert_called_once_with(job["id"], {"origin": job["origin"]})

    def test_standalone_fallback_for_another_lane_keeps_the_origin_thread(self):
        """A dead thread on an explicitly addressed non-origin lane must not clear the origin."""
        job = {**_job("17"), "deliver": "telegram:-1009999999999:17"}
        live_result = _SendResult(success=False, error="live adapter unavailable")
        standalone = {"success": True, "message_id": 9,
                      "thread_fallback": True, "requested_thread_id": 17}
        with patch("cron.jobs.update_job") as update_job:
            error, _, standalone_calls = _run(
                job, "Nightly report.", live_result, standalone_result=standalone)
        assert len(standalone_calls) == 1
        assert error is not None and "was not found" in error
        assert job["origin"]["thread_id"] == "17"
        update_job.assert_not_called()

    def test_media_thread_fallback_clears_the_origin_thread(self, tmp_path):
        """A media-only delivery whose adapter fell back to the chat root clears the origin thread
        and records the dead-thread delivery error."""
        media = tmp_path / "report.png"
        media.write_bytes(b"\x89PNG\r\n\x1a\n")
        job = _job("631677")
        sent = []

        def fake_send_media(adapter, chat_id, media_files, metadata, loop, job_arg, platform=None,
                            force_document=False):
            sent.append(list(media_files))
            job_arg["_media_thread_fallback"] = "631677"
            return []

        with patch("cron.scheduler_delivery._send_media_via_adapter", side_effect=fake_send_media), \
                patch("gateway.platforms.base.BasePlatformAdapter.filter_media_delivery_paths",
                      side_effect=lambda files, **_kw: files), \
                patch("cron.jobs.get_job", return_value={"id": job["id"], "origin": dict(job["origin"])}), \
                patch("cron.jobs.update_job") as update_job:
            error, _, _ = _run(job, f"Nightly report.\nMEDIA:{media}", _SendResult(message_id=1234))
        assert len(sent) == 1
        assert error is not None and "was not found" in error and "fell back to the chat root" in error
        assert "thread_id" not in job["origin"]
        update_job.assert_called_once_with(job["id"], {"origin": job["origin"]})

    @staticmethod
    def _target(job, chat_id, thread_id, origin_target=False):
        from cron.scheduler_delivery import _TargetDelivery
        return _TargetDelivery(
            job=job, platform=Platform.TELEGRAM, platform_name="telegram", chat_id=chat_id,
            thread_id=thread_id, transport=None, pconfig=None, runtime_adapter=MagicMock(),
            target_adapters={}, config=MagicMock(), loop=MagicMock(), notify_delivery=False,
            origin=job.get("origin", {}), origin_target=origin_target, origin_user_id=None,
            is_dm_target=True, mirror_text="", mirror_this_target=False, in_channel_surface=False,
            inchannel_continuable=False, opened_thread_id=None)

    def test_media_thread_fallback_does_not_leak_to_the_next_target_when_a_send_raises(self, tmp_path):
        """F3: a media send that raises after recording a dead topic must not hand the stale marker
        to the next broadcast target (which would record/clear a dead thread it never hit)."""
        from cron.scheduler_delivery import _live_send_media

        media = tmp_path / "a.pdf"
        media.write_bytes(b"%PDF-1.4")
        job = {"id": "j1", "origin": {"platform": "telegram", "chat_id": "111", "thread_id": "631677"}}
        first = self._target(job, "111", "631677", origin_target=True)
        second = self._target(job, "222", "17")
        calls = []

        def fake_send_media(adapter, chat_id, media_files, metadata, loop, job_arg, platform=None,
                            force_document=False):
            calls.append(chat_id)
            if len(calls) == 1:
                job_arg["_media_thread_fallback"] = "631677"
                raise TimeoutError("upload hung")
            return []

        first_errors, second_errors, unverified = [], [], []
        with patch("cron.scheduler_delivery._send_media_via_adapter", side_effect=fake_send_media), \
                patch("cron.jobs.get_job", return_value={"id": "j1", "origin": dict(job["origin"])}), \
                patch("cron.jobs.update_job") as update_job:
            with pytest.raises(TimeoutError):
                _live_send_media(first, {}, [(str(media), False)], first_errors, unverified)
            _live_send_media(second, {}, [(str(media), False)], second_errors, unverified)

        assert calls == ["111", "222"]
        assert "_media_thread_fallback" not in job
        assert any("631677" in e and "was not found" in e for e in first_errors)
        assert any("delivery via chat root unconfirmed" in e for e in first_errors)
        assert not any("was not found" in e for e in second_errors)
        assert "thread_id" not in job["origin"]
        update_job.assert_called_once_with("j1", {"origin": job["origin"]})

    def test_media_ack_lost_is_recorded_as_unverified_and_popped_when_a_send_raises(self, tmp_path):
        """F3: a raising media send that sets _media_ack_lost marks the target unverified and
        consumes the key in the same finally (no leak to the next target)."""
        from cron.scheduler_delivery import _live_send_media

        media = tmp_path / "a.pdf"
        media.write_bytes(b"%PDF-1.4")
        job = {"id": "j1", "origin": {"platform": "telegram", "chat_id": "111"}}
        first = self._target(job, "111", "631677")
        second = self._target(job, "222", "17")
        calls = []

        def fake_send_media(adapter, chat_id, media_files, metadata, loop, job_arg, platform=None,
                            force_document=False):
            calls.append(chat_id)
            if len(calls) == 1:
                job_arg["_media_ack_lost"] = True
                raise TimeoutError("upload hung")
            return []

        first_errors, second_errors, unverified = [], [], []
        with patch("cron.scheduler_delivery._send_media_via_adapter", side_effect=fake_send_media):
            with pytest.raises(TimeoutError):
                _live_send_media(first, {}, [(str(media), False)], first_errors, unverified)
            _live_send_media(second, {}, [(str(media), False)], second_errors, unverified)

        assert calls == ["111", "222"]
        assert "_media_ack_lost" not in job
        assert unverified == [first.where]
        assert first_errors == [] and second_errors == []

    def test_ambiguous_media_chat_root_fallback_reports_unconfirmed(self, tmp_path):
        """Finding 4: a lost chat-root ack after a dead-topic fallback is not a delivery."""
        from cron.scheduler_delivery import _live_send_media

        media = tmp_path / "report.png"
        media.write_bytes(b"\x89PNG\r\n\x1a\n")
        job = _job("631677")
        target = self._target(job, CHAT_ID, "631677", origin_target=True)
        errors, unverified = [], []

        def fake_send_media(adapter, chat_id, media_files, metadata, loop, job_arg, platform=None,
                            force_document=False):
            job_arg["_media_thread_fallback"] = "631677"
            job_arg["_media_thread_fallback_delivered"] = False
            job_arg["_media_ack_lost"] = True
            return []

        with patch("cron.scheduler_delivery._send_media_via_adapter", side_effect=fake_send_media), \
                patch("cron.jobs.get_job", return_value={"id": job["id"], "origin": dict(job["origin"])}), \
                patch("cron.jobs.update_job"):
            _live_send_media(target, {}, [(str(media), False)], errors, unverified)

        assert any("delivery via chat root unconfirmed" in e for e in errors)
        assert not any("fell back to the chat root" in e for e in errors)
        assert unverified == [target.where]
        assert "_media_thread_fallback_delivered" not in job
        assert "_media_thread_fallback" not in job and "_media_ack_lost" not in job

    def test_partial_media_batch_keeps_confirmed_chat_root_fallback(self, tmp_path):
        """Finding 4: a confirmed root fallback on one file is not erased by another file's failure."""
        from cron.scheduler_delivery import _live_send_media

        media = tmp_path / "report.png"
        media.write_bytes(b"\x89PNG\r\n\x1a\n")
        job = _job("631677")
        target = self._target(job, CHAT_ID, "631677", origin_target=True)
        errors, unverified = [], []

        def fake_send_media(adapter, chat_id, media_files, metadata, loop, job_arg, platform=None,
                            force_document=False):
            job_arg["_media_thread_fallback"] = "631677"
            job_arg["_media_thread_fallback_delivered"] = True
            return ["media send failed for b.png: flood control"]

        with patch("cron.scheduler_delivery._send_media_via_adapter", side_effect=fake_send_media), \
                patch("cron.jobs.get_job", return_value={"id": job["id"], "origin": dict(job["origin"])}), \
                patch("cron.jobs.update_job"):
            _live_send_media(target, {}, [(str(media), False)], errors, unverified)

        assert any("fell back to the chat root" in e for e in errors)
        assert not any("delivery via chat root unconfirmed" in e for e in errors)
        assert any("media send failed for b.png" in e for e in errors)

    def test_standalone_uncertain_thread_fallback_reports_unconfirmed(self):
        """Finding 4: a standalone send whose delivery is uncertain does not claim the chat root."""
        job = _job("631677")
        live_result = _SendResult(success=False, error="live adapter unavailable")
        standalone = {"success": True, "thread_fallback": True, "requested_thread_id": 631677,
                      "delivery": "uncertain"}
        with patch("cron.jobs.get_job", return_value={"id": job["id"], "origin": dict(job["origin"])}), \
                patch("cron.jobs.update_job"):
            error, router_calls, standalone_calls = _run(
                job, "Nightly report.", live_result, standalone_result=standalone)
        assert len(router_calls) == 1 and len(standalone_calls) == 1
        assert error is not None and "was not found" in error
        assert "delivery via chat root unconfirmed" in error
        assert "fell back to the chat root" not in error

    def test_unverified_text_fallback_reports_unconfirmed(self):
        """Finding 4: a text fallback acked without delivery evidence is not claimed delivered."""
        job = _job("631677")
        result = _SendResult(message_id=1234, raw_response={
            "thread_fallback": True, "requested_thread_id": "631677"})

        def confirm_with_gap(send_result, job_id="?", unverified=None):
            if unverified is not None:
                unverified.append(True)
            return True

        with patch("cron.scheduler_delivery._confirm_adapter_delivery", side_effect=confirm_with_gap), \
                patch("cron.jobs.get_job", return_value={"id": job["id"], "origin": dict(job["origin"])}), \
                patch("cron.jobs.update_job"):
            error, router_calls, _ = _run(job, "Nightly report.", result)

        assert len(router_calls) == 1
        assert error is not None and "was not found" in error
        assert "delivery via chat root unconfirmed" in error
        assert "fell back to the chat root" not in error
        assert RECORDED_VERIFICATION == [(job["id"], [f"telegram:{CHAT_ID}:631677"])]


def _run_with_mid_send_import(job, job_id, new_origin):
    """Drive ``_deliver_result`` over the real cron store with a send that imports a moved
    origin mid-flight: only the remote send is substituted.

    Inside the send the same job is merged through ``import_job_definitions`` with the
    authored ``new_origin`` (same schedule), exactly as a profile distribution does, then the
    adapter reports the dead-topic fallback for the route this fire started with.
    """
    from cron import jobs as cron_jobs
    from cron.job_definition import import_job_definitions

    loop = MagicMock()
    loop.is_running.return_value = True

    def fake_run_coro(coro, _loop):
        future = Future()
        try:
            future.set_result(asyncio.run(coro))
        except BaseException as e:
            future.set_exception(e)
        return future

    router = MagicMock()

    async def _deliver_to_platform(target, text, metadata, transport=None):
        local = cron_jobs.get_job(job_id)
        import_job_definitions(
            {job_id: {**local, "origin": dict(new_origin)}},
            paused_reason="Installed from a profile distribution; review it, then resume.")
        return _SendResult(message_id="42", raw_response={
            "thread_fallback": True,
            "requested_thread_id": str(job["origin"]["thread_id"])})

    router._deliver_to_platform = _deliver_to_platform

    with patch("gateway.config.load_gateway_config", return_value=_gateway_config()), \
            patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}), \
            patch("cron.scheduler_delivery._record_delivery_verification"), \
            patch("gateway.delivery.DeliveryRouter", return_value=router), \
            patch("gateway.outbound.send._send_to_platform", MagicMock()), \
            patch("asyncio.run_coroutine_threadsafe", side_effect=fake_run_coro):
        return _deliver_result(job, "Nightly report.", adapters=_adapters(), loop=loop)


class TestDeadOriginThreadForgottenAcrossAConcurrentImport:
    """#170900 F1: the persisted compare-and-clear matches the route the send was attempted on.

    Telegram topic numbers are chat-local. A profile-distribution import inside the send can
    move the job to another chat that reuses the same number, or rename the same route's chat.
    The old receipt must only spend the topic of the route it actually tried.
    """

    @staticmethod
    def _job_with_origin(origin):
        from cron import jobs as cron_jobs
        return cron_jobs.create_job(
            "Nightly report.", "0 9 * * *", name="Nightly", deliver="origin", origin=dict(origin))

    def test_import_moving_the_same_topic_number_to_another_chat_keeps_the_new_topic(self, tmp_path):
        from cron import jobs as cron_jobs
        old_origin = {"platform": "telegram", "chat_id": "-100123", "chat_name": "Old",
                      "thread_id": "17"}
        new_origin = {"platform": "telegram", "chat_id": "-100456", "chat_name": "New",
                      "thread_id": "17"}
        with cron_jobs.use_cron_store(tmp_path):
            job = self._job_with_origin(old_origin)
            job_id = job["id"]
            error = _run_with_mid_send_import(job, job_id, new_origin)

            assert error is not None and "was not found" in error
            stored = cron_jobs.get_job(job_id)
            assert stored["origin"]["chat_id"] == "-100456"
            assert stored["origin"]["chat_name"] == "New"
            assert stored["origin"].get("thread_id") == "17"  # not spent by the old chat's receipt
            targets = sched_delivery._resolve_delivery_targets(stored)
            assert [(t["platform"], t["chat_id"], t["thread_id"]) for t in targets] == [
                ("telegram", "-100456", "17")]

    def test_import_renaming_the_same_route_still_clears_the_dead_thread(self, tmp_path):
        from cron import jobs as cron_jobs
        old_origin = {"platform": "telegram", "chat_id": "-100123", "chat_name": "Old",
                      "thread_id": "17"}
        renamed = {"platform": "telegram", "chat_id": "-100123", "chat_name": "Renamed",
                   "thread_id": "17"}
        with cron_jobs.use_cron_store(tmp_path):
            job = self._job_with_origin(old_origin)
            job_id = job["id"]
            error = _run_with_mid_send_import(job, job_id, renamed)

            assert error is not None and "was not found" in error
            stored = cron_jobs.get_job(job_id)
            assert stored["origin"]["chat_name"] == "Renamed"
            assert "thread_id" not in stored["origin"]
            targets = sched_delivery._resolve_delivery_targets(stored)
            assert [(t["platform"], t["chat_id"], t["thread_id"]) for t in targets] == [
                ("telegram", "-100123", None)]
@pytest.mark.parametrize("failure,expected", [(False, "cron_j_run"), (True, None)])
def test_standalone_fallback_names_the_runs_session(failure, expected):
    """As the live lane's ``metadata["session_id"]``: a channel that keeps a transcript per delivery links the
    run instead of saving a copy. A failure notice is not the run's answer, so it names none."""
    _, _, standalone_calls = _run({**_job(), "_run_session_id": "cron_j_run"}, "Nightly report.",
                                  {"success": True, "filtered": "x", "delivered": False}, for_failure=failure)

    assert [call["kwargs"].get("session_id") for call in standalone_calls] == [expected]


class TestThreadedSendWithAnSdkRawResponse:
    """``raw_response`` is adapter-owned: only a dict can carry ``thread_fallback``."""

    def test_confirmed_send_is_not_repeated_standalone(self):
        result = _SendResult(message_id="om_1", raw_response=object())
        error, router_calls, standalone_calls = _run(_job(thread_id="99"), "Nightly report.", result)

        assert error is None
        assert len(router_calls) == 1
        assert standalone_calls == []

    def test_dict_thread_fallback_is_still_reported(self):
        result = _SendResult(message_id=1, raw_response={"thread_fallback": True})
        error, _, standalone_calls = _run(_job(thread_id="99"), "Nightly report.", result)

        assert "configured thread_id 99" in error
        assert standalone_calls == []
