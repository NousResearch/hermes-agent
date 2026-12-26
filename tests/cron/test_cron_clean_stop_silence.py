"""Cron bookkeeping keeps a clean-stop silent run successful and undelivered.

The agent reports a scheduled cron turn whose provider stopped cleanly with no reply
as the existing ``[SILENT]`` no-reply marker. Local and Telegram targets must both
suppress delivery, and the run must stay ``ok`` rather than being flipped to
``EMPTY_RESPONSE_ERROR``. An empty answer without that marker is still a failure.
"""

import pytest

from cron import scheduler
from cron.scheduler import _final_response_from_result, _is_cron_silence_response
from cron.scheduler_bookkeeping import EMPTY_RESPONSE_ERROR, fail_empty_response


class _AIAgent:
    pass


def _result(final_response):
    return {
        "final_response": final_response, "failed": False, "completed": True,
        "turn_exit_reason": "text_response(finish_reason=stop)", "model": "test/model",
        "messages": [], "api_calls": 1,
    }


def test_clean_cron_silent_marker_is_deliverable_silence_not_a_failure():
    answer = _final_response_from_result(_result("[SILENT]"), "job1", "disk-check", _AIAgent)

    assert answer == "[SILENT]"
    assert _is_cron_silence_response(answer)
    d = scheduler._RunDelivery(job={"id": "job1", "name": "disk-check"}, success=True, error=None)
    fail_empty_response(d, answer)
    assert d.success is True
    assert d.error is None


def test_blank_cron_answer_without_the_marker_is_still_a_failure():
    answer = _final_response_from_result(_result(""), "job1", "disk-check", _AIAgent)

    assert answer == ""
    d = scheduler._RunDelivery(job={"id": "job1", "name": "disk-check"}, success=True, error=None)
    fail_empty_response(d, answer)
    assert d.success is False
    assert d.error == EMPTY_RESPONSE_ERROR


def test_non_empty_normal_cron_reply_still_delivers():
    answer = _final_response_from_result(_result("Disk is 91% full."), "job1", "disk-check", _AIAgent)

    assert answer == "Disk is 91% full."
    assert not _is_cron_silence_response(answer)


@pytest.mark.parametrize("deliver", ["local", "telegram:12345"])
def test_clean_cron_silent_marker_suppresses_delivery_for_local_and_telegram(
    tmp_path, monkeypatch, deliver,
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    job = {
        "id": "job1", "name": "disk-check", "prompt": "Check the disk",
        "deliver": deliver, "schedule": {"kind": "interval", "minutes": 1},
    }
    d = scheduler._RunDelivery(job=job, success=True, error=None)
    sent = []
    monkeypatch.setattr(scheduler, "_deliver_result", lambda *a, **k: sent.append((a, k)))

    scheduler._save_compose_deliver(
        d, scheduler._FireOwnership(job), "[SILENT]", "raw output",
        adapters=None, loop=None, verbose=False, execution_token=None,
    )
    fail_empty_response(d, "[SILENT]")

    assert d.success is True
    assert d.error is None
    assert d.should_deliver is False
    assert d.delivery_attempted is False
    assert sent == []
