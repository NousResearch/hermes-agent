"""Exercise both SMS entry points against a disposable profile and a recording Twilio stub."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import UTC, datetime
import json
import logging
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import PlatformConfig
from hermes_constants import get_hermes_home
from plugins.platforms.sms import adapter, limits

SID = "AC" + "a" * 32
DESTINATION = "+12025550101"


def configure(**values):
    path = get_hermes_home() / "config.yaml"
    limits = {"enabled": True, **values}
    path.write_text(json.dumps({"platforms": {"sms": {"extra": {"send_limits": limits}}}}))


@pytest.fixture
def twilio(monkeypatch):
    for key, value in (("TWILIO_ACCOUNT_SID", SID), ("TWILIO_AUTH_TOKEN", "fake"),
                       ("TWILIO_PHONE_NUMBER", "+12025550102")):
        monkeypatch.setenv(key, value)
    record = {"category": "totalprice", "account_sid": SID, "price_unit": "usd", "price": "17.98",
              "start_date": datetime.now(UTC).strftime("%Y-%m-01")}
    session = Mock()
    session.get.return_value = nullcontext(Mock(status=200, json=AsyncMock(return_value={"usage_records": [record]})))
    session.post.return_value = nullcontext(Mock(status=201, json=AsyncMock(return_value={"sid": "SM1"})))
    monkeypatch.setattr(adapter, "_new_session", lambda **kw: nullcontext(session))
    sms = adapter.SmsAdapter(PlatformConfig(enabled=True))
    sms._http_session = session
    return sms, session, record


@pytest.mark.asyncio
async def test_last_segment_shared_by_gateway_and_standalone(twilio, caplog):
    sms, session, record = twilio
    configure()
    with caplog.at_level(logging.WARNING):
        assert (await sms.send(DESTINATION, "first")).success
        record["price"] = "17.00"  # delayed refresh must not release our reservation
        result = await adapter._standalone_send(sms.config, DESTINATION, "second")
    assert "monthly" in result["error"] and not result.get("retryable")
    assert "warning threshold" in caplog.text
    session.post.assert_called_once()


@pytest.mark.asyncio
async def test_no_partial_post_or_plain_text_retry_when_whole_reply_would_cross_cutoff(twilio):
    sms, session, _ = twilio
    configure()
    result = await sms._send_with_retry(DESTINATION, "x" * 1700)
    assert not result.success and "monthly" in result.error
    session.get.assert_called_once()
    session.post.assert_not_called()


@pytest.mark.asyncio
async def test_edit_on_disk_applies_to_next_send_and_does_not_reset_usage(twilio):
    sms, session, _ = twilio
    configure(enabled=False)
    assert (await sms.send(DESTINATION, "unmetered")).success
    session.get.assert_not_called()
    configure()
    assert (await adapter._standalone_send(sms.config, DESTINATION, "first"))["success"]
    configure(monthly_cents=2100)
    assert (await sms.send(DESTINATION, "second")).success
    configure()
    assert not (await sms.send(DESTINATION, "third")).success
    assert session.post.call_count == 3


@pytest.mark.parametrize(("message", "count"), [
    ("a" * 160, 1), ("a" * 161, 2), ("€" * 81, 2), ("a" * 152 + "^" + "a" * 152, 3),
    ("界" * 70, 1), ("界" * 71, 2), ("😀" * 35, 1), ("😀" * 67, 3),
])
def test_segment_boundaries(message, count):
    assert limits.segments(message) == count


@pytest.mark.asyncio
async def test_dupes_use_formatted_body_and_do_not_consume_burst(twilio):
    sms, session, record = twilio
    record["price"] = "0"
    configure(burst_messages=2)
    assert (await sms.send(DESTINATION, "**hello**")).success
    duplicate = await adapter._standalone_send(sms.config, DESTINATION, "hello")
    assert "duplicate" in duplicate["error"]
    assert (await sms.send("+12025550103", "hello")).success
    assert "burst" in (await sms.send(DESTINATION, "another")).error
    assert session.post.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_record", [
    {"price_unit": "gbp"}, {"price": "NaN"}, {"price": "-1"}, {"account_sid": "another"},
    {"category": "other"}, {"start_date": "2000-01-01"}, {"price": "17.9801"},
])
async def test_unverifiable_or_over_budget_usage_is_never_posted(twilio, bad_record):
    sms, session, record = twilio
    record.update(bad_record)
    configure()
    assert not (await sms.send(DESTINATION, "one")).success
    session.post.assert_not_called()


@pytest.mark.asyncio
async def test_invalid_policy_destination_or_failed_usage_check_blocks_both_paths(twilio):
    sms, session, _ = twilio
    configure(segment_cents=False)
    assert not (await sms.send(DESTINATION, "one")).success
    configure()
    assert not (await sms.send("+442012345678", "two")).success
    session.get.assert_not_called()
    session.get.side_effect = TimeoutError("private")
    result = await adapter._standalone_send(sms.config, DESTINATION, "three")
    assert "blocked" in result["error"] and "private" not in result["error"]
    session.post.assert_not_called()


@pytest.mark.asyncio
async def test_uncertain_post_keeps_the_reservation(twilio):
    sms, session, _ = twilio
    configure()
    session.post.side_effect = TimeoutError("unknown outcome")
    assert not (await sms.send(DESTINATION, "one")).success
    result = await adapter._standalone_send(sms.config, DESTINATION, "two")
    assert "monthly budget" in result["error"]
    session.post.assert_called_once()


@pytest.mark.asyncio
async def test_unavailable_ledger_blocks_before_post(twilio):
    sms, session, _ = twilio
    configure()
    (get_hermes_home() / "sms" / "limits.db").mkdir(parents=True)
    result = await sms.send(DESTINATION, "one")
    assert not result.success and result.error_kind == "forbidden"
    session.post.assert_not_called()


def test_concurrent_senders_can_only_reserve_the_final_segment_once(tmp_path):
    period = datetime.now(UTC).strftime("%Y-%m")
    policy = limits.Limits()

    def reserve(index):
        item = limits.Reservation.for_send(SID, period, 1798, DESTINATION, [str(index)])
        return limits.reserve(tmp_path, policy, item)

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(reserve, range(8)))
    assert results.count(None) == 1
    assert results.count("monthly budget") == 7


def test_utc_rollover_keeps_rolling_guards_and_isolates_profiles(tmp_path, monkeypatch):
    clock = Mock()
    monkeypatch.setattr(limits, "time", clock)
    jan = int(datetime(2027, 1, 1, tzinfo=UTC).timestamp())
    policy = limits.Limits(daily_segments=1)
    previous = limits.Reservation.for_send(SID, "2026-12", 1798, DESTINATION, ["hi"])
    current = limits.Reservation.for_send(SID, "2027-01", 0, DESTINATION, ["hi"])
    clock.time.return_value = jan - 1
    assert limits.reserve(tmp_path, policy, previous) is None
    clock.time.return_value = jan
    assert limits.reserve(tmp_path, policy, previous) == "usage period changed"
    assert limits.reserve(tmp_path, policy, current) == "duplicate message"
    other = tmp_path / "another"
    other.mkdir()
    assert limits.reserve(other, policy, current) is None
    clock.time.return_value = jan + 299
    assert limits.reserve(tmp_path, policy, current) is None
    assert limits.reserve(tmp_path, policy, current) == "daily segment limit"
