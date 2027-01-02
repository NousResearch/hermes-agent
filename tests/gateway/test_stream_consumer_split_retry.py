"""Split first-send rate-limit retry and delivered-head preservation (#177668)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig


def _long_words(count: int = 340) -> tuple[list[str], str]:
    words = [f"w{i:03d}" for i in range(count)]
    return words, " ".join(words)


def _make_adapter(handler):
    return SimpleNamespace(
        MAX_MESSAGE_LENGTH=800,
        send=handler,
        truncate_message=BasePlatformAdapter.truncate_message,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("refuse_call", [0, 1, 2])
async def test_split_first_send_retries_rate_limited_head_in_place(refuse_call):
    expected, text = _long_words()
    attempts: list[str] = []
    received: list[str] = []

    async def send(chat_id, content, **kwargs):
        words = [w for w in content.split() if w.startswith("w")]
        reject = len(attempts) + 1 == refuse_call
        attempts.append(words[0] + ("-" if reject else "+"))
        if reject:
            return SendResult(success=False, error="Too many requests", retry_after=0.001)
        received.extend(words)
        return SendResult(success=True, message_id=str(len(attempts)))

    consumer = GatewayStreamConsumer(_make_adapter(send), "chat", StreamConsumerConfig())
    consumer.on_delta(text)
    consumer.finish(text)
    await consumer.run()

    assert received == expected
    assert consumer.final_response_sent is True
    assert consumer.final_content_delivered is True
    if refuse_call == 0:
        assert attempts == ["w000+", "w136+", "w272+"]
    elif refuse_call == 1:
        assert attempts == ["w000-", "w000+", "w136+", "w272+"]
    else:
        assert attempts == ["w000+", "w136-", "w136+", "w272+"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        SendResult(success=False, error="Forbidden", raw_response={"permanent": True}),
        SendResult(success=False, error="Too many requests", retry_after=0.001),
    ],
    ids=["permanent", "exhausted_retry"],
)
async def test_split_first_send_failure_on_second_head_drops_confirmed_prefix(failure):
    _expected, text = _long_words()
    attempts: list[str] = []

    async def send(chat_id, content, **kwargs):
        words = [w for w in content.split() if w.startswith("w")]
        if words[0] == "w000":
            attempts.append("w000+")
            return SendResult(success=True, message_id="1")
        attempts.append(words[0] + "-")
        return failure

    consumer = GatewayStreamConsumer(_make_adapter(send), "chat", StreamConsumerConfig())
    consumer.on_delta(text)
    consumer.finish(text)
    await consumer.run()

    assert attempts[0] == "w000+"
    assert attempts.count("w000+") == 1
    assert len(attempts) == (2 if failure.raw_response else 3)
    assert "w000" not in consumer._accumulated
    assert consumer._accumulated.startswith("w136")
    assert consumer._already_sent is True
    assert consumer._turn_split_delivery is True
    assert consumer.final_response_sent is False
    assert consumer.final_content_delivered is False
    assert consumer.delivered_final_matches(text) is False


@pytest.mark.asyncio
async def test_split_first_send_long_retry_after_does_not_sleep_or_resend_prefix():
    _expected, text = _long_words()
    attempts: list[str] = []
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    async def send(chat_id, content, **kwargs):
        words = [w for w in content.split() if w.startswith("w")]
        if words[0] == "w000":
            attempts.append("w000+")
            return SendResult(success=True, message_id="1")
        attempts.append(words[0] + "-")
        return SendResult(success=False, error="Too many requests", retry_after=999.0)

    consumer = GatewayStreamConsumer(_make_adapter(send), "chat", StreamConsumerConfig())
    consumer.on_delta(text)
    consumer.finish(text)
    with patch("gateway.stream_consumer_fallback.asyncio.sleep", side_effect=fake_sleep):
        await consumer.run()

    assert attempts == ["w000+", "w136-"]
    assert sleeps == []
    assert "w000" not in consumer._accumulated
    assert consumer._accumulated.startswith("w136")
    assert consumer.final_content_delivered is False


@pytest.mark.asyncio
async def test_split_first_send_uncertain_second_head_is_not_retried_or_duplicated():
    expected, text = _long_words()
    attempts: list[str] = []
    received: list[str] = []

    async def send(chat_id, content, **kwargs):
        words = [w for w in content.split() if w.startswith("w")]
        if words[0] == "w136":
            attempts.append("w136?")
            received.extend(words)
            return SendResult(success=False, error="Timed out", retryable=False)
        attempts.append(words[0] + "+")
        received.extend(words)
        return SendResult(success=True, message_id=str(len(attempts)))

    consumer = GatewayStreamConsumer(_make_adapter(send), "chat", StreamConsumerConfig())
    consumer.on_delta(text)
    consumer.finish(text)
    await consumer.run()

    assert attempts == ["w000+", "w136?", "w272+"]
    assert received == expected
    assert consumer.delivery_uncertain is True


@pytest.mark.asyncio
async def test_mid_stream_split_failure_keeps_only_unseen_tail_for_later_tick():
    expected, text = _long_words()
    attempts: list[str] = []
    received: list[str] = []
    failed_once = False

    async def send(chat_id, content, **kwargs):
        nonlocal failed_once
        words = [w for w in content.split() if w.startswith("w")]
        if words[0] == "w136" and not failed_once:
            failed_once = True
            attempts.append("w136-")
            return SendResult(success=False, error="Forbidden", raw_response={"permanent": True})
        attempts.append(words[0] + "+")
        received.extend(words)
        return SendResult(success=True, message_id=str(len(attempts)))

    consumer = GatewayStreamConsumer(
        _make_adapter(send),
        "chat",
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=""),
    )
    consumer.on_delta(text)
    task = asyncio.create_task(consumer.run())
    for _ in range(100):
        if failed_once:
            break
        await asyncio.sleep(0.01)
    assert failed_once
    assert attempts == ["w000+", "w136-"]
    consumer.finish()
    await asyncio.wait_for(task, timeout=5)

    assert attempts[0] == "w000+"
    assert attempts.count("w000+") == 1
    assert received == expected


@pytest.mark.asyncio
async def test_split_first_send_aborts_retry_when_turn_resets_during_backoff():
    _expected, text = _long_words()
    attempts: list[str] = []
    current = True

    async def fake_sleep(_delay):
        nonlocal current
        current = False

    async def send(chat_id, content, **kwargs):
        words = [w for w in content.split() if w.startswith("w")]
        if words[0] == "w000":
            attempts.append("w000+")
            return SendResult(success=True, message_id="1")
        attempts.append(words[0] + "-")
        return SendResult(success=False, error="Too many requests", retry_after=0.01)

    consumer = GatewayStreamConsumer(_make_adapter(send), "chat", StreamConsumerConfig())
    consumer._run_still_current = lambda: current
    consumer.on_delta(text)
    consumer.finish(text)
    with patch("gateway.stream_consumer_fallback.asyncio.sleep", side_effect=fake_sleep):
        await consumer.run()

    assert attempts == ["w000+", "w136-"]
    assert consumer.final_response_sent is False
    assert consumer.final_content_delivered is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("missing_id_head", "rate_limit_first"),
    [
        ("w000", False),
        ("w136", False),
        ("w136", True),
    ],
    ids=["first_head_no_id", "second_head_no_id", "second_head_retry_no_id"],
)
async def test_split_first_send_idless_success_delivers_all_chunks_once(
    missing_id_head, rate_limit_first
):
    expected, text = _long_words()
    attempts: list[str] = []
    received: list[str] = []
    rate_limited = False

    async def send(chat_id, content, **kwargs):
        nonlocal rate_limited
        words = [w for w in content.split() if w.startswith("w")]
        if rate_limit_first and words[0] == missing_id_head and not rate_limited:
            rate_limited = True
            attempts.append(words[0] + "-")
            return SendResult(success=False, error="Too many requests", retry_after=0.001)
        attempts.append(words[0] + "+")
        received.extend(words)
        msg_id = None if words[0] == missing_id_head else str(len(attempts))
        return SendResult(success=True, message_id=msg_id)

    consumer = GatewayStreamConsumer(_make_adapter(send), "chat", StreamConsumerConfig())
    consumer.on_delta(text)
    consumer.finish(text)
    await consumer.run()

    assert received == expected
    assert consumer.final_response_sent is True
    assert consumer.final_content_delivered is True
    if rate_limit_first:
        assert attempts == ["w000+", "w136-", "w136+", "w272+"]
    else:
        assert attempts == ["w000+", "w136+", "w272+"]


@pytest.mark.asyncio
async def test_split_first_send_skipped_second_head_is_not_counted_delivered():
    _expected, text = _long_words()
    attempts: list[str] = []

    async def send(chat_id, content, **kwargs):
        words = [w for w in content.split() if w.startswith("w")]
        if words[0] == "w000":
            attempts.append("w000+")
            return SendResult(success=True, message_id="1")
        attempts.append(words[0] + "s")
        return SendResult(success=True, message_id=None, raw_response={"skipped": True})

    consumer = GatewayStreamConsumer(_make_adapter(send), "chat", StreamConsumerConfig())
    consumer.on_delta(text)
    consumer.finish(text)
    await consumer.run()

    assert attempts == ["w000+", "w136s"]
    assert "w000" not in consumer._accumulated
    assert consumer._accumulated.startswith("w136")
    assert "w272" in consumer._accumulated
    assert consumer.final_response_sent is False
    assert consumer.final_content_delivered is False
