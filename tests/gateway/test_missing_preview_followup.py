"""Missing active previews must not truncate the replacement answer."""
from unittest.mock import AsyncMock, MagicMock
import pytest
from gateway.stream_consumer import GatewayStreamConsumer
from gateway.platforms.base import SendResult


def consumer_for(error, *, partial=False):
    adapter = MagicMock()
    adapter.MAX_MESSAGE_LENGTH = 4096
    adapter.REQUIRES_EDIT_FINALIZE = False
    adapter.prefers_fresh_final_streaming = lambda *a, **k: False
    adapter.send = AsyncMock(return_value=SendResult(success=True, message_id='replacement'))
    adapter.edit_message = AsyncMock(return_value=SendResult(
        success=False, error=error,
        raw_response={'partial_overflow': True, 'delivered_prefix': 'The beginning '}
        if partial else None))
    consumer = GatewayStreamConsumer(adapter, 'synthetic-chat')
    consumer._message_id = 'deleted-preview'
    consumer._already_sent = True
    consumer._last_sent_text = 'The beginning '
    return consumer, adapter


@pytest.mark.asyncio
@pytest.mark.parametrize('finalize', [False, True])
@pytest.mark.parametrize('split', [False, True])
async def test_missing_preview_resends_complete_active_segment(finalize, split):
    consumer, adapter = consumer_for('Message to edit not found')
    # After splitting, _accumulated and the edit payload contain only the active
    # tail. Sealed heads are not part of this replacement and stay untouched.
    consumer._turn_split_delivery = split
    final = 'The beginning and the entire remaining answer.'
    await consumer._edit_existing(final, finalize=finalize, is_turn_final=finalize)
    await consumer._send_fallback_final(final)
    assert adapter.send.await_count == 1
    assert adapter.send.await_args.kwargs['content'] == final
    adapter.delete_message.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('error,partial', [
    ('Editing unsupported', False), ('Message to edit not found', True)])
async def test_known_visible_prefix_is_preserved(error, partial):
    consumer, adapter = consumer_for(error, partial=partial)
    final = 'The beginning and the entire remaining answer.'
    await consumer._edit_existing(final, finalize=False, is_turn_final=False)
    await consumer._send_fallback_final(final)
    assert adapter.send.await_args.kwargs['content'] == 'and the entire remaining answer.'


@pytest.mark.asyncio
async def test_missing_cosmetic_final_edit_is_not_falsely_marked_delivered():
    consumer, adapter = consumer_for('Message to edit not found')
    consumer._last_sent_text = 'Complete answer' + consumer.cfg.cursor
    await consumer._edit_existing('Complete answer', finalize=True, is_turn_final=True)
    assert not consumer.final_content_delivered
    await consumer._send_fallback_final('Complete answer')
    assert adapter.send.await_args.kwargs['content'] == 'Complete answer'


@pytest.mark.asyncio
@pytest.mark.parametrize('telegram_resend', [False, True])
async def test_stream_run_recovers_deleted_preview_without_losing_answer_head(telegram_resend):
    import asyncio
    from gateway.stream_consumer import StreamConsumerConfig
    adapter = MagicMock()
    adapter.MAX_MESSAGE_LENGTH = 4096
    adapter.REQUIRES_EDIT_FINALIZE = False
    adapter.prefers_fresh_final_streaming = lambda *a, **k: False
    sent = asyncio.Event()
    failed_edit = asyncio.Event()
    visible = []

    async def send(**kwargs):
        visible.append(kwargs['content'])
        sent.set()
        return SendResult(success=True, message_id=str(len(visible)))

    async def edit(**kwargs):
        visible.clear()  # Telegram reports the previously sent preview missing.
        failed_edit.set()
        return SendResult(success=False, error='Message to edit not found')

    adapter.send = AsyncMock(side_effect=send)
    adapter.edit_message = AsyncMock(side_effect=edit)
    adapter.RESEND_FINAL_ON_EMPTY_STREAM_FALLBACK = telegram_resend
    adapter.delete_message = AsyncMock(return_value=False)
    consumer = GatewayStreamConsumer(adapter, 'synthetic-chat',
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=''))
    consumer.on_delta('The beginning ')
    task = asyncio.create_task(consumer.run())
    await asyncio.wait_for(sent.wait(), 2)
    consumer.on_delta('and the entire remaining answer.')
    await asyncio.wait_for(failed_edit.wait(), 2)
    consumer.finish()
    await asyncio.wait_for(task, 2)
    assert visible == ['The beginning and the entire remaining answer.']
    assert consumer.final_content_delivered


@pytest.mark.asyncio
@pytest.mark.parametrize('telegram_resend', [False, True])
async def test_deleted_preview_then_overflow_and_done_in_same_tick_sends_all_once(telegram_resend):
    import asyncio
    from gateway.stream_consumer import StreamConsumerConfig
    adapter = MagicMock()
    adapter.MAX_MESSAGE_LENGTH = 4096
    adapter.REQUIRES_EDIT_FINALIZE = False
    adapter.prefers_fresh_final_streaming = lambda *a, **k: False
    sent = asyncio.Event()
    failed_edit = asyncio.Event()
    visible = []

    async def send(**kwargs):
        visible.append(kwargs['content'])
        sent.set()
        return SendResult(success=True, message_id=str(len(visible)))

    async def edit(**kwargs):
        visible.clear()
        failed_edit.set()
        return SendResult(success=False, error='Message to edit not found')

    adapter.send = AsyncMock(side_effect=send)
    adapter.edit_message = AsyncMock(side_effect=edit)
    adapter.RESEND_FINAL_ON_EMPTY_STREAM_FALLBACK = telegram_resend
    adapter.delete_message = AsyncMock(return_value=False)
    consumer = GatewayStreamConsumer(adapter, 'synthetic-chat',
        StreamConsumerConfig(edit_interval=0.01, buffer_threshold=5, cursor=''))
    consumer.on_delta('Start ')
    task = asyncio.create_task(consumer.run())
    await asyncio.wait_for(sent.wait(), 2)
    consumer.on_delta('more ')
    await asyncio.wait_for(failed_edit.wait(), 2)
    body = ' '.join(f'w{i:04d}' for i in range(1250))
    consumer.on_delta(body)
    consumer.finish()
    await asyncio.wait_for(task, 2)
    joined = ''.join(visible).replace(' ', '')
    assert joined == ('Start more ' + body).replace(' ', '')
    assert len(visible) >= 2
    assert consumer.final_content_delivered


@pytest.mark.asyncio
async def test_destination_decline_still_forbids_replacement_send():
    consumer, adapter = consumer_for('egress declined: Message to edit not found')
    await consumer._edit_existing('Final answer', finalize=True, is_turn_final=True)
    await consumer._send_fallback_final('Final answer')
    adapter.send.assert_not_called()
