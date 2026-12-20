"""A busy same-sender burst is one authority admission, as main merged it into one turn (N54).

Main merged a busy photo burst into the pending slot and debounced queue-mode split text from one
sender. Under the session authority every busy input was admitted on its own, so a thought split
over two messages (or a photo burst) ran as separate turns. Real GatewayRunner, DiscordAdapter,
SessionAuthority and drain over SQLite; the running user turn is a stand-in holding the slot.
"""
import asyncio
from pathlib import Path

import pytest

from tests.waiting import async_wait_until

PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 24

# (case, follow-ups as (sender, text, photo?[, replied-to id]), expected admitted
# (text, media count, replied-to id) after 'A')
CASES = [
    ('split-text', [('42', 'first half', False), ('42', 'second half', False)],
     [('first half\nsecond half', 0, None)]),
    ('photo-burst', [('42', 'look', True), ('42', '', True)], [('look', 2, None)]),
    # Different senders never merge, and arrival order holds.
    ('photo-sender-switch', [('42', 'mine', True), ('42', '', True), ('43', 'theirs', True), ('42', 'last', True)],
     [('mine', 2, None), ('theirs', 1, None), ('last', 1, None)]),
    ('two-senders', [('42', 'mine', False), ('43', 'theirs', False)], [('mine', 0, None), ('theirs', 0, None)]),
    # One merged turn keeps one reply: replies to different messages stay separate turns, and a
    # plain message joined by a reply keeps that reply.
    ('two-replies', [('42', 'about x', False, 'x'), ('42', 'about y', False, 'y')],
     [('about x', 0, 'x'), ('about y', 0, 'y')]),
    ('plain-then-reply', [('42', 'one', False), ('42', 'two', False, 'x')], [('one\ntwo', 0, 'x')]),
    # Z lands while Y waits for X's commit: Y keeps its place in front of Z.
    ('three-replies', [('42', 'about x', False, 'x'), ('42', 'about y', False, 'y'), ('42', 'about z', False, 'z')],
     [('about x', 0, 'x'), ('about y', 0, 'y'), ('about z', 0, 'z')]),
]


@pytest.mark.asyncio
@pytest.mark.parametrize('case,follow_ups,expected', CASES, ids=[c[0] for c in CASES])
async def test_busy_burst_is_admitted_once(monkeypatch, tmp_path, case, follow_ups, expected):
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import SendResult
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress_burst import holds_busy_burst
    from gateway.session_results import execution_result
    from plugins.platforms.discord.adapter import DiscordAdapter

    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '42,43')
    runner = GatewayRunner(GatewayConfig(group_sessions_per_user=False))  # one shared room session
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token='fixture-token', typing_indicator=False,
                                                   extra={'group_sessions_per_user': False}))

    async def send(chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id='sent')
    monkeypatch.setattr(adapter, 'send', send)
    adapter.gateway_runner = runner
    runner.adapters = {Platform.DISCORD: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='owner')
    runner._wire_adapter_handlers(adapter, busy_text_mode='queue')
    running, finish = asyncio.Event(), asyncio.Event()
    executed = []
    delivered_photos = []

    async def turn(event, source, quick_key, run_generation):
        executed.append(event.text)
        delivered_photos.extend((source.user_id, Path(path).read_bytes()) for path in event.media_urls)
        if event.text == 'A':
            running.set()
            await finish.wait()
        captured = execution_result.get()
        if captured is not None:
            captured['result'] = {'final_response': 'ok', 'messages': []}
        return 'ok'
    monkeypatch.setattr(runner, '_handle_message_with_agent', turn)

    def event(sender, text, photo, n, reply=None):
        source = adapter.build_source(chat_id='room', chat_type='group', user_id=sender)
        if not photo:
            return MessageEvent(text=text, source=source, message_id=f'm{n}', reply_to_message_id=reply,
                                reply_to_text=reply and f'quoted {reply}')
        path = tmp_path / f'p{n}.png'
        path.write_bytes(PNG + bytes([n]))
        return MessageEvent(text=text, source=source, message_id=f'm{n}', message_type=MessageType.PHOTO,
                            media_urls=[str(path)], media_types=['image/png'])

    await adapter.handle_message(event('42', 'A', False, 0))
    await asyncio.wait_for(running.wait(), 10)
    sent = [event(*spec[:3], n, *spec[3:]) for n, spec in enumerate(follow_ups, 1)]
    key = adapter._event_session_key(sent[0])
    callers = []
    for e in sent:  # in arrival order: each lands while the earlier one is still held
        callers.append(asyncio.create_task(adapter.handle_message(e)))
        async with asyncio.timeout(5):
            while not (holds_busy_burst(adapter, key) or e._gateway_accepted):
                await asyncio.sleep(0)
    # Each caller returns only once its input is durably committed (committed before ACK).
    await asyncio.wait_for(asyncio.gather(*callers), 10)
    assert all(e._gateway_accepted is True for e in sent), [e._gateway_accepted for e in sent]
    owner = runner.session_store.peek_session_id(runner.session_store._generate_session_key(sent[0].source))
    rows = authority.persistence.admissions.list(session_id=owner, pending_only=False)
    assert [(r.payload['text'], len(r.payload['native_text_v1'].get('media', [])),
             r.payload['native_text_v1']['event']['reply_to_message_id']) for r in rows[1:]] == expected
    finish.set()
    await async_wait_until(lambda: len(executed) >= 1 + len(expected), timeout=10, what='every merged turn executed')
    assert executed[1:] == [text for text, _, _ in expected]  # run in arrival order, not only queued in it
    # Match each original image to its sender after capture and drain, even when the album sizes agree.
    assert delivered_photos == [(spec[0], PNG + bytes([n])) for n, spec in enumerate(follow_ups, 1) if spec[2]]
    await asyncio.to_thread(runner.session_store.close_all_db_handles)
