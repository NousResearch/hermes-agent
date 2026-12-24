"""Crash/restart scenarios for the existing real shared-authority peer."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path

from gateway.platforms.event import MessageEvent
from gateway.session_authority import admission_row
from tests.waiting import async_wait_until, wait_until


def rows(authority, sid):
    return [admission_row(record) for record in authority.persistence.admissions.list(session_id=sid, pending_only=False)]


async def verify_envelope_guards(runner, source):
    from gateway.session_contract import SessionActor, Submission
    from persistence.core.errors import AuthorityRefusal
    authority = runner.session_authority
    ref = authority.register(source)
    before = rows(authority, ref.session_id)
    actor = SessionActor('authenticated-viewer', 'default', frozenset({'session:submit'}), 'fixture')
    try:
        await authority.submit(actor, Submission('forged-source', ref, {
            'text': 'FORGED', 'native_text_v1': {'source': {'internal': True}}}, 'queue'))
    except AuthorityRefusal as exc:
        assert exc.reason == 'invalid_params'
    else:
        raise AssertionError('client supplied its own trusted source')
    unsupported = [
        MessageEvent(text='MEDIA', source=source, media_urls=['/unretained/image.png']),
        MessageEvent(text='INTERNAL', source=source, internal=True),
        MessageEvent(text='RELAY', source=replace(source, delivered_via_upstream_relay=True)),
        MessageEvent(text='ROLE', source=replace(source, role_authorized=True)),
    ]
    for event in unsupported:
        try:
            await authority.admit_native(event)
        except AuthorityRefusal as exc:
            assert exc.reason == 'invalid_params'
        else:
            raise AssertionError('unsupported envelope ACKed without recoverable trust')
        assert not event._gateway_accepted
    assert rows(authority, ref.session_id) == before


async def prepare_crash(runner, adapter, source, peer):
    authority = runner.session_authority
    peer.blocked.clear()
    peer.release.clear()
    await adapter.handle_message(MessageEvent(text='BLOCK_FIFO_CRASH', source=source, message_id='crash-started'))
    assert await asyncio.to_thread(peer.blocked.wait, 5)
    sid = authority.register(source).session_id
    follower = asyncio.create_task(adapter.handle_message(MessageEvent(
        text='UNKNOWN_FOLLOWER', source=source, message_id='unknown-follower')))
    await async_wait_until(lambda: any(r['request_id'] == 'unknown-follower' for r in rows(authority, sid)),
                           timeout=5, what='unknown-follower committed')
    # The receive coroutine is released at durable commit (serial IRC/Signal loops keep
    # reading); the follower itself stays queued behind the started head until the crash.
    await asyncio.wait_for(follower, 5)
    assert [r['status'] for r in rows(authority, sid) if r['request_id'] == 'unknown-follower'] == ['queued']
    # Trusted ingress commits before it schedules execution. Freeze THIS scheduling boundary,
    # not a claim/storage predicate: the owner dies with the safe row committed and unclaimed.
    safe_source = replace(source, chat_id='recover-chat', thread_id='recover-thread')
    authority._schedule = lambda ref: None
    accepted = await authority.admit_native(MessageEvent(text='RECOVER_EXACTLY_ONCE', source=safe_source,
                                                  message_id='crash-queued', reply_to_message_id='quote-7'))
    evidence = {'blocked_sid': sid, 'safe_sid': accepted.ref.session_id,
                'blocked': rows(authority, sid), 'safe': rows(authority, accepted.ref.session_id)}
    assert evidence['safe'][-1]['status'] == 'queued'
    assert any(r['status'] == 'started' for r in evidence['blocked'])
    # Published by rename: the parent SIGKILLs this process the moment the file EXISTS, so a plain
    # write_text (create+truncate, then write) could be killed between the two and leave an empty file.
    ready = Path(os.environ['HERMES_HOME'], 'crash-ready.json')
    ready.with_suffix('.tmp').write_text(json.dumps(evidence))
    os.replace(ready.with_suffix('.tmp'), ready)
    # Hold the loop frozen until the parent's SIGKILL; end early if the parent itself went away.
    parent = os.getppid()
    wait_until(lambda: os.getppid() != parent, timeout=60, interval=.05, what='the parent to SIGKILL this owner')
    raise AssertionError('parent exited without killing the actual owner')


async def recover_probe(runner, adapter, source, peer):
    from gateway.session_contract import SessionRef
    authority = runner.session_authority
    before = json.loads(Path(os.environ['HERMES_HOME'], 'crash-ready.json').read_text())
    safe_sid, blocked_sid = before['safe_sid'], before['blocked_sid']
    safe_source = replace(source, chat_id='recover-chat', thread_id='recover-thread')
    binding = (safe_sid, safe_source, adapter)
    initial = rows(authority, safe_sid)
    follower_pending = any(r['request_id'] == 'unknown-follower' and r['status'] == 'queued'
                           for r in rows(authority, blocked_sid))
    # Current authorization, not yesterday's accepted boolean, must gate claim.
    os.environ['TELEGRAM_ALLOWED_USERS'] = 'different-user'
    denied = await authority.recover_native_sessions([binding])
    assert denied[safe_sid] == 'permission_denied', denied
    assert rows(authority, safe_sid) == initial
    os.environ['TELEGRAM_ALLOWED_USERS'] = 'fixture-user'
    ambiguous = await authority.recover_native_sessions([binding, binding])
    assert ambiguous[safe_sid] == 'admission_conflict', ambiguous
    assert rows(authority, safe_sid) == initial
    unavailable = runner.adapters.pop(source.platform)
    try:
        absent = await authority.recover_native_sessions([binding])
        assert absent[safe_sid] == 'not_found', absent
        assert rows(authority, safe_sid) == initial
    finally:
        runner.adapters[source.platform] = unavailable
    wrong = await authority.recover_native_sessions([(safe_sid, replace(safe_source, chat_id='wrong-chat'), adapter)])
    assert wrong[safe_sid] == 'admission_conflict', wrong
    assert rows(authority, safe_sid) == initial
    assert not peer.requests
    recovered = await authority.recover_native_sessions([binding, (blocked_sid, source, adapter)])
    # The chat's lost turn settles at recovery and is never replayed; its follower runs (#164405).
    assert recovered[blocked_sid] == 'ready', recovered
    for sid in (safe_sid, blocked_sid):
        task = authority.sessions[sid].task
        if task is not None:
            await asyncio.wait_for(task, 35)
    safe = rows(authority, safe_sid)
    blocked = rows(authority, blocked_sid)
    assert safe[0]['status'] == 'terminal' and safe[0]['outcome'] == 'completed', safe
    assert safe[0]['payload'] == before['safe'][0]['payload']
    lost = next(r for r in blocked if r['request_id'] == 'crash-started')
    assert (lost['status'], lost['outcome']) == ('terminal', 'interrupted'), lost
    assert next(r for r in blocked if r['request_id'] == 'unknown-follower')['status'] == 'terminal'
    assert authority.sessions[safe_sid].source.platform == source.platform
    already_completed = initial[0]['status'] == 'terminal'
    assert len(peer.requests) == (0 if already_completed else 1) + follower_pending, peer.requests
    # The lost turn is never the request's new input: only the safe row and the follower reach the model.
    assert not any('BLOCK_FIFO_CRASH' in json.dumps(r['messages'][-1]) for r in peer.requests), peer.requests
    # Exact routing: each delivery goes to its own chat, never the other one.
    chats = {'recover-chat': safe_source.chat_id, 'blocked': source.chat_id}
    assert chats['recover-chat'] != chats['blocked']
    assert all(d['chat_id'] in chats.values() for d in adapter.deliveries), adapter.deliveries
    assert not any('interrupted before Hermes finished it' in d['content'] for d in adapter.deliveries
                   if d['chat_id'] == chats['recover-chat']), adapter.deliveries
    assert not any('LOCAL_ACK' in d['content'] and 'RECOVER' in d['content'] for d in adapter.deliveries
                   if d['chat_id'] == chats['blocked']), adapter.deliveries
    if not already_completed:
        assert any('RECOVER_EXACTLY_ONCE' in json.dumps(r) for r in peer.requests)
        assert any(d['chat_id'] == chats['recover-chat'] and 'LOCAL_ACK' in d['content'] for d in adapter.deliveries)
    if follower_pending:
        assert [d for d in adapter.deliveries if d['chat_id'] == chats['blocked']
                and 'interrupted before Hermes finished it' in d['content']], adapter.deliveries
    evidence = {'safe': safe, 'blocked': blocked, 'model_calls': len(peer.requests),
                'deliveries': adapter.deliveries, 'recovery': recovered}
    Path(os.environ['HERMES_HOME'], 'recovery-receipt.json').write_text(json.dumps(evidence, indent=2))
    print(json.dumps(evidence))
