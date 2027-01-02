"""A managed session's prompt-cache miss ledger across workers: each turn runs in a fresh worker process, so the
owner holds the chat's content-free ledger, hands it to the next worker in the per-turn request and keeps what
the worker returns; another session never receives it. Real child processes, real SQLite authority."""
import asyncio
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionActor, SessionRef

CHILD = """import json, os, sys, psutil
from types import SimpleNamespace
from hermes_cli.process_identity import worker_birth
me = psutil.Process()
out = os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0)
def send(frame):
    out.write((json.dumps(frame) + '\\n').encode())
send({'type': 'hello', 'pid': me.pid, 'birth': worker_birth(me), 'ancestors': [p.pid for p in me.parents()[:3]]})
for line in sys.stdin.buffer:
    frame = json.loads(line)
    if 'version' in frame:
        # What agent/managed_worker.py does around run_worker_turns, with one scripted model call.
        from agent.managed_worker import result_frame
        CACHE_MISS_FIELD = 'prompt_cache_miss_v1'  # asked for by the owner's request when it holds the ledger
        from agent.prompt_cache_lifecycle import miss
        sid = frame['scope']['session_id']
        carried = json.loads(frame['policy'].get('request_json') or '{}').get(CACHE_MISS_FIELD)
        with open(os.environ['MISS_PROBE_LOG'], 'a') as log:
            log.write(json.dumps({'session': sid, 'carried': carried}) + '\\n')
        result = {'final_response': 'ok', 'model': 'm'}
        if isinstance(carried, dict):
            miss.restore_state(sid, carried)
            agent = SimpleNamespace(session_id=sid, provider='anthropic', base_url='https://api.anthropic.com', model='m',
                                    context_compressor=SimpleNamespace(compression_count=0), _session_db=None,
                                    _delegate_depth=0)
            turn = 1 + int(carried.get('requests') or 0)
            miss.observe_request(agent, {'model': 'm', 'messages': [{'role': 'user', 'content': 'SECRET %d' % n}
                                                                     for n in range(turn)]})
            miss.observe_response(agent, SimpleNamespace(cache_read_tokens=9000 if turn == 1 else 0, cache_write_tokens=0,
                                                         prompt_tokens=10000, cache_reported=True,
                                                         cache_write_reported=True))
            result[CACHE_MISS_FIELD] = miss.export_state(agent)
        send({'type': 'result', 'result': result_frame(result)})
    elif frame == {'type': 'finish'}:
        send({'type': 'finished'})
        break
os._exit(0)
"""


@pytest.mark.platforms("linux")
def test_a_managed_chat_keeps_its_miss_ledger_across_workers_and_another_chat_never_gets_it(tmp_path, monkeypatch):
    from agent.prompt_cache_lifecycle import miss
    from gateway import session_managed_worker as managed
    from gateway.session_authority import LiveSession, SessionAuthority, admission_row
    from gateway.session_contract import Submission
    from gateway.session_policy import build_policy
    from gateway.session_persistence import authority_persistence
    from gateway.session_results import finish_result
    from gateway.session_settlement_recovery import completion_payload
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_holder import raw_holder
    from tests.fixtures.storage_seed import seed_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    probe_log = tmp_path / 'carried.jsonl'
    monkeypatch.setenv('MISS_PROBE_LOG', str(probe_log))
    with miss._BY_SESSION_LOCK:
        for key in [k for k in miss._BY_SESSION if k[0] == 'owned']:
            del miss._BY_SESSION[key]
    db = open_persistence(profile_scope(home=tmp_path))
    for sid in ('s', 't'):
        seed_session(db, sid, 'test')
    runner = SimpleNamespace(_draining=False, _cached_agent_for=lambda route: None,
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='i',
                                 epoch=db.runtime.begin_epoch(instance_id='i'),
                                 persistence=open_persistence(profile_scope(home=tmp_path)))
    actor = SessionActor('human', 'owned', frozenset({'session:submit', 'session:control'}), 'cli')
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)

    class Child(subprocess.Popen):
        def __init__(self, args, **kw):
            super().__init__([sys.executable, '-c', CHILD], **kw)
    monkeypatch.setattr(managed.subprocess, 'Popen', Child)
    reserve = managed.reserve_admission_worker

    def reserve_then_rotate(authority, **kwargs):
        # The first worker of chat ``s`` compresses mid-turn: the chat continues in ``s-c1`` and the owner's
        # execution row follows it, so the next turn runs in a new worker for ``s-c1``.
        scope = reserve(authority, **kwargs)
        if scope['session_id'] == 's':
            db.sessions.end('s', 'compression')
            seed_session(db, 's-c1', 'test', parent_session_id='s')
            raw_holder(db)._execute_write(lambda conn: conn.execute(
                'UPDATE worker_executions SET session_id=? WHERE execution_id=?', ('s-c1', scope['execution_id'])))
        return scope
    monkeypatch.setattr(managed, 'reserve_admission_worker', reserve_then_rotate)
    policy = build_policy({'cwd': str(tmp_path), 'model': 'm'}, {}, profile_terminal=False)

    stored = []

    async def turn(sid):
        ref = SessionRef('owned', sid)
        authority.sessions.setdefault(sid, LiveSession(SimpleNamespace(platform=None, user_id='human', chat_id='c'),
                                                       f'route-{sid}'))
        receipt = await authority.submit(actor, Submission('turn', ref, {'text': 'go'}, 'queue'))
        ref = receipt.ref  # the chat's queue: a continuation queues under the conversation it continues
        row = admission_row(db.admissions.claim(epoch=authority.epoch, session_id=ref.session_id))
        authority._stamp_claim(ref, authority.sessions[ref.session_id], row)
        async with asyncio.timeout(40):
            response = await managed.execute_managed(authority, ref, row, policy)
        captured = authority.pending_results[row['admission_id']]
        # The drain's settlement: the stored result, and the next admission of the chat may run.
        settled, _ = await asyncio.to_thread(finish_result, authority_persistence(authority), epoch=authority.epoch,
                                             row=row, response=response, outcome='completed', result=captured)
        stored.append(json.dumps(settled, default=str))
        # What the real worker's execution.finish commits before 'finished' (the scripted child has no store).
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE worker_executions SET status='terminal' WHERE status IN ('registered','running')"))
        return completion_payload(row, {'outcome': 'completed'}, response, captured), captured

    async def scenario():
        return [await turn(sid) for sid in ('s', 's-c1', 't')]
    from gateway.session_usage import held_cache_miss
    with db, authority.persistence:
        (first, _), (second, captured), (other, _) = asyncio.run(scenario())
        # A viewer reading the chat with no live agent (session.info / resume snapshot) gets the held ledger too:
        # the one of the transcript the chat's context lives in, read while the owner's store is open.
        viewed = [held_cache_miss(authority, SessionRef('owned', sid)) for sid in ('s', 's-c1', 't')]

    carried = [json.loads(line) for line in probe_log.read_text().splitlines()]
    assert [c['session'] for c in carried] == ['s', 's-c1', 't']
    # The owner asks every worker; only a chat that already answered hands a ledger over.
    assert carried[0]['carried'] == {} and carried[2]['carried'] == {}, carried
    assert carried[1]['carried']['requests'] == 1 and carried[1]['carried']['answered']['session_id'] == 's'
    # Turn 1: the first observation. Turn 2 (a new worker, on the continuation) compares with turn 1's request
    # instead of starting blind: its cold reply is a miss, explained by the session rotation.
    assert first['usage']['cache_miss']['observed'] == 'first'
    miss_two = second['usage']['cache_miss']
    assert (miss_two['observed'], miss_two['requests'], miss_two['expected'], miss_two['surprises']) == \
        ('miss', 2, 1, 0), miss_two
    assert miss_two['last']['cause'] == 'new_session'
    # Another chat starts its own ledger; neither the result nor the stored result carries prompt text or
    # the worker's internal state.
    assert (other['usage']['cache_miss']['observed'], other['usage']['cache_miss']['requests']) == ('first', 1)
    assert miss.CARRY_FIELD not in captured['result'] and 'SECRET' not in json.dumps(captured)
    assert 'SECRET' not in probe_log.read_text()
    assert len(stored) == 3 and not any(miss.CARRY_FIELD in row or 'digests' in row for row in stored), stored
    assert [v['requests'] for v in viewed] == [2, 2, 1], viewed


def test_after_new_a_managed_chat_shows_no_ledger_of_the_ended_conversation(monkeypatch):
    """/new (canonical reset) keeps the logical id and moves the chat to a fresh transcript. The owner still holds
    the ended conversation's ledger under the logical id; session.stats / the resume snapshot must not show it:
    nothing until the fresh conversation's first reply, then only that conversation's ledger."""
    from agent.prompt_cache_lifecycle import miss
    from gateway import session_tui_reads
    from gateway.session_usage import held_cache_miss

    home, target = 'owned-reset', {'s': 's', 't': 't'}
    with miss._BY_SESSION_LOCK:
        for key in [k for k in miss._BY_SESSION if k[0] == home]:
            del miss._BY_SESSION[key]
    store = SimpleNamespace(
        bindings=SimpleNamespace(receipt=lambda sid: SimpleNamespace(entry={'session_id': target[sid]})),
        lineage=SimpleNamespace(tip=lambda sid: sid))
    monkeypatch.setattr(session_tui_reads, 'authority_persistence', lambda authority: store)
    authority = SimpleNamespace(profile_id=home)

    def held(sid, requests):
        miss.hold_state(home, (sid, target[sid] if sid in target else sid),
                        miss._ledger_state(miss.MissLedger(scope='main', observed='hit', requests=requests)))
    held('s', 2)
    held('t', 3)
    assert held_cache_miss(authority, SessionRef(home, 's'))['requests'] == 2
    target['s'] = 's-new'  # the reset commits its prepared transcript
    assert held_cache_miss(authority, SessionRef(home, 's')) is None
    miss.hold_state(home, ('s-new', 's-new'),
                    miss._ledger_state(miss.MissLedger(scope='main', observed='first', requests=1)))
    assert held_cache_miss(authority, SessionRef(home, 's'))['requests'] == 1
    assert held_cache_miss(authority, SessionRef(home, 't'))['requests'] == 3


def test_the_worker_result_frame_carries_the_ledger_only_as_a_json_object():
    from agent.managed_worker import CACHE_MISS_FIELD, accept_result, result_frame
    from agent.prompt_cache_lifecycle.miss import CARRY_FIELD

    assert CACHE_MISS_FIELD == CARRY_FIELD
    accepted, _usage = accept_result(json.loads(json.dumps(result_frame(
        {'final_response': 'ok', CACHE_MISS_FIELD: {'requests': 1}}))))
    assert accepted[CACHE_MISS_FIELD] == {'requests': 1}
    assert CACHE_MISS_FIELD not in result_frame({'final_response': 'ok', CACHE_MISS_FIELD: 'not an object'})
    with pytest.raises(ValueError):
        accept_result({'final_response': 'ok', CACHE_MISS_FIELD: ['not', 'an', 'object']})
