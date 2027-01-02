"""Authenticated TCP fixture with owner-seeded state; no external inference."""
import asyncio
import json
import os
from pathlib import Path
import shlex
import sys
import traceback
import weakref
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import transcript_rows


async def probe(mode):
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.run_api import start_gateway_api, stop_gateway_api
    from gateway.session_contract import SessionRef
    from hermes_cli import web_server
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket
    from tests.gateway.fixtures.local_recovery_probe import rpc
    from websockets.asyncio.client import connect

    home = Path(os.environ['HERMES_HOME'])
    (home / 'config.yaml').write_text('gateway:\n  multiplex_profiles: false\nmodel:\n  provider: custom\n  default: no-inference\n  base_url: http://127.0.0.1:1/v1\nauxiliary:\n  title_generation:\n    enabled: false\n')
    runner = GatewayRunner()
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id='ancillary')
    api = await start_gateway_api(runner)
    web_server.app.state.auth_required = True

    def socket(actor='owner'):
        ticket = mint_ticket(user_id=actor, provider='fixture')
        return connect(api.api_origin.replace('http:', 'ws:') + '/api/ws?ticket=' + ticket)

    try:
        async with socket() as ws, socket('peer_operator') as peer_operator:
            created = await rpc(ws, 'session.create', request_id='read-owner', source='gui', toolsets=[])
            assert 'result' in created, created
            sid = created['result']['session_id']
            ref = SessionRef(str(home), sid)
            live = authority.sessions[sid]
            methods = ['session.control.read', 'process.list', 'subagent.list', 'subagent.tail']
            for method in methods:
                args = {'subagent_id': 'unowned'} if method == 'subagent.tail' else {}
                shared = await rpc(peer_operator, method, session_id=sid, **args)
                original = await rpc(ws, method, session_id=sid, **args)
                # Both tickets are verified dashboard operators; underlying child
                # membership checks still apply, including the absent tail target.
                assert shared.get('result') == original.get('result'), (shared, original)
                assert shared.get('error') == original.get('error'), (shared, original)
                assert shared.get('error', {}).get('message') != 'permission_denied', shared
                denied = await rpc(ws, method, session_id=sid, profile='foreign', **args)
                assert denied.get('error', {}).get('message') == 'profile_mismatch', denied

            if mode == 'control':
                from hermes_cli.goals import GoalState, GoalGate
                from hermes_cli.loops import LoopState
                from hermes_cli.heartbeat import HeartbeatState
                # Owner writes fixture rows; reads must not call managers that clear barriers.
                goal = GoalState('OWNER_GOAL', status='paused', created_at=10, waiting_on_pid=99999999,
                                 gates=[GoalGate(command='owned command', last_output_tail='PRIVATE_GATE_OUTPUT')])
                loop = LoopState('OWNER_LOOP', status='paused', created_at=20, route={'token': 'PRIVATE_ROUTE'})
                heartbeat = HeartbeatState('OWNER_HEARTBEAT', 600, status='paused', created_at=30)
                for key, state in [('goal', goal), ('loop', loop), ('heartbeat', heartbeat)]:
                    authority.persistence.state_meta.set(key + ':' + sid, state.to_json())
                    authority.persistence.state_meta.set(key + ':' + live.route, state.to_json().replace('OWNER_', 'WRONG_ROUTE_'))
                before = raw_holder(authority.persistence)._conn.total_changes
                responses = [await rpc(ws, 'session.control.read', session_id=sid) for _ in range(2)]
                assert 'result' in responses[0], responses
                snap = responses[0]['result']['control']
                assert responses[0] == responses[1]
                assert snap['goal']['title'] == 'OWNER_GOAL' and snap['loop']['prompt'] == 'OWNER_LOOP'
                assert snap['heartbeat']['prompt'] == 'OWNER_HEARTBEAT' and snap['updated_at'] == 30
                assert snap['goal']['wait_barrier']['target'] == 99999999
                assert 'PRIVATE_' not in json.dumps(snap) and len(snap['revision']) == 64
                assert raw_holder(authority.persistence)._conn.total_changes == before
                for method, expected in [('process.list', {'processes': []}),
                                         ('subagent.list', {'subagents': [], 'delegations': [], 'outcomes': []})]:
                    result = await rpc(ws, method, session_id=sid)
                    assert result.get('result') == expected, result
                assert authority.agent(ref) is None
                assert not transcript_rows(authority.persistence, sid)
                authority.sessions.pop(sid)
                result = await rpc(ws, 'session.control.read', session_id=sid)
                assert result.get('error', {}).get('message') == 'not_found', result
                assert sid not in authority.sessions, 'read restored a cold session'
                authority.sessions[sid] = live
            elif mode == 'outcomes':
                await finished_outcomes(ws, rpc, authority, home, sid, ref)
            else:
                from terminal_backends.process_registry import process_registry
                from agent.subagents.child_run import _register_child
                from agent.subagents.registry import _unregister_subagent
                class Agent:
                    pass
                parent, old_parent, other_parent = Agent(), Agent(), Agent()
                parent.session_id = old_parent.session_id = sid
                other_parent.session_id = 'foreign-session'
                with runner._agent_cache_lock:
                    runner._agent_cache[live.route] = (parent, 'fixture')
                children = []
                processes = []
                gate = home / 'release-process'
                try:
                    for name, ancestor in [('owned', parent), ('rebound', old_parent),
                                           ('stale', old_parent), ('sibling', other_parent)]:
                        child = Agent()
                        child._subagent_id = name
                        child._delegate_parent_ref = weakref.ref(ancestor)
                        child._parent_session_id = ancestor.session_id
                        child._live_transcript_path = home / (name + '.txt')
                        child._live_transcript_path.write_text(name.upper() + '_PRIVATE\n' + 'x' * 18000 + '\n' + name.upper() + '_TAIL')
                        if name == 'rebound':
                            # The child was built while the turn held its canonical LiveSession.
                            child._canonical_session_owner = live
                        _register_child(child, ancestor, name + '-goal', owner_session_id=None,
                                        owner_transport=None, owner_session_record=None)
                        children.append(child)
                    command = (shlex.quote(sys.executable) + ' -c ' + shlex.quote(
                        "import pathlib,time;print('PROCESS_OWNED',flush=True);p=pathlib.Path(" + repr(str(gate)) + ");\nwhile not p.exists(): time.sleep(.02)"))
                    for task, route in [(sid, live.route), ('foreign', live.route), (sid, 'wrong-route')]:
                        processes.append(process_registry.spawn_local(command, cwd=str(home), task_id=task,
                                                                      owner_task_id=task, session_key=route))
                    from tests.waiting import async_wait_until
                    await async_wait_until(lambda: all('PROCESS_OWNED' in p.output_buffer for p in processes),
                                           timeout=10, what='every owned process printed PROCESS_OWNED')
                    process_result = await rpc(ws, 'process.list', session_id=sid)
                    rows = process_result.get('result', {}).get('processes')
                    assert rows and [p['session_id'] for p in rows] == [processes[0].id], process_result
                    assert rows[0]['status'] == 'running' and 'PROCESS_OWNED' in rows[0]['output_tail']
                    # Real process handoff stores the parent physical ID as its routing key.
                    transferred = process_registry.transfer_ownership(
                        processes[1].id, from_owner='foreign', to_owner=sid, to_task_id=sid, to_session_key=sid)
                    assert transferred is processes[1]
                    handed = await rpc(ws, 'process.list', session_id=sid)
                    assert {p['session_id'] for p in handed['result']['processes']} == {p.id for p in processes[:2]}, handed
                    roster = await rpc(ws, 'subagent.list', session_id=sid)
                    assert [r['subagent_id'] for r in roster.get('result', {}).get('subagents', [])] == ['owned', 'rebound'], roster
                    assert 'agent' not in roster['result']['subagents'][0]
                    for child in children:
                        tail = await rpc(ws, 'subagent.tail', session_id=sid, subagent_id=child._subagent_id)
                        data = tail['result']
                        assert data['available'] == (child._subagent_id in {'owned', 'rebound'}), tail
                        if data['available']:
                            assert data['text'].endswith(child._subagent_id.upper() + '_TAIL') and data['truncated']
                            assert len(data['text'].encode()) <= 16384
                        else:
                            assert data['text'] == ''
                    # A route can be reused while an old LiveSession remains attached.
                    with runner.session_store._lock:
                        entry = runner.session_store._entries[live.route]
                        entry.session_id = 'replacement-conversation'
                    rejected = await rpc(ws, 'subagent.list', session_id=sid)
                    assert rejected.get('error', {}).get('message') == 'stale_generation', rejected
                    # The control card is this session's own persisted state, keyed by its id: it
                    # stays readable after its chat moved on (a messaging /new), as before the
                    # shared gateway; only the live owner objects above are fenced.
                    moved = await rpc(ws, 'session.control.read', session_id=sid)
                    assert 'result' in moved and set(moved['result']['control']) >= {'goal', 'loop', 'heartbeat'}, moved
                    with runner.session_store._lock:
                        entry.session_id = sid
                    # Identical durable session IDs cannot transfer old-object read authority.
                    with runner._agent_cache_lock:
                        runner._agent_cache[live.route] = (Agent(), 'new-generation')
                    roster = await rpc(ws, 'subagent.list', session_id=sid)
                    assert [r['subagent_id'] for r in roster['result']['subagents']] == ['rebound'], roster
                    tail = await rpc(ws, 'subagent.tail', session_id=sid, subagent_id='owned')
                    assert not tail['result']['available']
                    from dataclasses import replace
                    from gateway.config import Platform
                    adapter = runner.adapters[Platform.LOCAL]
                    policy = adapter.policies[live.source.chat_id]
                    adapter.policies[live.source.chat_id] = replace(policy, ignore_user_config=True)
                    for method in ('process.list', 'subagent.list', 'subagent.tail'):
                        args = {'subagent_id': 'owned'} if method == 'subagent.tail' else {}
                        result = await rpc(ws, method, session_id=sid, **args)
                        assert result.get('error', {}).get('message') == 'unsupported_projection', result
                finally:
                    gate.touch()
                    for proc in processes:
                        await asyncio.to_thread(proc._completion_event.wait, 10)
                        assert proc.exited and proc.exit_code == 0
                    for child in children:
                        _unregister_subagent(child._subagent_id, agent=child)
            (home / 'receipt.json').write_text(json.dumps({'mode': mode, 'authenticated_ws': True,
                'foreign_actor_denied': True, 'foreign_profile_denied': True, 'no_inference': True}))
    finally:
        await stop_gateway_api(api)


async def finished_outcomes(ws, rpc, authority, home, sid, ref):
    """Finished background delegations, written by the real ledger writer, come back on ``subagent.list``
    for the session that dispatched them only: never another session's, nor another profile's store."""
    import time
    from agent.subagents import background as ad
    from gateway.session_ancillary import physical_target
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    other = (await rpc(ws, 'session.create', request_id='read-other', source='gui', toolsets=[]))['result']['session_id']
    from gateway.session_contract import SessionRef
    target, other_target = physical_target(authority, ref), physical_target(authority, SessionRef(str(home), other))
    assert target and other_target and target != other_target

    def seed(delegation_id, parent, statuses):
        now = time.time()
        ad._persist_dispatch({'delegation_id': delegation_id, 'session_key': '', 'parent_session_id': parent,
                              'dispatched_at': now - 60, 'is_batch': True, 'goals': [f'g{i}' for i in range(len(statuses))]})
        ad._persist_completion({'delegation_id': delegation_id, 'status': 'completed', 'completed_at': now},
                               {'results': [{'task_index': i, 'status': s, 'error': 'boom' if s == 'failed' else None}
                                            for i, s in enumerate(statuses)]})

    await asyncio.to_thread(seed, 'deleg_mine', target, ['completed', 'failed'])
    await asyncio.to_thread(seed, 'deleg_other', other_target, ['completed'])
    foreign_home = home / 'profiles' / 'foreign'
    foreign_home.mkdir(parents=True)
    token = set_hermes_home_override(str(foreign_home))
    try:  # same parent id in another profile's store
        await asyncio.to_thread(seed, 'deleg_foreign_profile', target, ['completed'])
        assert ad.delegation_outcomes_for_session(parent_session_id=target)[1][0]['delegation_id'] == 'deleg_foreign_profile'
    finally:
        reset_hermes_home_override(token)

    mine = (await rpc(ws, 'subagent.list', session_id=sid))['result']
    assert mine['outcomes'] == [{'delegation_id': 'deleg_mine', 'task_index': 0, 'status': 'completed'},
                                {'delegation_id': 'deleg_mine', 'task_index': 1, 'status': 'failed'}], mine
    assert [(d['delegation_id'], d['task_index'], d['goal'], d['error']) for d in mine['delegations']] == [
        ('deleg_mine', 1, 'g1', 'boom')], mine
    theirs = (await rpc(ws, 'subagent.list', session_id=other))['result']
    assert theirs['outcomes'] == [{'delegation_id': 'deleg_other', 'task_index': 0, 'status': 'completed'}], theirs
    assert theirs['delegations'] == [], theirs
    await asyncio.to_thread(rotated_outcomes, authority, ref, target, seed)
    rotated = (await rpc(ws, 'subagent.list', session_id=sid))['result']
    # Calls settled under the pre-compression id (A) stay with the chat after it rotated to B, a call split
    # across the boundary stays whole, and the unrelated session's (C) and the foreign profile's never join.
    assert [(o['delegation_id'], o['task_index'], o['status']) for o in rotated['outcomes']] == [
        ('deleg_mine', 0, 'completed'), ('deleg_mine', 1, 'failed'), ('deleg_split-0', 0, 'completed'),
        ('deleg_split-1', 1, 'completed'), ('deleg_after', 0, 'completed')], rotated
    theirs = (await rpc(ws, 'subagent.list', session_id=other))['result']
    assert [o['delegation_id'] for o in theirs['outcomes']] == ['deleg_other'], theirs


def rotated_outcomes(authority, ref, target, seed):
    """A non-in-place compression moves the chat from stored id *target* (A) to a child (B); one call's units
    finished on both sides of it, another after it."""
    import time
    from agent.subagents import background as ad
    from gateway.session_ancillary import physical_target
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    def unit(delegation_id, parent, index):
        now = time.time()
        ad._persist_dispatch({'delegation_id': delegation_id, 'session_key': '', 'parent_session_id': parent,
                              'dispatched_at': now - 30, 'is_batch': True, 'goals': ['s0', 's1'],
                              'task_indexes': [index], 'call_task_indexes': [0, 1]})
        ad._persist_completion({'delegation_id': delegation_id, 'status': 'completed', 'completed_at': now},
                               {'results': [{'task_index': index, 'status': 'completed'}]})

    unit('deleg_split-0', target, 0)
    child = target + '-compressed'
    db = authority.persistence
    db.lineage.publish_compression_child(target, CompressionChild(session_id=child, source='gui'),
                                         [NewMessage.from_live({'role': 'user', 'content': 'summary'})],
                                         require_compression_lease=False)
    route = authority.sessions[ref.session_id].route
    assert authority.runner.session_store.advance_compression_session(route, target, child) is not None
    assert physical_target(authority, ref) == child
    unit('deleg_split-1', child, 1)
    seed('deleg_after', child, ['completed'])


if __name__ == '__main__':
    status = 0
    try:
        asyncio.run(probe(sys.argv[1]))
    except BaseException:
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
