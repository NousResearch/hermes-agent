"""Authenticated TCP fixture for the Ink/Desktop verbs the owner serves itself; no inference."""
import asyncio
import json
import os
from pathlib import Path
import sys
import traceback
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages

_CONFIG = '''gateway:
  multiplex_profiles: false
model:
  provider: custom
  default: no-inference
  base_url: http://127.0.0.1:1/v1
auxiliary:
  title_generation:
    enabled: false
quick_commands:
  probe-exec:
    type: exec
    command: "touch {marker} && touch relative-exec-ran && echo QUICK_EXEC_OK"
'''


async def probe(mode):
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.run_api import start_gateway_api, stop_gateway_api
    from gateway.session_controls import AuthorityConnection
    from hermes_cli import web_server
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket
    from tests.gateway.fixtures.local_recovery_probe import rpc
    from websockets.asyncio.client import connect

    home = Path(os.environ['HERMES_HOME'])
    marker = home / 'quick-exec-ran'
    (home / 'config.yaml').write_text(_CONFIG.format(marker=marker), encoding='utf-8')
    runner = GatewayRunner()
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id='routes')
    api = await start_gateway_api(runner)
    web_server.app.state.auth_required = True

    ticket = mint_ticket(user_id='owner', provider='fixture')
    # The same operator with a read-only grant: control, submit and exec verbs must refuse it.
    reader = AuthorityConnection(authority, object(), {'user_id': 'owner', 'provider': 'fixture',
                                                       'capabilities': ['session:read']}, operator=True)
    try:
        async with connect(api.api_origin.replace('http:', 'ws:') + '/api/ws?ticket=' + ticket) as ws:
            # The session's own folder, distinct from the gateway process's cwd.
            work = home / 'session-work'
            work.mkdir(exist_ok=True)
            created = await rpc(ws, 'session.create', request_id='routes-owner', source='gui', toolsets=[],
                                cwd=str(work))
            assert 'result' in created, created
            sid = created['result']['session_id']
            receipt = {'mode': mode, 'authenticated_ws': True}
            await MODES[mode](authority, ws, reader, sid, marker, receipt)
            (home / 'receipt.json').write_text(json.dumps(receipt), encoding='utf-8')
    finally:
        await reader.close()
        await stop_gateway_api(api)


def _error(reply):
    return reply.get('error', {}).get('message')


async def _call(reader, method, **params):
    return await reader.dispatch({'id': method, 'method': method, 'params': params})


def _reactions(store, session_id, row_id):
    """The reactions stored on the session's row *row_id*."""
    [row] = [row for row in transcript_rows(store, session_id) if row['id'] == row_id]
    return (row['display_metadata'] or {}).get('reactions', [])


async def _react(authority, ws, reader, sid, marker, receipt):
    from tests.gateway.fixtures.local_recovery_probe import rpc
    from gateway.session_ancillary import physical_target
    from gateway.session_contract import SessionRef
    target = physical_target(authority, SessionRef(authority.profile_id, sid))
    user_row, _ = seed_messages(authority.persistence, target, {'role': 'user', 'content': 'REACT_USER_TEXT'},
                                {'role': 'assistant', 'content': 'REACT_ASSISTANT_TEXT'})
    added = await rpc(ws, 'message.react', session_id=sid, row_id=user_row, emoji='👍')
    assert added.get('result', {}).get('row_id') == user_row, added
    assert [r['emoji'] for r in added['result']['reactions']] == ['👍'], added
    assert [r['emoji'] for r in _reactions(authority.persistence, target, user_row)] == ['👍']
    newest = await rpc(ws, 'message.react', session_id=sid, newest_role='assistant', emoji='❤️')
    assert newest.get('result', {}).get('row_id') == authority.persistence.messages.latest_row_id(target, role='assistant'), newest
    cleared = await rpc(ws, 'message.react', session_id=sid, row_id=user_row, emoji=None)
    assert cleared.get('result', {}).get('reactions') == [], cleared
    for params, reason in [({'row_id': 999999, 'emoji': '👍'}, 'not_found'),
                           ({'emoji': '👍'}, 'invalid_params'),
                           ({'row_id': user_row, 'emoji': '👍', 'profile': 'foreign'}, 'profile_mismatch')]:
        denied = await rpc(ws, 'message.react', session_id=sid, **params)
        assert _error(denied) == reason, (params, denied)
    denied = await _call(reader, 'message.react', session_id=sid, row_id=user_row, emoji='👎')
    assert _error(denied) == 'permission_denied', denied
    assert _reactions(authority.persistence, target, user_row) == []
    receipt['reacted'] = True


async def _control(authority, ws, reader, sid, marker, receipt):
    from tests.gateway.fixtures.local_recovery_probe import rpc

    async def control(action, **args):
        params = {'action': action, **({'args': args} if args else {})}
        return await rpc(ws, 'session.control', session_id=sid, **params)

    updates = []
    authority.sessions[sid].event_stream.observers.add(
        lambda frame: frame['params']['type'] == 'session.control.update' and updates.append(frame['params']))
    async def save_legacy_heartbeat():
        # /heartbeat retired into `/loop … --later --forever`; a heartbeat saved before that keeps its row
        # and its card. Write the row as that command did, then type /loop, which repaints the cards.
        import time as _time
        from types import SimpleNamespace
        from gateway.session_ancillary import physical_target
        from gateway.session_persistence import authority_persistence
        from hermes_cli.heartbeat import HeartbeatState
        store = authority_persistence(authority)
        target = store.lineage.tip(physical_target(authority, SimpleNamespace(session_id=sid)))
        state = HeartbeatState(prompt='PING_HEARTBEAT', interval_seconds=600, created_at=_time.time())
        await asyncio.to_thread(store.state_meta.set, 'heartbeat:' + target, state.to_json())

    for command, kind in (('goal ship the owned fixture', 'goal'), ('loop every 10m CHECK_LOOP', 'loop'),
                          ('loop status', 'heartbeat')):
        if kind == 'heartbeat':
            await save_legacy_heartbeat()
        typed = await rpc(ws, 'slash.exec', session_id=sid, command=command)
        assert 'result' in typed, (command, typed)
        # A typed command repaints every viewer's cards too (Ink has no other refresh path).
        assert updates and updates.pop()['payload']['control'][kind]['status'] == 'active', (command, updates)
    denied = await _call(reader, 'session.control', session_id=sid, action='goal.pause')
    assert _error(denied) == 'permission_denied', denied
    # Every other viewer of the session: what its card repaints from.
    updates.clear()
    for action, check in [
            ('goal.pause', lambda c: c['goal']['status'] == 'paused'),
            ('goal.resume', lambda c: c['goal']['status'] == 'active'),
            ('loop.pause', lambda c: c['loop']['status'] == 'paused'),
            ('loop.resume', lambda c: c['loop']['status'] == 'active'),
            ('heartbeat.pause', lambda c: c['heartbeat']['status'] == 'paused'),
            ('heartbeat.resume', lambda c: c['heartbeat']['status'] == 'active')]:
        reply = await control(action)
        assert 'result' in reply, (action, reply)
        assert check(reply['result']['control']), (action, reply)
        assert set(reply['result']['dispatch']) == {'type', 'output', 'notice', 'message', 'display'}, reply
        read = await rpc(ws, 'session.control.read', session_id=sid)
        assert read['result']['control'] == reply['result']['control'], (action, read, reply)
        assert updates and updates[-1]['session_id'] == sid, (action, updates)
        assert updates.pop()['payload'] == {'control': reply['result']['control']}, (action, reply)
    # Free subgoal text is a criterion, never a /subgoal verb.
    added = await control('subgoal.add', text='clear the cache first')
    assert added['result']['control']['goal']['subgoals'] == ['clear the cache first'], added
    removed = await control('subgoal.remove', index=1)
    assert removed['result']['control']['goal']['subgoals'] == [], removed
    for action, args in [('goal.gate.add', {}), ('nonsense', {}), ('subgoal.remove', {'index': 0}),
                         ('subgoal.add', {'text': '  '})]:
        rejected = await control(action, **args)
        assert _error(rejected) == 'invalid_params', (action, rejected)
    for action, field in [('heartbeat.clear', 'heartbeat'), ('loop.stop', None), ('goal.clear', 'goal')]:
        reply = await control(action)
        assert 'result' in reply, (action, reply)
        if field:
            assert reply['result']['control'][field] is None, (action, reply)
    foreign = await rpc(ws, 'session.control', session_id=sid, action='goal.pause', profile='foreign')
    assert _error(foreign) == 'profile_mismatch', foreign
    receipt['controlled'] = True


async def _commands(authority, ws, reader, sid, marker, receipt):
    from tests.gateway.fixtures.local_recovery_probe import rpc
    from hermes_cli.plugins import _ensure_plugins_discovered
    calls = []

    def plugin(args):
        from gateway.session_context import get_session_env
        calls.append(args)
        return f'PLUGIN_OK {args} platform={get_session_env("HERMES_SESSION_PLATFORM")}'
    _ensure_plugins_discovered()._plugin_commands['probe-plugin'] = {
        'handler': plugin, 'description': 'fixture command', 'plugin': 'fixture'}

    for method, params in [('slash.exec', {'command': 'probe-exec'}),
                           ('command.dispatch', {'name': 'probe-plugin', 'arg': 'X'})]:
        denied = await _call(reader, method, session_id=sid, **params)
        assert _error(denied) == 'permission_denied', (method, denied)
    assert not marker.exists() and not calls, 'a read-only socket ran an exec/plugin command'
    (Path.cwd() / 'relative-exec-ran').unlink(missing_ok=True)
    ran = await rpc(ws, 'slash.exec', session_id=sid, command='probe-exec')
    assert ran.get('result') == {'type': 'exec', 'output': 'QUICK_EXEC_OK'}, ran
    assert marker.exists()
    # A relative path acts in the session's folder, never the gateway process's.
    work = Path(os.environ['HERMES_HOME']) / 'session-work'
    assert (work / 'relative-exec-ran').exists(), 'exec quick command ran outside the session folder'
    assert not (Path.cwd() / 'relative-exec-ran').exists()
    dispatched = await rpc(ws, 'command.dispatch', session_id=sid, name='probe-plugin', arg='ARG_ONE two')
    assert dispatched.get('result', {}).get('type') == 'exec', dispatched
    assert dispatched['result']['output'].startswith('PLUGIN_OK ARG_ONE two platform=local'), dispatched
    typed = await rpc(ws, 'slash.exec', session_id=sid, command='probe_plugin THREE')
    assert typed.get('result', {}).get('output', '').startswith('PLUGIN_OK THREE'), typed
    assert calls == ['ARG_ONE two', 'THREE']
    # Under multiplex the runner's own quick commands are the LAUNCH profile's; one sharing the plugin's
    # name must neither shadow nor refuse this session's plugin command.
    authority.runner.config.quick_commands['probe-plugin'] = {'type': 'exec', 'command': 'echo LAUNCH_QUICK'}
    shadowed = await rpc(ws, 'command.dispatch', session_id=sid, name='probe-plugin', arg='FOUR')
    assert shadowed.get('result', {}).get('output', '').startswith('PLUGIN_OK FOUR'), shadowed
    assert calls[-1] == 'FOUR'
    unknown = await rpc(ws, 'slash.exec', session_id=sid, command='no-such-command')
    assert _error(unknown) == 'unsupported_command', unknown
    assert not transcript_rows(authority.persistence, sid), 'a command started a turn'
    receipt['commands'] = True


async def _control_refusals(authority, ws, reader, sid, marker, receipt):
    """RT-8: a criterion button that cannot act is a refusal the card shows, never a success envelope."""
    from tests.gateway.fixtures.local_recovery_probe import rpc

    async def control(action, **args):
        return await rpc(ws, 'session.control', session_id=sid, action=action, args=args)

    def refused(reply, reason):
        assert 'result' not in reply, reply
        assert _error(reply) == reason and reply['error']['data'].get('detail'), reply

    refused(await control('subgoal.add', text='write the release notes'), 'goal_not_active')
    refused(await control('subgoal.clear'), 'goal_not_active')
    assert 'result' in await rpc(ws, 'slash.exec', session_id=sid, command='goal ship the owned fixture')
    added = await control('subgoal.add', text='cite the changelog')
    assert added['result']['control']['goal']['subgoals'] == ['cite the changelog'], added
    refused(await control('subgoal.remove', index=2), 'invalid_params')
    read = await rpc(ws, 'session.control.read', session_id=sid)
    assert read['result']['control']['goal']['subgoals'] == ['cite the changelog'], read
    receipt['refused'] = True


async def _connection_card(authority, ws, reader, sid, marker, receipt):
    """The Connect card over the authenticated socket: asked, handed over again on a resume, and pressed."""
    import threading
    from types import SimpleNamespace

    from gateway.local_desktop_ui import _card_channel
    from gateway.run import _profile_runtime_scope
    from tests.gateway.fixtures.local_recovery_probe import rpc
    from tools.connectors.contract import Actor, TargetState
    from tools.connectors.operation import Target
    from tools.connectors.run import Kind, run_operation

    async def question(rev):
        async with asyncio.timeout(20):
            while True:
                frame = json.loads(await ws.recv())
                if frame.get('method') == 'card' and frame['params']['rev'] >= rev:
                    return frame

    events = []
    turn = SimpleNamespace(_approval_owner=(authority, sid, 1), _publish_execution=lambda *event: events.append(event))
    authority.check_approval_generation = lambda *_: None
    assert not _card_channel(turn).draws('grant'), 'a client that never said it draws cards is sent none'
    assert 'result' in await rpc(ws, 'client.capabilities', cards=True)

    given = {}

    def run(operation, target, env):
        given.update(env)
        operation.transition(target.name, TargetState.initiated, Actor.backend_watcher)
        operation.transition(target.name, TargetState.connected, Actor.backend_watcher)

    target = Target('linear', 'mcp', 'install')
    target.required_env = [{'name': 'TOKEN', 'prompt': 'Token', 'required': True, 'secret': True, 'default': ''}]
    result = {}

    def call():
        with _profile_runtime_scope(Path(authority.profile_id)):
            kind = Kind(prepare=lambda _op: None, observe=lambda _op: None, run=run, note='')
            result.update(json.loads(run_operation([target, Target('notion', 'mcp', 'install')], kind, session_key=authority.sessions[sid].route,
                                                   tool_call_id='call-1', channel=_card_channel(turn))))
    tool = threading.Thread(target=call, daemon=True)
    tool.start()

    first = await question(1)
    resumed = await rpc(ws, 'session.resume', session_id=sid)
    assert [entry['id'] for entry in resumed['result']['open_requests']] == [first['id']], resumed

    def press(frame, action, **values):
        return {'jsonrpc': '2.0', 'id': frame['id'],
                'result': {'rev': frame['params']['rev'], 'action': action, 'values': values}}

    # A read-only grant answers nothing, by a press or by a call.
    await reader.dispatch(press(first, 'run:linear', **{'TOKEN:linear': 'stolen'}))
    data = first['params']['card']['data']
    owner = {'type': 'session', 'session_id': sid}
    for target_session in (sid, 'no-such-session'):  # refused before the id is looked up: it cannot probe for sessions
        denied = await _call(reader, 'connection.respond', owner={'type': 'session', 'session_id': target_session},
                             op_id=data['op_id'], result={'settled_by': 'continue'})
        assert _error(denied) == 'permission_denied', denied
    assert tool.is_alive() and given == {}

    # A viewer without cards holds the same card as an event and answers by call.
    assert resumed['result']['pending_connection']['op_id'] == data['op_id'], resumed
    for bad in ({'targets': [{'name': 'linear', 'status': 'connected'}]}, {'targets': [{'name': 'linear', 'status': 'approved'}]}):
        refused = await rpc(ws, 'connection.respond', owner=owner, op_id=data['op_id'], result=bad)
        assert refused['error']['data']['reason'] == 'INVALID_ANSWER', refused
    missing = await rpc(ws, 'connection.respond', owner=owner, op_id='no-such-op', result={'targets': []})
    assert missing['error']['code'] == 4004, missing
    await ws.send(json.dumps({'jsonrpc': '2.0', 'id': 'respond', 'method': 'connection.respond', 'params': {
        'owner': owner, 'op_id': data['op_id'],
        'result': {'targets': [{'name': 'linear', 'status': 'approved', 'env': {'TOKEN': 'mine'}}]}}}))
    second = await question(first['params']['rev'] + 1)
    while {row['name']: row['state'] for row in second['params']['card']['data']['targets']}['linear'] != 'connected':
        second = await question(second['params']['rev'] + 1)
    assert given == {'TOKEN': 'mine'} and 'mine' not in json.dumps(second)
    await ws.send(json.dumps(press(second, 'skip:notion')))
    await asyncio.to_thread(tool.join, 10)
    assert result['settled_by'] == 'all_resolved', result
    assert {row['name']: row['state'] for row in result['targets']} == {'linear': 'connected', 'notion': 'skipped'}
    assert events[-1][0] == 'card.update' and events[-1][1]['state'] == 'done'
    assert (await rpc(ws, 'session.resume', session_id=sid))['result']['open_requests'] == []
    assert (await rpc(ws, 'session.resume', session_id=sid))['result'].get('pending_connection') is None
    receipt['card'] = True


MODES = {'react': _react, 'control': _control, 'control_refusals': _control_refusals, 'commands': _commands,
         'connection_card': _connection_card}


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
