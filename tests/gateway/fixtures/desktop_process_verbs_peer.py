"""Authenticated WS fixture: Desktop's exact process/MCP frames on the shared owner; no inference."""
import asyncio
import json
import os
from pathlib import Path
import shlex
import sys
import traceback


async def probe():
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.run_api import start_gateway_api, stop_gateway_api
    from hermes_cli import web_server
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket
    from tests.gateway.fixtures.local_recovery_probe import rpc
    from terminal_backends.process_registry import process_registry
    from websockets.asyncio.client import connect

    home = Path(os.environ['HERMES_HOME'])
    (home / 'config.yaml').write_text('gateway:\n  multiplex_profiles: false\nmodel:\n  provider: custom\n  default: no-inference\n  base_url: http://127.0.0.1:1/v1\nauxiliary:\n  title_generation:\n    enabled: false\n', encoding='utf-8')
    runner = GatewayRunner()
    authority = await initialize_session_authority(runner, profile_id=str(home), instance_id='desktop-verbs')
    api = await start_gateway_api(runner)
    web_server.app.state.auth_required = True
    receipt, processes = {}, []
    command = shlex.quote(sys.executable) + ' -c ' + shlex.quote('import time; time.sleep(60)')
    try:
        ticket = mint_ticket(user_id='owner', provider='fixture')
        async with connect(api.api_origin.replace('http:', 'ws:') + '/api/ws?ticket=' + ticket) as ws:
            sid = (await rpc(ws, 'session.create', request_id='desktop', source='gui', toolsets=[]))['result']['session_id']
            route = authority.sessions[sid].route
            for task, key in [(sid, route), (sid, route), ('foreign', 'agent:main:telegram:dm:1')]:
                processes.append(process_registry.spawn_local(command, cwd=str(home), task_id=task, owner_task_id=task,
                                                              session_key=key))
            own, other, foreign = processes
            # The classic CLI's dock reads its rows' timing / verdict fields from process.list.
            listed = (await rpc(ws, 'process.list', session_id=sid))['result']['processes']
            receipt['list_fields'] = sorted({k for row in listed for k in ('started_epoch', 'exited_at', 'completion_reason')
                                             if k in row})
            receipt['list_ids'] = sorted(row['session_id'] for row in listed) == sorted([own.id, other.id])
            # The classic CLI's /tools: the session's catalog from the owner (toolsets=[] -> none).
            shown = await rpc(ws, 'tools.show', session_id=sid)
            receipt['tools_show'] = shown.get('result', shown.get('error'))
            # The classic CLI's /reload-skills: the owner rescans (a skill added on disk shows as added).
            skill = home / 'skills' / 'test' / 'zeta-skill'
            skill.mkdir(parents=True)
            (skill / 'SKILL.md').write_text('---\nname: zeta-skill\ndescription: Zeta.\n---\nZETA\n', encoding='utf-8')
            reloaded = await rpc(ws, 'skills.reload', session_id=sid)
            receipt['skills_reload'] = [a.get('name') for a in reloaded.get('result', {}).get('result', {}).get('added', [])] \
                if 'result' in reloaded else reloaded.get('error')
            # composer-status.ts: per-process Stop.
            kill = await rpc(ws, 'process.kill', process_id=own.id, session_id=sid)
            await asyncio.to_thread(own._completion_event.wait, 10)
            receipt['kill'] = kill.get('result', {}).get('status', kill.get('error'))
            receipt['foreign_kill'] = (await rpc(ws, 'process.kill', process_id=foreign.id, session_id=sid)).get('error', {}).get('message')
            # slash.ts /stop: the session id session.interrupt resolved.
            stop = await rpc(ws, 'process.stop', session_id=sid)
            await asyncio.to_thread(other._completion_event.wait, 10)
            receipt['stop'] = stop.get('result', stop.get('error'))
            receipt['exited'] = [p.exited for p in processes]
            # use-mcp-servers.ts / mcp.ts / repair.ts.
            reload = await rpc(ws, 'reload.mcp', confirm=True, session_id=sid)
            receipt['reload_mcp'] = reload.get('result', {}).get('status', reload.get('error'))
            # use-prompt-actions/index.ts: a non-image drop. This ``?ticket=`` login is a remote/web credential
            # (not a native owner): a bare host path is refused, the bytes it uploads are staged.
            (home / 'note.txt').write_text('hello', encoding='utf-8')
            by_path = await rpc(ws, 'file.attach', name='note.txt', path=str(home / 'note.txt'), session_id=sid)
            by_bytes = await rpc(ws, 'file.attach', name='n.txt', path='C:/x/n.txt', data_url='data:text/plain;base64,aGk=',
                                 session_id=sid)
            receipt['remote_by_path'] = by_path.get('error', by_path.get('result'))
            receipt['remote_by_bytes'] = by_bytes.get('result', {}).get('ref_text', by_bytes.get('error'))
        # A local native ticket (the Desktop/CLI bootstrap: ``native_bootstrap`` identity, redeemed exactly as
        # gateway/run_api.py does) names this host's filesystem, so its bare path attaches.
        from gateway.runtime_bootstrap import TicketStore
        from gateway.session_controls import AuthorityConnection
        store = TicketStore('desktop-verbs', frozenset({authority.profile_id}))
        grant = store.redeem(store.mint(profile_id=authority.profile_id, subject='uid:desk', purpose='interactive'),
                             profile_id=None, purpose='interactive')
        identity = {'user_id': grant['subject'], 'provider': 'local', 'profile_id': grant['profile_id'],
                    'instance_id': grant['instance_id'], 'capabilities': grant['capabilities'],
                    'native_bootstrap': True, 'profile_scope': grant.get('scope', 'profile')}
        local = AuthorityConnection(authority, object(), identity, operator=True)
        created = await local.dispatch({'id': 1, 'method': 'session.create', 'params': {
            'request_id': 'native', 'source': 'gui', 'toolsets': []}})
        nsid = created['result']['session_id']
        attached = await local.dispatch({'id': 2, 'method': 'file.attach', 'params': {
            'name': 'note.txt', 'path': str(home / 'note.txt'), 'session_id': nsid}})
        receipt['native_by_path'] = attached.get('result', {}).get('ref_text', attached.get('error'))
        receipt['staged'] = sorted(p.read_text(encoding='utf-8-sig') for p in (home / 'attachments').iterdir())
    finally:
        for proc in processes:
            if not proc.exited:
                process_registry.kill_process(proc.id)
        await stop_gateway_api(api)
    (home / 'receipt.json').write_text(json.dumps(receipt), encoding='utf-8')


if __name__ == '__main__':
    status = 0
    try:
        asyncio.run(probe())
    except BaseException:
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
