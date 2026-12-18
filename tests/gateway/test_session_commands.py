"""Local slash resolution is not another execution owner."""
import asyncio
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import sqlite3
import threading
from types import SimpleNamespace

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from tests.gateway.fixtures.local_recovery_probe import Model, daemon, rpc, websocket
from tests.waiting import async_wait_until
from tests.fixtures.child_env import hermes_child_env


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_plugin_slash_reply_format_is_opt_in(tmp_path, isolation):
    from tests.gateway.test_cli_plugin_command_in_gateway import _plugin_home

    text = "    indented code\n\n**Status**\nNext line\n"
    source = f"""\
from dataclasses import dataclass
from hermes_cli.slash_exec import CommandReply

@dataclass
class OtherReply:
    text: str
    format: str = "markdown"

def register(ctx):
    def report(args):
        if args == "other":
            return OtherReply({text!r})
        return CommandReply({text!r}, format="markdown") if args == "markdown" else {text!r}
    ctx.register_command("probe-report", report)
"""
    with _plugin_home(tmp_path, source) as (root, home, env):
        path = home / "config.yaml"
        config = json.loads(path.read_text())
        config["plugins"]["isolation"] = isolation
        path.write_text(json.dumps(config))

        async def probe(desc):
            async with websocket(home, desc) as ws:
                created = await rpc(ws, "session.create", request_id="plugin-report", source="gui", toolsets=[])
                sid = created["result"]["session_id"]
                for arg, fields in [("markdown", {"format": "markdown"}), ("plain", {})]:
                    for method, params in [
                        ("slash.exec", {"command": f"probe-report {arg}"}),
                        ("command.dispatch", {"name": "probe-report", "arg": arg}),
                    ]:
                        reply = await rpc(ws, method, session_id=sid, **params)
                        assert reply.get("result") == {"type": "exec", "output": text, **fields}, reply
                other = await rpc(ws, "slash.exec", session_id=sid, command="probe-report other")
                assert "format" not in other["result"], other
                transcript = await rpc(ws, "session.transcript", session_id=sid)
                assert transcript["result"]["rows"] == [], transcript

        with daemon(root, home, env, barrier=True, fixture="plugin_mcp_daemon.py") as (_proc, desc):
            asyncio.run(probe(desc))


@pytest.mark.platforms("linux")
def test_ordinary_daemon_slash_skill_uses_durable_fifo(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), Model)
    peer.requests = []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False},
        'model': {'provider': 'custom', 'default': 'slash-fixture', 'base_url': url},
        'auxiliary': {'title_generation': {'enabled': False}},
        'quick_commands': {'probe-quick': {'type': 'alias', 'target': '/probe-skill'}},
    }))
    skill = home / 'skills' / 'probe-skill'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text(
        '---\nname: probe-skill\ndescription: Disposable slash fixture\n---\n'
        '# Probe\nSLASH_SKILL_BODY: follow this owned fixture instruction.\n')
    env = hermes_child_env(('PATH', 'LANG', 'TZ', 'TIRITH_ENABLED'))
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home),
               PYTHONPATH=str(root), PYTHONUNBUFFERED='1',
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url,
               HERMES_DASHBOARD_SESSION_TOKEN='owned-slash-negative')
    receipts = []

    def rows():
        with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
            return list(db.execute('SELECT request_id,status,seq FROM session_admissions ORDER BY seq'))

    async def probe(desc):
        with pytest.raises(InvalidStatus):
            async with connect(desc['api_origin'].replace('http:', 'ws:') + '/api/ws'):
                pass
        async with websocket(home, desc) as ws:
            created = await rpc(ws, 'session.create', request_id='slash', source='gui', toolsets=[])
            sid = created['result']['session_id']

            async def command(method='slash.exec', **params):
                result = await rpc(ws, method, session_id=sid, **params)
                receipts.append(result)
                return result

            help_reply = await command(command='help')
            assert help_reply.get('result', {}).get('output'), help_reply
            for read_command in ('commands', 'context', 'version', 'whoami'):
                read_reply = await command(command=read_command)
                assert read_reply.get('result', {}).get('output'), read_reply
            status = await command(command='status')
            assert sid in status['result']['output'], status
            for method, params in [('slash.exec', {'command': 'probe-quick TASK_ONE'}),
                                   ('command.dispatch', {'name': 'probe-skill', 'arg': 'TASK_TWO'})]:
                result = await command(method, **params)
                assert result.get('result', {}).get('type') == 'skill', result
                assert 'SLASH_SKILL_BODY' in result['result']['message'], result
                assert 'SLASH_SKILL_BODY' not in result['result']['display'], result
            assert not peer.requests and not rows(), 'resolution executed a turn'
            await rpc(ws, 'prompt.submit', session_id=sid, input_id='warm', text='WARM_SLASH')
            await async_wait_until(lambda: (r := rows()) and r[0][1] == 'terminal', timeout=30, interval=.05,
                                   what='the warm turn to settle')
            block = await rpc(ws, 'prompt.submit', session_id=sid, input_id='block', text='BLOCK_STARTED')
            assert block.get('result', {}).get('status') == 'queued', block
            assert await asyncio.to_thread(peer.blocked.wait, 25), ([m for r in peer.requests for m in r['messages'] if m['role'] == 'user'], rows())
            for index, marker in enumerate(('TASK_ONE', 'TASK_TWO')):
                directive = await command(command='probe-quick ' + marker)
                admitted = await rpc(ws, 'prompt.submit', session_id=sid,
                                     input_id=marker, text=directive['result']['message'])
                receipts.append(admitted)
                assert admitted['result']['status'] == 'queued', admitted
                retry = await rpc(ws, 'prompt.submit', session_id=sid,
                                  input_id=marker, text=directive['result']['message'])
                assert retry['result']['admission_id'] == admitted['result']['admission_id']
            assert [r[:2] for r in rows()] == [('warm', 'terminal'), ('block', 'started'), ('TASK_ONE', 'queued'), ('TASK_TWO', 'queued')]
            busy_title = await command(command='title forbidden-while-busy')
            assert 'mid-turn' in busy_title['result']['output'], busy_title
            for params, reason in [({'command': 'help', 'profile': 'foreign'}, 'profile_mismatch'),
                                   ({'command': 'help', 'source': 'telegram'}, 'invalid_params'),
                                   ({'command': 'restart'}, 'unsupported_command'),
                                   ({'command': 'sethome'}, 'unsupported_command')]:
                denied = await command(**params)
                assert denied['error']['message'] == reason, denied
                if params['command'] in {'restart', 'sethome'}:  # a real command: say where it runs
                    assert 'only runs in a messaging chat' in denied['error']['data']['detail'], denied
            # A second dashboard operator shares access but still obeys the busy fence.
            other_url = desc['api_origin'].replace('http:', 'ws:') + '/api/ws?token=owned-slash-negative'
            async with connect(other_url) as other:
                for method, payload in [('slash.exec', {'command': 'title stolen'}),
                                        ('command.dispatch', {'name': 'title', 'arg': 'stolen'})]:
                    result = await rpc(other, method, session_id=sid, **payload)
                    receipts.append(result)
                    assert 'mid-turn' in result.get('result', {}).get('output', ''), result
            peer.release.set()
            await async_wait_until(lambda: all(row[1] == 'terminal' for row in rows()), timeout=45, interval=.05,
                                   what='every admission to settle')
            title = await command(command='title Owned slash title')
            assert 'Owned slash title' in title['result']['output'], title
            listing = await rpc(ws, 'session.list')
            assert next(r for r in listing['result']['sessions'] if r['id'] == sid)['title'] == 'Owned slash title'
            snapshot = await rpc(ws, 'session.resume', session_id=sid)
            assert 'TASK_TWO' in json.dumps(snapshot['result']['messages']), snapshot
            receipts.append({'session_id': sid, 'ledger': rows(), 'history': snapshot['result']['messages']})
    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
            texts = [next(m['content'] for m in reversed(r['messages']) if m['role'] == 'user') for r in peer.requests]
            # These are resolved skill prompts, not commands at dequeue. Both
            # submissions survive the retry and reach the same turn in FIFO order.
            assert len(texts) == 3 and texts[1] == 'BLOCK_STARTED', texts
            assert texts[2].count('TASK_ONE') == texts[2].count('TASK_TWO') == 1, texts
            assert texts[2].index('TASK_ONE') < texts[2].index('TASK_TWO'), texts
            systems = [[m for m in r['messages'] if m['role'] == 'system'] for r in peer.requests]
            assert systems[1] == systems[2], 'slash invalidated cached system prefix'
            proc.send_signal(signal.SIGINT)
            assert proc.wait(timeout=20) == 0
            print(json.dumps({'pid': proc.pid, 'exit': proc.returncode, 'descriptor': desc,
                              'wire_receipts': receipts, 'model_texts': texts,
                              'system_prefix_unchanged': True, 'unauthenticated_ws_rejected': True}))
    finally:
        peer.release.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)


@pytest.mark.asyncio
async def test_command_authority_precedes_resolution_and_mutation(tmp_path, monkeypatch):
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import SessionAuthority, LiveSession
    from gateway.session_controls import AuthorityConnection
    from agent import skill_commands

    runner = SimpleNamespace(_draining=False)
    authority = SessionAuthority(runner, profile_id=str(tmp_path), instance_id='owned', epoch=1, persistence=None)
    source = SessionSource(platform=Platform.LOCAL, chat_id='local-test', user_id='owner')
    authority.sessions['local-test'] = LiveSession(source, 'route')
    def forbidden(*args, **kwargs):
        pytest.fail('unauthorized command reached skill resolution')
    monkeypatch.setattr(skill_commands, 'get_skill_commands', forbidden)
    for identity, command, reason in [
        ({'user_id': 'owner', 'capabilities': ['session:read']}, 'title mutated', 'permission_denied'),
        ({'user_id': 'owner', 'capabilities': ['session:read']}, 'private-skill', 'permission_denied'),
        ({'user_id': 'other'}, 'help', 'permission_denied'),
        ({'user_id': 'owner', 'profile_id': 'foreign'}, 'help', 'profile_mismatch'),
        ({'user_id': 'owner', 'instance_id': 'stale'}, 'help', 'permission_denied'),
    ]:
        connection = AuthorityConnection(authority, object(), identity)
        for method, payload in [('slash.exec', {'command': command}),
                                ('command.dispatch', {'name': command.split()[0], 'arg': 'mutated'})]:
            result = await connection.dispatch({'id': 1, 'method': method,
                'params': {'session_id': 'local-test', **payload}})
            assert result.get('error', {}).get('message') == reason, result
        await connection.close()
