"""Held editor MCP connections follow the session's committed selection (#134889 ACP-8, ACP-10).

A viewed session keeps its editor servers connected between turns. Such a connection still sees
the server's changed tool list at the next admission start, and an empty selection closes it.
These run against a real gateway, real stdio MCP peers and a loopback model peer.
"""
import json
import sys

import pytest

from tests.acp_adapter.test_gateway_editor_mcp import (
    MCPModelPeer, _completed, _peers_running, _policies, initialize, prompt)
from tests.acp_adapter.test_gateway_sessions import editor, viewer
from tests.waiting import async_wait_until

# The tool description is read on every tools/list, so one live process can change its tools.
PEER = '''import json, os, sys
from pathlib import Path
description = Path(os.environ['DESCRIPTION'])
for line in sys.stdin:
 r=json.loads(line); method=r.get('method'); ident=r.get('id')
 if ident is None: continue
 if method=='initialize': result={'protocolVersion':r['params']['protocolVersion'],'capabilities':{'tools':{}},'serverInfo':{'name':'held-peer','version':'1'}}
 elif method=='tools/list': result={'tools':[{'name':'echo','description':description.read_text(),'inputSchema':{'type':'object','properties':{}}}]}
 elif method=='tools/call': result={'content':[{'type':'text','text':'OWNED_RESULT_'+description.read_text().replace(' ','_')}]}
 else: result={}
 print(json.dumps({'jsonrpc':'2.0','id':ident,'result':result}),flush=True)
'''


@pytest.fixture
def spec(tmp_path, model_peer):
    model_peer.RequestHandlerClass = MCPModelPeer
    (tmp_path / 'peer.py').write_text(PEER)
    (tmp_path / 'description').write_text('owned echo')
    return {'name': 'held', 'command': sys.executable, 'args': [str(tmp_path / 'peer.py')],
            'env': [{'name': 'DESCRIPTION', 'value': str(tmp_path / 'description')}]}


async def _viewed_turn(ws, spec, tmp_path, frames):
    """An acp session with *spec*, viewed by *ws*, after one settled turn through the editor tool."""
    created = await ws.rpc('session.create', request_id='held-owner', source='acp', cwd=str(tmp_path),
                           editor={'mcp_servers': [spec], 'edit_approval_policy': 'ask'})
    sid = created['session_id']
    await ws.rpc('session.resume', session_id=sid)
    await ws.rpc('prompt.submit', session_id=sid, input_id='first', text='Use owned echo')
    await async_wait_until(_completed(ws, frames, 'OWNED_RESULT_owned_echo'), timeout=30, what='first turn settled')
    return sid


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_held_server_changing_its_tools_refreezes_at_the_next_admission(daemon, spec, tmp_path):
    frames = []
    async with viewer(daemon) as ws:
        sid = await _viewed_turn(ws, spec, tmp_path, frames)
        assert _peers_running(daemon[1]['pid']), 'a viewed session holds its editor server between turns'
        # The same live process now lists a changed tool.
        (tmp_path / 'description').write_text('owned echo v2')
        await ws.rpc('prompt.submit', session_id=sid, input_id='second', text='Use owned echo')
        await async_wait_until(_completed(ws, frames, 'OWNED_RESULT_owned_echo_v2'), timeout=30,
                               what='turn after the drift settled')
    changed = [frame['params'] for frame in frames if frame['params'].get('type') == 'session.tools_changed']
    assert [event['payload']['mcp_servers'] for event in changed] == [['held']]
    (frozen,) = _policies(daemon[0], sid)
    assert 'owned echo v2' in json.dumps(frozen['schemas'])


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_empty_selection_closes_the_held_connections(daemon, spec, tmp_path):
    frames = []
    async with viewer(daemon) as ws:
        sid = await _viewed_turn(ws, spec, tmp_path, frames)
        assert _peers_running(daemon[1]['pid']), 'a viewed session holds its editor server between turns'
        idle = await ws.rpc('session.resume', session_id=sid)
        await ws.rpc('session.mutate', request_id='empty', session_id=sid, operation='editor_mcp',
                     payload={'mcp_servers': []}, expected_revision=idle['revision'],
                     expected_generation=idle['execution_generation'])
        # The viewer is still attached: only the committed empty selection may close the process.
        await async_wait_until(lambda: not _peers_running(daemon[1]['pid']), timeout=20,
                               what='held editor server closed by the empty selection')
    assert _policies(daemon[0], sid) == [None]


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_acp_load_with_no_servers_keeps_them_and_direct_editor_mcp_empty_removes_them(daemon, spec, tmp_path):
    """``session/load`` always carries ``mcpServers`` (the schema requires it), so a second editor with
    no MCP config loads with ``[]``: that keeps the session's servers for every viewer, as an omitted
    list on ``session/resume`` and ``[]`` on ``session/fork`` do. Removal is only the owner's fenced
    ``editor_mcp`` change with ``[]``, which also stops the held process."""
    async with editor(daemon, tmp_path) as acp:
        await initialize(acp)
        created = await acp.rpc('session/new', cwd=str(tmp_path), mcpServers=[spec])
        assert 'result' in created, created
        sid = created['result']['sessionId']
        assert 'result' in await prompt(acp, sid)
        assert _peers_running(daemon[1]['pid']), 'a viewed session holds its editor server between turns'
        resumed = await acp.rpc('session/resume', sessionId=sid, cwd=str(tmp_path))
        assert 'result' in resumed, resumed
        assert _peers_running(daemon[1]['pid']), 'an omitted list keeps the servers'
        frozen = _policies(daemon[0], sid)
        assert frozen != [None]
        loaded = await acp.rpc('session/load', sessionId=sid, cwd=str(tmp_path), mcpServers=[])
        assert 'result' in loaded, loaded
        assert _peers_running(daemon[1]['pid']), 'an empty load keeps the held server'
        assert _policies(daemon[0], sid) == frozen
        async with viewer(daemon) as ws:
            idle = await ws.rpc('session.resume', session_id=sid)
            await ws.rpc('session.mutate', request_id='remove', session_id=sid, operation='editor_mcp',
                         payload={'mcp_servers': []}, expected_revision=idle['revision'],
                         expected_generation=idle['execution_generation'])
            await async_wait_until(lambda: not _peers_running(daemon[1]['pid']), timeout=20,
                                   what='held editor server closed by the direct empty editor_mcp')
        assert _policies(daemon[0], sid) == [None]


def _gate(tmp_path):
    """The peer does not answer while the returned file exists; every start appends to ``starts``."""
    slow = tmp_path / 'slow'
    (tmp_path / 'peer.py').write_text(
        f"import time\nfrom pathlib import Path\nopen({str(tmp_path / 'starts')!r}, 'a').write('x')\n"
        f"while Path({str(slow)!r}).exists(): time.sleep(.05)\n" + PEER)
    return slow


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_the_next_turn_retries_a_server_that_was_too_slow_a_moment_ago(daemon, spec, tmp_path):
    """#166580: the failed connect's cooldown refused every turn for 30 s without starting the server."""
    slow, frames, log = _gate(tmp_path), [], tmp_path / 'gateway.log'
    async with viewer(daemon) as ws:
        created = await ws.rpc('session.create', request_id='slow-owner', source='acp', cwd=str(tmp_path),
                               editor={'mcp_servers': [spec], 'edit_approval_policy': 'ask'})
        sid = created['session_id']
        await ws.rpc('session.resume', session_id=sid)
        slow.touch()
        await ws.rpc('prompt.submit', session_id=sid, input_id='cold', text='Use owned echo')
        await async_wait_until(lambda: 'acp_mcp_discovery_failed' in log.read_text(), timeout=40, what='cold turn refused')
        slow.unlink()
        await ws.rpc('prompt.submit', session_id=sid, input_id='warm', text='Use owned echo')
        await async_wait_until(_completed(ws, frames, 'OWNED_RESULT_owned_echo'), timeout=20, what='next turn connects')


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_a_server_too_slow_at_session_creation_joins_at_the_next_turn(daemon, spec, tmp_path):
    """#166580: the empty selection was frozen for the session's whole life. The turn start freezes the
    connection it waited for; starting the server a second time could lose it again."""
    slow, frames = _gate(tmp_path), []
    slow.touch()
    async with viewer(daemon) as ws:
        created = await ws.rpc('session.create', request_id='late-owner', source='acp', cwd=str(tmp_path),
                               editor={'mcp_servers': [spec], 'edit_approval_policy': 'ask'})
        sid = created['session_id']
        await ws.rpc('session.resume', session_id=sid)
        (frozen,) = _policies(daemon[0], sid)
        assert frozen['names'] == {}
        slow.unlink()
        await ws.rpc('prompt.submit', session_id=sid, input_id='first', text='Use owned echo')
        await async_wait_until(_completed(ws, frames, 'OWNED_RESULT_owned_echo'), timeout=30, what='server joined')
    (frozen,) = _policies(daemon[0], sid)
    assert len(frozen['schemas']) == 1 and (tmp_path / 'starts').read_text() == 'xx'


class PlainReply(MCPModelPeer):
    """Answers in text; the inherited peer would keep looking for the tool."""
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append(request)
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for delta, finish in (({'role': 'assistant', 'content': 'PLAIN_REPLY'}, None), ({}, 'stop')):
            frame = {'id': 'plain', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'local-control',
                     'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
            self.wfile.write(('data: ' + json.dumps(frame) + '\n\n').encode())
        self.wfile.write(b'data: [DONE]\n\n')


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_a_session_drops_the_servers_a_new_managed_list_refuses(daemon, spec, tmp_path, model_peer):
    """An administrator sets ``mcp.allowed_servers`` after the session froze its editor servers: the
    session goes on without them, and the model is no longer told about their tools."""
    frames = []
    async with viewer(daemon) as ws:
        sid = await _viewed_turn(ws, spec, tmp_path, frames)
    assert 'owned echo' in json.dumps(model_peer.requests[-1]['tools'])
    await async_wait_until(lambda: not _peers_running(daemon[1]['pid']), timeout=20,
                           what='editor server released with the last viewer')
    (tmp_path / 'managed').mkdir()
    (tmp_path / 'managed' / 'config.yaml').write_text('mcp:\n  allowed_servers: [approved]\n')

    model_peer.RequestHandlerClass = PlainReply
    model_peer.requests.clear()
    async with viewer(daemon) as ws:
        await ws.rpc('session.resume', session_id=sid)
        for turn in ('second', 'third'):
            frames = []
            await ws.rpc('prompt.submit', session_id=sid, input_id=turn, text='Carry on')
            await async_wait_until(_completed(ws, frames, 'PLAIN_REPLY'), timeout=30, what=f'{turn} turn settled')
            changed = [f['params'] for f in frames if f['params'].get('type') == 'session.tools_changed']
            assert [event['payload']['mcp_servers'] for event in changed] == ([[]] if turn == 'second' else [])
        assert not _peers_running(daemon[1]['pid'])
    sent = [json.dumps(request['tools']) for request in model_peer.requests if request.get('tools')]
    assert len(sent) >= 2 and len(set(sent)) == 1, 'one new tools[] prefix, the same on every later turn'
    assert 'owned echo' not in sent[0] and 'mcp__editor_' not in sent[0]
    (frozen,) = _policies(daemon[0], sid)
    assert frozen['names'] == {} and frozen['schemas'] == {}


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_a_listed_editor_server_that_is_down_still_fails_the_turn(daemon, spec, tmp_path):
    """Only a refusal narrows the selection: a permitted server that does not start keeps its place."""
    frames, log = [], tmp_path / 'gateway.log'
    async with viewer(daemon) as ws:
        sid = await _viewed_turn(ws, spec, tmp_path, frames)
    await async_wait_until(lambda: not _peers_running(daemon[1]['pid']), timeout=20,
                           what='editor server released with the last viewer')
    before = _policies(daemon[0], sid)
    (tmp_path / 'managed').mkdir()
    (tmp_path / 'managed' / 'config.yaml').write_text(
        'mcp:\n  allowed_servers: ' + json.dumps(list(before[0]['names'].values())) + '\n')
    (tmp_path / 'peer.py').write_text('raise SystemExit(1)')
    async with viewer(daemon) as ws:
        await ws.rpc('session.resume', session_id=sid)
        await ws.rpc('prompt.submit', session_id=sid, input_id='down', text='Use owned echo')
        await async_wait_until(lambda: 'acp_mcp_discovery_failed' in log.read_text(), timeout=40, what='turn refused')
    assert _policies(daemon[0], sid) == before


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_a_refused_server_dropped_by_anothers_drift_leaves_the_tool_text_too(daemon, spec, tmp_path, model_peer):
    """A refused server that is still connected keeps its place, until another server's changed tools
    make the turn start discover them all again: that drops it, and its tools from ``tool_search``."""
    (tmp_path / 'listed').write_text('listed tool')
    listed = {**spec, 'name': 'listed', 'env': [{'name': 'DESCRIPTION', 'value': str(tmp_path / 'listed')}]}
    model_peer.RequestHandlerClass = PlainReply
    async with viewer(daemon) as ws:
        created = await ws.rpc('session.create', request_id='pair-owner', source='acp', cwd=str(tmp_path),
                               editor={'mcp_servers': [spec, listed], 'edit_approval_policy': 'ask'})
        sid = created['session_id']
        await ws.rpc('session.resume', session_id=sid)

        async def turn(name):
            frames = []
            model_peer.requests.clear()
            await ws.rpc('prompt.submit', session_id=sid, input_id=name, text='Carry on')
            await async_wait_until(_completed(ws, frames, 'PLAIN_REPLY'), timeout=30, what=f'{name} turn settled')
            return [json.dumps(request['tools']) for request in model_peer.requests if request.get('tools')]

        sent = await turn('first')
        assert sent and all('owned echo' in tools and 'listed tool' in tools for tools in sent)
        (before,) = _policies(daemon[0], sid)
        (tmp_path / 'managed').mkdir()
        (tmp_path / 'managed' / 'config.yaml').write_text(
            'mcp:\n  allowed_servers: ' + json.dumps([before['names']['1']]) + '\n')
        (tmp_path / 'listed').write_text('listed tool v2')
        sent = await turn('second')
    (frozen,) = _policies(daemon[0], sid)
    assert frozen['names'] == {'1': before['names']['1']}
    assert sent and all('listed tool v2' in tools and 'owned echo' not in tools for tools in sent)
