"""``acp.session_list_surfaces``: an editor lists and continues a TUI chat through the gateway owner."""
import pytest

from tests.acp_adapter.test_gateway_sessions import editor, viewer
from tests.waiting import async_wait_until

OPTED_IN = {'acp': {'session_list_surfaces': ['acp', 'tui']}}


async def _tui_chat(ws, cwd):
    created = await ws.rpc('session.create', request_id='tui-chat', source='tui', cwd=str(cwd))
    sid = created['session_id']
    accepted = await ws.rpc('prompt.submit', session_id=sid, input_id='tui-turn', text='WS_SHARED from the TUI')

    async def settled():
        receipt = await ws.rpc('prompt.receipt', session_id=sid, admission_id=accepted['admission_id'])
        return receipt['status'] == 'terminal'
    await async_wait_until(settled, timeout=30, what='the TUI turn')
    return sid


def _policy(info):
    return {key: info.get(key) for key in ('source', 'cwd', 'enabled_toolsets', 'model')}


@pytest.mark.platforms("linux")
@pytest.mark.asyncio
async def test_tui_chat_is_not_listed_by_default(daemon, tmp_path, model_peer):
    async with viewer(daemon) as ws:
        await _tui_chat(ws, tmp_path)
        async with editor(daemon, tmp_path) as acp:
            await acp.rpc('initialize', protocolVersion=1, clientCapabilities={})
            listed = await acp.rpc('session/list', cwd=str(tmp_path))
            assert listed['result']['sessions'] == [], listed


@pytest.mark.platforms("linux")
@pytest.mark.parametrize('daemon', [OPTED_IN], indirect=True)
@pytest.mark.asyncio
async def test_opted_in_tui_chat_is_listed_and_loads_without_changing_its_policy(daemon, tmp_path, model_peer):
    async with viewer(daemon) as ws:
        sid = await _tui_chat(ws, tmp_path)
        before = _policy(await ws.rpc('session.info', session_id=sid))
        async with editor(daemon, tmp_path) as acp:
            await acp.rpc('initialize', protocolVersion=1, clientCapabilities={})
            listed = await acp.rpc('session/list', cwd=str(tmp_path))
            assert [s['sessionId'] for s in listed['result']['sessions']] == [sid], listed
            loaded = await acp.rpc('session/load', cwd=str(tmp_path), sessionId=sid, mcpServers=[])
            assert 'result' in loaded, loaded
            reply = await acp.rpc('session/prompt', sessionId=sid, prompt=[{'type': 'text', 'text': 'WS_SHARED from ACP'}])
            assert reply.get('result', {}).get('stopReason') == 'end_turn', reply
        # The editor is one more viewer of the TUI's conversation: its surface, tools and folder stay the TUI's.
        assert _policy(await ws.rpc('session.info', session_id=sid)) == before
        assert before['source'] == 'tui'
