"""Authenticated WS fixture: the shared owner's ``reload.mcp`` consent answers, on a profile whose one MCP
server cannot connect; no inference."""
import asyncio
import json
import os
from pathlib import Path
import sys
import traceback


async def probe():
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.run_api import start_gateway_api, stop_gateway_api
    from hermes_cli import web_server
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket
    from tests.gateway.fixtures.local_recovery_probe import rpc
    from hermes_cli.config import load_config
    from websockets.asyncio.client import connect

    home = Path(os.environ['HERMES_HOME'])
    (home / 'config.yaml').write_text(
        'gateway:\n  multiplex_profiles: false\nmodel:\n  provider: custom\n  default: no-inference\n'
        '  base_url: http://127.0.0.1:1/v1\nauxiliary:\n  title_generation:\n    enabled: false\n'
        'mcp_servers:\n  dead:\n    url: http://127.0.0.1:9/mcp\n    connect_timeout: 2\n')
    runner = GatewayRunner()
    await initialize_session_authority(runner, profile_id=str(home), instance_id='reload-consent')
    api = await start_gateway_api(runner)
    web_server.app.state.auth_required = True
    receipt = {}

    def answer(reply):
        if 'result' in reply:
            return {'status': reply['result'].get('status'), 'opted_out': reply['result'].get('opted_out')}
        return {'reason': reply['error'].get('data', {}).get('reason'), 'detail': reply['error'].get('data', {}).get('detail')}

    def gate():
        return load_config()['approvals']['mcp_reload_confirm']

    try:
        ticket = mint_ticket(user_id='owner', provider='fixture')
        async with connect(api.api_origin.replace('http:', 'ws:') + '/api/ws?ticket=' + ticket) as ws:
            sid = (await rpc(ws, 'session.create', request_id='consent', source='gui', toolsets=[]))['result']['session_id']
            for step, params in [('bare', {}), ('cancel', {'answer': 'cancel'}), ('always', {'answer': 'always'})]:
                receipt[step] = answer(await rpc(ws, 'reload.mcp', session_id=sid, **params))
                receipt[f'{step}_gate'] = gate()
            # The opt-out landed: a bare reload no longer asks first.
            receipt['after'] = answer(await rpc(ws, 'reload.mcp', session_id=sid))
    finally:
        await stop_gateway_api(api)
    (home / 'receipt.json').write_text(json.dumps(receipt))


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
