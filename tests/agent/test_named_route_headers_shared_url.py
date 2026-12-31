"""Two named custom routes at ONE URL are two accounts: the Anthropic-wire agent client and the
auxiliary ``call_llm`` client of route A send route A's key with route A's ``extra_headers`` only,
never route B's account header (the OpenAI-wire agent client already binds by route name).

Real clients against a loopback endpoint that records what each request carried.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

_ANTHROPIC_REPLY = {'id': 'msg_1', 'type': 'message', 'role': 'assistant', 'model': 'm1',
                    'content': [{'type': 'text', 'text': 'ok'}], 'stop_reason': 'end_turn',
                    'stop_sequence': None, 'usage': {'input_tokens': 1, 'output_tokens': 1}}
_OPENAI_REPLY = {'id': 'c1', 'object': 'chat.completion', 'created': 0, 'model': 'm1',
                 'choices': [{'index': 0, 'finish_reason': 'stop',
                              'message': {'role': 'assistant', 'content': 'ok'}}],
                 'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}


def _anthropic_stream() -> bytes:
    start = {**_ANTHROPIC_REPLY, 'content': [], 'usage': {'input_tokens': 1, 'output_tokens': 0}}
    events = [('message_start', {'type': 'message_start', 'message': start}),
              ('content_block_start', {'type': 'content_block_start', 'index': 0,
                                       'content_block': {'type': 'text', 'text': ''}}),
              ('content_block_delta', {'type': 'content_block_delta', 'index': 0,
                                       'delta': {'type': 'text_delta', 'text': 'ok'}}),
              ('content_block_stop', {'type': 'content_block_stop', 'index': 0}),
              ('message_delta', {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn', 'stop_sequence': None},
                                 'usage': {'output_tokens': 1}}),
              ('message_stop', {'type': 'message_stop'})]
    return ''.join(f'event: {name}\ndata: {json.dumps(data)}\n\n' for name, data in events).encode()


@pytest.fixture
def endpoint():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
            seen.append({k.lower(): v for k, v in self.headers.items()})
            anthropic = self.path.endswith('/messages')
            if anthropic and request.get('stream'):
                body, kind = _anthropic_stream(), 'text/event-stream'
            else:
                body, kind = json.dumps(_ANTHROPIC_REPLY if anthropic else _OPENAI_REPLY).encode(), 'application/json'
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{server.server_address[1]}/v1', seen
    server.shutdown()


def _two_routes(tmp_path, monkeypatch, url, api_mode=None):
    """Route A (no header block) and route B (its own account header) at the same URL."""
    home = tmp_path / 'profile'
    home.mkdir()
    mode = {'api_mode': api_mode} if api_mode else {}
    (home / 'config.yaml').write_text(json.dumps({
        'model': {'provider': 'route-a', 'default': 'm1'},
        'providers': {'route-a': {'base_url': url, 'api_key': 'a-token', 'default_model': 'm1', **mode},
                      'route-b': {'base_url': url, 'api_key': 'b-token', 'default_model': 'm1', **mode,
                                  'extra_headers': {'X-Org': 'b-org'}}}}))
    monkeypatch.setenv('HERMES_HOME', str(home))
    for name in ('ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN', 'OPENAI_API_KEY', 'OPENAI_BASE_URL'):
        monkeypatch.delenv(name, raising=False)


def _credential(headers):
    return headers.get('x-api-key') or headers.get('authorization', '').removeprefix('Bearer ')


def test_an_anthropic_wire_agent_on_route_a_never_sends_route_bs_header(tmp_path, monkeypatch, endpoint):
    url, seen = endpoint
    _two_routes(tmp_path, monkeypatch, url, api_mode='anthropic_messages')
    from run_agent import AIAgent
    agent = AIAgent(model='m1', provider='custom', requested_provider='route-a', base_url=url, api_key='a-token',
                    api_mode='anthropic_messages', quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent._anthropic_client.messages.create(model='m1', max_tokens=8, messages=[{'role': 'user', 'content': 'hi'}])
    assert _credential(seen[-1]) == 'a-token'
    assert 'x-org' not in seen[-1]


@pytest.mark.parametrize('api_mode', ['anthropic_messages', None])
def test_an_auxiliary_call_on_named_route_a_never_sends_route_bs_header(tmp_path, monkeypatch, endpoint, api_mode):
    url, seen = endpoint
    _two_routes(tmp_path, monkeypatch, url, api_mode=api_mode)
    from agent.auxiliary_client import call_llm
    call_llm(provider='route-a', model='m1', messages=[{'role': 'user', 'content': 'hi'}], max_tokens=8)
    assert _credential(seen[-1]) == 'a-token'
    assert 'x-org' not in seen[-1]


@pytest.mark.parametrize('api_mode', ['anthropic_messages', None])
def test_an_auxiliary_call_on_the_main_named_route_never_sends_route_bs_header(tmp_path, monkeypatch, endpoint,
                                                                                api_mode):
    """Aux ``main`` reuses the main runtime's URL and key; the header comes from the route it is named for."""
    url, seen = endpoint
    _two_routes(tmp_path, monkeypatch, url, api_mode=api_mode)
    from agent.auxiliary_client import call_llm
    call_llm(provider='main', model='m1', messages=[{'role': 'user', 'content': 'hi'}], max_tokens=8,
             main_runtime={'provider': 'custom', 'requested_provider': 'route-a', 'base_url': url,
                           'api_key': 'a-token', 'model': 'm1', **({'api_mode': api_mode} if api_mode else {})})
    assert _credential(seen[-1]) == 'a-token'
    assert 'x-org' not in seen[-1]


@pytest.mark.parametrize('api_mode', ['anthropic_messages', 'chat_completions'])
def test_a_credential_rotation_on_route_a_never_picks_up_route_bs_header(tmp_path, monkeypatch, endpoint, api_mode):
    """A pool rotation rebuilds the client and re-derives its route headers; route A keeps its own."""
    url, seen = endpoint
    _two_routes(tmp_path, monkeypatch, url, api_mode=api_mode)
    from run_agent import AIAgent
    agent = AIAgent(model='m1', provider='custom', requested_provider='route-a', base_url=url, api_key='a-token',
                    api_mode=api_mode, quiet_mode=True, skip_context_files=True, skip_memory=True)
    assert agent._swap_credential(SimpleNamespace(id='a2', runtime_api_key='a-token-2', base_url=url))
    messages = [{'role': 'user', 'content': 'hi'}]
    if api_mode == 'anthropic_messages':
        agent._anthropic_client.messages.create(model='m1', max_tokens=8, messages=messages)
    else:
        agent.client.chat.completions.create(model='m1', max_tokens=8, messages=messages)
    assert _credential(seen[-1]) == 'a-token-2'
    assert 'x-org' not in seen[-1]


def test_route_b_still_sends_its_own_header(tmp_path, monkeypatch, endpoint):
    """Control: the binding drops only another route's header, never the route's own."""
    url, seen = endpoint
    _two_routes(tmp_path, monkeypatch, url, api_mode='anthropic_messages')
    from agent.auxiliary_client import call_llm
    call_llm(provider='route-b', model='m1', messages=[{'role': 'user', 'content': 'hi'}], max_tokens=8)
    assert (_credential(seen[-1]), seen[-1].get('x-org')) == ('b-token', 'b-org')
