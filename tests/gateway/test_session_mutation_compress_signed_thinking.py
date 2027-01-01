"""Gateway ``/compress`` (``session.mutate compress``) retires the kept rows' signed thinking (#139791).

Desktop, the TUI and mobile compress through ``session.mutate``, which summarizes outside the agent's
``compress_context``. Each signed block the compaction keeps was bound to the prefix it replaced, so the next
request must not replay it. A real gateway daemon compresses a cold session (on a signed route, and on one that does
not sign) through a plugin context engine (no model call, nothing leaves the host); afterwards a native Anthropic
agent opened on the committed session builds its next request with production assembly and the native converter.
"""
import asyncio
import json
from pathlib import Path

import pytest

from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket
from tests.fixtures.signed_thinking import wire_opaques
from tests.fixtures.storage_seed import seed_messages

MODEL, URL = 'claude-sonnet-5-5', 'https://api.anthropic.com'
KEEP = 4

ENGINE = '''
from agent.context_engine import ContextEngine

class TailEngine(ContextEngine):
    @property
    def name(self):
        return "tail_engine"

    def update_from_response(self, usage):
        pass

    def should_compress(self, prompt_tokens=None):
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        return [messages[0], {"role": "user", "content": "[Summary] earlier turns"}, *messages[-KEEP:]]

def register(ctx):
    ctx.register_context_engine(TailEngine())
'''.replace('KEEP', str(KEEP))


def _history(turns):
    rows = []
    for i in range(turns):
        rows += [{'role': 'user', 'content': f'user message {i}'},
                 {'role': 'assistant', 'content': f'assistant reply {i}', 'reasoning_details': [
                     {'type': 'thinking', 'thinking': f'thought {i}', 'signature': f'sig-{i}'}]}]
    return rows


@pytest.mark.parametrize('url', [URL, 'https://api.kimi.com/coding'], ids=['signed-route', 'unsigned-route'])
def test_gateway_compress_retires_kept_signed_thinking(tmp_path, monkeypatch, url):
    """Whatever route the session compacts on, the next native Anthropic request on it (the same route, or after a
    switch back from one that does not sign) replays none of the kept blocks."""
    from persistence_assembly import open_persistence, profile_scope
    from persistence.workers.vocabulary import ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY as KEY

    root = Path(__file__).resolve().parents[2]
    home, user = tmp_path / 'state', tmp_path / 'user'
    home.mkdir(mode=0o700)
    user.mkdir()
    (home / 'plugins' / 'tail_engine').mkdir(parents=True)
    (home / 'plugins' / 'tail_engine' / '__init__.py').write_text(ENGINE)
    cfg = {'gateway': {'multiplex_profiles': False}, 'context': {'engine': 'tail_engine'},
           'model': {'provider': 'anthropic', 'default': MODEL, 'base_url': url},
           'auxiliary': {'title_generation': {'enabled': False}}, 'platform_toolsets': {'cli': []}}
    (home / 'config.yaml').write_text(json.dumps(cfg))
    (home / 'models_dev_cache.json').write_text(json.dumps({'anthropic': {'id': 'anthropic', 'env': [], 'models': {
        MODEL: {'id': MODEL, 'name': MODEL, 'limit': {'context': 200000, 'output': 8000}}}}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               ANTHROPIC_API_KEY='sk-ant-loopback-only', PYTHONUNBUFFERED='1')

    async def call(ws, method, **params):
        response = await rpc(ws, method, **params)
        assert 'result' in response, response
        return response['result']

    async def create(desc):
        async with websocket(home, desc) as ws:
            return (await call(ws, 'session.create', source='cli', request_id='owner', toolsets=[],
                               model=MODEL, provider='anthropic', base_url=url))['session_id']

    async def compress(desc, sid):
        async with websocket(home, desc) as ws:
            before = await call(ws, 'session.resume', session_id=sid)
            return await call(ws, 'session.mutate', session_id=sid, request_id='compress', operation='compress',
                              payload={}, expected_revision=before['revision'],
                              expected_generation=before['execution_generation'])

    with daemon(root, home, env, barrier=False) as (_, desc):
        sid = asyncio.run(create(desc))
    monkeypatch.setenv('HERMES_HOME', str(home))
    with open_persistence(profile_scope(home=home)) as store:
        seed_messages(store, sid, *_history(6))
    with daemon(root, home, env, barrier=False) as (_, desc):  # a cold session: no resident agent
        result = asyncio.run(compress(desc, sid))

    from run_agent import AIAgent
    target = result['target_session_id']
    with open_persistence(profile_scope(home=home)) as store:
        kept = [m.as_openai_message() for m in store.messages.read_conversation(target)]
        kept_sigs = [d['signature'] for m in kept for d in m.get('reasoning_details') or ()]
        assert kept_sigs == [f'sig-{i}' for i in range(6 - KEEP // 2, 6)], kept  # the engine kept signed rows
        agent = AIAgent(api_key='sk-ant-loopback-only', base_url=URL, provider='anthropic',
                        api_mode='anthropic_messages', model=MODEL, quiet_mode=True, skip_context_files=True,
                        skip_memory=True, enabled_toolsets=[], session_id=target, session_db=store, persistence=store)
        stored = store.sessions.get_model_config_value(target, KEY, None)
        wire = wire_opaques(agent, kept)
    assert len(stored) == len(kept_sigs) and wire == []
