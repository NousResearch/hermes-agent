"""ACP liveness regressions through the real NeMo Relay stream pipeline."""
from __future__ import annotations

import sys
from time import monotonic
from typing import Any

import httpx
import pytest

from agent import chat_completion_helpers, relay_runtime
from run_agent import AIAgent
from tests.agent.test_acp_incremental_stream import StreamingACP

pytestmark = pytest.mark.platforms("posix")

# Adapted from the deterministic RC1 audit: a genuinely busy peer and a silent peer
# both keep the same pipe open, but only real accepted activity can extend the stale clock.
_PEER = '''
import json, signal, sys, time
from pathlib import Path

def send(**message):
    print(json.dumps(dict(jsonrpc='2.0', **message)), flush=True)

for line in sys.stdin:
    msg = json.loads(line)
    method = msg['method']
    if method == 'session/prompt':
        with Path('prompts').open('a') as log:
            log.write('prompt\\n')
        if sys.argv[1] == 'quiet':
            signal.pause()
        for i in range(8):
            send(method='session/update', params={'sessionId': 's', 'update': {
                'sessionUpdate': 'agent_thought_chunk', 'content': {'type': 'text', 'text': f'thought {i} '}}})
            time.sleep(0.5)
        Path('accepted').touch()
        send(method='session/update', params={'sessionId': 's', 'update': {
            'sessionUpdate': 'agent_message_chunk', 'content': {'type': 'text', 'text': 'done'}}})
        result = {'stopReason': 'end_turn'}
    elif method == 'session/new':
        result = {'sessionId': 's'}
    else:
        result = {'protocolVersion': 1}
    send(id=msg['id'], result=result)
'''
_NOTICE = "⚙ Model is processing"


@pytest.mark.parametrize('quiet', [False, True], ids=['busy-ipc', 'quiet-dead'])
def test_staged_activity_resets_only_the_real_relay_stream_stale_clock(tmp_path, monkeypatch, quiet):
    pytest.importorskip('nemo_relay')
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'profile'))
    monkeypatch.setenv('HERMES_STREAM_STALE_TIMEOUT', '2')
    monkeypatch.setenv('HERMES_STREAM_RETRIES', '0')
    relay_runtime._reset_for_tests()
    client = StreamingACP(command=sys.executable, args=['-u', '-c', _PEER, 'quiet' if quiet else 'busy'],
                          acp_cwd=str(tmp_path))
    agent: Any = AIAgent(api_key='fixture', base_url='https://example.invalid/v1', provider='test-provider',
                         model='test/model', quiet_mode=True, skip_context_files=True, skip_memory=True)
    agent.session_id = 'acp-managed-stale-test'
    agent._interrupt_requested = False
    monkeypatch.setattr(agent, '_create_request_openai_client', lambda *a, **k: client)
    notices = []
    agent.thinking_callback = notices.append
    pulses, real_chunks_while_held = [], []
    intercepts = []
    count_chunk = chat_completion_helpers._StreamingCall._count_chunk

    def count_model_chunk(call, diag, chunk):
        if not (tmp_path / 'accepted').exists():
            real_chunks_while_held.append(chunk)
        return count_chunk(call, diag, chunk)

    monkeypatch.setattr(chat_completion_helpers._StreamingCall, '_count_chunk', count_model_chunk)
    lease = relay_runtime.SESSION_COORDINATOR.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(), session_id=agent.session_id, platform='cli')
    assert isinstance(lease.host, relay_runtime.RelayRuntime)
    turn = relay_runtime.SESSION_COORDINATOR.begin_turn(lease, turn_id='turn', task_id='task')

    async def observe(name, request, _context, next_call):
        intercepts.append(name)
        upstream = await next_call(request)
        async def stream():
            async for chunk in upstream:
                if isinstance(chunk, dict) and chunk.get('hermes_acp_activity') is True:
                    assert not chunk['choices'] and chunk.get('usage') is None
                    assert chunk.get('hermes_acp_activity_live') is False
                    pulses.append(monotonic())
                yield chunk
        return stream()

    relay = lease.host.relay
    lease.host.retain_managed_execution('test-acp-stale')
    relay.intercepts.register_llm_stream_execution('test-acp-stale', 1, observe)
    kwargs = {'model': 'test/model', 'messages': [{'role': 'user', 'content': 'fixture'}],
              'tools': [{'type': 'function', 'function': {'name': 'fixture', 'parameters': {}}}]}
    try:
        if quiet:
            with pytest.raises(httpx.RemoteProtocolError, match='superseded'):
                agent._interruptible_streaming_api_call(kwargs)
            assert not pulses and _NOTICE not in notices
        else:
            result = agent._interruptible_streaming_api_call(kwargs)
            assert result.choices[0].message.content == 'done'
            assert len(pulses) >= 4 and pulses[-1] - pulses[0] >= 2
            assert notices.count(_NOTICE) == 1
            assert _NOTICE not in (result.choices[0].message.reasoning_content or '')
        assert not real_chunks_while_held  # No heartbeat was counted as a first token or a usage frame.
        assert (tmp_path / 'prompts').read_text().splitlines() == ['prompt']
        assert len(intercepts) == 1
        peer, = client.children
        assert peer.returncode is not None and peer.stdout.closed and peer.stderr.closed
    finally:
        relay.intercepts.deregister_llm_stream_execution('test-acp-stale')
        lease.host.release_managed_execution('test-acp-stale')
        relay_runtime.SESSION_COORDINATOR.end_turn(turn, outcome='success')
        relay_runtime.SESSION_COORDINATOR.release_conversation(lease)
        relay_runtime._reset_for_tests()
        client.close()
