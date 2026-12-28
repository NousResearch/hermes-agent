"""A messaging chat opened in a local viewer (Hermes Desktop) gets the same live usage a local chat does.

Every live sender of ``session.usage`` was behind ``local_viewer_turn`` (a local route or a detached
conversation), so a Telegram chat opened in the Desktop showed no cache-hit, context or t/s readout:
its per-step frames never went to the session's stream and its resume snapshot carried no ``usage``
(#175746).
"""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from gateway.config import Platform


def _agent():
    compressor = SimpleNamespace(last_prompt_tokens=900, context_length=128000, _config_context_length=128000,
                                 compression_count=1)
    return SimpleNamespace(
        model='fake-model', provider='custom', session_id='sid',
        session_input_tokens=100, session_output_tokens=40, session_cache_read_tokens=10,
        session_cache_write_tokens=5, session_prompt_tokens=115, session_completion_tokens=40,
        session_total_tokens=155, session_reasoning_tokens=3, session_api_calls=2,
        context_compressor=compressor, _api_latency_history=deque([1.0, 3.0]),
        _api_output_history=deque([10, 30]), get_rate_limit_state=lambda: None,
        _session_messages=[], _turn_base_usage_anchor=None)


def _messaging_turn(published, agent):
    from gateway.run_turn_runner import TurnRunner
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(source=SimpleNamespace(platform=Platform.TELEGRAM, chat_id='chat'),
                                _step_callback_sync=None, _run_still_current=lambda: True, agent_holder=[agent],
                                _hooks_ref=SimpleNamespace(loaded_hooks=[]))
    turn._runner = SimpleNamespace()
    turn._approval_owner = (SimpleNamespace(sessions={'s': SimpleNamespace()}), 's', 1)
    turn._publish_execution = lambda kind, payload: published.append((kind, payload)) or True
    return turn


def test_a_messaging_turn_publishes_usage_at_each_api_step():
    from tui_gateway.contracts.registry import EVENTS
    published = []
    turn = _messaging_turn(published, _agent())
    turn._step_callback_sync(2, [])
    frames = [payload for kind, payload in published if kind == 'session.usage']
    assert frames, [kind for kind, _ in published]
    assert frames[0]['usage']['cache_hit_pct'] == 9 and frames[0]['usage']['calls'] == 2
    EVENTS['session.usage'].payload.model_validate(frames[0])


@pytest.mark.asyncio
async def test_a_messaging_resume_snapshot_carries_the_status_bar_usage(monkeypatch):
    """Opening the chat fills the meters before any turn of its own: the snapshot reads the resident
    agent (or the stored row) the same way a local route's resume does."""
    from gateway import session_local, session_usage
    from gateway.session_controls import AuthorityConnection
    agent = _agent()
    conn = object.__new__(AuthorityConnection)
    conn.authority = SimpleNamespace(profile_id='p', agent=lambda ref: agent)
    live = SimpleNamespace(source=SimpleNamespace(platform=Platform.TELEGRAM))
    ref = SimpleNamespace(session_id='s')
    monkeypatch.setattr(session_local, 'local_session_info',
                        lambda authority, r: {'source': 'telegram', 'model': 'fake-model', 'lazy': False})
    seen = {}

    def snapshot(authority, r, resident):
        seen['agent'] = resident
        return {'calls': 2, 'cache_hit_pct': 9}

    monkeypatch.setattr(session_usage, 'snapshot_usage', snapshot)

    info = await conn._resume_local_info(ref, live, None, live_reconnect=False, inventory_may_follow=True)

    assert info['usage'] == {'calls': 2, 'cache_hit_pct': 9}
    assert info['model'] == 'fake-model' and seen['agent'] is agent
