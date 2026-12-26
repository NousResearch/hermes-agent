"""Hygiene and manual /compress build their agent off the gateway's event loop.

``AIAgent(...)`` binds its context engine on the calling thread, and a plugin's ``clone_for_agent()``
opens and repairs its own store (hermes-lcm's ``_init_db``); the build also reads config from disk.
The live turn and ``/bg`` construct theirs in a worker. Hygiene and ``/compress`` constructed theirs
inline, so on a stalled disk the loop-liveness watchdog exited 75 during a build.

Each case holds the engine's store call on whichever thread reaches it and requires the loop to keep
running meanwhile: the stall's own thread releases it only after a timeout, so a build waiting on the
loop thread is seen as that timeout having passed.
"""
import asyncio
import sqlite3
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from tests.waiting import async_wait_until

STALL_S = 5.0
ENGINE = 'build-off-loop'


class _Stall:
    """Holds the store call on whichever thread reaches it until ``release()`` or ``STALL_S``;
    ``on_loop`` records whether the loop thread was the one held."""

    def __init__(self):
        self.reached, self.released, self.timed_out = threading.Event(), threading.Event(), threading.Event()
        self.on_loop = False
        self.loop_thread = threading.get_ident()

    def hold(self):
        self.on_loop |= threading.get_ident() == self.loop_thread
        self.reached.set()
        if not self.released.wait(STALL_S):
            self.timed_out.set()

    def release(self):
        self.released.set()


def _engine():
    """A plugin context engine whose per-agent clone opens its store: a real SQLite call that stays
    inside the engine until ``stall`` releases it."""
    from agent.context_engine import ContextEngine
    from hermes_constants import get_hermes_home_override

    class Engine(ContextEngine):
        name = ENGINE
        stall = None
        clones = []

        def update_from_response(self, usage):
            pass

        def should_compress(self, prompt_tokens=None):
            return False

        def compress(self, messages, current_tokens=None):
            return messages

        def on_session_start(self, session_id, **kwargs):
            pass

        def clone_for_agent(self):
            self.clones.append((threading.get_ident(), get_hermes_home_override()))
            conn = sqlite3.connect(':memory:')
            conn.create_function('hold', 0, self.stall.hold)
            try:
                conn.execute('SELECT hold()').fetchall()
            finally:
                conn.close()
            clone = object.__new__(type(self))
            clone.__dict__.update(self.__dict__)
            return clone

    return Engine()


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['hygiene', 'manual'])
async def test_compaction_agent_builds_off_the_loop(tmp_path, monkeypatch, kind):
    import hermes_cli.config
    from hermes_constants import get_hermes_home_override, reset_hermes_home_override, set_hermes_home_override
    from gateway.run import GatewayRunner, _GATEWAY_HYGIENE_PLATFORM

    stall = _Stall()
    engine = _engine()
    type(engine).stall = stall
    cfg = {'context': {'engine': ENGINE}}
    monkeypatch.setattr(hermes_cli.config, 'load_config_readonly', lambda: cfg)
    monkeypatch.setattr(hermes_cli.config, 'load_config', lambda: cfg)
    for key in ('HERMES_SESSION_SOURCE', 'HERMES_SESSION_SOURCE_EXPLICIT', 'HERMES_SINGLE_QUERY_SESSION'):
        monkeypatch.delenv(key, raising=False)
    runner = object.__new__(GatewayRunner)
    runner._session_db = SimpleNamespace(get_session=AsyncMock(return_value=None))
    runtime = dict(api_key='fixture-key', provider='openrouter', base_url='https://openrouter.ai/api/v1')
    with (
        patch('plugins.context_engine.load_context_engine', return_value=None),
        patch('hermes_cli.plugins.get_plugin_context_engine', return_value=engine),
        patch('tools.schemas.get_tool_definitions', return_value=[]),
        patch('tools.schemas.check_toolset_requirements', return_value={}),
        patch('agent.process_bootstrap.OpenAI'),
    ):
        if kind == 'hygiene':
            build = runner._hmwa_hygiene_build_agent('fixture-model', runtime, SimpleNamespace(session_id='hygiene'))
        else:
            build = runner._build_manual_compression_agent('manual', 'fixture-model', runtime)
        token = set_hermes_home_override(tmp_path)
        try:
            task = asyncio.create_task(build)
        finally:
            reset_hermes_home_override(token)
        try:
            await async_wait_until(stall.reached.is_set, timeout=STALL_S * 2, what='the build reached the store')
            loop_ran_while_held = not stall.timed_out.is_set()
            stall.release()
            built = await asyncio.wait_for(task, STALL_S * 2)
        finally:
            stall.release()
            task.cancel()
    agent = built[0] if kind == 'hygiene' else built
    try:
        assert loop_ran_while_held and not stall.on_loop, f'{kind} built its agent on the gateway loop'
        assert [thread for thread, _ in type(engine).clones] != [stall.loop_thread]
        assert [home for _, home in type(engine).clones] == [str(tmp_path)], 'the build lost the caller\'s scope'
        assert agent.platform == _GATEWAY_HYGIENE_PLATFORM
        assert agent._cache_ttl == '5m'
    finally:
        agent.close()
