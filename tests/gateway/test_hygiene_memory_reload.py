"""Gateway hygiene keeps the stored prompt it cannot rebuild; the session's next turn must then rebuild it.

Without that, a memory entry the user replaced or removed kept coming back as current after hygiene summarized
the turns that changed it: every later turn restored the stored prompt verbatim.
"""
import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.agent.test_session_prompt_refresh import _agent, _turn
from tests.e2e.core.history._helpers import NO_BACKGROUND_REVIEW, OFFLINE_CONFIG
from tests.fakes.fake_llm_provider import FakeLLMServer, write_hermes_home
from tests.gateway.fixtures.storage_handles import storage_handle

OLD, NEW, KEPT = "Prefers tabs for indentation", "Prefers spaces for indentation", "Lives in Lisbon"


@pytest.mark.parametrize(("operation", "present"), [
    ({"action": "patch", "old_text": OLD, "content": NEW}, (False, True)),
    ({"action": "remove", "old_text": OLD}, (False, False)),
    (None, (True, False)),
], ids=["patch", "remove", "unchanged"])
def test_the_turn_after_hygiene_reloads_memory_once(monkeypatch, operation, present):
    from gateway.run import GatewayRunner
    from tools.memory_tool import memory_tool

    home = Path(os.environ["HERMES_HOME"])
    with FakeLLMServer() as srv:
        write_hermes_home(home, srv.base_url, extra_config=OFFLINE_CONFIG + NO_BACKGROUND_REVIEW)
        (home / "memories").mkdir(exist_ok=True)
        (home / "memories" / "USER.md").write_text(f"{OLD}\n§\n{KEPT}", encoding="utf-8")
        history, before = _turn(srv, home, "chat-a", "hello", [])
        if operation:
            writer = _agent(srv, home, "chat-a")
            assert '"success": true' in memory_tool(target="user", operations=[operation], store=writer._memory_store)
            writer.close()
        history, frozen = _turn(srv, home, "chat-a", "x" * 4000, history)
        assert frozen == before  # a memory write alone keeps the cached prompt

        runner = object.__new__(GatewayRunner)
        runner.session_store = SimpleNamespace(persistence=storage_handle(home))
        runtime = {"provider": "custom", "base_url": srv.base_url, "api_key": "sk-fake-e2e"}
        hygiene, _ = asyncio.run(
            runner._hmwa_hygiene_build_agent("fake-model", runtime, SimpleNamespace(session_id="chat-a")))
        hygiene.compression_in_place = True
        ends = []
        monkeypatch.setattr(hygiene.context_compressor, "on_session_end", lambda sid, messages: ends.append(sid))
        monkeypatch.setattr(hygiene.context_compressor, "compress", lambda *_a, **_k: [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"}, {"role": "assistant", "content": "kept"}])
        history, _ = hygiene._compress_context(history, "", approx_tokens=100_000, trigger="gateway_hygiene")
        assert hygiene._last_compaction_in_place is True
        runner._cleanup_agent_resources(hygiene)
        assert ends == []

        history, first = _turn(srv, home, "chat-a", "next", history)
        history, second = _turn(srv, home, "chat-a", "and again", history)
    assert (OLD in first, NEW in first) == present and KEPT in first
    assert second == first
    if operation is None:
        assert first == before
