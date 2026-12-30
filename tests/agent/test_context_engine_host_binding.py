"""A plugin context engine learns who it serves and how each compaction ends through typed host calls."""

import asyncio
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from agent.context_engine import CompactionEnded, CompactionStarted, ContextEngine, ContextOwner, EngineHost, OwnerRole, TurnSnapshot
from agent.compaction.conversation_compression import finalize_context_engine_compression_notification
from agent.conversation_loop import _notify_context_engine_turn_complete
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

if TYPE_CHECKING:
    from run_agent import AIAgent


_SUMMARY: list[dict[str, object]] = [{"role": "user", "content": "summary"}, {"role": "user", "content": "m9"}]
_MESSAGES = [{"role": "user", "content": f"m{i}"} for i in range(10)]


class _ProbeEngine(ContextEngine):
    def __init__(self, compressed: list[dict[str, object]] | None = None) -> None:
        self.turn: TurnSnapshot | None = None
        self.compressed = compressed
        self.host: EngineHost | None = None
        self.owner_at_start: ContextOwner | None = None
        self.events: list[CompactionStarted | CompactionEnded | str] = []
        self.ended: list[str] = []

    @property
    def name(self) -> str:
        return "probe"

    def update_from_response(self, usage: dict[str, object]) -> None:
        pass

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages: list[dict[str, object]], current_tokens: int | None = None,
                 focus_topic: str | None = None, force: bool = False, memory_context: str = "") -> list[dict[str, object]]:
        if self.compressed is None:
            raise RuntimeError("summary model unavailable")
        return self.compressed

    def bind_host(self, host: EngineHost) -> None:
        self.host = host

    def on_turn_snapshot(self, turn: TurnSnapshot) -> None:
        self.turn = turn

    def on_session_start(self, session_id: str, **kwargs: object) -> None:
        if self.host is not None:
            self.owner_at_start = self.host.owner()
        if kwargs.get("boundary_reason") == "compression":
            self.events.append("compression")

    def on_compaction_started(self, event: CompactionStarted) -> None:
        self.events.append(event)

    def on_session_end(self, session_id: str, messages: list[dict[str, object]]) -> None:
        self.ended.append(session_id)

    def on_compaction_ended(self, event: CompactionEnded) -> None:
        self.events.append(event)


def _agent(engine: _ProbeEngine, *, home: Path | None = None, platform: str = "cli",
           parent_session_id: str | None = None) -> "AIAgent":
    cfg = {"context": {"engine": "probe"}, "compression": {"threshold": 0.6},
           "model": {"context_length": 204_800}}
    with (
        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("hermes_cli.config.load_config_readonly", return_value=cfg),
        patch("plugins.context_engine.load_context_engine", return_value=engine),
        patch("agent.model_metadata.get_model_context_length", return_value=204_800),
        patch("agent.compaction.context_compressor.get_model_context_length", return_value=204_800),
    ):
        from run_agent import AIAgent

        persistence = None
        if home is not None:
            persistence = storage_handle(home)
            seed_session(persistence, "live-session", platform)
        return AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                       quiet_mode=True, skip_context_files=True, skip_memory=True, platform=platform,
                       parent_session_id=parent_session_id, session_id="live-session",
                       persistence=persistence)


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["cli exit", "/new", "shutdown idle-cache"])
async def test_real_session_boundary_ends_the_engine_once(boundary: str) -> None:
    from gateway.run import GatewayRunner
    from hermes_cli.cli_shutdown import _shutdown_agent_memory_provider

    engine = _ProbeEngine()
    agent = _agent(engine, platform="cli" if boundary == "cli exit" else "telegram")
    if boundary == "cli exit":
        _shutdown_agent_memory_provider(agent)
        agent.close()
    else:
        runner = object.__new__(GatewayRunner)
        runner._run_housekeeping_in_executor = asyncio.to_thread
        if boundary == "/new":
            with patch.object(runner, "_cached_agent_for", return_value=agent):
                await runner._cleanup_old_agent_for_reset("tg:1")
        else:
            await runner._cleanup_agent_resources_off_loop(agent, context=boundary)
    assert engine.ended == ["live-session"]


def test_engine_reads_its_owner_and_builds_the_configured_stock_compressor() -> None:
    child_engine = _ProbeEngine()
    _agent(child_engine, platform="subagent", parent_session_id="parent-1")
    assert child_engine.owner_at_start == ContextOwner("live-session", "parent-1", OwnerRole.SUBAGENT, 0)

    engine = _ProbeEngine()
    agent = _agent(engine)
    assert engine.owner_at_start == ContextOwner("live-session", None, OwnerRole.PRIMARY, 0)
    assert engine.host is not None
    with patch.object(agent, "_memory_write_origin", "background_review"):
        assert engine.host.owner().role is OwnerRole.BACKGROUND_REVIEW

    part = {"text": "original"}
    _notify_context_engine_turn_complete(agent, [{"content": [part]}], usage={"total_tokens": 13},
                                         logger=logging.getLogger(__name__), turn_id="t1")
    part["text"] = "changed"
    assert engine.turn and engine.turn.turn_id == "t1" and engine.turn.usage == {"total_tokens": 13}
    assert engine.turn.messages[0]["content"] == ({"text": "original"},)

    stock = engine.host.stock_compressor()
    assert isinstance(stock, ContextEngine) and stock is not engine
    assert (stock.name, stock.threshold_percent, stock.context_length) == ("compressor", 0.6, 204_800)
    engine.update_model(model="test/smaller-model", context_length=32_768)
    smaller_stock = engine.host.stock_compressor()
    assert smaller_stock.context_length == 32_768


@pytest.mark.parametrize("compressed", [_SUMMARY, None])
def test_each_started_compaction_ends_once_with_whether_the_host_kept_the_rows(
    compressed: list[dict[str, object]] | None, tmp_path: Path,
) -> None:
    engine = _ProbeEngine(compressed)
    agent = _agent(engine, home=tmp_path)
    if compressed is None:
        with pytest.raises(RuntimeError, match="summary model unavailable"):
            agent._compress_context(list(_MESSAGES), "sys", approx_tokens=10_000)
    else:
        agent._compress_context(list(_MESSAGES), "sys", approx_tokens=10_000)

    started, *notices, ended = engine.events
    assert isinstance(started, CompactionStarted) and isinstance(ended, CompactionEnded)
    assert (started.trigger, started.owner.session_id, started.approx_tokens) == ("auto", "live-session", 10_000)
    assert [row["content"] for row in started.messages] == [f"m{i}" for i in range(10)]
    assert engine.host is not None
    assert (ended.started, ended.committed) == (started, compressed is not None)
    assert ended.session_id == engine.host.owner().session_id
    assert notices == (["compression"] if ended.committed else [])
    assert ended.session_id == "live-session"  # compaction commits in place


def test_a_manual_compaction_ends_when_its_hosts_transaction_rolls_back(tmp_path: Path) -> None:
    engine = _ProbeEngine(_SUMMARY)
    agent = _agent(engine, home=tmp_path)
    agent._compress_context(list(_MESSAGES), "sys", force=True, defer_context_engine_notification=True)
    assert [type(event) for event in engine.events] == [CompactionStarted]
    assert finalize_context_engine_compression_notification(agent, committed=False) is False

    started, ended = engine.events
    assert isinstance(started, CompactionStarted) and isinstance(ended, CompactionEnded)
    assert (started.trigger, ended.started, ended.committed) == ("manual", started, False)


@pytest.mark.parametrize("deferred", [True, False])
def test_surviving_history_write_reports_committed_even_when_split_status_aborts(deferred: bool) -> None:
    from agent.context_engine.host import CompactionLifecycle, start_engine_attempt

    engine = _ProbeEngine(_SUMMARY)
    agent = SimpleNamespace(context_compressor=engine, session_id="session", platform="cli", _delegate_depth=0,
                            _memory_write_origin="assistant_tool", _parent_session_id=None)
    lifecycle = CompactionLifecycle(agent, status_emitted=False, deferred=deferred, emit_done=lambda: None)
    lifecycle.engine_attempt = start_engine_attempt(
        agent, _MESSAGES, attempt_id="att-1", trigger="auto", approx_tokens=10_000, focus_topic=None,
    )
    lifecycle.commit_status = "aborted"
    lifecycle.history_kept = True
    lifecycle.complete()
    if deferred:
        assert [type(event) for event in engine.events] == [CompactionStarted]
        finalize_context_engine_compression_notification(agent, committed=False)
        finalize_context_engine_compression_notification(agent, committed=True)

    started, ended = engine.events
    assert isinstance(started, CompactionStarted) and isinstance(ended, CompactionEnded)
    assert ended.committed is not deferred
