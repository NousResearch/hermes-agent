"""Signed-thinking transcripts, a real agent per generated example, and the thinking its next request replays.

Shared by the #139791 properties (``tests/agent/compaction/test_compaction_retires_signed_thinking*``) and the
gateway ``session.mutate compress`` test. Every example gets its own temporary profile, store and agents, closed
before the next draw. Only the summary model call is replaced (the external LLM boundary); nothing is sent.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

import pytest
from hypothesis import HealthCheck, settings, strategies as st

from agent.anthropic_message_convert import convert_messages_to_anthropic
from agent.context_engine import ContextEngine
from agent.turn_request_assembly import assemble_api_request
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

ANTHROPIC = "https://api.anthropic.com"
KIMI = "https://api.kimi.com/coding"
MODEL = "claude-sonnet-5-5"  # replays every turn's thinking (preserved thinking)
SETTINGS = settings(max_examples=5, deadline=None, suppress_health_check=[HealthCheck.too_slow])
_FILLER = " ".join(["context"] * 400)


# -- transcripts -------------------------------------------------------------------------------------------------


@st.composite
def blocks(draw: Any, tag: str, count: int) -> list[tuple[str, str]]:
    """``count`` signed blocks as (carrier, opaque value); the value is unique per block. Integers, not
    ``st.text``: drawing text makes Hypothesis harvest string constants from every loaded module, and a real
    agent loads thousands."""
    return [
        (draw(st.sampled_from(["details", "ordered", "redacted"])), f"{tag}-{i}-{draw(st.integers(0, 10**6))}")
        for i in range(count)
    ]


def _assistant(i: int, carrier: str, opaque: str) -> dict[str, Any]:
    row: dict[str, Any] = {"role": "assistant", "content": f"assistant reply {i}"}
    if carrier == "details":
        row["reasoning_details"] = [{"type": "thinking", "thinking": f"thought {i}", "signature": opaque}]
    elif carrier == "ordered":
        row["anthropic_content_blocks"] = [
            {"type": "thinking", "thinking": f"thought {i}", "signature": opaque},
            {"type": "text", "text": f"assistant reply {i}"},
        ]
    else:
        row["anthropic_content_blocks"] = [{"type": "redacted_thinking", "data": opaque},
                                           {"type": "text", "text": f"assistant reply {i}"}]
    return row


def turns(blocks: list[tuple[str, str]], start: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, (carrier, opaque) in enumerate(blocks, start):
        rows += [{"role": "user", "content": f"user message {i} {_FILLER}"}, _assistant(i, carrier, opaque)]
    return rows


def history(blocks: list[tuple[str, str]]) -> list[dict[str, Any]]:
    return [{"role": "system", "content": "system prompt"}, *turns(blocks)]


def _opaque(block: dict[str, Any]) -> Any:
    return block.get("signature") if block.get("type") == "thinking" else block.get("data")


def kept_opaques(rows: list[dict[str, Any]]) -> set[str]:
    return {
        _opaque(block) for row in rows if isinstance(row, dict)
        for key in ("reasoning_details", "anthropic_content_blocks")
        for block in row.get(key) or ()
        if isinstance(block, dict) and block.get("type") in ("thinking", "redacted_thinking")
    }


def wire_opaques(agent: Any, history: list[dict[str, Any]]) -> list[Any]:
    """The thinking the next request replays: production assembly, then the native converter."""
    history = [*history, {"role": "user", "content": "next question"}]
    agent._current_turn_timestamp = time.time()  # what turn start stamps before the first request
    assembled = assemble_api_request(
        agent, messages=copy.deepcopy(history), current_turn_user_idx=len(history) - 1,
        _ext_prefetch_cache="", _plugin_user_context="", active_system_prompt="", pending_moa_prepared_request=None,
        request_logger=logging.getLogger("compaction-thinking-test"),
    )
    _, wire = convert_messages_to_anthropic(copy.deepcopy(assembled.api_messages), base_url=agent.base_url,
                                            model=agent.model)
    return [
        _opaque(block) for message in wire if message["role"] == "assistant" and isinstance(message["content"], list)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") in ("thinking", "redacted_thinking")
    ]


# -- a real agent, fresh per generated example -------------------------------------------------------------------


@contextlib.contextmanager
def _profile() -> Iterator[Any]:
    """A temporary profile and its store, private to one generated example and closed after it."""
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        home = Path(tmp)
        mp.setenv("HERMES_HOME", str(home))
        (home / "config.yaml").write_text("compression:\n  enabled: true\n", encoding="utf-8")
        store = open_persistence(profile_scope(home=home))
        try:
            yield store
        finally:
            store.close()


def real_agent(store: Any, session_id: str, *, base_url: str = ANTHROPIC, engine: ContextEngine | None = None,
               api_mode: str = "anthropic_messages", provider: str = "anthropic") -> Any:
    """A real agent on ``session_id``; only its summary model call is replaced."""
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="sk-ant-test-loopback", base_url=base_url, provider=provider, api_mode=api_mode,
        model=MODEL, quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
        session_id=session_id, session_db=store, persistence=store,
    )
    agent.save_trajectories = False
    if engine is not None:
        agent.context_compressor = engine
    else:
        cc = agent.context_compressor
        cc._generate_summary = lambda *_a, **_kw: cc._with_summary_prefix("what happened so far")
        cc.tail_token_budget = 3_000
    return agent


@contextlib.contextmanager
def example(*, base_url: str = ANTHROPIC, engine: ContextEngine | None = None,
            persisted: bool = True) -> Iterator[tuple[Any, Any]]:
    """(agent, store) for one generated example: a fresh profile, store, session and agent. ``persisted=False``
    builds the agent with no session store (persistence off), so its compactions commit only in memory."""
    with _profile() as store:
        seed_session(store, "s1", "cli", model=MODEL)
        yield real_agent(store if persisted else None, "s1", base_url=base_url, engine=engine), store


def compact(agent: Any, rows: list[dict[str, Any]], **kw: Any) -> list[dict[str, Any]]:
    compressed, _ = agent._compress_context(rows, "system prompt", approx_tokens=agent.context_compressor.context_length,
                                            task_id="t", **kw)
    return compressed


def committed(agent: Any) -> bool:
    outcome = agent._last_compression_outcome
    return outcome is not None and outcome.status == "committed"


class TailEngine(ContextEngine):
    """A plugin engine through the public contract only: one summary row, then the last ``keep`` rows verbatim."""

    name = "tail-engine"

    def __init__(self, keep: int) -> None:
        self.keep = keep
        self.context_length, self.threshold_tokens = 200_000, 150_000
        self.last_prompt_tokens = self.last_completion_tokens = self.last_total_tokens = 0
        self.compression_count = 0

    def update_from_response(self, usage: dict[str, Any]) -> None:
        pass

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return False

    def compress(self, messages: list[dict[str, Any]], current_tokens: int | None = None,
                 focus_topic: str | None = None, force: bool = False, memory_context: str = "") -> list[dict[str, Any]]:
        self.compression_count += 1
        return [messages[0], {"role": "user", "content": "[Summary] earlier turns"}, *messages[-self.keep:]]

    def update_model(self, model: str, context_length: int, base_url: str = "", api_key: str = "",
                     provider: str = "", api_mode: str = "") -> None:
        self.context_length = context_length
