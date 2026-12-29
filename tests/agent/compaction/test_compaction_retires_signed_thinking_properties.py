"""A committed compaction retires the signed thinking its kept rows carry, before the next request (#139791).

A signed thinking block is bound to the prefix it was produced under: the system prompt, the tools and every
earlier message. Compaction summarizes the head and rebuilds the system prompt, so each signed block in the rows
it keeps was signed against a prefix the API never sees again; on accounts under preserved-thinking enforcement
the first request after every compaction failed with ``Invalid signature in thinking block`` and only the
signature-recovery retry (a second full-prompt cache write) went through.

Every test drives a real ``AIAgent`` on a native route through its real ``_compress_context`` commit, then builds
the next request with production request assembly and the native converter. Only the summary model call is
replaced (the external LLM boundary); nothing is sent. The expected replay is derived from the generated
transcript: exactly the blocks produced after the boundary, in order.
"""

from __future__ import annotations

import copy
import itertools
import logging
import time
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from agent.anthropic_message_convert import convert_messages_to_anthropic
from agent.anthropic_thinking_replay import rejected_thinking_fingerprints
from agent.context_engine import ContextEngine
from agent.turn_request_assembly import assemble_api_request
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

ANTHROPIC = "https://api.anthropic.com"
KIMI = "https://api.kimi.com/coding"
MODEL = "claude-sonnet-5-5"  # replays every turn's thinking (preserved thinking)
_SETTINGS = settings(max_examples=6, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
_FILLER = " ".join(["context"] * 400)
_SESSIONS = itertools.count()


# -- transcripts -------------------------------------------------------------------------------------------------


@st.composite
def _blocks(draw: Any, tag: str, count: int) -> list[tuple[str, str]]:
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


def _turns(blocks: list[tuple[str, str]], start: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, (carrier, opaque) in enumerate(blocks, start):
        rows += [{"role": "user", "content": f"user message {i} {_FILLER}"}, _assistant(i, carrier, opaque)]
    return rows


def _history(blocks: list[tuple[str, str]]) -> list[dict[str, Any]]:
    return [{"role": "system", "content": "system prompt"}, *_turns(blocks)]


def _opaque(block: dict[str, Any]) -> Any:
    return block.get("signature") if block.get("type") == "thinking" else block.get("data")


def _kept_opaques(rows: list[dict[str, Any]]) -> set[str]:
    return {
        _opaque(block) for row in rows if isinstance(row, dict)
        for key in ("reasoning_details", "anthropic_content_blocks")
        for block in row.get(key) or ()
        if isinstance(block, dict) and block.get("type") in ("thinking", "redacted_thinking")
    }


def _wire_opaques(agent: Any, history: list[dict[str, Any]]) -> list[Any]:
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


# -- a real agent ------------------------------------------------------------------------------------------------


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "hermes_home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("compression:\n  enabled: true\n", encoding="utf-8")
    return home


@pytest.fixture
def store(home: Path) -> Any:
    handle = open_persistence(profile_scope(home=home))
    yield handle
    handle.close()


def _agent(*, base_url: str = ANTHROPIC, store: Any = None) -> Any:
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="sk-ant-test-1234567890", base_url=base_url, provider="anthropic", api_mode="anthropic_messages",
        model=MODEL, quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[],
        session_db=store, persistence=store,
    )
    agent.save_trajectories = False
    return agent


def _fresh_session(agent: Any, store: Any = None, engine: ContextEngine | None = None) -> str:
    """What ``/new`` and ``/resume`` do: set the id, then reset the session-scoped state."""
    session_id = f"s-{next(_SESSIONS)}"
    if store is not None:
        seed_session(store, session_id, "cli", model=MODEL)
    old, agent.session_id = agent.session_id, session_id
    agent.reset_session_state(old_session_id=old)
    if engine is not None:
        agent.context_compressor = engine
    else:
        cc = agent.context_compressor
        cc._generate_summary = lambda *_a, **_kw: cc._with_summary_prefix("what happened so far")
        cc.tail_token_budget = 3_000
    return session_id


def _compact(agent: Any, rows: list[dict[str, Any]], **kw: Any) -> list[dict[str, Any]]:
    compressed, _ = agent._compress_context(rows, "system prompt", approx_tokens=agent.context_compressor.context_length,
                                            task_id="t", **kw)
    return compressed


def _committed(agent: Any) -> bool:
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


# -- properties --------------------------------------------------------------------------------------------------


def test_next_request_replays_only_blocks_produced_after_the_boundary(home: Path) -> None:
    """Whatever carrier holds them (ordered blocks, ``reasoning_details``, redacted), no block signed before a
    committed compaction reaches the next request; every block produced after it still replays, in order."""
    agent = _agent()

    @_SETTINGS
    @given(data=st.data(), before=st.integers(8, 14), after=st.integers(0, 3))
    def check(data: Any, before: int, after: int) -> None:
        old, new = data.draw(_blocks("old", before)), data.draw(_blocks("new", after))
        _fresh_session(agent)
        compressed = _compact(agent, _history(old))
        assert _committed(agent)
        assert _kept_opaques(compressed), "the kept rows must carry pre-boundary thinking for this to mean anything"

        assert _wire_opaques(agent, [*compressed, *_turns(new, start=100)]) == [opaque for _, opaque in new]

    check()


def test_retirement_survives_a_restart_on_the_same_session(home: Path, store: Any) -> None:
    """The retirement is durable session state: another agent opening the same session (``--resume``, a gateway
    rebuild, a backend restart) never held the in-memory set, and still does not replay the pre-boundary blocks."""
    agent, resumed = _agent(store=store), _agent(store=store)

    @_SETTINGS
    @given(data=st.data(), before=st.integers(8, 12), after=st.integers(1, 3))
    def check(data: Any, before: int, after: int) -> None:
        old, new = data.draw(_blocks("old", before)), data.draw(_blocks("new", after))
        session_id = _fresh_session(agent, store)
        compressed = _compact(agent, _history(old))
        assert _committed(agent) and _kept_opaques(compressed)

        old_id, resumed.session_id = resumed.session_id, session_id
        resumed.reset_session_state(old_session_id=old_id)
        assert _wire_opaques(resumed, [*compressed, *_turns(new, start=100)]) == [opaque for _, opaque in new]

    check()


def test_a_plugin_engine_compaction_retires_the_rows_it_kept(home: Path) -> None:
    """A plugin engine reports no built-in progress verdict, yet its rewrite replaces the prefix just the same."""
    agent = _agent()

    @_SETTINGS
    @given(data=st.data(), before=st.integers(6, 12), keep=st.integers(2, 6))
    def check(data: Any, before: int, keep: int) -> None:
        old = data.draw(_blocks("old", before))
        _fresh_session(agent, engine=TailEngine(keep))
        compressed = _compact(agent, _history(old))
        assert _committed(agent) and _kept_opaques(compressed)

        assert _wire_opaques(agent, compressed) == []

    check()


def test_manual_compress_here_retires_its_verbatim_tail(home: Path) -> None:
    """``/compress here N`` hands the head in and keeps the last N exchanges verbatim after the summary; those
    exchanges were signed under the replaced prefix too."""
    agent = _agent()

    @_SETTINGS
    @given(data=st.data(), head_turns=st.integers(6, 9), tail=st.integers(1, 3))
    def check(data: Any, head_turns: int, tail: int) -> None:
        # The head keeps enough exchanges to summarize past the compressor's protected first turns.
        rows = _history(data.draw(_blocks("old", head_turns + tail)))
        head, verbatim = rows[: len(rows) - 2 * tail], rows[len(rows) - 2 * tail:]
        _fresh_session(agent)
        compressed = _compact(agent, head, verbatim_tail=verbatim, force=True)
        assert _committed(agent) and _kept_opaques(verbatim)

        assert _wire_opaques(agent, [*compressed, *verbatim]) == []

    check()


def test_routes_without_signed_replay_store_nothing(home: Path, store: Any) -> None:
    """A route whose upstream does not sign replayed thinking keeps its own replay contract: compaction stores no
    fingerprint for the session, so nothing is suppressed there or after a later switch to a signed route."""
    agent = _agent(base_url=KIMI, store=store)

    @_SETTINGS
    @given(data=st.data(), before=st.integers(8, 12))
    def check(data: Any, before: int) -> None:
        session_id = _fresh_session(agent, store)
        compressed = _compact(agent, _history(data.draw(_blocks("old", before))))
        assert _committed(agent) and _kept_opaques(compressed)

        assert rejected_thinking_fingerprints(store, session_id, persistence=store) == set()

    check()


def test_a_compaction_that_commits_nothing_retires_nothing(home: Path) -> None:
    """Too little history to compact: the transcript and its prefix stand, so every block keeps replaying."""
    agent = _agent()

    @_SETTINGS
    @given(data=st.data(), count=st.integers(1, 2))
    def check(data: Any, count: int) -> None:
        old = data.draw(_blocks("old", count))
        _fresh_session(agent)
        returned = _compact(agent, _history(old))
        assert not _committed(agent)

        assert _wire_opaques(agent, returned) == [opaque for _, opaque in old]

    check()
