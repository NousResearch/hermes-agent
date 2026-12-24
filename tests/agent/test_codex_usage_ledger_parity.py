"""Behavior-contract tests for Codex app-server usage ledger parity with agent/turn_usage.py."""

from __future__ import annotations

from decimal import Decimal
import threading
from types import SimpleNamespace

import pytest

from agent.codex_runtime import _record_codex_app_server_usage
from agent.turn_usage import unlatch_compressor_on_usage_less_response
from agent.usage_pricing import CostResult


class _FakeDB:
    def __init__(self) -> None:
        self.queued: list[tuple[str, dict]] = []

    def queue_token_counts(self, session_id: str, **kwargs) -> None:
        self.queued.append((session_id, kwargs))


class _FakeCompressor:
    def __init__(self, *, awaiting: bool = False) -> None:
        self.awaiting_real_usage_after_compression = awaiting
        self.updates: list[dict] = []
        self.usage_less_calls: int = 0
        self.context_length: int = 128_000
        self.model: str = "gpt-5.3-codex"
        self.base_url: str = "https://chatgpt.com/backend-api/codex"

    def update_from_response(self, usage_dict: dict) -> None:
        self.updates.append(dict(usage_dict))
        self.awaiting_real_usage_after_compression = False

    def note_usage_less_response(self) -> None:
        self.usage_less_calls += 1


def _make_codex_agent(*, awaiting: bool = False):
    db = _FakeDB()
    warmer = SimpleNamespace(_lock=threading.RLock())
    agent = SimpleNamespace(
        model="gpt-5.3-codex",
        provider="openai-codex",
        base_url="https://chatgpt.com/backend-api/codex",
        api_key="",
        platform="cli",
        session_id="sess-codex-1",
        _session_db=db,
        _session_db_created=True,
        _ensure_db_session=lambda: None,
        _prompt_cache_warmer=warmer,
        context_compressor=_FakeCompressor(awaiting=awaiting),
        session_api_calls=0,
        session_prompt_tokens=0,
        session_completion_tokens=0,
        session_total_tokens=0,
        session_input_tokens=0,
        session_output_tokens=0,
        session_cache_read_tokens=0,
        session_cache_write_tokens=0,
        session_reasoning_tokens=0,
        session_estimated_cost_usd=0.0,
        session_cost_status="unknown",
        session_cost_source="none",
    )
    return agent, db, warmer


def test_codex_usage_commits_tokens_calls_and_cost_under_session_totals_lock(monkeypatch):
    agent, db, warmer = _make_codex_agent()
    monkeypatch.setattr(
        "agent.turn_usage.usage_cost_or_unknown",
        lambda *a, **kw: CostResult(
            amount_usd=Decimal("0.07"), status="estimated", source="custom_contract", label="$0.07",
        ),
    )
    entered_pricing = threading.Event()
    orig_cost = __import__("agent.turn_usage", fromlist=["usage_cost_or_unknown"]).usage_cost_or_unknown

    def _signaling_cost(*a, **kw):
        entered_pricing.set()
        return orig_cost(*a, **kw)

    monkeypatch.setattr("agent.turn_usage.usage_cost_or_unknown", _signaling_cost)
    turn = SimpleNamespace(
        token_usage_last={
            "inputTokens": 1200,
            "cachedInputTokens": 400,
            "cacheWriteInputTokens": 100,
            "outputTokens": 250,
            "reasoningOutputTokens": 50,
            "totalTokens": 1450,
        },
        model_context_window=None,
    )

    out: dict = {}

    def _run():
        out.update(_record_codex_app_server_usage(agent, turn))

    with warmer._lock:
        t = threading.Thread(target=_run)
        t.start()
        assert entered_pricing.wait(timeout=2.0)
        # While warmer._lock is held, Codex usage MUST NOT mutate any live counters yet.
        assert agent.session_api_calls == 0
        assert agent.session_prompt_tokens == 0
        assert agent.session_estimated_cost_usd == 0.0
        # Simulate a session switch committed under the same lock before Codex writes.
        agent.session_id = "sess-codex-2"
    t.join(timeout=2.0)

    assert agent.session_api_calls == 1
    assert agent.session_prompt_tokens == 1200
    assert agent.session_input_tokens == 700
    assert agent.session_cache_read_tokens == 400
    assert agent.session_cache_write_tokens == 100
    assert agent.session_output_tokens == 250
    assert agent.session_completion_tokens == 250
    assert agent.session_reasoning_tokens == 50
    assert agent.session_total_tokens == 1450
    assert agent.session_estimated_cost_usd == pytest.approx(0.07)
    assert agent.session_cost_status == "estimated"
    assert len(db.queued) == 1
    # DB row uses the session_id captured inside session_totals_lock.
    assert db.queued[0][0] == "sess-codex-2"
    assert out["last_prompt_tokens"] == 1200


def test_codex_usage_less_turn_uses_lock_and_shared_compressor_unlatch():
    agent, db, warmer = _make_codex_agent(awaiting=True)
    turn = SimpleNamespace(token_usage_last=None)

    with warmer._lock:
        t = threading.Thread(target=lambda: _record_codex_app_server_usage(agent, turn))
        t.start()
        assert agent.session_api_calls == 0
    t.join(timeout=2.0)

    assert agent.session_api_calls == 1
    assert agent.context_compressor.awaiting_real_usage_after_compression is False
    assert agent.context_compressor.updates == [{}]
    assert agent.context_compressor.usage_less_calls == 1
    assert len(db.queued) == 1
    assert db.queued[0][0] == "sess-codex-1"
    assert db.queued[0][1]["api_call_count"] == 1


def test_unlatch_compressor_on_usage_less_response_respects_accepted_flag():
    comp = _FakeCompressor(awaiting=True)
    unlatch_compressor_on_usage_less_response(comp, accepted=False)
    assert comp.awaiting_real_usage_after_compression is True
    assert comp.updates == []
    assert comp.usage_less_calls == 0

    unlatch_compressor_on_usage_less_response(comp, accepted=True)
    assert comp.awaiting_real_usage_after_compression is False
    assert comp.updates == [{}]
    assert comp.usage_less_calls == 1


@pytest.mark.parametrize("reading", [
    # codex-rs recompute_token_usage after installing the compacted history: a local estimate, inputTokens=0.
    {"inputTokens": 0, "cachedInputTokens": 0, "outputTokens": 0, "reasoningOutputTokens": 0, "totalTokens": 12_000},
    # The compaction request itself, priced on the pre-compaction history.
    {"inputTokens": 88_000, "cachedInputTokens": 0, "outputTokens": 900, "reasoningOutputTokens": 0, "totalTokens": 88_900},
    None,
])
def test_compact_only_turn_accounts_the_call_but_leaves_the_verdict_pending(reading):
    agent, db, _ = _make_codex_agent(awaiting=True)
    turn = SimpleNamespace(token_usage_last=reading, model_context_window=None)

    _record_codex_app_server_usage(agent, turn, messages=[{"role": "user", "content": "hi"}], adjudicate=False)

    assert agent.session_api_calls == 1
    assert len(db.queued) == 1
    assert agent.context_compressor.updates == []
    assert agent.context_compressor.awaiting_real_usage_after_compression is True
    assert getattr(agent, "_usage_anchor", None) is None

    # The next real turn on the compacted thread adjudicates it.
    real = SimpleNamespace(token_usage_last={"inputTokens": 20_000, "outputTokens": 50, "totalTokens": 20_050},
                           model_context_window=None)
    _record_codex_app_server_usage(agent, real)
    assert agent.context_compressor.awaiting_real_usage_after_compression is False
    assert agent.context_compressor.updates[-1]["prompt_tokens"] == 20_000
