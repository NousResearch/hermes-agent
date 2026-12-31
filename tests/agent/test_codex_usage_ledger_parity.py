"""Behavior-contract tests for Codex app-server usage ledger parity with agent/turn_usage.py."""

from __future__ import annotations

from decimal import Decimal
import threading
from types import SimpleNamespace

import pytest

from agent.codex_runtime import _finish_codex_turn, _record_codex_app_server_usage
from agent.context_engine.contract import ContextEngine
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
    assert agent.context_compressor.updates == [{"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}]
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
    assert comp.updates == [{"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}]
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

class _PluginEngine(ContextEngine):
    """A contract-following plugin: tracks tokens from ``prompt_tokens`` and knows nothing of the host's latch."""

    def __init__(self) -> None:
        self.updates: list[dict] = []
        self.context_length = 128_000

    @property
    def name(self) -> str:
        return "plugin"

    def update_from_response(self, usage: dict) -> None:
        self.updates.append(dict(usage))
        self.last_prompt_tokens = usage["prompt_tokens"]

    def should_compress(self, prompt_tokens=None) -> bool:
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        return messages


@pytest.mark.parametrize("usage, prompt_tokens", [
    ({"inputTokens": 70_000, "outputTokens": 50, "totalTokens": 70_050}, 70_000),
    (None, 0),
])
def test_host_consumes_its_compaction_latch_on_a_plugin_engine(usage, prompt_tokens):
    """The host arms awaiting_real_usage_after_compression on any engine, so it must also consume it: a plugin
    that only tracks tokens would otherwise keep gateway hygiene at skipped:awaiting-usage forever."""
    agent, _, _ = _make_codex_agent()
    agent.context_compressor = engine = _PluginEngine()
    engine.awaiting_real_usage_after_compression = True

    _record_codex_app_server_usage(agent, SimpleNamespace(token_usage_last=usage, model_context_window=None))

    assert engine.awaiting_real_usage_after_compression is False
    assert engine.updates[-1]["prompt_tokens"] == prompt_tokens  # the contract's keys, even without usage


_ESTIMATE = {"inputTokens": 0, "cachedInputTokens": 0, "outputTokens": 0, "reasoningOutputTokens": 0,
             "totalTokens": 12_000}


def _finish(agent, **turn):
    turn = SimpleNamespace(**{"token_usage_last": None, "model_context_window": None, "compacted": False,
                              "tool_iterations": 0, "final_text": "", "interrupted": False, "error": None, **turn})
    _finish_codex_turn(agent, turn, [], original_user_message="next", should_review_memory=False, final_response="")


@pytest.mark.parametrize("turn, settles", [
    (dict(interrupted=True, error="turn timed out after 600s"), False),
    (dict(interrupted=True), False),
    (dict(error="turn ended status=failed: server overloaded"), False),
    (dict(error="turn ended status=failed: out of room", context_window_exceeded=True), True),
    (dict(), True),  # a completed reply without usage still ends the wait (#2153)
    (dict(interrupted=True, token_usage_last={"inputTokens": 20_000, "outputTokens": 5, "totalTokens": 20_005}), True),
    # Codex's post-compaction estimate (inputTokens=0) is not a reading of the compacted thread.
    (dict(interrupted=True, token_usage_last=_ESTIMATE), False),
    (dict(error="turn ended status=failed: server overloaded", token_usage_last=_ESTIMATE), False),
    # A completed turn whose last report is the estimate sampled nothing after codex compacted the thread.
    (dict(token_usage_last=_ESTIMATE), False),
    # Reply accepted at the deadline before turn/completed: its usage is unknown, not absent (not #2153).
    (dict(completion_unconfirmed=True), False),
    (dict(completion_unconfirmed=True, token_usage_last={"inputTokens": 20_000, "outputTokens": 5,
                                                         "totalTokens": 20_005}), True),
])
def test_only_a_turn_that_measured_the_thread_settles_the_compaction_verdict(turn, settles):
    agent, db, _ = _make_codex_agent(awaiting=True)
    for name, value in dict(_iters_since_skill=0, _skill_nudge_interval=0, _turns_since_memory=0,
                            valid_tool_names=set()).items():
        setattr(agent, name, value)
    compressor = agent.context_compressor

    _finish(agent, **turn)

    assert agent.session_api_calls == 1 and len(db.queued) == 1
    assert compressor.awaiting_real_usage_after_compression is (not settles)
    # A stopped or failed turn without usage is no evidence that the provider omits usage.
    assert compressor.usage_less_calls == (1 if settles and not turn.get("token_usage_last") else 0)


def test_a_native_compaction_reporting_only_its_estimate_arms_the_wait_and_a_stop_keeps_it():
    """Codex compacted the thread itself, then the turn stopped before the next model reply: the estimate must
    neither stop the compaction from arming the wait nor end it, while the session totals still count it."""
    agent, db, _ = _make_codex_agent(awaiting=False)
    for name, value in dict(_iters_since_skill=0, _skill_nudge_interval=0, _turns_since_memory=0,
                            valid_tool_names=set(), _emit_status=lambda *_: None, event_callback=None).items():
        setattr(agent, name, value)
    compressor = agent.context_compressor
    compressor.compression_count, compressor.last_prompt_tokens = 0, 90_000

    _finish(agent, compacted=True, interrupted=True, token_usage_last=_ESTIMATE, thread_id="th", turn_id="tu")

    assert compressor.awaiting_real_usage_after_compression is True
    assert compressor.last_prompt_tokens == -1  # the pre-compaction reading is not reused
    assert compressor.updates == [] and agent.session_api_calls == 1 and len(db.queued) == 1


def test_a_completed_turn_that_compacted_natively_keeps_the_wait_it_armed():
    """Codex sampled, then compacted at the end of the turn and completed: the last report is the estimate. The
    wait the compaction armed must survive the completion, or hygiene recompacts the thread at once."""
    agent, db, _ = _make_codex_agent(awaiting=False)
    for name, value in dict(_iters_since_skill=0, _skill_nudge_interval=0, _turns_since_memory=0,
                            valid_tool_names=set(), _emit_status=lambda *_: None, event_callback=None).items():
        setattr(agent, name, value)
    compressor = agent.context_compressor
    compressor.compression_count, compressor.last_prompt_tokens = 0, 90_000

    _finish(agent, compacted=True, token_usage_last=_ESTIMATE, thread_id="th", turn_id="tu")

    assert compressor.awaiting_real_usage_after_compression is True
    assert compressor.updates == [] and compressor.usage_less_calls == 0
    assert agent.session_api_calls == 1 and len(db.queued) == 1
