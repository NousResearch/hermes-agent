"""Behavior contract tests for MoA context-window isolation and advisor spend flushing.

Verifies two W4 invariants:
1. Context authority (``context_compressor.update_from_response``, compression budget rearm,
   ``_last_turn_usage``, verbose cache-% report) tracks the aggregator's own context window —
   never the MoA-folded sum of advisor fan-out prompts — while billing totals and ``state.db``
   record the full folded spend once.
2. Pending and late-arriving MoA advisor fan-out spend is booked into the session ledger
   (tokens, finite positive cost, cost metadata, ``state.db``, zero context mutation) when an
   aggregator response omits usage, is interrupted, or when the MoA facade is retired via
   ``bind_moa_runtime``, ``_replace_primary_openai_client``, ``_rebuild_primary_client``,
   or ``_drop_shared_client`` — always attributed to the outgoing preset.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.agent_runtime_helpers import _rebuild_primary_client
from agent.client_lifecycle import ClientLifecycleMixin
from agent.moa_loop import MoAClient, _RefAccounting
from agent.turn_api_call import handle_api_interrupt
from agent.moa_accounting import retire_moa_facade
from agent.turn_usage import flush_pending_moa_usage, record_response_usage
from agent.usage_pricing import CanonicalUsage, CostResult
from run_agent import AIAgent


class _FakeSessionDB:
    def __init__(self):
        self.queued: list[tuple[str, dict]] = []

    def queue_token_counts(self, session_id: str, **kwargs):
        self.queued.append((session_id, kwargs))


class _FakeCompressor:
    def __init__(self, threshold_tokens: int = 50_000, pending_verify: bool = False):
        self.threshold_tokens = threshold_tokens
        self._verify_compaction_cleared_threshold = pending_verify
        self.awaiting_real_usage_after_compression = False
        self.updates: list[dict] = []

    def update_from_response(self, usage_dict: dict):
        self.updates.append(dict(usage_dict))
        self._verify_compaction_cleared_threshold = False
        self.awaiting_real_usage_after_compression = False


def _make_agent(client, compressor: _FakeCompressor | None = None, *, model: str = "closed"):
    db = _FakeSessionDB()
    vprints: list[str] = []
    agent = SimpleNamespace(
        model=model,
        provider="moa",
        requested_provider="moa",
        base_url="moa://local",
        api_mode="chat_completions",
        api_key="moa-virtual-provider",
        platform="cli",
        session_id="sess-moa-1",
        log_prefix="",
        verbose_logging=False,
        quiet_mode=False,
        client=client,
        context_compressor=compressor or _FakeCompressor(),
        _session_db=db,
        _session_db_created=True,
        _ensure_db_session=MagicMock(),
        session_api_calls=0,
        _usage_anchor=None,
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
        _last_turn_usage=None,
        _last_prompt_size_tokens=0,
        _turn_route_task="",
        _api_latency_history=None,
        _api_output_history=None,
        thinking_callback=None,
        _current_streamed_assistant_text="",
        _has_pending_redirect=lambda: False,
        _vprint=lambda msg, **kw: vprints.append(str(msg)),
        _drop_trailing_empty_response_scaffolding=lambda msgs: None,
        _strip_think_blocks=lambda text: text,
        _persist_session=MagicMock(),
        _vprints=vprints,
    )
    return agent, db


def _make_real_moa_client(agent, *, preset: str = "closed", usage: CanonicalUsage | None = None, cost: float | None = None):
    facade = MoAClient(preset, agent=agent)
    if usage is not None:
        facade.chat.completions._pending_reference_usage = usage
    facade.chat.completions._pending_reference_cost = cost
    return facade


def test_moa_compressor_and_cache_report_use_aggregator_only_while_ledger_books_folded_spend(monkeypatch):
    advisor_usage = CanonicalUsage(input_tokens=10_000, cache_read_tokens=80_000, output_tokens=2_000)
    compressor = _FakeCompressor(threshold_tokens=50_000, pending_verify=True)
    agent, db = _make_agent(None, compressor=compressor)
    facade = _make_real_moa_client(agent, preset="closed", usage=advisor_usage, cost=0.35)
    facade.chat.completions.last_aggregator_slot = {
        "model": "anthropic/claude-opus-4.8",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
    }
    agent.client = facade

    monkeypatch.setattr(
        "agent.turn_usage.usage_cost_or_unknown",
        lambda *a, **kw: CostResult(amount_usd=Decimal("0.10"), status="estimated", source="custom_contract", label="$0.10"),
    )

    response = SimpleNamespace(
        id="resp-moa-1",
        usage=SimpleNamespace(
            prompt_tokens=10_000,
            completion_tokens=400,
            total_tokens=10_400,
            prompt_tokens_details=SimpleNamespace(cached_tokens=1_000),
        ),
    )

    outcome = record_response_usage(
        agent,
        response,
        messages=[{"role": "user", "content": "hi"}],
        api_call_count=1,
        api_duration=0.8,
        compression_attempts=2,
        max_compression_attempts=3,
        accepted=True,
    )

    # Context authority must see ONLY the aggregator's 10k window, NOT the 100k folded total.
    assert len(compressor.updates) == 1
    assert compressor.updates[0]["prompt_tokens"] == 10_000
    assert compressor.updates[0]["cache_read_tokens"] == 1_000
    assert compressor.updates[0]["completion_tokens"] == 400
    assert compressor.updates[0]["total_tokens"] == 10_400
    assert agent._last_turn_usage["prompt_tokens"] == 10_000
    assert agent._last_prompt_size_tokens == 10_000
    # Because 10k < 50k threshold, post-compaction budget rearms (100k would have blocked it).
    assert outcome.rearmed is True
    assert outcome.compression_attempts == 0
    # Cache report must use aggregator cache/prompt (10% hit), never folded 81,000/10,000 (810% hit).
    cache_lines = [line for line in agent._vprints if "Cache:" in line]
    assert len(cache_lines) == 1
    assert "1,000/10,000 tokens (10% hit" in cache_lines[0]

    # Billing / session totals must record BOTH aggregator + advisor spend exactly once.
    assert agent.session_prompt_tokens == 100_000
    assert agent.session_completion_tokens == 2_400
    assert agent.session_total_tokens == 102_400
    assert agent.session_estimated_cost_usd == pytest.approx(0.45)
    assert len(db.queued) == 1
    assert db.queued[0][1]["input_tokens"] + db.queued[0][1]["cache_read_tokens"] == 100_000
    assert db.queued[0][1]["output_tokens"] == 2_400
    assert db.queued[0][1]["estimated_cost_usd"] == pytest.approx(0.45)
    assert flush_pending_moa_usage(agent) is False


def test_usage_less_moa_response_flushes_advisor_spend_without_touching_context():
    advisor_usage = CanonicalUsage(input_tokens=12_000, output_tokens=500)
    compressor = _FakeCompressor()
    agent, db = _make_agent(None, compressor=compressor)
    agent.client = _make_real_moa_client(agent, preset="closed", usage=advisor_usage, cost=0.12)

    response = SimpleNamespace(id="resp-moa-nousage", usage=None)
    record_response_usage(
        agent,
        response,
        messages=[{"role": "user", "content": "hi"}],
        api_call_count=1,
        api_duration=0.4,
        compression_attempts=0,
        max_compression_attempts=3,
        accepted=True,
    )

    assert compressor.updates == []
    assert agent.session_api_calls == 1
    assert agent.session_prompt_tokens == 12_000
    assert agent.session_completion_tokens == 500
    assert agent.session_estimated_cost_usd == pytest.approx(0.12)
    assert agent.session_cost_status == "estimated"
    assert agent.session_cost_source == "moa_reference"
    assert any(q[1].get("input_tokens") == 12_000 and q[1].get("api_call_count") == 0 for q in db.queued)
    assert flush_pending_moa_usage(agent) is False


def test_late_advisor_callback_after_facade_retirement_books_directly_onto_agent():
    agent, db = _make_agent(None)
    old_facade = _make_real_moa_client(
        agent,
        preset="closed",
        usage=CanonicalUsage(input_tokens=1_000, output_tokens=100),
        cost=0.02,
    )
    new_facade = _make_real_moa_client(agent, preset="new-preset")
    agent.client = new_facade
    agent.model = "new-preset"

    # Retire old facade: pre-retirement pending spend booked under "closed".
    assert retire_moa_facade(agent, old_facade, new_facade) is True
    assert agent.session_prompt_tokens == 1_000
    assert agent.session_estimated_cost_usd == pytest.approx(0.02)
    assert db.queued[-1][1]["model"] == "closed"

    # Abandoned advisor future completes late on the retired facade.
    late_usage = CanonicalUsage(input_tokens=40, output_tokens=2)
    old_facade.chat.completions._record_late_reference_accounting(
        "ref-late",
        _RefAccounting(usage=late_usage, cost_usd=0.01),
    )

    # Late spend must be booked immediately onto the agent (not stranded on old_facade) under "closed".
    assert agent.session_prompt_tokens == 1_040
    assert agent.session_completion_tokens == 102
    assert agent.session_estimated_cost_usd == pytest.approx(0.03)
    assert len(db.queued) == 2
    assert db.queued[-1][1]["model"] == "closed"
    assert db.queued[-1][1]["input_tokens"] == 40
    assert old_facade.chat.completions._pending_reference_usage.total_tokens == 0


def test_swap_sites_retire_old_facade_with_outgoing_preset_name(monkeypatch):
    from agent import moa_loop

    # 1. bind_moa_runtime (even when agent.model was already mutated to "new-preset")
    agent, db = _make_agent(None, model="new-preset")
    old_facade = _make_real_moa_client(agent, preset="closed", usage=CanonicalUsage(input_tokens=7_500, output_tokens=300), cost=0.08)
    agent.client = old_facade
    new_facade = _make_real_moa_client(agent, preset="new-preset")
    monkeypatch.setattr(moa_loop, "build_moa_facade", lambda _agent, _model: new_facade)
    moa_loop.bind_moa_runtime(agent, "new-preset")
    assert agent.client is new_facade
    assert agent.session_prompt_tokens == 7_500
    assert db.queued[-1][1]["model"] == "closed"
    assert flush_pending_moa_usage(agent, moa_client=old_facade) is False

    # 2. ClientLifecycleMixin._replace_primary_openai_client
    agent2, db2 = _make_agent(None, model="closed")
    old2 = _make_real_moa_client(agent2, preset="closed", usage=CanonicalUsage(input_tokens=500, output_tokens=50), cost=0.01)
    agent2.client = old2
    agent2._openai_client_lock = lambda: nullcontext()
    agent2._retire_shared_openai_client = lambda *a, **kw: None
    agent2._client_log_context = lambda: ""
    assert ClientLifecycleMixin._replace_primary_openai_client(agent2, reason="test_replace") is True
    assert agent2.session_prompt_tokens == 500
    assert db2.queued[-1][1]["model"] == "closed"
    assert flush_pending_moa_usage(agent2, moa_client=old2) is False

    # 3. _rebuild_primary_client (restore / transport recovery)
    agent3, db3 = _make_agent(None, model="closed")
    old3 = _make_real_moa_client(agent3, preset="closed", usage=CanonicalUsage(input_tokens=600, output_tokens=60), cost=0.02)
    agent3.client = old3
    _rebuild_primary_client(agent3, {"client_kwargs": {}}, reason="test_rebuild")
    assert agent3.session_prompt_tokens == 600
    assert db3.queued[-1][1]["model"] == "closed"
    assert flush_pending_moa_usage(agent3, moa_client=old3) is False

    # 4. AIAgent._drop_shared_client (eviction / close)
    agent4, db4 = _make_agent(None, model="closed")
    old4 = _make_real_moa_client(agent4, preset="closed", usage=CanonicalUsage(input_tokens=700, output_tokens=70), cost=0.03)
    agent4.client = old4
    closed_clients = []
    AIAgent._drop_shared_client(agent4, closed_clients.append)
    assert closed_clients == [old4]
    assert agent4.client is None
    assert agent4.session_prompt_tokens == 700
    assert db4.queued[-1][1]["model"] == "closed"


@pytest.mark.parametrize("bad_cost", [float("nan"), float("inf"), float("-inf"), -1.25, "not-a-number"])
def test_flush_rejects_non_finite_or_negative_advisor_cost(bad_cost):
    agent, db = _make_agent(None)
    agent.client = _make_real_moa_client(agent, preset="closed", usage=CanonicalUsage(input_tokens=100), cost=bad_cost)

    assert flush_pending_moa_usage(agent) is True
    assert math.isfinite(agent.session_estimated_cost_usd)
    assert agent.session_estimated_cost_usd == 0.0
    assert agent.session_cost_status == "unknown"
    assert db.queued[-1][1]["estimated_cost_usd"] is None


def test_handle_api_interrupt_flushes_pending_moa_advisor_spend():
    advisor_usage = CanonicalUsage(input_tokens=6_000, output_tokens=250)
    compressor = _FakeCompressor()
    agent, db = _make_agent(None, compressor=compressor)
    agent.client = _make_real_moa_client(agent, preset="closed", usage=advisor_usage, cost=0.05)

    verdict = handle_api_interrupt(
        agent,
        _retry=SimpleNamespace(restart_with_redirected_messages=False),
        thinking_spinner=None,
        messages=[{"role": "user", "content": "hi"}],
        conversation_history=[],
        api_start_time=0.0,
        interrupted=False,
        final_response=None,
    )

    assert verdict.action == "break"
    assert verdict.interrupted is True
    assert compressor.updates == []
    assert agent.session_prompt_tokens == 6_000
    assert agent.session_completion_tokens == 250
    assert agent.session_estimated_cost_usd == pytest.approx(0.05)
    assert len(db.queued) == 1
    assert flush_pending_moa_usage(agent) is False


def test_late_callback_after_session_switch_bills_originating_session_only():
    agent, db = _make_agent(None)
    agent.session_id = "sess-A"
    old_facade = _make_real_moa_client(agent, preset="closed")
    assert retire_moa_facade(agent, old_facade, None) is False  # marks retired even when empty

    # Agent switched to a brand-new session B with zero totals.
    agent.session_id = "sess-B"
    late_usage = CanonicalUsage(input_tokens=42, output_tokens=8)
    old_facade.chat.completions._record_late_reference_accounting(
        "ref-late",
        _RefAccounting(usage=late_usage, cost_usd=0.10),
        origin_session_id="sess-A",
        origin_task="chat",
    )

    # Session B's live counters must remain untouched; DB must receive session A's spend.
    assert agent.session_prompt_tokens == 0
    assert agent.session_estimated_cost_usd == 0.0
    assert len(db.queued) == 1
    assert db.queued[0][0] == "sess-A"
    assert db.queued[0][1]["input_tokens"] == 42
    assert db.queued[0][1]["estimated_cost_usd"] == pytest.approx(0.10)
    assert db.queued[0][1]["model"] == "closed"


def test_ordinary_fanout_deposit_after_facade_retirement_books_directly():
    agent, db = _make_agent(None)
    facade = _make_real_moa_client(agent, preset="closed")
    retire_moa_facade(agent, facade, None)

    facade.chat.completions._fold_pending_accounting(
        CanonicalUsage(input_tokens=42, output_tokens=3),
        0.04,
        session_id="sess-moa-1",
    )

    assert agent.session_prompt_tokens == 42
    assert agent.session_estimated_cost_usd == pytest.approx(0.04)
    assert len(db.queued) == 1
    assert facade.chat.completions._pending_reference_usage.total_tokens == 0


def test_sum_reference_accounting_isolates_invalid_advisor_costs():
    from agent.moa_loop import _sum_reference_accounting

    usage, cost = _sum_reference_accounting([
        ("a", "ok", _RefAccounting(usage=CanonicalUsage(input_tokens=100), cost_usd=0.10)),
        ("b", "ok", _RefAccounting(usage=CanonicalUsage(input_tokens=50), cost_usd=-0.05)),
        ("c", "ok", _RefAccounting(usage=CanonicalUsage(input_tokens=25), cost_usd=float("nan"))),
    ])
    assert usage.input_tokens == 175
    assert cost == pytest.approx(0.10)


def test_late_callback_on_active_facade_after_session_switch_bills_origin_session():
    agent, db = _make_agent(None)
    agent.session_id = "sess-A"
    agent._turn_route_task = "chat"
    agent._session_reset_epoch = 1
    facade = _make_real_moa_client(agent, preset="closed")
    agent.client = facade

    # Session switches to B without retiring the MoA facade.
    agent.session_id = "sess-B"
    agent._turn_route_task = "other"
    agent._session_reset_epoch = 2

    facade.chat.completions._record_late_reference_accounting(
        "ref-late",
        _RefAccounting(usage=CanonicalUsage(input_tokens=42, output_tokens=8), cost_usd=0.10),
        origin_session_id="sess-A",
        origin_task="chat",
        origin_epoch=1,
    )

    # Active facade must not leak spend into session B or leave it pending for retirement.
    assert agent.session_prompt_tokens == 0
    assert agent.session_estimated_cost_usd == 0.0
    assert facade.chat.completions._pending_reference_usage.total_tokens == 0
    assert len(db.queued) == 1
    assert db.queued[0][0] == "sess-A"
    assert db.queued[0][1]["task"] == "chat"
    assert db.queued[0][1]["input_tokens"] == 42
    assert db.queued[0][1]["estimated_cost_usd"] == pytest.approx(0.10)


def test_session_totals_lock_serializes_late_booking_against_reset_without_warmer():
    import threading
    from agent.prompt_cache_lifecycle import session_totals_lock
    from agent.turn_usage import book_moa_advisor_usage

    agent, db = _make_agent(None)
    agent.session_id = "sess-A"
    agent._session_reset_epoch = 1
    lock = session_totals_lock(agent)
    assert hasattr(lock, "acquire") and hasattr(lock, "release")

    entered = threading.Event()
    done = threading.Event()

    def _late_worker():
        entered.set()
        book_moa_advisor_usage(
            agent,
            CanonicalUsage(input_tokens=50),
            0.10,
            model="closed",
            session_id="sess-A",
            task="chat",
            reset_epoch=1,
        )
        done.set()

    with lock:
        t = threading.Thread(target=_late_worker)
        t.start()
        assert entered.wait(timeout=2.0)
        # Switch session & bump reset epoch while holding the lock.
        agent.session_id = "sess-B"
        agent._session_reset_epoch = 2
        agent.session_prompt_tokens = 0
        agent.session_estimated_cost_usd = 0.0
    t.join(timeout=2.0)
    assert done.is_set()
    # Session B counters stay zero; DB receives session A's spend.
    assert agent.session_prompt_tokens == 0
    assert agent.session_estimated_cost_usd == 0.0
    assert len(db.queued) == 1
    assert db.queued[0][0] == "sess-A"


def test_cli_style_session_switch_before_reset_preserves_origin_attribution():
    agent, db = _make_agent(None)
    agent.session_id = "sess-A"
    agent._turn_route_task = "chat"
    agent._session_reset_epoch = 1
    facade = _make_real_moa_client(agent, preset="closed")
    agent.client = facade

    # Ordinary fan-out deposit under session A, task chat, epoch 1.
    facade.chat.completions._fold_pending_accounting(
        CanonicalUsage(input_tokens=42, output_tokens=8),
        0.10,
        session_id="sess-A",
        task="chat",
        reset_epoch=1,
    )

    # CLI /new or /resume reassigns session_id BEFORE calling reset_session_state() without old_session_id.
    agent.session_id = "sess-B"
    agent._turn_route_task = ""
    agent._session_reset_epoch = 2

    assert flush_pending_moa_usage(agent) is True
    assert agent.session_prompt_tokens == 0
    assert agent.session_estimated_cost_usd == 0.0
    assert len(db.queued) == 1
    assert db.queued[0][0] == "sess-A"
    assert db.queued[0][1]["task"] == "chat"
    assert db.queued[0][1]["input_tokens"] == 42
    assert db.queued[0][1]["estimated_cost_usd"] == pytest.approx(0.10)


def test_same_session_id_reset_epoch_mismatch_protects_live_counters():
    from agent.turn_usage import book_moa_advisor_usage

    agent, db = _make_agent(None)
    agent.session_id = "sess-A"
    agent._session_reset_epoch = 2

    assert book_moa_advisor_usage(
        agent, CanonicalUsage(input_tokens=30), 0.05,
        model="closed", session_id="sess-A", task="chat", reset_epoch=1,
    ) is True
    # Same session ID, stale epoch -> live counters stay zero, DB gets session A.
    assert agent.session_prompt_tokens == 0
    assert agent.session_estimated_cost_usd == 0.0
    assert len(db.queued) == 1
    assert db.queued[0][0] == "sess-A"


def test_session_totals_lock_identity_persists_across_warmer_creation():
    from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer, session_totals_lock

    agent, _ = _make_agent(None)
    lock_before = session_totals_lock(agent)
    warmer = PromptCacheWarmer(agent)
    agent._prompt_cache_warmer = warmer
    lock_after = session_totals_lock(agent)

    assert lock_before is lock_after
    assert warmer._lock is lock_before


@pytest.mark.parametrize("new_session_id", ["sess-B", "sess-A"])
def test_response_folding_concurrent_session_reset_isolates_advisor_spend(monkeypatch, new_session_id):
    import threading
    from agent.prompt_cache_lifecycle import session_totals_lock

    agent, db = _make_agent(None)
    agent.session_id = "sess-A"
    agent._turn_route_task = "chat"
    agent._session_reset_epoch = 1
    facade = _make_real_moa_client(agent, preset="closed")
    agent.client = facade
    facade.chat.completions._fold_pending_accounting(
        CanonicalUsage(input_tokens=42), 0.10,
        session_id="sess-A", task="chat", reset_epoch=1,
    )

    monkeypatch.setattr(
        "agent.turn_usage.usage_cost_or_unknown",
        lambda *a, **kw: CostResult(amount_usd=Decimal("0.02"), status="estimated", source="custom_contract", label="$0.02"),
    )
    reached_compressor = threading.Event()
    orig_update = agent.context_compressor.update_from_response

    def _signaling_update(usage_dict):
        orig_update(usage_dict)
        reached_compressor.set()

    agent.context_compressor.update_from_response = _signaling_update
    response = SimpleNamespace(
        id="resp-race",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=0, total_tokens=10),
    )

    def _run_record():
        record_response_usage(
            agent, response, messages=[{"role": "user", "content": "hi"}],
            api_call_count=1, api_duration=0.1, compression_attempts=0, max_compression_attempts=3,
        )

    lock = session_totals_lock(agent)
    with lock:
        t = threading.Thread(target=_run_record)
        t.start()
        assert reached_compressor.wait(timeout=2.0)
        # Switch session (or keep same ID) & bump reset epoch AFTER consume, BEFORE lock commit.
        agent.session_id = new_session_id
        agent._session_reset_epoch = 2
        agent.session_prompt_tokens = 0
        agent.session_estimated_cost_usd = 0.0
    t.join(timeout=2.0)

    # New epoch live totals must NOT absorb the stale epoch's 42 advisor tokens / $0.10.
    assert agent.session_prompt_tokens == 10
    assert agent.session_estimated_cost_usd == pytest.approx(0.02)
    assert len(db.queued) == 2
    advisor_rows = [(sid, row) for sid, row in db.queued if row["api_call_count"] == 0]
    agg_rows = [(sid, row) for sid, row in db.queued if row["api_call_count"] == 1]
    assert len(advisor_rows) == 1 and len(agg_rows) == 1
    assert advisor_rows[0][0] == "sess-A"
    assert advisor_rows[0][1]["input_tokens"] == 42
    assert advisor_rows[0][1]["estimated_cost_usd"] == pytest.approx(0.10)
    assert agg_rows[0][0] == new_session_id
    assert agg_rows[0][1]["input_tokens"] == 10
    assert agg_rows[0][1]["estimated_cost_usd"] == pytest.approx(0.02)


def test_backoff_interrupt_settles_pending_moa_spend_before_persistence():
    from agent.turn_interrupt_exit import interruptible_backoff_sleep

    agent, db = _make_agent(None)
    agent.session_id = "sess-A"
    agent._turn_route_task = "chat"
    agent._session_reset_epoch = 1
    agent._interrupt_requested = True
    agent._vprint = lambda *a, **kw: None
    agent._drop_trailing_empty_response_scaffolding = lambda msgs: None
    persisted_tokens_at_save: list[int] = []
    agent._persist_session = lambda msgs, hist: persisted_tokens_at_save.append(agent.session_prompt_tokens)
    agent.clear_interrupt = lambda preserve_redirect=False: False
    agent._drain_pending_steer = lambda: None
    agent._pending_steer = None
    agent._steer_queue = []
    agent._interrupt_is_user_stop = False
    facade = _make_real_moa_client(agent, preset="closed")
    agent.client = facade
    facade.chat.completions._fold_pending_accounting(
        CanonicalUsage(input_tokens=77), 0.09,
        session_id="sess-A", task="chat", reset_epoch=1,
    )

    result = interruptible_backoff_sleep(
        agent,
        1.0,
        _retry=None,
        messages=[{"role": "user", "content": "hi"}],
        conversation_history=[],
        api_call_count=1,
        abort_message="Interrupted during retry backoff.",
        interrupt_text="Operation interrupted.",
        activity_label="Retry backoff",
    )

    assert result is not None and result["interrupted"] is True
    assert persisted_tokens_at_save == [77]
    assert agent.session_prompt_tokens == 77
    assert agent.session_estimated_cost_usd == pytest.approx(0.09)
    assert facade.chat.completions._interrupt_generation == 1
    assert facade.consume_reference_entries() == []
    assert len(db.queued) == 1
    assert db.queued[0][0] == "sess-A"
    assert db.queued[0][1]["model"] == "closed"
    assert db.queued[0][1]["task"] == "chat"
    assert flush_pending_moa_usage(agent) is False
    assert len(db.queued) == 1


def test_interrupt_supersedes_inflight_ordinary_fanout_deposit():
    agent, db = _make_agent(None)
    agent.session_id = "sess-A"
    agent._session_reset_epoch = 1
    facade = _make_real_moa_client(agent, preset="closed")
    agent.client = facade

    # Fan-out started at interrupt_gen=0, then interrupt flushes empty facade (bumping gen to 1).
    origin_gen = facade.chat.completions._interrupt_generation
    handle_api_interrupt(
        agent,
        _retry=SimpleNamespace(restart_with_redirected_messages=False),
        thinking_spinner=None,
        messages=[{"role": "user", "content": "hi"}],
        conversation_history=[],
        api_start_time=0.0,
        interrupted=False,
        final_response=None,
    )
    assert agent.session_prompt_tokens == 0

    # In-flight ordinary fan-out completes afterward with stale interrupt_gen=0.
    facade.chat.completions._fold_pending_accounting(
        CanonicalUsage(input_tokens=77), 0.09,
        session_id="sess-A", task="chat", reset_epoch=1, interrupt_gen=origin_gen,
    )

    # Must settle immediately (never stranded in _pending_entries).
    assert facade.consume_reference_entries() == []
    assert agent.session_prompt_tokens == 77
    assert agent.session_estimated_cost_usd == pytest.approx(0.09)
    assert len(db.queued) == 1
    assert db.queued[0][0] == "sess-A"


def test_response_folding_preserves_distinct_task_ownership(monkeypatch):
    agent, db = _make_agent(None)
    agent.session_id = "sess-A"
    agent._session_reset_epoch = 1
    agent._turn_route_task = "voice"
    facade = _make_real_moa_client(agent, preset="closed")
    agent.client = facade
    facade.chat.completions._fold_pending_accounting(
        CanonicalUsage(input_tokens=42), 0.10,
        session_id="sess-A", task="chat", reset_epoch=1,
    )
    monkeypatch.setattr(
        "agent.turn_usage.usage_cost_or_unknown",
        lambda *a, **kw: CostResult(amount_usd=Decimal("0.02"), status="estimated", source="custom_contract", label="$0.02"),
    )
    response = SimpleNamespace(
        id="resp-task",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=0, total_tokens=10),
    )

    record_response_usage(
        agent, response, messages=[{"role": "user", "content": "hi"}],
        api_call_count=1, api_duration=0.1, compression_attempts=0, max_compression_attempts=3,
    )

    by_task = {row["task"]: row for _sid, row in db.queued}
    assert by_task["chat"]["input_tokens"] == 42
    assert by_task["chat"]["estimated_cost_usd"] == pytest.approx(0.10)
    assert by_task["voice"]["input_tokens"] == 10
    assert by_task["voice"]["estimated_cost_usd"] == pytest.approx(0.02)


@pytest.mark.parametrize("mode", ["nonretryable", "retry_exhausted"])
def test_terminal_aggregator_failure_settles_pending_moa_spend_before_persistence(mode):
    from agent.error_classifier import ClassifiedError, FailoverReason
    from agent.turn_recovery import max_retries_exhausted_result, nonretryable_client_error_result

    agent, db = _make_agent(None)
    agent.session_id = "sess-A"
    agent._turn_route_task = "chat"
    agent._session_reset_epoch = 1
    agent._vprint = lambda *a, **kw: None
    agent._flush_status_buffer = lambda: None
    agent._emit_diagnostic_status = lambda *a, **kw: None
    agent._summarize_api_error = lambda exc: str(exc)
    agent._dump_api_request_debug = lambda *a, **kw: None
    agent._credential_pool = None
    agent._active_credential = None
    agent.base_url = "moa://local"
    persisted_at_save: list[tuple[int, float]] = []
    agent._persist_session = lambda msgs, hist: persisted_at_save.append(
        (agent.session_prompt_tokens, agent.session_estimated_cost_usd)
    )
    facade = _make_real_moa_client(agent, preset="closed")
    agent.client = facade
    facade.chat.completions._fold_pending_accounting(
        CanonicalUsage(input_tokens=77), 0.09,
        session_id="sess-A", task="chat", reset_epoch=1,
    )

    err = RuntimeError("aggregator rejected request" if mode == "nonretryable" else "aggregator timed out")
    msgs = [{"role": "user", "content": "hi"}]
    if mode == "nonretryable":
        classified = ClassifiedError(
            reason=FailoverReason.format_error, retryable=False, status_code=400,
        )
        result = nonretryable_client_error_result(
            agent, err, classified, status_code=400, api_kwargs=None, api_messages=msgs,
            messages=msgs, conversation_history=[], api_call_count=1, approx_tokens=100,
            provider="moa", base_url="moa://local", model="closed",
        )
    else:
        classified = ClassifiedError(
            reason=FailoverReason.timeout, retryable=True, status_code=None,
        )
        result = max_retries_exhausted_result(
            agent, err, classified, attempts=3, is_rate_limited=False, error_msg=str(err),
            api_kwargs=None, api_messages=msgs, messages=msgs, conversation_history=[],
            api_call_count=1, approx_tokens=100, provider="moa", base_url="moa://local", model="closed",
        )

    assert result["completed"] is False and result.get("error")
    assert persisted_at_save == [(77, pytest.approx(0.09))]
    assert agent.session_prompt_tokens == 77
    assert agent.session_estimated_cost_usd == pytest.approx(0.09)
    assert agent.session_api_calls == 0
    assert agent.context_compressor.updates == []
    assert facade.consume_reference_entries() == []
    assert len(db.queued) == 1
    assert db.queued[0][0] == "sess-A"
    assert db.queued[0][1]["model"] == "closed"
    assert db.queued[0][1]["task"] == "chat"
    assert db.queued[0][1]["api_call_count"] == 0
    assert flush_pending_moa_usage(agent) is False
    assert len(db.queued) == 1


def test_exception_in_context_engine_preserves_pending_moa_spend_for_cleanup_flush():
    agent, db = _make_agent(None)
    agent.session_id = "sess-A"
    agent._turn_route_task = "chat"
    agent._session_reset_epoch = 1
    facade = _make_real_moa_client(agent, preset="closed")
    agent.client = facade
    facade.chat.completions._fold_pending_accounting(
        CanonicalUsage(input_tokens=77), 0.09,
        session_id="sess-A", task="chat", reset_epoch=1,
    )

    def _boom(_usage_dict):
        raise RuntimeError("context engine exploded")

    agent.context_compressor.update_from_response = _boom
    response = SimpleNamespace(
        id="resp-boom",
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=0, total_tokens=10),
    )

    with pytest.raises(RuntimeError, match="context engine exploded"):
        record_response_usage(
            agent, response, messages=[{"role": "user", "content": "hi"}],
            api_call_count=1, api_duration=0.1, compression_attempts=0, max_compression_attempts=3,
        )

    # Spend was NOT destructively popped before the crash; safety-net flush recovers it cleanly.
    assert flush_pending_moa_usage(agent) is True
    assert agent.session_prompt_tokens == 77
    assert agent.session_estimated_cost_usd == pytest.approx(0.09)
    assert len(db.queued) == 1
    assert db.queued[0][0] == "sess-A"
    assert db.queued[0][1]["model"] == "closed"
    assert db.queued[0][1]["task"] == "chat"
    assert db.queued[0][1]["api_call_count"] == 0
    assert flush_pending_moa_usage(agent) is False


def test_compression_disabled_overflow_settles_pending_moa_spend_before_persistence():
    from agent.error_classifier import ClassifiedError, FailoverReason
    from agent.turn_recovery import route_classified_error
    from agent.turn_retry_state import TurnRetryState

    agent, db = _make_agent(None)
    agent.session_id = "sess-A"
    agent._turn_route_task = "chat"
    agent._session_reset_epoch = 1
    agent.compression_enabled = False
    agent._vprint = lambda *a, **kw: None
    agent._flush_status_buffer = lambda: None
    persisted_at_save: list[tuple[int, float]] = []
    agent._persist_session = lambda msgs, hist: persisted_at_save.append(
        (agent.session_prompt_tokens, agent.session_estimated_cost_usd)
    )
    facade = _make_real_moa_client(agent, preset="closed")
    agent.client = facade
    facade.chat.completions._fold_pending_accounting(
        CanonicalUsage(input_tokens=77), 0.09,
        session_id="sess-A", task="chat", reset_epoch=1,
    )

    err = RuntimeError("context length exceeded")
    classified = ClassifiedError(reason=FailoverReason.context_overflow, retryable=False, status_code=400)
    msgs = [{"role": "user", "content": "hi"}]
    verdict = route_classified_error(
        agent, err, classified, TurnRetryState(),
        error_msg=str(err), error_context={}, recovered_with_pool=False,
        base_url="moa://local", model="closed", messages=msgs, api_messages=msgs,
        system_message=None, active_system_prompt="", conversation_history=[],
        retry_count=0, max_retries=3, compression_attempts=0, max_compression_attempts=3,
        api_call_count=1, effective_task_id=None,
    )

    assert verdict.action == "return"
    assert persisted_at_save == [(77, pytest.approx(0.09))]
    assert agent.session_prompt_tokens == 77
    assert agent.session_estimated_cost_usd == pytest.approx(0.09)
    assert facade.consume_reference_entries() == []
    assert len(db.queued) == 1
    assert db.queued[0][0] == "sess-A"
    assert db.queued[0][1]["task"] == "chat"
