"""Counting a long history before a turn never holds the gateway's event loop."""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

from agent.compaction.context_accounting import USAGE_ANCHOR_MODEL_CONFIG_KEY, capture_usage_anchor
from gateway.run_turn_hygiene import GatewayTurnHygieneMixin
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_session


def test_history_is_counted_in_a_worker_and_the_figure_is_the_estimate(monkeypatch):
    from agent import model_metadata

    real, threads = model_metadata.estimate_messages_tokens_rough, []

    def counting(messages, **kwargs):
        threads.append(threading.get_ident())
        return real(messages, **kwargs)

    monkeypatch.setattr(model_metadata, "estimate_messages_tokens_rough", counting)
    history = [{"role": "user", "content": "word " * 200}] * 20
    hs = SimpleNamespace(model="test/model", base_url="", api_key="", provider="", config_context_length=1_000_000,
                         threshold_pct=0.5, hard_msg_limit=5000)
    runner = GatewayTurnHygieneMixin()
    fresh = SimpleNamespace(last_prompt_tokens=0, session_id="S1")
    plan = asyncio.run(runner._hmwa_hygiene_plan(hs, history, fresh, "key"))
    assert plan.approx_tokens == real(history) and not plan.needs_compress
    assert threads and threading.get_ident() not in threads

    threads.clear()
    measured = SimpleNamespace(last_prompt_tokens=100_000, session_id="S1")
    plan = asyncio.run(runner._hmwa_hygiene_plan(hs, history, measured, "key"))
    assert plan.approx_tokens == 100_000 and not plan.needs_compress and threads == []


def test_hygiene_prices_the_stored_transcript_after_deferred_compaction(tmp_path):
    hs = SimpleNamespace(model="test/model", base_url="", api_key="", provider="", config_context_length=100_000,
                         threshold_pct=0.5, hard_msg_limit=5000)
    sid = "deferred-hygiene"
    runner = GatewayTurnHygieneMixin()
    store = open_persistence(profile_scope(home=tmp_path))
    runner.persistence = store
    runner._session_has_compression_in_flight = AsyncMock(return_value=False)
    entry = SimpleNamespace(last_prompt_tokens=80_000, session_id=sid)
    try:
        seed_session(store, sid, "telegram")
        old = [{"role": "user", "content": f"before compaction {i}"} for i in range(6)]
        store.messages.append_batch(sid, [NewMessage.from_live(msg) for msg in old])
        history = transcript_rows(store, sid)
        anchor = capture_usage_anchor(80_000, 0, history)
        store.sessions.patch_model_config(sid, {USAGE_ANCHOR_MODEL_CONFIG_KEY: anchor})
        before = asyncio.run(runner._hmwa_hygiene_plan(hs, history, entry, "key"))
        assert before.needs_compress

        # The summary commits, but the earlier turn publishes its count late.
        summary = [{"role": "user", "content": f"after compaction {i}"} for i in range(5)]
        store.messages.compact(sid, [NewMessage.from_live(msg) for msg in summary])
        history = transcript_rows(store, sid)
        after = asyncio.run(runner._hmwa_hygiene_plan(hs, history, entry, "key"))
        assert not after.needs_compress

        # The next turn supplies usage for the new transcript. The planner can
        # use it without zeroing the cached count or trusting its old value.
        entry.last_prompt_tokens = 12_000
        fresh = capture_usage_anchor(12_000, 50, history)
        store.sessions.patch_model_config(sid, {USAGE_ANCHOR_MODEL_CONFIG_KEY: fresh})
        plan = asyncio.run(runner._hmwa_hygiene_plan(hs, history, entry, "key"))
        assert plan.approx_tokens == 12_050
        assert entry.last_prompt_tokens == 12_000
    finally:
        store.close()
