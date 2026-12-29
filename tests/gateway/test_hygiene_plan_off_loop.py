"""Counting a long history before a turn never holds the gateway's event loop."""
import asyncio
import threading
from types import SimpleNamespace

from gateway.run_turn_hygiene import GatewayTurnHygieneMixin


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
