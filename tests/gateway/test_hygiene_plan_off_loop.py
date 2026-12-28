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

def test_elective_hygiene_leaves_eligible_checkpoint_to_turn(monkeypatch):
    from unittest.mock import AsyncMock
    from tests.agent.test_astra_oauth_native_compaction import _checkpoint_history, _CODEX

    runner = GatewayTurnHygieneMixin()
    model = "gpt-6.3-astra"
    runtime = dict(api_mode="codex_responses", provider="openai-codex", api_key="test", base_url=_CODEX)
    entry = SimpleNamespace(session_id="s")
    hs = SimpleNamespace(model=model, compression_enabled=True, hard_msg_limit=5, data={"compression": {}})
    plan = runner._HygienePlan(True, 200000, 4, 150000)
    runner._hmwa_hygiene_settings = AsyncMock(return_value=hs)
    runner._hmwa_hygiene_plan = AsyncMock(return_value=plan)
    runner._resolve_session_agent_runtime = lambda **kw: (model, runtime)
    runner._event_thread_metadata = lambda *args: {}
    runner._hmwa_hygiene_detached_attempt = AsyncMock()

    def check(history, expected):
        runner._hmwa_hygiene_detached_attempt.reset_mock()
        result = asyncio.run(runner._hmwa_run_session_hygiene(
            SimpleNamespace(text="new"), None, entry, "key", history, "key", 1))
        assert result is history
        assert runner._hmwa_hygiene_detached_attempt.await_count == expected

    check(_checkpoint_history(model), 0)
    check(_checkpoint_history("other"), 1)
    hs.data["compression"]["codex_responses_native"] = False
    check(_checkpoint_history(model), 1)
    hs.data["compression"] = {"checkpoint_required": True}
    check(_checkpoint_history(model), 1)
    hs.data["compression"] = {}
    hs.hard_msg_limit = plan.msg_count
    check(_checkpoint_history(model), 1)


def test_generic_gateway_completion_keeps_its_producer_origin():
    from gateway.platforms.event import MessageEvent
    from gateway.response_filters import display_metadata_for_event

    event = MessageEvent(text="same", internal=True, metadata={})
    event.set_turn_origin("delegation_result")
    assert display_metadata_for_event(event)["completion_resumes_parent"] is True
    event.metadata["notification_category"] = "diagnostic"
    assert not display_metadata_for_event(event).get("completion_resumes_parent")



def test_grouped_completion_and_diagnostic_card_have_distinct_replay_semantics():
    from agent.compaction.replay import resumes_parent
    from gateway.platforms.event import MessageEvent
    from gateway.response_filters import display_kind_for_event, display_metadata_for_event

    event = MessageEvent(text="same", internal=True, metadata={"automation_identities": ['["completion", "id"]']})
    event.set_turn_origin("process_notification")

    def row():
        return {"display_kind": display_kind_for_event(event), "display_metadata": display_metadata_for_event(event)}

    assert resumes_parent(row())
    event.metadata = {"display_kind": "async_delegation_complete", "display_text": "same",
                      "notification_category": "diagnostic"}
    assert not resumes_parent(row())
