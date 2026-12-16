"""A charge the provider reports on the response (OpenRouter ``usage.cost``) is the bill: the turn producer
stores it as an actual cost even for a model no catalog prices, and insights shows it as provider-reported.
A call nobody priced stays unknown end to end, so the total says it is partial instead of folding it in as $0."""
from openai.types import CompletionUsage

from agent.insights import InsightsEngine
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

_UNLISTED = "acme/unlisted-model-x"  # no catalog entry anywhere


def _record(agent, cost=None):
    from agent import turn_usage
    usage = CompletionUsage(prompt_tokens=1200, completion_tokens=80, total_tokens=1280,
                            **({} if cost is None else {"cost": cost}))
    turn_usage.record_response_usage(agent, type("R", (), {"usage": usage, "id": None, "model": _UNLISTED})(),
                                     messages=[{"role": "user", "content": "hi"}], api_call_count=1, api_duration=0.1,
                                     compression_attempts=0, max_compression_attempts=3)


def test_reported_cost_flows_from_producer_to_store_to_insights(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    import agent.usage_pricing as pricing
    monkeypatch.setattr(pricing, "get_pricing_entry", lambda *a, **k: None)  # no catalog, no network
    from run_agent import AIAgent
    db = open_persistence(profile_scope(home=tmp_path), eager=True)
    agent = AIAgent(api_key="k", base_url="https://openrouter.ai/api/v1", provider="openrouter",
                    api_mode="chat_completions", model=_UNLISTED, session_id="paid", platform="cli",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, save_trajectories=False,
                    enabled_toolsets=["file"])
    try:
        for sid in ("paid", "unpriced"):
            seed_session(db, sid, "cli", model=_UNLISTED)
        agent.persistence = agent._session_db = db
        agent._session_db_created = True
        _record(agent, cost=0.024)
        assert (agent.session_cost_status, agent.session_estimated_cost_usd) == ("actual", 0.024)
        agent.session_id = "unpriced"
        _record(agent)
        assert agent.session_cost_status == "unknown"
        engine = InsightsEngine(db, persistence=db)
        report = engine.generate(days=30)
        text, chat = engine.format_terminal(report), engine.format_gateway(report)
    finally:
        agent.persistence = agent._session_db = None
        agent.close()
        db.close()
    o = report["overview"]
    assert (o["actual_cost"], o["estimated_cost"]) == (0.024, 0.024)
    assert o["unknown_cost_sessions"] == 1 and "unlisted-model-x" in o["models_with_pricing"]
    assert "  Total:              $0.02 provider-reported (partial: 1 unpriced session(s) not counted)" in text
    assert "**Cost:** $0.02 provider-reported (partial: 1 unpriced session(s) not counted)" in chat
    assert "$0.00" not in text and "estimated" not in text


def test_moa_advisor_estimate_keeps_a_reported_aggregator_charge_an_estimate():
    """An aggregator charge the provider reported plus advisors priced from catalogs is one estimate, never
    an "actual" figure that silently omits the advisors; an unpriced call stores no cost, never 0."""
    from decimal import Decimal

    from agent.turn_usage import cost_columns
    from agent.usage_pricing import CostResult
    reported = CostResult(amount_usd=Decimal("0.024"), status="actual", source="provider_cost_api", label="$0.0240")
    assert cost_columns(reported) == {"estimated_cost_usd": 0.024, "actual_cost_usd": 0.024,
                                      "cost_status": "actual", "cost_source": "provider_cost_api"}
    mixed = cost_columns(reported, 0.01)
    assert (mixed["estimated_cost_usd"], mixed["actual_cost_usd"], mixed["cost_status"]) == (0.034, None, "estimated")
    unknown = cost_columns(CostResult(amount_usd=None, status="unknown", source="none", label="n/a"))
    assert (unknown["estimated_cost_usd"], unknown["actual_cost_usd"]) == (None, None)
