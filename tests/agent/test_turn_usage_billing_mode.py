"""Per-response accounting persists the serving route's billing mode."""

from types import SimpleNamespace

import pytest

from agent.turn_usage import record_response_usage
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent


@pytest.mark.parametrize(("provider", "base_url", "mode", "cost_status"), [
    ("openai", "https://api.openai.com/v1", "official_docs_snapshot", "estimated"),
    ("custom", "https://unpriced.example/v1", "unknown", "unknown"),
])
def test_turn_usage_persists_billing_mode(tmp_path, provider, base_url, mode, cost_status):
    session_id = "s"
    with open_persistence(profile_scope(home=tmp_path)) as store:
        agent = AIAgent(
            api_key="test-key", base_url=base_url, provider=provider, model="gpt-6-astra",
            api_mode="chat_completions", platform="cli", session_db=store, persistence=store, session_id=session_id,
            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["file"],
        )
        try:
            response = SimpleNamespace(usage={"prompt_tokens": 100, "completion_tokens": 5})
            record_response_usage(
                agent, response, messages=[{"role": "user", "content": "hi"}], api_call_count=1,
                api_duration=0.1, compression_attempts=0, max_compression_attempts=3,
            )
            assert store.usage.flush_usage()
            session = store.sessions.get(session_id)
            assert session is not None
            row = session.as_session_row()
            assert row["cost_status"] == cost_status
            assert row["billing_mode"] == mode
            rows = store.usage_analytics.insight_model_usage(started_since=0)
            assert [(row["session_id"], row["billing_mode"]) for row in rows] == [(session_id, mode)]
        finally:
            agent.close()
