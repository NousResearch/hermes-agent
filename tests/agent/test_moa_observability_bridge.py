"""Per-advisor MoA metrics crossing the plugin-hook boundary.

MoA runs N advisor models before its aggregator and returns only the
aggregator's response, so an observability plugin sees one generation for the
whole fan-out. ``_RefAccounting`` already computes each advisor's usage and
dollars — advisors routinely run on a different provider than the aggregator,
so their spend cannot be priced at the aggregator's rate. These tests pin the
bridge that carries it out: the renderer, the non-consuming accessor, and the
conversation-loop helper that reads it.
"""

import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from agent.moa_loop import _RefAccounting
from agent.moa_trace import _slot_trace, slot_metrics
from agent.usage_pricing import CanonicalUsage


def _acct():
    return _RefAccounting(
        CanonicalUsage(input_tokens=100, output_tokens=50, reasoning_tokens=7),
        0.0042,
        "ok",
        "pricing_table",
        messages=[{"role": "user", "content": "x" * 10000}],
        output="advice",
        model="claude-sonnet-4-6",
        provider="anthropic",
        temperature=0.7,
    )


class TestSlotMetrics:
    def test_carries_model_provider_usage_and_cost(self):
        m = slot_metrics(_acct(), "anthropic:claude-sonnet-4-6")

        assert m["label"] == "anthropic:claude-sonnet-4-6"
        assert m["model"] == "claude-sonnet-4-6"
        assert m["provider"] == "anthropic"
        assert m["cost_usd"] == 0.0042
        assert m["cost_status"] == "ok"
        assert m["cost_source"] == "pricing_table"
        assert m["usage"]["input_tokens"] == 100
        assert m["usage"]["output_tokens"] == 50
        assert m["usage"]["reasoning_tokens"] == 7

    def test_drops_input_messages(self):
        # input_messages is the bulk of a trace record and would cross the hook
        # boundary for every advisor on every turn.
        assert "input_messages" in _slot_trace(_acct(), "label")
        assert "input_messages" not in slot_metrics(_acct(), "label")

    def test_output_override_wins(self):
        # The privacy-redacted advisor text lives alongside the accounting, not
        # on it, so the caller supplies the output.
        m = slot_metrics(_acct(), "label", output="[redacted]")
        assert m["output"] == "[redacted]"

    def test_a_priced_advisor_stays_plain_json(self):
        # Pricing works in Decimal; the SDK drops a whole event that holds one.
        acct = _acct()
        acct.cost_usd = Decimal("0.0042")
        assert json.loads(json.dumps(slot_metrics(acct, "label")))["cost_usd"] == 0.0042

    def test_missing_accounting_does_not_raise(self):
        m = slot_metrics(None, "label")
        assert m["label"] == "label"
        assert m["usage"] == {}


class TestLastReferenceMetricsAccessor:
    def _client(self):
        from agent.moa_loop import MoAClient

        return MoAClient("closed")

    def test_read_does_not_consume(self):
        client = self._client()
        payload = [slot_metrics(_acct(), "label")]
        client.chat.completions._last_reference_metrics = payload

        # post_api_request fires on a different branch than
        # consume_and_save_trace, so a consuming read would race it.
        assert client.last_reference_metrics() is payload
        assert client.last_reference_metrics() is payload

class TestConversationLoopHelper:
    def test_returns_none_for_a_non_moa_client(self):
        from agent.conversation_loop import _moa_reference_metrics_for_hook

        class _Agent:
            client = object()

        assert _moa_reference_metrics_for_hook(_Agent()) is None

    def test_only_advisor_records_reach_hooks(self):
        from types import SimpleNamespace
        from agent.conversation_loop import _moa_reference_metrics_for_hook

        records = [slot_metrics(_acct(), "advisor")]
        for supplied, expected in [(records, records), (object(), None), ([object()], None)]:
            client = SimpleNamespace(last_reference_metrics=lambda value=supplied: value)
            assert _moa_reference_metrics_for_hook(SimpleNamespace(client=client)) == expected


class TestAggregatorPriceReachesPlugins:
    """The payload names the virtual preset, which has no price: the event must carry the model that
    answered, priced as the session books it."""

    @staticmethod
    def _turn(monkeypatch, tmp_path, preset_enabled, *, tier=None):
        from hermes_cli import lifecycle
        from hermes_cli.plugin_sdk.delivery import SdkCallback
        from hermes_sdk import hooks
        from run_agent import AIAgent

        home = tmp_path / ".hermes"
        home.mkdir()
        (home / "config.yaml").write_text(f"""
moa:
  default_preset: review
  presets:
    review:
      enabled: {str(preset_enabled).lower()}
      reference_models:
        - provider: openai-codex
          model: gpt-5.5
      aggregator:
        provider: {"openai" if tier else "anthropic"}
        model: {"gpt-6-astra" if tier else "claude-opus-4-8"}
""", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))

        def answer(**kwargs):
            acting = kwargs["task"] == "moa_aggregator"
            message = SimpleNamespace(content="acted" if acting else "advice", tool_calls=[])
            usage = SimpleNamespace(prompt_tokens=1000, completion_tokens=100, total_tokens=1100) if acting else None
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                                   usage=usage, model=kwargs["model"], service_tier=tier)

        monkeypatch.setattr("agent.moa_loop.call_llm", answer)
        events = []
        subscriber = SdkCallback(lambda event, _session_id: events.append(event), hooks.model.request.finished)
        monkeypatch.setattr(lifecycle, "has_hook", lambda name: name == "post_api_request")
        monkeypatch.setattr(lifecycle, "invoke_hook",
                            lambda name, **payload: subscriber(**payload) if name == "post_api_request" else [])
        agent = AIAgent(
            api_key="moa-virtual-provider", base_url="http://127.0.0.1/v1", model="review", provider="moa",
            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["file"], max_iterations=1,
        )
        assert agent.run_conversation("solve this")["final_response"] == "acted"
        return agent, events

    @pytest.mark.parametrize("preset_enabled", [True, False])
    def test_a_plugin_sees_the_price_the_session_books(self, monkeypatch, tmp_path, preset_enabled):
        agent, (event,) = self._turn(monkeypatch, tmp_path, preset_enabled)

        assert agent.session_estimated_cost_usd > 0
        assert event.cost["amount_usd"] == pytest.approx(agent.session_estimated_cost_usd)
        assert event.cost["status"] == "estimated"
        assert event.moa_aggregator == {"provider": "anthropic", "model": "claude-opus-4-8"}
        # The route the user picked stays readable: plugins tell a MoA turn by it.
        assert (event.provider, event.model) == ("moa", "review")
        advisors = [(row["provider"], row["cost_usd"]) for row in event.moa_references]
        assert advisors == ([("openai-codex", 0)] if preset_enabled else [])

    @pytest.mark.parametrize("tier", ["default", "ultrafast"])
    def test_aggregator_price_uses_the_served_tier(self, monkeypatch, tmp_path, tier):
        agent, (event,) = self._turn(monkeypatch, tmp_path, False, tier=tier)
        assert agent.session_estimated_cost_usd > 0
        assert event.cost["amount_usd"] == pytest.approx(agent.session_estimated_cost_usd)

    def test_a_turn_without_moa_names_no_aggregator(self):
        from agent.turn_response_intake import _moa_aggregator_for_hook

        for client in (object(), None, SimpleNamespace(last_aggregator_slot=None),
                       SimpleNamespace(last_aggregator_slot=object())):
            assert _moa_aggregator_for_hook(SimpleNamespace(client=client)) is None
