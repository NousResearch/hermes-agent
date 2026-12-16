"""Direct Codex OAuth Persistent turn setup (codex rust-v0.177.3 world-state parity)."""
from types import SimpleNamespace

import pytest

from agent import codex_persistent_turn as cpt
from agent import codex_service_tiers as tiers

BUDGET = {"instructions": "Work until done.", "deadline_template": "Deadline: {{ deadline }}.",
          "budget_seconds": 86400, "refresh_interval_seconds": 43200}
CATALOG = [{"slug": "gpt-6.3-astra", "supported_reasoning_levels": [{"effort": "max"}, {"effort": "persistent"}],
            "model_messages": {"persistent_instructions": "Catalog persistent text.", "persistent_turn_budget": BUDGET}}]
T0 = 1_700_000_000.0


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setattr(tiers, "persistent_messages_for_model",
                        lambda token, base, model: tiers._advertised_persistent_messages(CATALOG[0]))
    return SimpleNamespace(provider="openai-codex", api_mode="codex_responses", api_key="tok",
                           base_url="https://chatgpt.com/backend-api/codex", model="gpt-6.3-astra-900k")


def user(text):
    return {"role": "user", "content": [{"type": "input_text", "text": text}]}


def req(items, effort="disabled", model="gpt-6.3-astra-900k"):
    return {"model": model, "input": [dict(i) for i in items], "reasoning": {"effort": effort, "summary": "auto"}}


def dev_texts(kwargs):
    return [i["content"][0]["text"] for i in kwargs["input"] if i.get("role") == "developer"]


def test_remember_catalog_retains_persistent_fields():
    tiers.remember_catalog("k-test", CATALOG + [{"slug": "bad", "model_messages": {"persistent_turn_budget": {"budget_seconds": "x"}}}])
    assert tiers._persistent_messages["k-test"]["gpt-6.3-astra"] == ("Catalog persistent text.", BUDGET)
    assert tiers._persistent_messages["k-test"]["bad"] == (None, None)
    zero = dict(BUDGET, refresh_interval_seconds=0)
    assert tiers._persistent_turn_budget(zero)["refresh_interval_seconds"] is None


def test_activation_sends_catalog_instructions_and_deadline_before_user(agent):
    history = [user("hi")]
    kw = cpt.apply_codex_persistent_turn(req(history), agent, now=T0)
    assert [i.get("role") for i in kw["input"]] == ["developer", "developer", "user"]
    mode, budget = dev_texts(kw)
    assert mode == "<persistent_mode>\nCatalog persistent text.\n</persistent_mode>"
    assert budget == ("<developer_instructions>Work until done.</developer_instructions>\n\n"
                      f"Deadline: {cpt.format_deadline(T0 + 86400)}.")


def test_continuation_replays_identically_then_renews_deadline_only(agent):
    history = [user("hi")]
    first = cpt.apply_codex_persistent_turn(req(history), agent, now=T0)["input"]
    history += [{"type": "function_call", "call_id": "c", "name": "x", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c", "output": "ok"}]
    second = cpt.apply_codex_persistent_turn(req(history), agent, now=T0 + 60)["input"]
    assert second[:3] == first  # prefix byte-identical: no duplicate context, cache stays warm
    assert len(dev_texts({"input": second})) == 2
    renewed = cpt.apply_codex_persistent_turn(req(history), agent, now=T0 + 43200)
    texts = dev_texts(renewed)
    assert texts[-1] == (f"<developer_instructions>Deadline: {cpt.format_deadline(T0 + 43200 + 86400)}."
                         " This replaces the previous task deadline.</developer_instructions>")
    assert renewed["input"][-1]["role"] == "developer"


def test_internal_continuation_keeps_the_root_turn_deadline(agent):
    agent._current_turn_id = "turn-1"
    history = [user("hi")]
    first = cpt.apply_codex_persistent_turn(req(history), agent, now=T0)["input"]
    history += [{"role": "assistant", "content": [{"type": "output_text", "text": "done?"}]}, user("Verify first.")]
    nudged = cpt.apply_codex_persistent_turn(req(history), agent, now=T0 + 600)
    assert nudged["input"][:3] == first and len(dev_texts(nudged)) == 2  # no reset, no replacement deadline
    agent._current_turn_id = "turn-2"
    history += [{"role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}, user("next")]
    assert dev_texts(cpt.apply_codex_persistent_turn(req(history), agent, now=T0 + 900))[-1].endswith(
        f"Deadline: {cpt.format_deadline(T0 + 900 + 86400)}.")  # a real new turn renews it


def test_new_turn_gets_full_budget_and_switch_off_retires_both(agent):
    history = [user("hi")]
    cpt.apply_codex_persistent_turn(req(history), agent, now=T0)
    history += [{"role": "assistant", "content": "done"}, user("next")]
    kw = cpt.apply_codex_persistent_turn(req(history), agent, now=T0 + 100)
    assert dev_texts(kw)[-1].startswith("<developer_instructions>Work until done.")
    assert len(dev_texts(kw)) == 3  # mode unchanged -> not repeated
    history += [{"role": "assistant", "content": "ok"}, user("back to max")]
    off = cpt.apply_codex_persistent_turn(req(history, effort="max"), agent, now=T0 + 200)
    assert dev_texts(off)[-2:] == [cpt.REMOVAL_NOTICE, cpt.BUDGET_REMOVAL_NOTICE]
    history += [{"role": "assistant", "content": "ok"}, user("again")]
    again = cpt.apply_codex_persistent_turn(req(history, effort="max"), agent, now=T0 + 300)
    assert len(dev_texts(again)) == 5  # replay only, no new notices
    back = cpt.apply_codex_persistent_turn(req(history + [{"role": "assistant", "content": "k"}, user("on")]), agent, now=T0 + 400)
    assert dev_texts(back)[-2] == "<persistent_mode>\nCatalog persistent text.\n</persistent_mode>"


def test_ineligible_routes_and_models_are_untouched(agent):
    for patch in ({"base_url": "https://relay.example/v1"}, {"provider": "openai"}, {"api_mode": "codex_app_server"}):
        other = SimpleNamespace(**{**vars(agent), **patch})
        kw = req([user("hi")])
        assert cpt.apply_codex_persistent_turn(kw, other, now=T0)["input"] == [user("hi")]
    kw = req([user("hi")], model="gpt-6.2-astra")  # override to an older model
    assert cpt.apply_codex_persistent_turn(kw, agent, now=T0)["input"] == [user("hi")]
    assert cpt.apply_codex_persistent_turn(req([user("hi")], effort="max"), agent, now=T0)["input"] == [user("hi")]


def test_rewritten_history_resends_full_context(agent):
    cpt.apply_codex_persistent_turn(req([user("hi")]), agent, now=T0)
    compacted = [user("summary of earlier work"), user("hi")]
    kw = cpt.apply_codex_persistent_turn(req(compacted), agent, now=T0 + 5)
    texts = dev_texts(kw)
    assert len(texts) == 2 and texts[0].startswith("<persistent_mode>\nCatalog")


def test_subagent_gets_instructions_without_deadline_and_bundled_fallback(agent, monkeypatch):
    monkeypatch.setattr(tiers, "persistent_messages_for_model", lambda *a: None)
    agent._delegate_depth = 1
    kw = req([user("hi")])
    kw["tools"] = [{"type": "function", "name": "clarify"}]
    texts = dev_texts(cpt.apply_codex_persistent_turn(kw, agent, now=T0))
    assert len(texts) == 1 and "## Proactivity" in texts[0]
    assert "{{" not in texts[0] and "via clarify" in texts[0]


def test_app_server_forwards_persistent_verbatim():
    from agent.codex_runtime import _codex_turn_effort
    agent = SimpleNamespace(provider="openai-codex", api_mode="codex_app_server",
                            base_url="https://chatgpt.com/backend-api/codex",
                            reasoning_config={"enabled": True, "effort": "persistent"})
    assert _codex_turn_effort(agent, "gpt-6.3-astra") == "persistent"
    assert _codex_turn_effort(agent, "gpt-6.2-astra") != "persistent"
