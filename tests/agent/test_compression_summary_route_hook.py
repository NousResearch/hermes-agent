"""``summary_route`` lets a plugin pick the compression summary model on the main route.

Asked only when nothing else chose the route (``auxiliary.compression`` on ``auto`` with no model or
base URL, no ``summary_model``, no stall pin, no main-model fallback latch). The chosen model runs on
the main provider, endpoint and key; a ``service_tier`` survives only when Hermes's fast-mode table
agrees. A failed summary retries once on the main model without asking the hook.
"""

from unittest.mock import MagicMock, patch

import pytest

from agent.context_compressor import ContextCompressor

MAIN = dict(model="gpt-6.3-astra", provider="openai-codex", base_url="https://chatgpt.com/backend-api/codex",
            api_key="main-key", api_mode="codex_responses")


def _compressor(summary_model_override=None):
    with patch("agent.context_compressor.get_model_context_length", return_value=400000):
        c = ContextCompressor(model=MAIN["model"], provider=MAIN["provider"], base_url=MAIN["base_url"],
                              api_key=MAIN["api_key"], api_mode=MAIN["api_mode"], quiet_mode=True,
                              summary_model_override=summary_model_override)
    c._session_id = "s1"
    return c


def _ok(text="summary"):
    resp = MagicMock()
    resp.choices = [MagicMock()]
    resp.choices[0].message.content = text
    return resp


@pytest.fixture
def hook():
    calls, results = [], []

    def fake_invoke(name, **kwargs):
        if name != "summary_route":
            return []
        calls.append(kwargs)
        return list(results)
    with patch("hermes_cli.plugins.invoke_hook", fake_invoke), \
         patch("agent.auxiliary_task_config._get_auxiliary_task_config", return_value={"provider": "auto"}):
        yield calls, results


def _route(c, pinned=None):
    kwargs = {"task": "compression", "messages": []}
    c._apply_summary_route(kwargs, pinned)
    return kwargs


def test_chosen_model_runs_on_the_main_route_and_payload_has_no_secrets(hook):
    calls, results = hook
    results.append({"model": "gpt-6.1-terra"})
    kwargs = _route(_compressor())
    assert calls == [{"session_id": "s1", "task": "compression", "provider": "openai-codex",
                      "model": "gpt-6.3-astra", "api_mode": "codex_responses"}]
    assert (kwargs["provider"], kwargs["model"], kwargs["base_url"], kwargs["api_key"], kwargs["api_mode"]) == (
        "openai-codex", "gpt-6.1-terra", MAIN["base_url"], "main-key", "codex_responses")
    assert getattr(kwargs["task"], "route_authoritative", False)  # task route fields cannot leak in
    assert "extra_body" not in kwargs


def test_service_tier_kept_only_when_hermes_agrees(hook):
    _, results = hook
    results.append({"model": "gpt-6.1-terra", "service_tier": "priority"})
    with patch("hermes_cli.models.resolve_fast_mode_overrides", return_value={"service_tier": "priority"}):
        assert _route(_compressor())["extra_body"] == {"service_tier": "priority"}
    with patch("hermes_cli.models.resolve_fast_mode_overrides", return_value=None):
        assert "extra_body" not in _route(_compressor())
    results[:] = [{"model": "gpt-6.1-terra", "service_tier": "flex"}]
    with patch("hermes_cli.models.resolve_fast_mode_overrides", return_value={"service_tier": "priority"}):
        assert "extra_body" not in _route(_compressor())


@pytest.mark.parametrize("bad", [
    None, "gpt-6.1-terra", {}, {"model": ""}, {"model": "a b"}, {"model": 3}, {"model": "x" * 201},
    {"model": "gpt-6.1-terra", "provider": "openrouter"}, {"model": "gpt-6.1-terra", "api_key": "k"},
    {"model": "gpt-6.1-terra", "service_tier": 1},
])
def test_invalid_results_change_nothing(hook, bad):
    _, results = hook
    results.append(bad)
    assert _route(_compressor()) == {"task": "compression", "messages": []}


def test_first_valid_result_wins(hook):
    _, results = hook
    results.extend([{"provider": "x"}, {"model": "gpt-6.1-terra"}, {"model": "gpt-6.2-sol"}])
    assert _route(_compressor())["model"] == "gpt-6.1-terra"


def test_same_model_without_tier_is_a_no_op(hook):
    _, results = hook
    results.append({"model": "gpt-6.3-astra"})
    assert _route(_compressor()) == {"task": "compression", "messages": []}


def test_not_asked_when_something_else_chose_the_route(hook):
    calls, results = hook
    results.append({"model": "gpt-6.1-terra"})
    assert _route(_compressor(summary_model_override="pinned-model"))["model"] == "pinned-model"
    stall = {"provider": "openrouter", "model": "fallback/m"}
    assert _route(_compressor(), pinned=stall)["model"] == "fallback/m"
    c = _compressor()
    c._summary_model_fallen_back = True
    assert _route(c)["model"] == "gpt-6.3-astra"
    for cfg in ({"provider": "openrouter"}, {"provider": "auto", "model": "m"}, {"provider": "auto", "base_url": "http://x"}):
        with patch("agent.auxiliary_task_config._get_auxiliary_task_config", return_value=cfg):
            assert _route(_compressor()) == {"task": "compression", "messages": []}
    assert calls == []


def test_hook_error_fails_open():
    def boom(name, **kwargs):
        raise RuntimeError("plugin crashed")
    with patch("hermes_cli.plugins.invoke_hook", boom), \
         patch("agent.auxiliary_task_config._get_auxiliary_task_config", return_value={}):
        assert _route(_compressor()) == {"task": "compression", "messages": []}


def test_failed_chosen_model_retries_on_main_without_asking_again(hook):
    calls, results = hook
    results.append({"model": "gpt-6.1-terra"})
    seen = []

    def call(**kwargs):
        seen.append(kwargs.get("model"))
        kwargs["route_info"].update(provider="openai-codex", model=kwargs.get("model") or "gpt-6.3-astra")
        if len(seen) == 1:
            return {"choices": [{"message": {"content": "  "}}]}  # empty: a failed summary
        return _ok("summary via main model")
    c = _compressor()
    with patch("agent.context_compressor.call_llm", side_effect=call):
        result = c._generate_summary([{"role": "user", "content": "do it"}, {"role": "assistant", "content": "ok"}])
    assert seen == ["gpt-6.1-terra", "gpt-6.3-astra"]
    assert result is not None and "summary via main model" in result
    assert c._last_aux_model_failure_model == "gpt-6.1-terra"
    assert len(calls) == 1, 'the main-model retry is not routed by the hook'
