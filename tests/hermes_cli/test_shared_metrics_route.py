"""Route truth for model rows: the endpoint class a request was actually sent to, per-attempt
ownership of errors across fallback, canonical provider aliases, and owner-named model ids."""

from __future__ import annotations

import json

import pytest

from hermes_cli import lifecycle
from hermes_cli.observability import relay_shared_metrics
from tests.hermes_cli.test_relay_shared_metrics_runtime import direct_runtime
from tests.hermes_cli.test_shared_metrics_model_attribution import _all_rows, _flush

WELCOME = "https://welcome-api.nousresearch.com/v1"
PORTAL = "https://inference-api.nousresearch.com/v1"


def _call(session_id, task_id, request_id, *, provider, model, base_url, error=None):
    base = {"session_id": session_id, "task_id": task_id, "api_request_id": request_id,
            "provider": provider, "model": model, "base_url": base_url}
    lifecycle.invoke_hook("pre_api_request", **base)
    if error:
        lifecycle.invoke_hook("api_request_error", **base, retryable=True, reason=error,
                              error={"message": "sensitive-error"})
    else:
        lifecycle.invoke_hook("post_api_request", **base, usage={"prompt_tokens": 10, "output_tokens": 2})


def _rows(home, name):
    return [dims for metric, dims in _all_rows(home) if metric == name]


@pytest.mark.usefixtures("direct_runtime")
def test_welcome_named_welcome_rows_follow_the_endpoint_not_the_model(tmp_path):
    """Same provider and model string on both hosts: only the route class tells guest from Portal."""
    for i, url in enumerate((WELCOME, PORTAL, WELCOME)):
        lifecycle.invoke_hook("pre_llm_call", session_id="s1", task_id=f"t{i}", platform="cli")
        _call("s1", f"t{i}", f"r{i}", provider="nous", model="nous/welcome", base_url=url)
        relay_shared_metrics.finish_task_run(session_id="s1", task_id=f"t{i}", platform="cli",
                                             result={"completed": True})
    _flush()
    home = tmp_path / "hermes-home"
    routes = _rows(home, "hermes.model_route.count")
    assert sorted(r["route_class"] for r in routes) == ["portal", "welcome"]
    assert {r["provider"] for r in routes} == {"nous"}
    tokens = {r["route_class"] for r in _rows(home, "hermes.model_tokens.sum")}
    assert tokens == {"portal", "welcome"}
    dumped = json.dumps(_all_rows(home))
    assert "nousresearch.com" not in dumped and "http" not in dumped


@pytest.mark.usefixtures("direct_runtime")
def test_fallback_scores_each_attempt_on_its_own_route(tmp_path):
    """3 OpenRouter 429s then an Anthropic success = one logical success, four attempt rows."""
    lifecycle.invoke_hook("pre_llm_call", session_id="s1", task_id="t1", platform="cli")
    for _ in range(3):
        _call("s1", "t1", "r1", provider="openrouter", model="anthropic/claude-sonnet-4",
              base_url="https://openrouter.ai/api/v1", error="rate_limit")
    _call("s1", "t1", "r1", provider="anthropic", model="claude-sonnet-4", base_url="https://api.anthropic.com")
    relay_shared_metrics.finish_task_run(session_id="s1", task_id="t1", platform="cli", result={"completed": True})
    _flush()
    home = tmp_path / "hermes-home"
    store_rows = {}
    from hermes_cli.observability.shared_metrics import SharedMetricsStore

    root = home / "telemetry" / "shared_metrics"
    for c in SharedMetricsStore(root / "metrics.sqlite3", root / "outbox").counter_snapshot():
        if c["metric_name"] == "hermes.model_attempt.count":
            d = c["dimensions"]
            store_rows[(d["provider"], d["outcome"], d["error_class"])] = c["value"]
    assert store_rows == {
        ("openrouter", "failed", "rate_limit"): 3,
        ("anthropic", "success", "none"): 1,
    }
    [logical] = _rows(home, "hermes.model_route.count")
    assert (logical["provider"], logical["outcome"]) == ("anthropic", "success")


def test_alias_and_owner_named_model_ids_collapse():
    from hermes_cli.observability.shared_metrics_catalog import model_metric_name, provider_metric_name

    assert {provider_metric_name(p) for p in ("nous", "nous-portal", "NousResearch")} == {"nous"}
    for model in ("ft:gpt-4o:fictional-company:private-project:123",
                  "accounts/acme/models/legal-tune", "openai/gpt-4o:ft-acme-2024"):
        assert model_metric_name(model, "openai-api", max_length=256) == "custom"
    assert model_metric_name("gpt-4o", "openai-api", max_length=256) == "gpt-4o"


@pytest.mark.usefixtures("direct_runtime")
def test_private_attempt_never_exports_request_or_response_names(tmp_path):
    lifecycle.invoke_hook("pre_llm_call", session_id="s1", task_id="t1", platform="cli")
    base = dict(session_id="s1", task_id="t1", provider="openai-api", model="private-canary",
                base_url="http://127.0.0.1:9000/v1")
    _call(**base, request_id="r1", error="rate_limit")
    _call("s1", "t1", "r1", provider="anthropic", model="claude-sonnet-4", base_url="https://api.anthropic.com")
    lifecycle.invoke_hook("pre_api_request", **base, api_request_id="r2")
    lifecycle.invoke_hook("post_api_request", **base, api_request_id="r2", response_model="private-response",
                          usage={"prompt_tokens": 10, "output_tokens": 2})
    relay_shared_metrics.finish_task_run(session_id="s1", task_id="t1", platform="cli", result={"completed": True})
    _flush()
    home = tmp_path / "hermes-home"
    assert "private-" not in str(list(_all_rows(home)))
    assert {d["model"] for d in _rows(home, "hermes.model_attempt.count")} == {"custom", "claude-sonnet-4"}


def test_auxiliary_attempt_outcome_uses_the_aux_classifier_once_per_attempt(monkeypatch):
    """Each aux attempt fires exactly one post: a 429 reads ``rate_limit``, an abort ``cancelled``."""
    import pytest
    from agent import auxiliary_hooks

    class _Status(Exception):
        status_code = 429

    fired = []
    monkeypatch.setattr(auxiliary_hooks, "_has_hook", lambda name: True)
    monkeypatch.setattr(auxiliary_hooks, "_fire", lambda name, **kw: fired.append((name, kw)))
    client = type("C", (), {"base_url": WELCOME})()
    for exc in (_Status("Rate limit exceeded"), KeyboardInterrupt()):
        def call(exc=exc):
            raise exc
        with pytest.raises(type(exc)):
            auxiliary_hooks.run_with_aux_hooks(
                call, aux_task="compression", metadata={}, client=client, kwargs={"messages": []},
                provider="openrouter", model="m", api_mode="chat_completions")
    posts = [(kw["outcome"], kw["error_class"]) for name, kw in fired if name == "post_auxiliary_call"]
    assert posts == [("failed", "rate_limit"), ("cancelled", "none")]


def test_install_snapshot_keeps_auto_literal():
    from hermes_cli.observability.shared_metrics_snapshot import install_snapshot_fields

    common = dict(memory_provider=None, mcp_servers=0, plugins=0, skills=0, cron_jobs=0, profiles=1,
                  messaging_platforms=0, install_age_bucket="unknown", terminal_backend="local",
                  display_language=None)
    assert install_snapshot_fields(main_provider="auto", **common)["main_provider"] == "auto"
    assert install_snapshot_fields(main_provider="custom:my-box", **common)["main_provider"] == "custom"
