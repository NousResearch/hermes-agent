"""Route-swap tests for the opt-in ``auxiliary.<task>.inherit_main_route_when`` rule.

A relay-lane session must be able to compress (or run any opted-in aux task) on
its own relay model instead of a globally pinned compression endpoint, while
every other lane keeps its pin untouched. Default behaviour (no rule, no match,
no main runtime) must be byte-identical to the pre-rule code path.

Credential placeholders below are deliberately bland literals: the file-writing
tooling rewrites credential-looking literals, which would corrupt this file.
"""
import pytest

from agent import auxiliary_client as ac
from agent.auxiliary_task_config import (
    authoritative_auxiliary_task,
    session_auxiliary_scope,
)

VALUE_R = "alpha1"  # stand-in for the relay endpoint's credential
VALUE_P = "beta2"   # stand-in for the pinned endpoint's credential

PIN = ("custom", "qwen4", "http://localhost:8020/v1", VALUE_P, None)

RELAY_RULE = {"main_models": ["qwen38-relay-8000", "qwen38-relay-8001"]}

RELAY_RUNTIME = {
    "provider": "custom",
    "model": "qwen38-relay-8000",
    "base_url": "http://127.0.0.1:8309/v1",
    "api_key": VALUE_R,
    "api_mode": "chat_completions",
}

AMD_LANE_RUNTIME = {
    "provider": "local_amd_vllm",
    "model": "Qwen4-35B-UD-Q4",
    "base_url": "http://localhost:8020/v1",
    "api_key": None,
}


def _rule_cfg(rule=None, **extra):
    cfg = {
        "provider": "custom",
        "model": "qwen4",
        "base_url": "http://localhost:8020/v1",
        "api_key": VALUE_P,
    }
    if rule is not None:
        cfg["inherit_main_route_when"] = rule
    cfg.update(extra)
    return cfg


@pytest.fixture()
def rule_config(monkeypatch):
    """Install a task-config source whose single block is set per test."""
    def _install(cfg):
        monkeypatch.setattr(ac, "_get_auxiliary_task_config", lambda task: cfg)
    return _install


# ── helper matrix ────────────────────────────────────────────────────────────

def test_no_rule_pin_stands(rule_config):
    rule_config(_rule_cfg(rule=None))
    assert ac._inherit_main_route_if_matched("compression", RELAY_RUNTIME, PIN) == PIN


def test_empty_rule_dict_pin_stands(rule_config):
    rule_config(_rule_cfg(rule={}))
    assert ac._inherit_main_route_if_matched("compression", RELAY_RUNTIME, PIN) == PIN


def test_model_match_inherits_main_route(rule_config):
    rule_config(_rule_cfg(rule=RELAY_RULE))
    out = ac._inherit_main_route_if_matched("compression", RELAY_RUNTIME, PIN)
    assert out == (
        "custom", "qwen38-relay-8000", "http://127.0.0.1:8309/v1", VALUE_R, "chat_completions",
    )


def test_second_relay_model_matches(rule_config):
    rule_config(_rule_cfg(rule=RELAY_RULE))
    out = ac._inherit_main_route_if_matched(
        "compression", dict(RELAY_RUNTIME, model="qwen38-relay-8001"), PIN)
    assert out[1] == "qwen38-relay-8001"
    assert out[2] == "http://127.0.0.1:8309/v1"


def test_non_matching_lane_keeps_pin(rule_config):
    rule_config(_rule_cfg(rule=RELAY_RULE))
    assert ac._inherit_main_route_if_matched("compression", AMD_LANE_RUNTIME, PIN) == PIN


def test_provider_match_same_origin_keeps_pin_key(rule_config):
    # Rule names the other lane's provider; the inherited endpoint is the pin's
    # own origin and main carries no key, so the pin's key still describes it.
    rule_config(_rule_cfg(rule={"main_providers": ["local_amd_vllm"]}))
    out = ac._inherit_main_route_if_matched("compression", AMD_LANE_RUNTIME, PIN)
    assert out == ("local_amd_vllm", "Qwen4-35B-UD-Q4", "http://localhost:8020/v1", VALUE_P, None)


def test_provider_match_different_endpoint_drops_pin_key(rule_config):
    rule_config(_rule_cfg(rule={"main_providers": ["local_amd_vllm"]}))
    rt = dict(AMD_LANE_RUNTIME, base_url="http://other-host:9000/v1")
    out = ac._inherit_main_route_if_matched("compression", rt, PIN)
    assert out[0] == "local_amd_vllm"
    assert out[2] == "http://other-host:9000/v1"
    assert out[3] is None  # the pin's key never rides to a different endpoint


def test_base_url_match_ignores_trailing_slash(rule_config):
    rule_config(_rule_cfg(rule={"main_base_urls": ["http://127.0.0.1:8309/v1/"]}))
    rt = {"provider": "custom", "model": "qwen38-relay-8000", "base_url": "http://127.0.0.1:8309/v1",
          "api_key": VALUE_R}
    out = ac._inherit_main_route_if_matched("compression", rt, PIN)
    assert out[2] == "http://127.0.0.1:8309/v1"
    assert out[3] == VALUE_R


def test_bare_string_field_accepted_as_single_item(rule_config):
    rule_config(_rule_cfg(rule={"main_models": "qwen38-relay-8001"}))
    out = ac._inherit_main_route_if_matched(
        "compression", dict(RELAY_RUNTIME, model="qwen38-relay-8001"), PIN)
    assert out[1] == "qwen38-relay-8001"


def test_case_insensitive_matching(rule_config):
    rule_config(_rule_cfg(rule=RELAY_RULE))
    out = ac._inherit_main_route_if_matched(
        "compression", dict(RELAY_RUNTIME, model="Qwen38-Relay-8000"), PIN)
    assert out[1] == "Qwen38-Relay-8000"  # runtime spelling preserved, match still fires


def test_no_runtime_never_inherits(rule_config):
    rule_config(_rule_cfg(rule=RELAY_RULE))
    assert ac._inherit_main_route_if_matched("compression", None, PIN) == PIN
    assert ac._inherit_main_route_if_matched("compression", {}, PIN) == PIN


def test_no_task_never_inherits(rule_config):
    rule_config(_rule_cfg(rule=RELAY_RULE))
    assert ac._inherit_main_route_if_matched("", RELAY_RUNTIME, PIN) == PIN
    assert ac._inherit_main_route_if_matched(None, RELAY_RUNTIME, PIN) == PIN


def test_authoritative_task_never_inherits(rule_config):
    # One-shot fallback tasks name a complete route explicitly (#113322): the
    # rule must not rewrite them even when it would match the session.
    rule_config(_rule_cfg(rule=RELAY_RULE))
    task = authoritative_auxiliary_task("compression")
    assert task.route_authoritative
    assert ac._inherit_main_route_if_matched(task, RELAY_RUNTIME, PIN) == PIN


@pytest.mark.parametrize("bad_rule", [42, "yes", ["main_models"], {"main_models": 42}, {"main_models": [1, 2]}])
def test_malformed_rule_ignored_never_raises(rule_config, bad_rule):
    rule_config(_rule_cfg(rule=bad_rule))
    assert ac._inherit_main_route_if_matched("compression", RELAY_RUNTIME, PIN) == PIN


def test_config_lookup_failure_never_raises(monkeypatch):
    def boom(task):
        raise RuntimeError("config exploded")
    monkeypatch.setattr(ac, "_get_auxiliary_task_config", boom)
    assert ac._inherit_main_route_if_matched("compression", RELAY_RUNTIME, PIN) == PIN


def test_pin_key_never_leaks_to_other_endpoint(rule_config):
    rule_config(_rule_cfg(rule=RELAY_RULE))
    rt = {"provider": "custom", "model": "qwen38-relay-8001", "base_url": "http://127.0.0.1:8309/v1"}
    out = ac._inherit_main_route_if_matched("compression", rt, PIN)
    assert out[3] is None


# ── real config layering (session_auxiliary_scope) ──────────────────────────

def test_rule_survives_task_config_layering():
    with session_auxiliary_scope({"compression": _rule_cfg(rule=RELAY_RULE)}):
        cfg = ac._get_auxiliary_task_config("compression")
        assert cfg["inherit_main_route_when"] == RELAY_RULE
        out = ac._inherit_main_route_if_matched("compression", RELAY_RUNTIME, PIN)
        assert out[1] == "qwen38-relay-8000"


def test_authoritative_config_strips_route_but_guard_blocks():
    with session_auxiliary_scope({"compression": _rule_cfg(rule=RELAY_RULE, timeout=600)}):
        task = authoritative_auxiliary_task("compression")
        cfg = ac._get_auxiliary_task_config(task)
        assert "provider" not in cfg and "base_url" not in cfg
        assert cfg.get("inherit_main_route_when") == RELAY_RULE  # non-route key survives strip
        assert cfg.get("timeout") == 600  # non-route policy kept (#113322)
        assert ac._inherit_main_route_if_matched(task, RELAY_RUNTIME, PIN) == PIN  # guard wins


# ── get_text_auxiliary_client integration (feasibility path) ────────────────

def _capture_resolve_provider_client(monkeypatch):
    captured = {}

    def fake(provider, **kwargs):
        captured["provider"] = provider
        captured.update(kwargs)
        return object(), kwargs.get("model")

    monkeypatch.setattr(ac, "resolve_provider_client", fake)
    return captured


def test_get_text_auxiliary_client_inherits_on_relay_lane(monkeypatch, rule_config):
    rule_config(_rule_cfg(rule=RELAY_RULE))
    monkeypatch.setattr(ac, "_resolve_task_provider_model", lambda task: PIN)
    captured = _capture_resolve_provider_client(monkeypatch)
    ac.get_text_auxiliary_client("compression", main_runtime=RELAY_RUNTIME)
    assert captured["provider"] == "custom"
    assert captured["model"] == "qwen38-relay-8000"
    assert captured["explicit_base_url"] == "http://127.0.0.1:8309/v1"
    assert captured["explicit_api_key"] == VALUE_R


def test_get_text_auxiliary_client_keeps_pin_on_other_lane(monkeypatch, rule_config):
    rule_config(_rule_cfg(rule=RELAY_RULE))
    monkeypatch.setattr(ac, "_resolve_task_provider_model", lambda task: PIN)
    captured = _capture_resolve_provider_client(monkeypatch)
    ac.get_text_auxiliary_client("compression", main_runtime=AMD_LANE_RUNTIME)
    assert captured["model"] == "qwen4"
    assert captured["explicit_base_url"] == "http://localhost:8020/v1"
    assert captured["explicit_api_key"] == VALUE_P


def test_get_text_auxiliary_client_without_runtime_keeps_pin(monkeypatch, rule_config):
    rule_config(_rule_cfg(rule=RELAY_RULE))
    monkeypatch.setattr(ac, "_resolve_task_provider_model", lambda task: PIN)
    captured = _capture_resolve_provider_client(monkeypatch)
    ac.get_text_auxiliary_client("compression")
    assert captured["model"] == "qwen4"
    assert captured["explicit_base_url"] == "http://localhost:8020/v1"


# ── _prepare_aux_request integration (the actual compression call path) ─────

def _run_prepare(monkeypatch, cfg, task="compression", explicit=None, runtime=RELAY_RUNTIME):
    captured = {}
    monkeypatch.setattr(ac, "_get_auxiliary_task_config", lambda t: cfg)
    monkeypatch.setattr(
        ac, "_resolve_task_provider_model",
        lambda t, provider, model, base_url, api_key: PIN,
    )

    def fake_resolve_client(t, **kwargs):
        captured["resolved"] = kwargs
        model = kwargs["resolved_model"]
        provider = kwargs["resolved_provider"]
        return object(), model, provider, provider

    monkeypatch.setattr(ac, "_resolve_call_client", fake_resolve_client)
    monkeypatch.setattr(ac, "_get_task_extra_body", lambda t: {})
    monkeypatch.setattr(ac, "_effective_aux_timeout", lambda t, to: 30.0)
    monkeypatch.setattr(ac, "_compression_fast_lane_controls", lambda *a, **k: (None, {}))
    monkeypatch.setattr(ac, "_set_relay_auxiliary_route", lambda *a, **k: None)
    monkeypatch.setattr(ac, "_record_route_info", lambda info, label, model: captured.__setitem__("route_model", model))
    monkeypatch.setattr(ac, "_build_call_kwargs", lambda *a, **k: {})
    monkeypatch.setattr(ac, "layer_caller_headers", lambda k, h: None)
    monkeypatch.setattr(ac, "_prepare_aux_media", lambda *a, **k: None)
    kwargs = {
        "provider": None, "model": None, "base_url": None, "api_key": None,
        "main_runtime": runtime, "messages": [], "temperature": None, "max_tokens": None,
        "tools": None, "timeout": None, "extra_body": None, "reasoning_config": None,
        "extra_headers": None, "api_mode": None, "route_info": None, "async_mode": False,
    }
    kwargs.update(explicit or {})
    ac._prepare_aux_request(task, **kwargs)
    return captured


def test_prepare_aux_request_inherits_relay_route(monkeypatch):
    captured = _run_prepare(monkeypatch, _rule_cfg(rule=RELAY_RULE))
    resolved = captured["resolved"]
    assert resolved["resolved_model"] == "qwen38-relay-8000"
    assert resolved["resolved_base_url"] == "http://127.0.0.1:8309/v1"
    assert resolved["resolved_api_key"] == VALUE_R
    # Telemetry route info rides the inherited route, not the pin.
    assert captured["route_model"] == "qwen38-relay-8000"


def test_prepare_aux_request_no_rule_keeps_pin(monkeypatch):
    captured = _run_prepare(monkeypatch, _rule_cfg(rule=None))
    assert captured["resolved"]["resolved_base_url"] == "http://localhost:8020/v1"
    assert captured["route_model"] == "qwen4"


def test_prepare_aux_request_other_lane_keeps_pin(monkeypatch):
    captured = _run_prepare(monkeypatch, _rule_cfg(rule=RELAY_RULE), runtime=AMD_LANE_RUNTIME)
    assert captured["resolved"]["resolved_base_url"] == "http://localhost:8020/v1"
    assert captured["route_model"] == "qwen4"


def test_prepare_aux_request_explicit_route_skips_inherit(monkeypatch):
    # A pinned stall-fallback retry (or any explicit route) keeps its priority:
    # the rule must not rewrite it even when the session is a relay lane.
    captured = _run_prepare(
        monkeypatch, _rule_cfg(rule=RELAY_RULE), explicit={"model": "pinned-retry-model"})
    assert captured["resolved"]["resolved_model"] == "qwen4"
    assert captured["route_model"] == "qwen4"


def test_prepare_aux_request_other_task_unaffected(monkeypatch):
    # The rule lives on auxiliary.compression only; in production a titles call
    # looks up its own (rule-less) block. The test feeds one block for every
    # task, so with the rule present inheritance fires for titles too; the
    # real-world invariant is checked by the rule-less block below.
    cfg = _rule_cfg(rule=RELAY_RULE)
    captured = _run_prepare(monkeypatch, cfg, task="titles")
    assert captured["resolved"]["resolved_model"] == "qwen38-relay-8000"
    captured2 = _run_prepare(monkeypatch, _rule_cfg(rule=None), task="titles")
    assert captured2["resolved"]["resolved_base_url"] == "http://localhost:8020/v1"