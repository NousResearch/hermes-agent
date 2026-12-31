"""Fail-closed toolset_rbac policy load (H2): a broken config denies + WARNs, never gates off."""

import json
import logging
from types import SimpleNamespace

from gateway.toolset_access import AccessSubject


def _boom(*args, **kwargs):
    raise RuntimeError("config load failed")


def _warnings(caplog, logger_name):
    return [r for r in caplog.records if r.levelno == logging.WARNING and r.name == logger_name]


def test_calls_load_policy_denies_on_error(monkeypatch, caplog):
    from tools import calls
    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    with caplog.at_level(logging.WARNING, logger="tools.calls"):
        policy = calls._load_rbac_policy()
    assert policy is not None
    owner = AccessSubject("local", "local:owner", True, "os-process")
    assert calls._rbac_refusal("web_search", owner, policy) is not None
    assert _warnings(caplog, "tools.calls")


def test_handle_function_call_denies_when_policy_load_fails(monkeypatch, caplog):
    from tools.calls import handle_function_call
    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    with caplog.at_level(logging.WARNING, logger="tools.calls"):
        raw = handle_function_call("web_search", {"query": "x"})
    assert "not permitted" in json.loads(raw)["error"]
    assert _warnings(caplog, "tools.calls")


def test_memory_tool_denies_when_policy_load_fails(monkeypatch, caplog):
    from tools.memory_tool import memory_tool
    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    with caplog.at_level(logging.WARNING):
        raw = memory_tool(action="add", content="x", target="memory", store=object())
    assert "restricted to the owner" in json.loads(raw)["error"]


def test_cron_scheduler_policy_fail_closed(monkeypatch, caplog):
    from cron.scheduler import _cron_rbac_policy
    monkeypatch.setattr("gateway.toolset_access.load_policy_from_config", _boom)
    with caplog.at_level(logging.WARNING, logger="cron.scheduler"):
        policy = _cron_rbac_policy({"toolset_rbac": {"subject_roles": {}}})
    assert policy is not None
    assert _warnings(caplog, "cron.scheduler")


def test_cronjob_gate_fail_closed(monkeypatch, caplog):
    from tools.cronjob_tools import _cron_rbac_gate
    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    with caplog.at_level(logging.WARNING, logger="tools.cronjob_tools"):
        policy, _actor, refusal = _cron_rbac_gate(None)
    assert policy is not None and refusal is not None
    assert _warnings(caplog, "tools.cronjob_tools")


def test_cron_fire_run_now_fail_closed(monkeypatch, caplog):
    from gateway.cron_fire import _run_now_rbac_refusal
    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    with caplog.at_level(logging.WARNING, logger="gateway.cron_fire"):
        # D4: the run-now gate also takes the control-socket peer to resolve the acting subject (Req 17).
        refusal = _run_now_rbac_refusal("job-1", None, None)
    assert refusal is not None
    assert _warnings(caplog, "gateway.cron_fire")


def test_auto_resume_fail_closed(monkeypatch, caplog):
    from gateway.run_auto_resume import _auto_resume_rbac
    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    with caplog.at_level(logging.WARNING, logger="gateway.run_auto_resume"):
        policy, subject, _cap = _auto_resume_rbac({}, {})
    assert policy is not None and subject is None
    assert _warnings(caplog, "gateway.run_auto_resume")


def test_web_server_cron_policy_fail_closed(monkeypatch, caplog):
    from hermes_cli import web_server_cron
    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    with caplog.at_level(logging.WARNING, logger="hermes_cli.web_server"):
        policy = web_server_cron._cron_rbac_policy_for_profile(None)
    assert policy is not None
    assert _warnings(caplog, "hermes_cli.web_server")


def test_bind_source_agent_rbac_fail_closed(monkeypatch, caplog):
    from gateway.toolset_access import bind_source_agent_rbac
    monkeypatch.setattr("hermes_cli.config.load_config", _boom)
    agent = SimpleNamespace()
    with caplog.at_level(logging.WARNING, logger="gateway.toolset_access"):
        bind_source_agent_rbac(SimpleNamespace(), agent, None)
    assert getattr(agent, "_toolset_policy", None) is not None
    assert agent._rbac_subject is None
    assert _warnings(caplog, "gateway.toolset_access")
