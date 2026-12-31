"""Which ``platform`` ``transform_llm_output`` sees for a cron agent's reply (#64150).

Only an agent on ``cron`` inside a bound firing run whose targets share one chat platform sees that
platform. Every other case keeps the agent's own platform, a turn with no transform never resolves
the targets, and a delivery resolver that fails never costs the turn its reply.
"""

from types import SimpleNamespace

import pytest

from agent import turn_finalizer
from hermes_cli.config_backend import ConfigBackendUnavailable


def _seen_platform(monkeypatch, agent_platform, *, job=None, child=False, resolver=None):
    from agent.delegation_context import delegated_child_context
    from cron.execution_identity import enter_cron_execution, exit_cron_execution

    seen = []

    def invoke_hook(name, **kwargs):
        if name == "transform_llm_output":
            seen.append(kwargs["platform"])
            return ["shaped"]
        return []

    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", invoke_hook)
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda name: name == "transform_llm_output")
    if resolver is not None:
        monkeypatch.setattr("cron.plugin_api.delivery_platforms", resolver)
    agent = SimpleNamespace(session_id="s", model="m", platform=agent_platform)
    token = enter_cron_execution(job, "exec-1", {}) if job is not None else None
    try:
        if child:
            with delegated_child_context("child"):
                reply = turn_finalizer.apply_llm_output_transform(agent, "raw", turn_id="t")
        else:
            reply = turn_finalizer.apply_llm_output_transform(agent, "raw", turn_id="t")
    finally:
        exit_cron_execution(token)
    assert reply == ("shaped", True, "raw")
    return seen


_SLACK_PAIR = {"id": "j", "deliver": "slack:C1,slack:C2"}


@pytest.mark.parametrize(("agent_platform", "job", "child", "expected"), [
    ("cron", _SLACK_PAIR, False, ["slack"]),
    ("cron", {"id": "j", "deliver": "slack:C1,telegram:5"}, False, ["cron"]),
    ("cron", {"id": "j", "deliver": "local"}, False, ["cron"]),
    ("cron", None, False, ["cron"]),
    ("cron", _SLACK_PAIR, True, ["cron"]),
    ("telegram", _SLACK_PAIR, False, ["telegram"]),
], ids=["one_platform", "mixed", "delivers_nowhere", "no_firing_run", "delegated_child", "not_cron"])
def test_transform_platform(monkeypatch, agent_platform, job, child, expected):
    assert _seen_platform(monkeypatch, agent_platform, job=job, child=child) == expected


@pytest.mark.parametrize("store", ["inbox", "room", "bot-chat"])
def test_cron_local_stores_are_not_a_chat_platform(monkeypatch, store):
    assert _seen_platform(monkeypatch, "cron", job=_SLACK_PAIR, resolver=lambda: (store,)) == ["cron"]


@pytest.mark.parametrize("error", [OSError("gateway config unreadable"), ConfigBackendUnavailable(1)],
                         ids=["error", "config_backend_down"])
def test_unresolvable_targets_keep_cron_and_the_reply(monkeypatch, error):
    def broken(*_args, **_kwargs):
        raise error

    assert _seen_platform(monkeypatch, "cron", job=_SLACK_PAIR, resolver=broken) == ["cron"]


def test_no_transform_never_resolves_the_targets(monkeypatch):
    from cron.execution_identity import enter_cron_execution, exit_cron_execution

    resolver_calls = []
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda _name: False)
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda *_a, **_k: [])
    monkeypatch.setattr("cron.plugin_api.delivery_platforms", lambda: resolver_calls.append(1) or ("slack",))
    agent = SimpleNamespace(session_id="s", model="m", platform="cron")
    token = enter_cron_execution(_SLACK_PAIR, "exec-1", {})
    try:
        assert turn_finalizer.apply_llm_output_transform(agent, "raw", turn_id="t") == ("raw", False, None)
    finally:
        exit_cron_execution(token)
    assert resolver_calls == []
