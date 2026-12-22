"""Per-source turn caps for unattended runs: ``cron.max_turns`` and ``kanban.worker_max_turns``.

Both default to null (inherit ``agent.max_turns``), so chats can keep a high cap while scheduled
cron runs and dispatcher-owned Kanban workers stay bounded.
"""

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("raw, expected", [
    (None, None),
    (60, 60),
    ("60", "60"),
    ("unlimited", "unlimited"),
    ("none", "none"),
    (0, 0),          # 0 means unlimited, as for agent.max_turns
    ("", None),
    ("  ", None),
    ("sixty", None),  # unreadable: inherit, never refuse the card
    (True, None),
    ([60], None),
])
def test_worker_turn_cap_parsing(raw, expected):
    from gateway.session_kanban import kanban_worker_turn_cap

    assert kanban_worker_turn_cap({"kanban": {"worker_max_turns": raw}}) == expected


@pytest.mark.parametrize("config", [None, {}, {"kanban": None}, {"kanban": "x"}, {"kanban": {}}])
def test_worker_turn_cap_absent(config):
    from gateway.session_kanban import kanban_worker_turn_cap

    assert kanban_worker_turn_cap(config) is None


def _card():
    return SimpleNamespace(id="t_cap", assignee="worker", model_override="cap-model",
                           provider_override=None, reasoning_effort=None)


def _policy_config(**sections):
    return {"model": {"default": "cap-model"}, "agent": {"max_turns": 1024}, **sections}


def test_launch_policy_uses_worker_cap(tmp_path, monkeypatch):
    from gateway.session_kanban import kanban_launch_policy

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    policy = kanban_launch_policy(_card(), str(tmp_path), _policy_config(kanban={"worker_max_turns": 60}))
    assert policy.max_turns == 60


def test_launch_policy_inherits_agent_cap_when_unset(tmp_path, monkeypatch):
    from gateway.session_kanban import kanban_launch_policy

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert kanban_launch_policy(_card(), str(tmp_path), _policy_config()).max_turns == 1024
    bad = _policy_config(kanban={"worker_max_turns": "sixty"})
    assert kanban_launch_policy(_card(), str(tmp_path), bad).max_turns == 1024


def _cron_setup(monkeypatch, cfg):
    from cron import scheduler

    monkeypatch.setattr(scheduler, "_load_prefill_messages", lambda cfg, job_id: None)
    monkeypatch.setattr(scheduler, "_guard_job_credential_exfil", lambda job: None)
    blocked = object()
    monkeypatch.setattr(scheduler, "_preflight_or_block", lambda *a, **k: blocked)
    jc = SimpleNamespace(cfg=cfg, model="cap-model")
    return scheduler._resolve_cron_agent_setup({"id": "j"}, "j", "job", jc).max_iterations


def test_cron_max_turns_overrides_agent_cap(monkeypatch):
    assert _cron_setup(monkeypatch, {"agent": {"max_turns": 1024}, "cron": {"max_turns": 60}}) == 60


def test_cron_inherits_agent_cap_when_unset(monkeypatch):
    assert _cron_setup(monkeypatch, {"agent": {"max_turns": 1024}, "cron": {}}) == 1024
    assert _cron_setup(monkeypatch, {"agent": {"max_turns": 1024}}) == 1024
    assert _cron_setup(monkeypatch, {"agent": {"max_turns": 1024}, "cron": None}) == 1024


def test_cron_cap_unlimited_spelling(monkeypatch):
    from hermes_cli.config import TURN_LIMIT_UNLIMITED

    cfg = {"agent": {"max_turns": 60}, "cron": {"max_turns": "unlimited"}}
    assert _cron_setup(monkeypatch, cfg) == TURN_LIMIT_UNLIMITED


def test_defaults_declare_both_keys():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["cron"]["max_turns"] is None
    assert DEFAULT_CONFIG["kanban"]["worker_max_turns"] is None
