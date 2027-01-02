"""User-defined ask rules (``approvals.ask``): the tier between ``deny`` and the allowlist.

A match prompts instead of blocking, keeps prompting under the yolo / mode=off bypass, and fails
closed where nobody can answer. Inspired by Claude Cowork's "Restrict to Ask" tool policy, which
keeps prompting inside "Skip all approvals" mode.
"""

import pytest

from approval import context as approval_context
from approval import gate as mod


@pytest.fixture
def approvals_config(monkeypatch):
    state = {"config": {"mode": "manual", "ask": []}}

    def set_config(**cfg):
        state["config"] = {"mode": "manual", **cfg}

    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: state["config"])
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", False)
    for var in ("HERMES_YOLO_MODE", "HERMES_GATEWAY_SESSION", "HERMES_CRON_SESSION",
                "HERMES_INTERACTIVE", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(var, raising=False)
    return set_config


def test_ask_rule_prompts_through_every_bypass_and_persists_per_rule(approvals_config, monkeypatch):
    """mode=off + process yolo + a permanent-allowlist hit: a matching command still reaches the
    human prompt (and only that command does); a session grant on one rule covers that rule alone."""
    approvals_config(mode="off", ask=["ssh *"])
    monkeypatch.setattr(mod, "_YOLO_MODE_FROZEN", True)
    monkeypatch.setattr(mod, "_command_matches_permanent_allowlist", lambda command: True)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    prompts, answer = [], {"choice": "deny"}

    def human(command, description, **kwargs):
        prompts.append((command, description))
        return answer["choice"]

    denied = mod.check_all_command_guards("ssh prod uptime", "local", approval_callback=human)
    assert denied["approved"] is False and denied["pattern_key"] == "ask_rule:ssh *"
    assert prompts == [("ssh prod uptime", "matches your approvals.ask rule 'ssh *'")]

    # Non-matching commands keep the bypass the user asked for — even dangerous ones.
    assert mod.check_all_command_guards("rm -rf build/", "local", approval_callback=human)["approved"] is True
    assert len(prompts) == 1

    answer["choice"] = "session"
    assert mod.check_all_command_guards("ssh prod uptime", "local", approval_callback=human)["approved"] is True
    assert mod.check_all_command_guards("ssh prod reboot", "local", approval_callback=human)["approved"] is True
    assert len(prompts) == 2  # the per-rule grant covers the second ssh without a new prompt
    mod.clear_session(mod.get_current_session_key())


def test_saved_answer_for_one_rule_never_covers_another_in_the_same_command(approvals_config, monkeypatch):
    approvals_config(mode="off", ask=["ssh *", "scp *"])
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    mod.approve_session(mod.get_current_session_key(), "ask_rule:ssh *")
    prompts = []

    def human(command, description, **kwargs):
        prompts.append(description)
        return "deny"

    try:
        result = mod.check_all_command_guards("ssh a uptime && scp f b:", "local", approval_callback=human)
    finally:
        mod.clear_session(mod.get_current_session_key())
    assert result["approved"] is False and prompts == ["matches your approvals.ask rule 'scp *'"]


def test_a_saved_ask_answer_never_covers_a_disk_wipe_in_the_same_command(approvals_config, monkeypatch):
    """An ask rule may waive nothing that is asked every time: under mode=off a wipe is still named and asked once."""
    approvals_config(mode="off", ask=["ssh *"])
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    session = mod.get_current_session_key()
    mod.approve_session(session, "ask_rule:ssh *")
    prompts = []

    def human(command, description, **kwargs):
        prompts.append((description, kwargs.get("allow_session")))
        return "deny"

    try:
        result = mod.check_all_command_guards("ssh a uptime; wipefs -a /dev/sdb", "local", approval_callback=human)
    finally:
        mod.clear_session(session)
    assert result["approved"] is False and len(prompts) == 1
    assert "ask rule" not in prompts[0][0] and prompts[0][1] is False


def test_ask_rule_blocks_where_no_human_can_answer(approvals_config, monkeypatch):
    """cron_mode: approve waives the heuristic prompt, never an explicit ask rule; the same rule in
    an isolated container prompts (deny-style intent about what the agent may DO, not reach)."""
    approvals_config(ask=["ssh *"])
    monkeypatch.setattr(approval_context, "_get_cron_approval_mode", lambda: "approve")
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")

    blocked = mod.check_all_command_guards("ssh prod uptime", "local")
    assert blocked["approved"] is False and blocked.get("user_ask") is True
    assert "approvals.ask rule 'ssh *'" in blocked["message"]
    assert mod.check_all_command_guards("rm -rf build/", "local")["approved"] is True  # cron approve-mode intact

    assert mod.check_all_command_guards("ssh prod uptime", "modal").get("user_ask") is True
    assert mod.check_all_command_guards("rm -rf build/", "modal")["approved"] is True


@pytest.mark.parametrize("value, command, blocked", [
    ("git push", "git push origin main", False),  # the whole string is the rule, and it has no wildcard
    ("git push", "git push", True),
    ("ssh *", "ssh prod uptime", True),
    ("ssh *", "ls", False),
    (True, "ls", True),  # not a list of rules at all: ask, never crash or skip
])
def test_ask_written_as_a_plain_value_is_one_rule(approvals_config, value, command, blocked):
    approvals_config(mode="off", ask=value)
    result = mod.check_all_command_guards(command, "local")
    assert (result["approved"], bool(result.get("user_ask"))) == (not blocked, blocked)
    if value is True:
        assert "write them as a list" in result["message"]
