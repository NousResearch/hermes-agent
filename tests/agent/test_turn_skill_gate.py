"""Invariant: the skills.required_load turn gate blocks/flags a trading answer
whose skill is not loaded (L6 tool discipline, code-gated).

Proven red on base: ``agent.turn_skill_gate`` does not exist before the fix.
"""
from __future__ import annotations

import pytest

from agent.turn_skill_gate import (
    SkillLoadGateVerdict,
    evaluate_skill_load_gate,
    loaded_skill_names,
    run_skill_load_gate,
)

_RULE = {"match": r"(?i)\b(trade|trading|bybit|freqtrade)\b", "skill": "trading-ops", "action": "block"}


def _skill_view_message(name: str) -> dict:
    return {
        "role": "assistant",
        "tool_calls": [{"id": "tc1", "function": {"name": "skill_view", "arguments": f'{{"name": "{name}"}}'}}],
    }


def test_unloaded_skill_on_matching_turn_blocks():
    verdict = evaluate_skill_load_gate("what's my bybit position?", [], [_RULE])
    assert verdict is not None and verdict.action == "block"
    assert verdict.skill == "trading-ops"
    assert "trading-ops" in verdict.message


def test_loaded_skill_via_skill_view_passes():
    verdict = evaluate_skill_load_gate(
        "what's my bybit position?", [_skill_view_message("trading-ops")], [_RULE])
    assert verdict is None


def test_auto_load_counts_as_loaded():
    verdict = evaluate_skill_load_gate("trading pnl today", [], [_RULE], auto_load=["trading-ops"])
    assert verdict is None


def test_non_matching_turn_passes():
    assert evaluate_skill_load_gate("write me a haiku about orchards", [], [_RULE]) is None


def test_flag_action_yields_flag_verdict():
    rule = {"match": r"trading", "skill": "trading-ops", "action": "flag"}
    verdict = evaluate_skill_load_gate("trading question", [], [rule])
    assert verdict is not None and verdict.action == "flag"


def test_default_action_is_flag():
    rule = {"match": r"trading", "skill": "trading-ops"}
    verdict = evaluate_skill_load_gate("trading question", [], [rule])
    assert verdict is not None and verdict.action == "flag"


def test_malformed_rules_are_skipped_not_raised():
    rules = [
        "not-a-mapping",
        {"skill": "trading-ops"},                    # no match
        {"match": r"trading"},                        # no skill
        {"match": r"(", "skill": "trading-ops"},      # invalid regex
        _RULE,
    ]
    verdict = evaluate_skill_load_gate("trading question", [], rules)
    assert verdict is not None and verdict.action == "block"


def test_empty_rules_never_fire():
    assert evaluate_skill_load_gate("trading question", [], []) is None
    assert evaluate_skill_load_gate("trading question", [], None) is None


def test_loaded_skill_names_unions_view_calls_and_auto_load():
    names = loaded_skill_names([_skill_view_message("trading-ops")], auto_load=["github"])
    assert names == {"trading-ops", "github"}


def test_run_skill_load_gate_fails_open_on_config_error(monkeypatch):
    import hermes_cli.config as config_mod

    def _boom():
        raise RuntimeError("config unreadable")

    monkeypatch.setattr(config_mod, "load_config_readonly", _boom)
    agent = object()
    assert run_skill_load_gate(agent, original_user_message="trading question", messages=[]) is None


def test_run_skill_load_gate_reads_config_rules(monkeypatch):
    import hermes_cli.config as config_mod

    monkeypatch.setattr(
        config_mod, "load_config_readonly",
        lambda: {"skills": {"required_load": [_RULE], "auto_load": []}},
    )
    verdict = run_skill_load_gate(object(), original_user_message="bybit pnl?", messages=[])
    assert isinstance(verdict, SkillLoadGateVerdict)
    assert verdict.action == "block"