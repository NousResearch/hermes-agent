"""CLI REPL credit-notice gating: _on_notice queues, _flush_credit_notices renders.

Routine credit notices honor the per-platform show_credits toggle (resolved for
the "cli" platform key); depletion / restored / the usage-window hard stop / the
paid-spending transition always print. suppress_warning_notifications still hides
credit notices as diagnostics.
"""

import cli
from types import SimpleNamespace
from cli import HermesCLI
from agent.credits_tracker import AgentNotice


def _make_cli(config):
    inst = HermesCLI.__new__(HermesCLI)
    inst.config = config
    # The _on_notice policy wrapper reads the turn snapshot from the agent; keep the
    # test hermetic instead of falling back to the active profile's config.yaml.
    inst.agent = SimpleNamespace(_notification_config=config)
    return inst


def _flush_capturing(inst, monkeypatch):
    printed = []
    monkeypatch.setattr(cli, "_cprint", lambda text: printed.append(text))
    inst._flush_credit_notices()
    return printed


def test_routine_notice_suppressed_when_show_credits_off(monkeypatch):
    inst = _make_cli({"display": {"show_credits": False}})
    inst._on_notice(
        AgentNotice(text="• Grant spent · $5.00 top-up left", level="info", key="credits.grant_spent")
    )
    assert _flush_capturing(inst, monkeypatch) == []


def test_routine_notice_shown_by_default(monkeypatch):
    inst = _make_cli({})  # no config → default True for cli
    inst._on_notice(
        AgentNotice(text="• Grant spent · $5.00 top-up left", level="info", key="credits.grant_spent")
    )
    printed = _flush_capturing(inst, monkeypatch)
    assert len(printed) == 1 and "Grant spent" in printed[0]


def test_depletion_always_printed_even_when_off(monkeypatch):
    inst = _make_cli({"display": {"show_credits": False}})
    inst._on_notice(
        AgentNotice(text="✕ Credit access paused · run /usage for balance", level="error", key="credits.depleted")
    )
    printed = _flush_capturing(inst, monkeypatch)
    assert len(printed) == 1 and "Credit access paused" in printed[0]


def test_per_platform_cli_override_off(monkeypatch):
    inst = _make_cli({"display": {"platforms": {"cli": {"show_credits": False}}}})
    inst._on_notice(
        AgentNotice(text="⚠ Credits 90% used · $20.00 cap", level="warn", key="credits.usage")
    )
    assert _flush_capturing(inst, monkeypatch) == []


def test_non_credit_notice_never_gated(monkeypatch):
    inst = _make_cli({"display": {"show_credits": False}})
    inst._on_notice(AgentNotice(text="Memory updated", level="info", key="memory.updated"))
    printed = _flush_capturing(inst, monkeypatch)
    assert len(printed) == 1 and "Memory updated" in printed[0]


def test_window_stop_and_paid_spending_transition_always_printed_when_off(monkeypatch):
    """credits.window_limit is a hard stop and credits.window_payg is the switch to
    purchased credits: neither is a routine balance cue, so show_credits off keeps them."""
    inst = _make_cli({"display": {"show_credits": False}})
    inst._on_notice(
        AgentNotice(text="✕ You've hit your daily limit", level="error", key="credits.window_limit")
    )
    inst._on_notice(
        AgentNotice(text="• You've hit your daily limit · now using credits", level="warn",
                     key="credits.window_payg")
    )
    printed = _flush_capturing(inst, monkeypatch)
    assert len(printed) == 2
    assert "hit your daily limit" in printed[0]
    assert "now using credits" in printed[1]


def test_window_approach_heads_up_filtered_when_off(monkeypatch):
    """credits.window.<gauge id> is the routine 90% heads-up and honors show_credits."""
    inst = _make_cli({"display": {"show_credits": False}})
    inst._on_notice(
        AgentNotice(text="⚠ 90% of your daily limit used", level="warn", key="credits.window.day")
    )
    assert _flush_capturing(inst, monkeypatch) == []


def test_diagnostic_suppression_still_hides_credit_notices(monkeypatch):
    """show_credits True never bypasses display.suppress_warning_notifications: every
    credits.* notice is a diagnostic and is dropped before the flush queue."""
    inst = _make_cli({"display": {"show_credits": True, "suppress_warning_notifications": True}})
    inst._on_notice(
        AgentNotice(text="✕ Credit access paused · run /usage for balance", level="error",
                     key="credits.depleted")
    )
    inst._on_notice(
        AgentNotice(text="• Grant spent · $5.00 top-up left", level="info", key="credits.grant_spent")
    )
    assert _flush_capturing(inst, monkeypatch) == []
