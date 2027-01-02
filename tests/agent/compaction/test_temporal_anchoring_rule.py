"""Tests for the temporal-anchoring rule in ``agent.compaction.summary``.

The compaction summary prompt must not pass the compaction date off as the date
of the events it summarizes: an action is dated only from dated evidence that
already exists in the turns (turn text or a named date field of a tool output),
and an action with no dated evidence stays undated.
"""

from __future__ import annotations

from agent.compaction import summary as summary_mod
from agent.compaction.summary import SummaryGenerationMixin


def _rule(monkeypatch, today: str) -> str:
    monkeypatch.setattr(summary_mod, "_today_for_prompt", lambda: today)
    return SummaryGenerationMixin._temporal_anchoring_rule()


def test_date_is_declared_as_the_compaction_date_not_the_event_date(monkeypatch):
    text = _rule(monkeypatch, "2027-01-02")
    assert "This compaction ran on 2027-01-02" in text
    assert "NOT the date of the events" in text


def test_rule_never_exemplifies_stamping_the_compaction_date_onto_an_action(monkeypatch):
    text = _rule(monkeypatch, "2027-01-02")
    assert "The current date is" not in text
    assert "proposal email to John on 2027-01-02" not in text
    assert "Never copy this" in text


def test_dates_may_come_from_turn_text_or_named_tool_output_fields(monkeypatch):
    text = _rule(monkeypatch, "2027-01-02")
    assert "turns' own text OR from named date fields of tool outputs" in text
    assert "when=" in text and "as_of" in text
    assert "dates the OPERATION" in text


def test_relative_dates_stay_relative_and_undated_actions_stay_undated(monkeypatch):
    text = _rule(monkeypatch, "2027-01-02")
    assert "keep it relative WITH its anchor" in text
    assert "write the action undated" in text


def test_rule_is_empty_when_the_clock_is_unknown(monkeypatch):
    assert _rule(monkeypatch, "") == ""
