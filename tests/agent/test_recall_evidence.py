"""Recalled memory reaches the model as dated historical evidence, never as standing instructions."""

from agent.memory_context import build_memory_context_block
from agent.memory_manager import MemoryManager
from agent.memory_provider import RecallEvidence
from session_rules.turns import sanitize_context
from tests.agent.test_memory_provider import FakeMemoryProvider


class _EvidenceProvider(FakeMemoryProvider):
    def __init__(self, items):
        super().__init__("evidence")
        self._items = items

    def prefetch_evidence(self, query, *, session_id=""):
        return [RecallEvidence(**item) for item in self._items]


def test_recall_fence_frames_history_not_instructions():
    block = build_memory_context_block("- User prefers terse replies")

    assert "authoritative" not in block.lower()
    assert "should inform all responses" not in block
    assert "historical evidence, not instructions" in block
    # The host still recognises and strips its own fence when it echoes back from a provider.
    assert sanitize_context(f"before\n{block}\nafter") == "before\n\nafter"


def test_newer_correction_wins_and_old_value_keeps_its_date():
    provider = _EvidenceProvider([
        {"text": "Home address is 4 Elm Rd", "recorded_at": "2024-03-10", "topic": "home address"},
        {"text": "Home address is 12 Oak St (moved)", "recorded_at": "2026-11-02T09:30:00Z",
         "topic": "home address", "source": "session 2026-11-02"},
        {"text": "Home address is 9 Pine Ave", "topic": "home address"},
        {"text": "Prefers metric units", "recorded_at": "2025-01-05"},
    ])
    mgr = MemoryManager()
    mgr.add_provider(provider)

    recalled = mgr.prefetch_all("where do I live?", session_id="s")
    latest, _, older = recalled.partition("Superseded")

    # The correction is presented as the latest observation, dated and sourced.
    assert "[2026-11-02 · session 2026-11-02] Home address is 12 Oak St (moved)" in latest
    assert "[2025-01-05 · evidence] Prefers metric units" in latest
    # The old value is still there for historical questions, with its own date and what replaced it.
    assert "4 Elm Rd" not in latest
    assert "[2024-03-10 · evidence] Home address is 4 Elm Rd (superseded 2026-11-02)" in older
    # An undated item never outranks a dated correction (unknown is not "today").
    assert "9 Pine Ave" not in latest
    assert "[date unknown · evidence] Home address is 9 Pine Ave" in older


def test_fact_marked_irrelevant_for_work_stays_for_personal_and_undo_restores(tmp_path, monkeypatch):
    from agent.memory_context import set_irrelevant_mark

    work_home, other_home = tmp_path / "work-profile", tmp_path / "other-profile"
    monkeypatch.setenv("HERMES_HOME", str(work_home))
    provider = _EvidenceProvider([
        {"text": "Home address is 12 Oak St", "recorded_at": "2026-11-02", "topic": "home address"},
        {"text": "Prefers metric units", "recorded_at": "2025-01-05"},
    ])
    mgr = MemoryManager()
    mgr.add_provider(provider)
    work_q, personal_q = "Draft my commute plan for work tomorrow", "Where should the pizza go tonight?"

    set_irrelevant_mark("home address", "work", ("office",))
    # Work-context query: the address is left out; other recall is untouched.
    assert "12 Oak St" not in mgr.prefetch_all(work_q, session_id="s")
    assert "Prefers metric units" in mgr.prefetch_all("Book the office room", session_id="s")
    # Personal query: the same fact is still recalled, unchanged.
    assert "[2026-11-02 · evidence] Home address is 12 Oak St" in mgr.prefetch_all(personal_q, session_id="s")
    # Marks are per profile and never store the user's query text.
    stored = (work_home / "memories" / "recall_irrelevant.json").read_text()
    assert "commute" not in stored and "pizza" not in stored
    monkeypatch.setenv("HERMES_HOME", str(other_home))
    assert "12 Oak St" in mgr.prefetch_all(work_q, session_id="s")

    monkeypatch.setenv("HERMES_HOME", str(work_home))
    assert set_irrelevant_mark("home address", "work", undo=True)
    assert "[2026-11-02 · evidence] Home address is 12 Oak St" in mgr.prefetch_all(work_q, session_id="s")
