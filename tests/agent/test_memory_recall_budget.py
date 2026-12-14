"""``memory.recall_budget_chars``: one optional per-turn budget over the combined recall block."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given, strategies as st

from agent.memory_context import budget_recall
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from hermes_cli.config import atomic_config_write

HISTORICAL = "- (2024-03-02, notes/moves.md) Address history: " + "lived at 12 Old Mill Lane, boxes, permits. " * 40
CORRECTION = "- (2026-12-10, chat) Correction: current address is 48 Harbour Road."
LEASE = "- (2023-07-19, notes/moves.md) Lease paperwork: " + "deposit receipts, meter readings. " * 40


class _Recall(MemoryProvider):
    name = "recall"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        pass

    def get_tool_schemas(self):
        return []

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        return "## Recalled notes\n" + "\n".join([HISTORICAL, CORRECTION, LEASE])


def _recall_in(home: Path, monkeypatch, memory: dict, spill_dir: Path, session: str) -> str:
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    atomic_config_write(home / "config.yaml", {"memory": memory, "hooks": {"output_spill": {"directory": str(spill_dir)}}})
    manager = MemoryManager()
    manager.add_provider(_Recall())
    return manager.prefetch_all("where do I live now?", session_id=session)


@pytest.mark.parametrize("spill_writable", [True, False])
def test_short_correction_survives_budget_and_held_back_hits_stay_in_their_scope(tmp_path, monkeypatch, spill_writable):
    off = _recall_in(tmp_path / "off", monkeypatch, {}, tmp_path / "off-spill", "s-off")
    assert off == _Recall().prefetch("")  # no key: opaque provider output passes through untouched

    spill_a = tmp_path / "a-spill"
    if not spill_writable:
        spill_a.write_text("a file, not a directory", encoding="utf-8")
    got = _recall_in(tmp_path / "a", monkeypatch, {"recall_budget_chars": 600}, spill_a, "session-a")

    body, _, note = got.rpartition("\n\n")
    assert CORRECTION in body and HISTORICAL not in body and LEASE not in body
    assert len(body) <= 600
    assert "2 longer or lower-priority recalled entries" in note
    if not spill_writable:
        assert "could not be saved" in note
        return
    saved = Path(note.split("saved to ", 1)[1].split(";", 1)[0])
    assert saved.parent == spill_a / "session-a"
    assert saved.read_text(encoding="utf-8") == f"## Recalled notes\n{HISTORICAL}\n{LEASE}\n"

    # Another profile and session: its note points only at its own scope and never at session-a's file.
    other = _recall_in(tmp_path / "b", monkeypatch, {"recall_budget_chars": 600}, tmp_path / "b-spill", "session-b")
    assert str(spill_a) not in other and str(tmp_path / "b-spill" / "session-b") in other


_entry = st.text(alphabet=st.characters(categories=("L", "N", "Zs")), min_size=1, max_size=120).map(
    lambda s: s.strip() or "x")


@st.composite
def _recall_text(draw) -> str:
    lines: list[str] = []
    for _ in range(draw(st.integers(1, 12))):
        kind = draw(st.sampled_from(["bullet", "nested", "heading", "prose", "blank"]))
        text = draw(_entry)
        lines += {"bullet": [f"- {text}"], "nested": [f"- {text}", f"  {text}"], "heading": [f"## {text}"],
                  "prose": [text], "blank": [""]}[kind]
    return "\n".join(lines)


@given(text=_recall_text(), budget=st.integers(-5, 900))
def test_budget_never_exceeds_cap_cuts_an_entry_or_loses_one(text, budget):
    result = budget_recall(text, budget)
    if budget <= 0 or len(text) <= budget:
        assert result.kept == text and not result.omitted
        return
    assert len(result.kept) <= budget
    original = {ln for ln in text.split("\n") if ln.strip()}
    kept = {ln for ln in result.kept.split("\n") if ln.strip()}
    omitted = {ln for ln in result.omitted.split("\n") if ln.strip()}
    # Every line shipped or held back is an original line, whole, and none is dropped silently.
    assert kept | omitted == original
