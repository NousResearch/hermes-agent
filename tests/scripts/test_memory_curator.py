"""Tests for the memory curator: what it reports and what it is allowed to write.

The curator is the P1 half of the memory policy: P4 keeps a single write from
degrading the store, P1 lets a REVIEWED plan clean up what already piled up.
The script never decides on its own what to forget -- it reports, and it applies
only a plan that passes every guard (no invented entries, no protected entry
touched, no empty store, snapshot first).
"""

import json
from pathlib import Path

import pytest

from scripts.memory_curator import (
    Policy,
    analyze,
    apply_plan,
    read_entries,
    validate_plan,
    write_entries,
)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    """An isolated HERMES_HOME with a memories dir, as the curator resolves it per call."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "memories").mkdir()
    return tmp_path


def _store(home: Path, entries: list[str], name: str = "MEMORY.md") -> Path:
    path = home / "memories" / name
    path.write_text("\n§\n".join(entries), encoding="utf-8")
    return path


def _policy(**over) -> Policy:
    base = dict(max_entry_chars=200, min_entry_chars=15, protected_patterns=("never delete",))
    base.update(over)
    return Policy(**base)


class TestAnalyze:
    def test_exact_duplicate_is_flagged_and_the_first_is_kept(self):
        entries = ["a durable fact worth keeping", "A Durable Fact Worth Keeping", "another fact"]
        report = analyze(entries, _policy())
        assert report["duplicates"] == [1]
        assert report["duplicate_of"][1] == 0

    def test_trivial_entry_is_flagged(self):
        entries = ["ok", "a durable fact worth keeping"]
        report = analyze(entries, _policy())
        assert report["trivial"] == [0]

    def test_protected_entry_is_flagged(self):
        entries = ["never delete the skill archive", "a durable fact worth keeping"]
        report = analyze(entries, _policy())
        assert report["protected"] == [0]

    def test_near_duplicate_pair_is_flagged(self):
        entries = [
            "the user prefers brief responses in spanish",
            "the user prefers brief responses in spanish language",
        ]
        report = analyze(entries, _policy())
        assert report["near_duplicates"], "a high-overlap pair must be reported"


class TestValidatePlan:
    def test_remove_of_an_existing_entry_is_accepted(self):
        entries = ["a durable fact worth keeping", "another durable fact"]
        new, error = validate_plan(
            {"target": "memory", "operations": [{"action": "remove", "old_text": entries[1]}]},
            entries, _policy(), limit=1000)
        assert error is None
        assert new == [entries[0]]

    def test_add_operation_is_refused(self):
        entries = ["a durable fact worth keeping"]
        new, error = validate_plan(
            {"target": "memory", "operations": [{"action": "add", "content": "invented fact"}]},
            entries, _policy(), limit=1000)
        assert new is None
        assert "may not" in error.lower()

    def test_replace_that_introduces_new_text_is_refused(self):
        entries = ["the user prefers brief responses"]
        new, error = validate_plan(
            {"target": "memory", "operations": [
                {"action": "replace", "old_text": entries[0], "content": "the user prefers long responses"}]},
            entries, _policy(), limit=1000)
        assert new is None
        assert "not present" in error.lower()

    def test_replace_that_only_rewords_the_entry_is_accepted(self):
        entries = ["the user prefers brief responses"]
        new, error = validate_plan(
            {"target": "memory", "operations": [
                {"action": "replace", "old_text": entries[0], "content": "brief responses for the user"}]},
            entries, _policy(), limit=1000)
        assert error is None
        assert new == ["brief responses for the user"]

    def test_protected_entry_may_not_be_touched(self):
        entries = ["never delete the skill archive"]
        new, error = validate_plan(
            {"target": "memory", "operations": [{"action": "remove", "old_text": entries[0]}]},
            entries, _policy(), limit=1000)
        assert new is None
        assert "protected" in error.lower()

    def test_old_text_that_is_not_an_exact_entry_is_refused(self):
        entries = ["a durable fact worth keeping"]
        new, error = validate_plan(
            {"target": "memory", "operations": [{"action": "remove", "old_text": "a durable fact"}]},
            entries, _policy(), limit=1000)
        assert new is None
        assert "exact" in error.lower()

    def test_emptying_the_store_is_refused(self):
        entries = ["a durable fact worth keeping"]
        new, error = validate_plan(
            {"target": "memory", "operations": [{"action": "remove", "old_text": entries[0]}]},
            entries, _policy(), limit=1000)
        assert new is None
        assert "empty" in error.lower()

    def test_two_operations_on_the_same_entry_are_refused(self):
        entries = ["a durable fact worth keeping", "another durable fact"]
        new, error = validate_plan(
            {"target": "memory", "operations": [
                {"action": "remove", "old_text": entries[0]},
                {"action": "replace", "old_text": entries[0], "content": "something else entirely"}]},
            entries, _policy(), limit=1000)
        assert new is None
        assert "same entry" in error.lower()


class TestApplyPlan:
    def test_dry_run_leaves_the_file_untouched(self, home):
        path = _store(home, ["a durable fact worth keeping", "another durable fact"])
        plan = home / "plan.json"
        plan.write_text(json.dumps({"target": "memory", "operations": [
            {"action": "remove", "old_text": "another durable fact"}]}), encoding="utf-8")
        ok, message = apply_plan(plan, home, _policy(), yes=False)
        assert ok is False
        assert "dry-run" in message.lower()
        assert read_entries(path) == ["a durable fact worth keeping", "another durable fact"]

    def test_apply_removes_the_entry_and_writes_a_snapshot(self, home):
        path = _store(home, ["a durable fact worth keeping", "another durable fact"])
        plan = home / "plan.json"
        plan.write_text(json.dumps({"target": "memory", "operations": [
            {"action": "remove", "old_text": "another durable fact"}]}), encoding="utf-8")
        ok, message = apply_plan(plan, home, _policy(), yes=True)
        assert ok is True, message
        assert read_entries(path) == ["a durable fact worth keeping"]
        snapshots = list((home / "memories" / ".snapshots").glob("MEMORY.md-*.md"))
        assert len(snapshots) == 1
        assert "another durable fact" in snapshots[0].read_text(encoding="utf-8")

    def test_apply_refuses_an_invalid_plan_and_writes_nothing(self, home):
        path = _store(home, ["a durable fact worth keeping"])
        plan = home / "plan.json"
        plan.write_text(json.dumps({"target": "memory", "operations": [
            {"action": "add", "content": "invented fact"}]}), encoding="utf-8")
        ok, _message = apply_plan(plan, home, _policy(), yes=True)
        assert ok is False
        assert read_entries(path) == ["a durable fact worth keeping"]
        assert not (home / "memories" / ".snapshots").exists()

    def test_written_file_round_trips_through_the_store(self, home):
        """The curator must write the exact format the memory store reads back."""
        entries = ["a durable fact worth keeping", "another durable fact"]
        path = _store(home, entries)
        write_entries(path, entries[:1])
        from tools.memory_tool import MemoryStore
        store = MemoryStore(memory_char_limit=1000)
        store.load_from_disk()
        assert store.memory_entries == entries[:1]


class TestUsageCeiling:
    """The P1 spec: a write is only accepted when it leaves the store under 80% of its limit."""

    def test_apply_refuses_a_plan_that_would_leave_the_store_above_the_ceiling(self, home):
        entries = ["the user prefers brief responses in spanish", "the user works on neurodiag-desktop"]
        _store(home, entries)
        plan = home / "plan.json"
        plan.write_text(json.dumps({"target": "memory", "operations": [
            {"action": "remove", "old_text": entries[1]}]}), encoding="utf-8")
        written, message = apply_plan(plan, home, _policy(memory_char_limit=50), yes=True, max_usage=80)
        assert not written
        assert "80%" in message
        assert not (home / "memories" / ".snapshots").exists()

    def test_apply_writes_when_the_result_falls_under_the_ceiling(self, home):
        entries = ["the user prefers brief responses in spanish", "the user works on neurodiag-desktop"]
        path = _store(home, entries)
        plan = home / "plan.json"
        plan.write_text(json.dumps({"target": "memory", "operations": [
            {"action": "remove", "old_text": entries[1]}]}), encoding="utf-8")
        written, _message = apply_plan(plan, home, _policy(memory_char_limit=200), yes=True, max_usage=80)
        assert written
        assert read_entries(path) == [entries[0]]
