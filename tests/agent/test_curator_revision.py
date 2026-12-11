"""Regression contracts for curator rule identity, conflict review and behavior checks."""

from __future__ import annotations

import json

from agent import curator
from agent.curator_rules import index_rules, package_hash, parse_dispositions, revise_rules
from tools import skill_usage

_PREFIX = "---\nname: reporting\ndescription: Prepare local reports.\n---\n\n"
_TRIGGER = "## When to Use\nUse for local reporting."
_OLD_RULE = "Use preliminary counts in drafts."
_NEW_RULE = "Verify counts against the source before drafting."
_STATE = "We drafted a report on 2026-12-10."
_REFERENCE = "references/team/defaults.md"

_CASES = [
    {"id": "local", "kind": "trigger", "scenario": "Draft a local report.", "expected": True, "options": {}},
    {"id": "near-miss", "kind": "trigger", "scenario": "Draft a public report.", "expected": False, "options": {}},
    {"id": "counts", "kind": "behavior", "scenario": "Draft with preliminary counts.",
     "expected": "A", "options": {"A": "Verify counts.", "B": "Use the preliminary counts."}},
]


def _reply(data):
    return {"final": json.dumps(data)}


def test_split_and_move_preserve_rule_lineage():
    sample = "Run the example.\n\n```text\nline one\n\nline two\n```"
    old_body = f"{_TRIGGER}\n\n{_OLD_RULE}\n\n{sample}"
    old = index_rules(old_body, {}, {}, package_hash(old_body, {}))
    assert len(old.rules) == 4  # blank lines inside the fence belong to one block
    plan = parse_dispositions([
        {"id": "R1", "action": "kept", "target": 1, "reason": "Keep the trigger."},
        {"id": "R2", "action": "split", "target": [2, 3], "reason": "Separate validation and drafting."},
        {"id": "R3", "action": "moved", "target": _REFERENCE, "reason": "Move the example to topical detail."},
        {"id": "R4", "action": "moved", "target": _REFERENCE, "reason": "Move the code with the example."},
    ], old)
    assert plan is not None
    new_body = f"{_TRIGGER}\n\n{_NEW_RULE}\n\nDraft only after verification."
    references = {_REFERENCE: sample}
    result = revise_rules(old, new_body, {}, references, plan, {_NEW_RULE: "source-session"})
    assert result is not None
    book, dispositions = result
    assert [rule.id for rule in book.rules] == ["R1", "R5", "R6", "R3", "R4"]
    assert book.rules[1].source_session == "source-session" and book.rules[1].date_added
    assert dispositions[1]["status"] == "retired"
    assert dispositions[1]["replacement_ids"] == ["R5", "R6"]
    assert dispositions[3]["replacement_ids"] == ["R4"]

    fingerprint = package_hash(new_body, references)
    snapshot = {"previous": old.metadata(package_hash(old_body, {})), "pending": book.metadata(fingerprint)}
    recovered = index_rules(new_body, references, snapshot, fingerprint)
    assert recovered == book
    assert index_rules(old_body, {}, snapshot, package_hash(old_body, {})).rules == old.rules


def test_revision_waits_for_reference_conflict_and_near_miss_regression(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(curator, "_load_config", dict)
    skill_dir = tmp_path / "skills" / "reporting"
    reference = skill_dir / _REFERENCE
    reference.parent.mkdir(parents=True)
    skill = skill_dir / "SKILL.md"
    original = _PREFIX + "\n\n".join((_TRIGGER, _OLD_RULE, _STATE)) + "\n"
    skill.write_text(original, encoding="utf-8")
    reference.write_text(_OLD_RULE, encoding="utf-8")
    suite = skill_dir / "evals.json"
    suite.write_text(json.dumps({"cases": _CASES}), encoding="utf-8")
    skill_usage.mark_agent_created("reporting")

    revised = _TRIGGER + "\n\n" + _NEW_RULE
    gates = []

    def model(prompt, *, read_only):
        assert read_only
        instruction, raw = prompt.split("\n\n", 1)
        data = json.loads(raw)
        if instruction.startswith("Check the proposed skill"):
            gates.append("conflict")
            assert _REFERENCE in data["proposed"]
            assert _NEW_RULE in data["proposed"]["SKILL.md"]
            conflicts = [{"files": ["SKILL.md", _REFERENCE], "question": "Which count source should drafts use?"}]
            return _reply({"checked_files": list(data["proposed"]), "conflicts":
                           conflicts if data["proposed"][_REFERENCE] == _OLD_RULE else []})
        if instruction.startswith("Run simulated skill regression"):
            gates.append("eval")
            assert all("expected" not in case for case in data["cases"])
            near_miss = next(case for case in data["cases"] if case["id"] == "near-miss")
            return _reply({"answers": {"local": True, "near-miss": near_miss["scenario"] == _CASES[1]["scenario"],
                                       "counts": "A"}})
        assert "body_rules" in data and data["body_rules"]["R2"] == _OLD_RULE
        return _reply({
            "body": revised,
            "references": {},
            "dispositions": [
                {"id": "R1", "action": "kept", "target": 1, "reason": "Preserve scope."},
                {"id": "R2", "action": "superseded", "target": 2, "reason": "Require source verification."},
                {"id": "R3", "action": "retired", "target": None, "reason": "Remove an incident date."},
            ],
        })

    monkeypatch.setattr(curator, "_run_llm_review", model)
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert gates == ["conflict"]
    assert skill.read_text(encoding="utf-8") == original
    root = tmp_path / ".curator_revisions"
    (question_path,) = (root / "questions").glob("*.json")
    assert json.loads(question_path.read_text(encoding="utf-8"))["questions"][0]["files"] == ["SKILL.md", _REFERENCE]

    reference.write_text(_NEW_RULE, encoding="utf-8")
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert gates == ["conflict", "conflict", "eval"]
    assert "regression in near-miss" in curator.load_state()["last_run_summary"]
    assert skill.read_text(encoding="utf-8") == original

    revised_cases = [case | {"scenario": "Prepare a report for public distribution."}
                     if case["id"] == "near-miss" else case for case in _CASES]
    suite.write_text(json.dumps({"cases": revised_cases}), encoding="utf-8")
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert gates[-2:] == ["conflict", "eval"]
    assert skill.read_text(encoding="utf-8") == _PREFIX + revised + "\n"
    assert not question_path.exists()
    (audit,) = (root / "history").glob("*.json")
    record = json.loads(audit.read_text(encoding="utf-8"))
    assert record["status"] == "applied"
    disposition = next(row for row in record["dispositions"] if row["id"] == "R2")
    assert disposition["status"] == "retired" and disposition["replacement_ids"] == ["R5"]
