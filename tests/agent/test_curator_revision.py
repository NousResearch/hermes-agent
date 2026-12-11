"""Regression contracts for curator rule identity, conflict review and behavior checks."""

from __future__ import annotations

import json

from agent import curator
from agent.curator_revision import record_observation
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


def _capture(lesson, session, role, quote):
    response = _reply({"observation": {"skill": "reporting", "lesson": lesson, "quote": quote}})
    return record_observation(response["final"], session, [(role, quote)])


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
    result = revise_rules(old, new_body, {}, references, plan)
    assert result is not None
    book, dispositions = result
    assert [rule.id for rule in book.rules] == ["R1", "R5", "R6", "R3", "R4"]
    assert book.rules[1].date_added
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
    for session in ("first", "second"):
        assert _capture(_NEW_RULE, session, "user", _NEW_RULE)

    revised = _TRIGGER + "\n\n" + _NEW_RULE
    gates = []

    def model(prompt, *, read_only):
        assert read_only
        instruction, raw = prompt.split("\n\n", 1)
        data = json.loads(raw)
        if instruction.startswith("Validate evidence for proposed skill rules"):
            return _reply({"rules": [
                {"id": rule_id, "prior_rules": [], "observations": [o["id"] for o in data["observations"]]}
                for rule_id in data["proposed_rules"]
            ]})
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


def test_curator_preserves_provisional_evidence_and_protects_user_rules(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(curator, "_load_config", dict)
    skill = tmp_path / "skills" / "reporting" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    original = _PREFIX + _TRIGGER + "\n\n" + _OLD_RULE + "\n"
    skill.write_text(original, encoding="utf-8")
    (skill.parent / "evals.json").write_text(json.dumps({"cases": _CASES}), encoding="utf-8")
    skill_usage.mark_agent_created("reporting")
    inbox = tmp_path / ".curator_revisions" / "inbox.json"
    proposal = ""
    checks = []

    def model(prompt, *, read_only):
        assert read_only
        instruction, raw = prompt.split("\n\n", 1)
        data = json.loads(raw)
        if instruction.startswith("Validate evidence"):
            checks.append("evidence")
            observations = data["observations"]
            direct = [row for row in observations if row["user_stated"] and row["lesson"] == proposal]
            select = direct if len(direct) >= 2 else observations
            return _reply({"rules": [
                {"id": key, "prior_rules": [], "observations": [row["id"] for row in select]}
                for key in data["proposed_rules"]
            ]})
        if instruction.startswith("Check the proposed skill"):
            return _reply({"checked_files": ["SKILL.md"], "conflicts": []})
        if instruction.startswith("Run simulated skill regression"):
            return _reply({"answers": {"local": True, "near-miss": False, "counts": "A"}})
        if not proposal:
            return _reply({"no_change": True})
        existing = next(key for key, text in data["body_rules"].items() if text != _TRIGGER)
        return _reply({
            "body": _TRIGGER + "\n\n" + proposal, "references": {},
            "dispositions": [
                {"id": "R1", "action": "kept", "target": 1, "reason": "Preserve scope."},
                {"id": existing, "action": "superseded", "target": 2, "reason": "Update how counts are verified."},
            ],
        })

    monkeypatch.setattr(curator, "_run_llm_review", model)
    assert _capture(_NEW_RULE, "session-one", "user", _NEW_RULE)
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert len(json.loads(inbox.read_text(encoding="utf-8"))["observations"]) == 1

    proposal = _NEW_RULE
    assert _capture("Compare report totals with the original source.", "session-one", "tool",
                    "Count verification matched the original source.")
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert skill.read_text(encoding="utf-8") == original
    assert "needs a second supporting session" in curator.load_state()["last_run_summary"]
    assert len(json.loads(inbox.read_text(encoding="utf-8"))["observations"]) == 2

    assert _capture(_NEW_RULE, "session-two", "user", _NEW_RULE)
    curator.run_curator_review(synchronous=True, consolidate=False)
    accepted = _PREFIX + _TRIGGER + "\n\n" + _NEW_RULE + "\n"
    assert skill.read_text(encoding="utf-8") == accepted
    (unused,) = json.loads(inbox.read_text(encoding="utf-8"))["observations"]
    assert unused["evidence_role"] == "tool"
    (index_path,) = (inbox.parent / "rules").glob("*.json")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    (rule,) = [row for row in index["previous"]["active"] if row["provenance"] == "user-stated"]
    assert rule["confidence"] == "confirmed"
    assert rule["source_session"] == "session-one"
    assert rule["supporting_sessions"] == ["session-one", "session-two"]

    proposal = "Use the preliminary counts without checking."
    for session in ("session-three", "session-four"):
        assert _capture(proposal, session, "tool", "Preliminary counts were available for reporting.")
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert skill.read_text(encoding="utf-8") == accepted
    assert "user-stated rule requires explicit revision" in curator.load_state()["last_run_summary"]
    assert checks == ["evidence", "evidence"]
