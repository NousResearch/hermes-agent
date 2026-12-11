"""Regression contracts for curator rule identity, conflict review and behavior checks."""

from __future__ import annotations

import json

import pytest

from agent import curator, curator_revision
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
    rewrite_reference = False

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
        plan = {
            "body": revised,
            "references": {},
            "dispositions": [
                {"id": "R1", "action": "kept", "target": 1, "reason": "Preserve scope."},
                {"id": "R2", "action": "superseded", "target": 2, "reason": "Require source verification."},
                {"id": "R3", "action": "retired", "target": None, "reason": "Remove an incident date."},
            ],
        }
        if rewrite_reference:
            assert data["existing_references"][_REFERENCE].strip() == _OLD_RULE
            rule = data["reference_rules"][0]
            plan["references"] = {_REFERENCE: _NEW_RULE}
            plan["dispositions"].append({
                "id": rule["id"], "action": "superseded", "target": 1, "reason": "Align with verified counts.",
            })
        return _reply(plan)

    monkeypatch.setattr(curator, "_run_llm_review", model)
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert gates == ["conflict"]
    assert skill.read_text(encoding="utf-8") == original
    root = tmp_path / ".curator_revisions"
    (question_path,) = (root / "questions").glob("*.json")
    assert json.loads(question_path.read_text(encoding="utf-8"))["questions"][0]["files"] == ["SKILL.md", _REFERENCE]

    rewrite_reference = True
    reference.write_text(_OLD_RULE + "\n", encoding="utf-8")
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert gates == ["conflict", "conflict", "eval"]
    assert "regression in near-miss" in curator.load_state()["last_run_summary"]
    assert skill.read_text(encoding="utf-8") == original
    assert reference.read_text(encoding="utf-8") == _OLD_RULE + "\n"

    revised_cases = [case | {"scenario": "Prepare a report for public distribution."}
                     if case["id"] == "near-miss" else case for case in _CASES]
    suite.write_text(json.dumps({"cases": revised_cases}), encoding="utf-8")
    write_revision = curator_revision._write_revision
    edited_reference = _NEW_RULE + "\nKeep a copy of the verified source."

    def edit_reference_after_write(*args, **kwargs):
        outcome = write_revision(*args, **kwargs)
        if outcome.status == "applied":
            assert reference.read_text(encoding="utf-8") == _NEW_RULE
            reference.write_text(edited_reference, encoding="utf-8")
        return outcome

    monkeypatch.setattr(curator_revision, "_write_revision", edit_reference_after_write)
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert gates[-2:] == ["conflict", "eval"]
    assert skill.read_text(encoding="utf-8") == _PREFIX + revised + "\n"
    assert not question_path.exists()
    (audit,) = (root / "history").glob("*.json")
    record = json.loads(audit.read_text(encoding="utf-8"))
    assert record["status"] == "applied"
    disposition = next(row for row in record["dispositions"] if row["id"] == "R2")
    assert disposition["status"] == "retired" and disposition["replacement_ids"] == ["R5"]
    assert next(row for row in record["dispositions"] if row["id"] == "R4")["replacement_ids"] == ["R6"]

    def review_edited_reference(prompt, *, read_only):
        assert read_only
        request = json.loads(prompt.split("\n\n", 1)[1])
        assert request["existing_references"][_REFERENCE] == edited_reference
        return _reply({"no_change": True})

    monkeypatch.setattr(curator, "_run_llm_review", review_edited_reference)
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert "reporting: no change" in curator.load_state()["last_run_summary"]


def test_curator_rejects_new_state_in_an_already_flagged_body(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(curator, "_load_config", dict)
    skill = tmp_path / "skills" / "reporting" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    body = f"{_TRIGGER}\n\n{_OLD_RULE}\n\nScore: 82.1"
    original = _PREFIX + body + "\n"
    skill.write_text(original, encoding="utf-8")
    (skill.parent / "evals.json").write_text(json.dumps({"cases": _CASES}), encoding="utf-8")
    skill_usage.mark_agent_created("reporting")

    def model(prompt, *, read_only):
        assert read_only
        instruction, raw = prompt.split("\n\n", 1)
        data = json.loads(raw)
        if instruction.startswith("Validate evidence"):
            return _reply({"rules": [
                {"id": rule_id, "prior_rules": ["R3"], "observations": []}
                for rule_id in data["proposed_rules"]
            ]})
        if instruction.startswith("Check the proposed skill"):
            return _reply({"checked_files": list(data["proposed"]), "conflicts": []})
        if instruction.startswith("Run simulated skill regression"):
            return _reply({"answers": {"local": True, "near-miss": False, "counts": "A"}})
        return _reply({
            "body": body.replace("82.1", "82.9"),
            "references": {},
            "dispositions": [
                {"id": "R1", "action": "kept", "target": 1, "reason": "Preserve scope."},
                {"id": "R2", "action": "kept", "target": 2, "reason": "Preserve the existing procedure."},
                {"id": "R3", "action": "superseded", "target": 3, "reason": "Update the score."},
            ],
        })

    monkeypatch.setattr(curator, "_run_llm_review", model)
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert skill.read_text(encoding="utf-8") == original
    assert "revision adds project state (score-snapshot)" in curator.load_state()["last_run_summary"]


@pytest.mark.parametrize("filename", [_REFERENCE, "evals.json"])
def test_curator_retries_no_change_when_review_inputs_change(tmp_path, monkeypatch, filename):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(curator, "_load_config", dict)
    skill_dir = tmp_path / "skills" / "reporting"
    changed = skill_dir / filename
    changed.parent.mkdir(parents=True)
    skill = skill_dir / "SKILL.md"
    original = _PREFIX + "\n\n".join((_TRIGGER, _OLD_RULE)) + "\n"
    skill.write_text(original, encoding="utf-8")
    initial = json.dumps({"cases": _CASES}) if filename == "evals.json" else _OLD_RULE
    changed.write_text(initial, encoding="utf-8")
    skill_usage.mark_agent_created("reporting")
    assert _capture(_NEW_RULE, "session", "user", _NEW_RULE)
    snapshots = []

    def model(_prompt, *, read_only):
        assert read_only
        snapshots.append(changed.read_text(encoding="utf-8"))
        if len(snapshots) == 2:
            changed.write_text(initial + "\n\n", encoding="utf-8")
        return _reply({"no_change": True})

    monkeypatch.setattr(curator, "_run_llm_review", model)
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert "reporting: no change" in curator.load_state()["last_run_summary"]

    changed.write_text(initial + "\n", encoding="utf-8")
    curator.run_curator_review(synchronous=True, consolidate=False)
    stale_summary = curator.load_state()["last_run_summary"]
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert snapshots == [initial, initial + "\n", initial + "\n\n"]
    assert "inputs changed while the revision was being reviewed" in stale_summary
    assert "reporting: no change" in curator.load_state()["last_run_summary"]
    assert skill.read_text(encoding="utf-8") == original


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


@pytest.mark.parametrize("changed", [None, "body", "reference", "suite", "rule-index", "receipt", "interrupted"])
def test_curator_approval_replays_only_the_frozen_revision(tmp_path, monkeypatch, changed):
    from approval import write_approval as approval
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from tools.skill_manager_tool import apply_skill_pending

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(curator, "_load_config", dict)
    monkeypatch.setattr(approval, "write_approval_enabled", lambda subsystem: subsystem == approval.SKILLS)
    skill_dir = tmp_path / "skills" / "reporting"
    reference = skill_dir / _REFERENCE
    reference.parent.mkdir(parents=True)
    prior_reference = "Retain a copy of report inputs."
    revised_reference = "Keep a copy of the report inputs."
    reference.write_text(prior_reference, encoding="utf-8")
    original = _PREFIX + "\n\n".join((_TRIGGER, _OLD_RULE, _STATE)) + "\n"
    skill = skill_dir / "SKILL.md"
    skill.write_text(original, encoding="utf-8")
    suite = skill_dir / "evals.json"
    suite.write_text(json.dumps({"cases": _CASES}), encoding="utf-8")
    skill_usage.mark_agent_created("reporting")

    moved = "references/reporting.md"
    revised = _TRIGGER + f"\n\nSee {moved} for the drafting procedure."

    def model(prompt, *, read_only):
        assert read_only
        instruction, raw = prompt.split("\n\n", 1)
        data = json.loads(raw)
        if instruction.startswith("Validate evidence"):
            return _reply({"rules": [
                {"id": key, "prior_rules": ["R4" if text == revised_reference else "R2"], "observations": []}
                for key, text in data["proposed_rules"].items()
            ]})
        if instruction.startswith("Check the proposed skill"):
            return _reply({"checked_files": list(data["proposed"]), "conflicts": []})
        if instruction.startswith("Run simulated skill regression"):
            return _reply({"answers": {"local": True, "near-miss": False, "counts": "A"}})
        return _reply({
            "body": revised, "references": {moved: _OLD_RULE, _REFERENCE: revised_reference},
            "dispositions": [
                {"id": "R1", "action": "kept", "target": 1, "reason": "Preserve scope."},
                {"id": "R2", "action": "moved", "target": moved, "reason": "Keep the procedure in its reference."},
                {"id": "R3", "action": "retired", "target": None, "reason": "Remove session history."},
                {"id": "R4", "action": "superseded", "target": 1, "reason": "Use consistent wording."},
            ],
        })

    monkeypatch.setattr(curator, "_run_llm_review", model)
    curator.run_curator_review(synchronous=True, consolidate=False)
    (pending,) = approval.list_pending(approval.SKILLS)
    pending_id = pending["id"]
    payload = pending["payload"]
    preview = handle_pending_subcommand("skills", ["diff", pending_id])
    assert preview is not None and f"-{_STATE}" in preview and f"+++ b/{moved}" in preview
    assert f"-{prior_reference}" in preview and f"+{revised_reference}" in preview
    assert skill.read_text(encoding="utf-8") == original
    assert reference.read_text(encoding="utf-8") == prior_reference
    assert not (skill_dir / moved).exists()
    root = tmp_path / ".curator_revisions"
    receipt_path = root / "history" / f"{payload['curator_receipt']['id']}.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "staged"
    assert not (root / "rules").exists()
    curator.run_curator_review(synchronous=True, consolidate=False)
    assert len(approval.list_pending(approval.SKILLS)) == 1

    committed = _PREFIX + revised + "\n"
    if changed == "body":
        skill.write_bytes(b"\xef\xbb\xbf" + skill.read_bytes())
    if changed == "reference":
        reference.write_text(reference.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    if changed == "suite":
        suite.write_text(suite.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    if changed in {"rule-index", "interrupted"}:
        import hashlib

        path = root / "rules" / f"{hashlib.sha256(b'reporting').hexdigest()}.json"
        path.parent.mkdir()
        path.write_text(json.dumps(receipt["rule_snapshot"]), encoding="utf-8")
    if changed == "receipt":
        receipt_path.write_text(json.dumps({**receipt, "before": "Altered receipt."}), encoding="utf-8")
        assert "receipt is missing or changed" in handle_pending_subcommand("skills", ["diff", pending_id])
    else:
        assert handle_pending_subcommand("skills", ["diff", pending_id]) == preview
    if changed == "interrupted":
        # Simulate a crash after committing the batch and before finalizing its receipt.
        receipt_path.write_text(json.dumps({**receipt, "status": "applying"}), encoding="utf-8")
        skill.write_text(committed, encoding="utf-8")
        (skill_dir / moved).write_text(_OLD_RULE, encoding="utf-8")
        reference.write_text(revised_reference, encoding="utf-8")

    before_approval = skill.read_bytes()
    before_reference = reference.read_bytes()
    result = handle_pending_subcommand("skills", ["approve", pending_id])
    if changed in {None, "interrupted"}:
        assert result is not None and "Approved 1 skills write(s)" in result
        assert skill.read_text(encoding="utf-8") == committed
        assert (skill_dir / moved).read_text(encoding="utf-8") == _OLD_RULE
        assert reference.read_text(encoding="utf-8") == revised_reference
        assert json.loads(receipt_path.read_text(encoding="utf-8"))["status"] == "applied"
        assert not approval.list_pending(approval.SKILLS)
        patches = skill_usage.get_record("reporting")["patch_count"]
        if changed == "interrupted":
            assert patches == 0
        replay = json.loads(apply_skill_pending(payload, origin=pending["origin"]))
        assert replay["success"] and skill_usage.get_record("reporting")["patch_count"] == patches
    else:
        assert result is not None and "Approved 0 skills write(s)" in result
        error = "receipt is missing or changed" if changed == "receipt" else "reviewed revision has changed"
        assert error in result
        assert skill.read_bytes() == before_approval
        assert reference.read_bytes() == before_reference
        assert not (skill_dir / moved).exists()
        assert approval.get_pending(approval.SKILLS, pending_id) is not None
        if changed == "body":
            curator.run_curator_review(synchronous=True, consolidate=False)
            assert len(approval.list_pending(approval.SKILLS)) == 2
