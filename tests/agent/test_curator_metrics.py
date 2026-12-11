"""Curation reports and grounded rule usage in an isolated profile."""

import json
from datetime import UTC, datetime

import pytest

from agent import curator
from agent.curator_revision import select_candidate
from tools import skill_ledger, skill_usage

_NAME = "compile-check"
_RULE = "Run the compiler before recording a successful build."
_STATE = "We ran the build on 2026-12-10."
_BODY = f"## When to Use\n\n{_RULE}\n\n{_STATE}\n"
_CONTENT = f"---\nname: {_NAME}\ndescription: Check build output.\n---\n{_BODY}"
_QUOTE = "Compilation succeeded"


def _skill(home, content=_CONTENT):
    path = home / "skills" / _NAME / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    skill_usage.mark_agent_created(_NAME)
    return path


def test_curator_run_reports_usage_and_recorded_rollback_rate(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = _skill(tmp_path)
    skill_usage.bump_patch(_NAME)
    skill_usage.bump_patch(_NAME)
    skill_usage.bump_use(_NAME)
    original = skill_ledger.append_entry(
        "edit", _NAME, after=[{"path": path.relative_to(tmp_path / "skills").as_posix(), "sha256": "a" * 64}]
    )
    assert original
    assert skill_ledger.append_entry("rollback", _NAME, evidence={"rollback_target": original})
    assert skill_ledger.append_entry("rollback", _NAME, evidence={"rollback_target": original})
    assert skill_ledger.append_entry("rollback", _NAME, evidence={"rollback_target": "missing-entry"})
    curator.run_curator_review(synchronous=True, dry_run=True, consolidate=False)
    report = next((tmp_path / "logs" / "curator").iterdir())
    metrics = json.loads((report / "run.json").read_text(encoding="utf-8"))["curation_metrics"]
    assert metrics["skills"] == [{
        "skill": _NAME, "uses": 1, "patches": 2, "patches_per_use": 2,
        "body_chars": len(_BODY), "state_flagged_share": round(len(_STATE) / len(_BODY), 4),
        "open_conflicts": 0, "retained_edits": 1, "rolled_back_edits": 1, "rollback_rate": 1,
        "rule_application_sessions": None, "rule_bypass_sessions": None,
    }]
    assert "## Curation metrics" in (report / "REPORT.md").read_text(encoding="utf-8")


def _call(call_id, tool):
    return {"id": call_id, "type": "function", "function": {"name": tool, "arguments": "{}"}}


def _result(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(content)}


def test_rule_counts_require_ordered_evidence_and_current_rule(tmp_path, monkeypatch):
    from agent.curator_metrics import measure_skills, record_rule_application
    from agent.curator_receipt import revision_directory
    from agent.curator_revision import _sidecar
    from agent.curator_rules import index_rules, package_hash
    from utils import atomic_json_write

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = _skill(tmp_path)
    fingerprint = package_hash(_CONTENT, {})
    index = index_rules(_BODY, {}, {}, fingerprint)
    rule = next(rule for rule in index.rules if rule.text == _RULE)
    atomic_json_write(_sidecar("rules", _NAME), {"previous": index.metadata(fingerprint)})
    atomic_json_write(_sidecar("questions", _NAME), {"skill": _NAME, "date": datetime.now(UTC).isoformat(),
                                                  "base": fingerprint, "questions": [{"question": "Which compiler?"}]})
    review = json.dumps({"observation": None, "application": {"skill": _NAME, "rule": _RULE, "quote": _QUOTE}})
    view_call = _call("view", "skill_view")
    run_call = _call("run", "terminal")
    view = _result("view", {"success": True, "name": _NAME, "content": _CONTENT})
    terminal = _result("run", {"exit_code": 0, "output": _QUOTE})
    parallel = [{"role": "assistant", "tool_calls": [view_call, run_call]}, view, terminal]
    assert not record_rule_application(review, "parallel-session", parallel)
    trace = [{"role": "assistant", "tool_calls": [view_call]}, view, {"role": "assistant", "tool_calls": [run_call]}]
    assert not record_rule_application(review, "failed-session", [
        *trace, _result("run", {"exit_code": 1, "output": _QUOTE}),
    ])
    assert record_rule_application(review, "first-session", [*trace, terminal])
    assert not record_rule_application(review, "first-session", [*trace, terminal])
    assert record_rule_application(review, "second-session", [*trace, terminal])

    measurements = measure_skills(skill_usage.curated_report())["skills"][0]
    assert measurements["rule_application_sessions"][rule.id] == 2
    assert measurements["open_conflicts"] == 1
    assert measurements["patches_per_use"] is None
    saved = (revision_directory() / "applications.json").read_text(encoding="utf-8")
    assert all(data not in saved for data in ("first-session", "second-session", _RULE, _QUOTE))

    path.write_text(_CONTENT.replace("the compiler", "the test suite"), encoding="utf-8")
    assert not record_rule_application(review, "stale-session", [*trace, terminal])
    assert measure_skills(skill_usage.curated_report())["skills"][0]["rule_application_sessions"] is None


@pytest.mark.parametrize("scenario", ["apply", "late_application", "late_approval"])
def test_curator_moves_only_optional_rules_with_distinct_bypass_evidence(tmp_path, monkeypatch, scenario):
    from agent.curator_metrics import record_rule_application
    from agent.curator_revision import _sidecar
    from agent.curator_rules import index_rules, package_hash
    from approval import write_approval
    from tools.skill_manager_tool import apply_skill_pending
    from utils import atomic_json_write

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(curator, "_load_config", dict)
    if scenario == "late_approval":
        monkeypatch.setattr(write_approval, "evaluate_gate", lambda _: write_approval.GateDecision(stage=True))
    trigger = "## When to Use\nUse for checking build results."
    optional = ("Optionally inspect the timing breakdown after a successful build. "
                "Review packaging and compiler timing separately, since the two phases behave differently "
                "on otherwise identical targets.")
    body = f"{trigger}\n\n{_RULE}\n\n{optional}\n"
    content = _CONTENT.removesuffix(_BODY) + "\n" + body
    path = _skill(tmp_path, content)
    fingerprint = package_hash(content, {})
    index = index_rules(body, {}, {}, fingerprint)
    atomic_json_write(_sidecar("rules", _NAME), {"previous": index.metadata(fingerprint)})
    cases = [
        {"id": "build", "kind": "trigger", "scenario": "Check a build.", "expected": True, "options": {}},
        {"id": "deploy", "kind": "trigger", "scenario": "Deploy an artifact.", "expected": False, "options": {}},
        {"id": "timing", "kind": "behavior", "scenario": "Investigate packaging time.",
         "expected": "A", "options": {"A": "Review the timing breakdown.", "B": "Skip the timing breakdown."}},
    ]
    atomic_json_write(path.parent / "evals.json", {"cases": cases})

    def capture(session, task, changes):
        result = "Build check completed successfully"
        application = {"skill": _NAME, "rule": optional, "quote": result, **changes}
        review = json.dumps({"observation": None, "application": application})
        trace = [
            {"role": "user", "content": task},
            {"role": "assistant", "tool_calls": [_call("view", "skill_view")]},
            _result("view", {"success": True, "name": _NAME, "content": content}),
            {"role": "assistant", "tool_calls": [_call("run", "terminal")]},
            _result("run", {"exit_code": 0, "output": result}),
        ]
        return record_rule_application(review, session, trace)

    task_one = "Check the build output for alpha"
    task_two = "Check the build output for beta"
    task_three = "Check the build output for gamma"
    bypass = {"outcome": "bypassed"}
    assert not capture("wrong-task", task_one, bypass | {"task_quote": task_two})
    assert not capture("required-rule", task_one, bypass | {"task_quote": task_one, "rule": _RULE})
    assert capture("alpha", task_one, bypass | {"task_quote": task_one})
    assert capture("replay", task_one, bypass | {"task_quote": "output for alpha"})
    assert capture("beta", task_two, bypass | {"task_quote": task_two})
    assert select_candidate(skill_usage.curated_report(), periodic=True) is None
    assert capture("gamma", task_three, bypass | {"task_quote": task_three})

    reference = "references/timing.md"
    after = f"{trigger}\n\n{_RULE}\n\nFor timing analysis, read [Build timing]({reference})."
    plan = [
        {"id": "R1", "action": "kept", "target": 1, "reason": "Preserve the trigger."},
        {"id": "R2", "action": "kept", "target": 2, "reason": "Preserve the required step."},
        {"id": "R3", "action": "moved", "target": reference, "reason": "Keep optional timing detail accessible."},
    ]

    def model(prompt, *, read_only):
        assert read_only
        instruction, raw = prompt.split("\n\n", 1)
        data = json.loads(raw)
        if instruction.startswith("Validate evidence"):
            return {"final": json.dumps({"rules": [
                {"id": rule_id, "prior_rules": ["R3"], "observations": []}
                for rule_id in data["proposed_rules"]
            ]})}
        if instruction.startswith("Check the proposed skill"):
            return {"final": json.dumps({"checked_files": list(data["proposed"]), "conflicts": []})}
        if instruction.startswith("Run simulated skill regression"):
            if scenario == "late_application":
                assert capture("alpha", task_one, {"outcome": "applied"})
            return {"final": json.dumps({"answers": {"build": True, "deploy": False, "timing": "A"}})}
        assert data["optional_demotion_candidates"] == ["R3"]
        return {"final": json.dumps({"body": after, "references": {reference: optional}, "dispositions": plan})}

    monkeypatch.setattr(curator, "_run_llm_review", model)
    curator.run_curator_review(synchronous=True, consolidate=False)
    if scenario == "late_approval":
        (pending,) = write_approval.list_pending(write_approval.SKILLS)
        assert capture("alpha", task_one, {"outcome": "applied"})
        result = json.loads(apply_skill_pending(pending["payload"], origin=pending["origin"]))
        assert result["success"] is False and "new or expired usage evidence" in result["error"]
    (audit,) = (tmp_path / ".curator_revisions" / "history").glob("*.json")
    receipt = json.loads(audit.read_text(encoding="utf-8"))
    assert receipt["demotion_rule"] == "R3"
    if scenario != "apply":
        assert receipt["status"] == "blocked"
        assert path.read_text(encoding="utf-8") == content
        assert not (path.parent / reference).exists()
    else:
        assert receipt["status"] == "applied"
        assert path.read_text(encoding="utf-8").endswith(after + "\n")
        assert (path.parent / reference).read_text(encoding="utf-8").strip() == optional
        moved = next(row for row in receipt["rule_snapshot"]["pending"]["active"] if row["id"] == "R3")
        assert moved["file"] == reference
