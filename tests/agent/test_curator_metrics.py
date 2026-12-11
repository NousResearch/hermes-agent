"""Curation reports and grounded rule usage in an isolated profile."""

import json
from datetime import UTC, datetime

from agent import curator
from tools import skill_ledger, skill_usage

_NAME = "compile-check"
_RULE = "Run the compiler before recording a successful build."
_STATE = "We ran the build on 2026-12-10."
_BODY = f"## When to Use\n\n{_RULE}\n\n{_STATE}\n"
_CONTENT = f"---\nname: {_NAME}\ndescription: Check build output.\n---\n{_BODY}"
_QUOTE = "Compilation succeeded"


def _skill(home):
    path = home / "skills" / _NAME / "SKILL.md"
    path.parent.mkdir(parents=True)
    path.write_text(_CONTENT, encoding="utf-8")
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
        "rule_application_sessions": None,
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
