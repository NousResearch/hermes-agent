"""A skill_manage batch takes a source baseline only when the whole batch commits.

A patch that moves a source's ``retrieved`` date re-baselines that source. Inside an atomic
batch, a later op can still fail and roll ``SKILL.md`` back to the old date; the baseline
must roll back with it, or the stale-source warning the old date carried is lost.
"""

import json
from pathlib import Path

import pytest

from tools import skill_sources
from tools import skill_manager_tool  # registers skill_manage
from tools.registry import registry


def skill_manage(operations):
    """The model-facing call shape: one operations array through the tool registry."""
    return json.loads(registry.dispatch("skill_manage", {"operations": operations}))

SKILL = """\
---
name: refund-policy
description: Use when answering refund questions. Cite the policy.
metadata:
  hermes:
    sources:
      - path: {doc}
        retrieved: {retrieved}
---

# Refund policy

Refunds within 30 days.
"""


def _stale_skill(tmp_path: Path) -> tuple[Path, Path]:
    """A skill written from a local doc, then the doc edited: its source now reads stale."""
    doc = tmp_path / "refund-policy.md"
    doc.write_text("# Refunds\n\n30 days\n", encoding="utf-8")
    created = skill_manage([{
        "action": "create", "name": "refund-policy",
        "content": SKILL.format(doc=doc, retrieved="2026-12-01")}])
    assert created.get("success") and not created.get("staged"), created
    doc.write_text("# Refunds\n\n14 days now\n", encoding="utf-8")
    skill_dir = skill_sources.get_skills_dir() / "refund-policy"
    assert "changed since this skill was written" in (skill_sources.source_note("refund-policy", skill_dir) or "")
    return skill_dir, doc


def _date_patch():
    return {"action": "patch", "name": "refund-policy",
            "old_string": "retrieved: 2026-12-01", "new_string": "retrieved: 2026-12-15"}


def test_failed_batch_keeps_the_stale_source_warning(tmp_path):
    skill_dir, _doc = _stale_skill(tmp_path)
    skill_md = (skill_dir / "SKILL.md").read_bytes()
    state_before = skill_sources.state_path().read_bytes()

    result = skill_manage([
        _date_patch(),
        {"action": "patch", "name": "refund-policy",
         "old_string": "text that is not in the skill", "new_string": "x"}])

    assert result["success"] is False and result["failed_index"] == 1, result
    assert (skill_dir / "SKILL.md").read_bytes() == skill_md
    assert skill_sources.state_path().read_bytes() == state_before
    assert "changed since this skill was written" in (skill_sources.source_note("refund-policy", skill_dir) or "")


@pytest.mark.parametrize("method", ["default", "relative", "write_file"])
def test_committed_batch_rebaselines_the_refreshed_source(tmp_path, method):
    skill_dir, doc = _stale_skill(tmp_path)
    refresh = _date_patch()
    if method == "relative":
        refresh["file_path"] = "./SKILL.md"
    elif method == "write_file":
        refresh = {"action": "write_file", "name": "refund-policy", "file_path": "SKILL.md",
                   "file_content": SKILL.format(doc=doc, retrieved="2026-12-15")}
    result = skill_manage([
        refresh,
        {"action": "write_file", "name": "refund-policy",
         "file_path": "references/notes.md", "file_content": "14 days\n"}])

    assert result["success"] is True, result
    assert skill_sources.source_note("refund-policy", skill_dir) is None
    record = skill_sources.load_state()["sources"]["refund-policy"][f"path:{doc}"]
    assert record["retrieved"] == "2026-12-15" and record["last_status"] == "baseline_recorded"
