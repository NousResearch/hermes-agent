"""Actual local sync + skill_manage approval, using disposable profiles and packages."""
import json
from pathlib import Path

import pytest

from approval import write_approval
from tools import skill_manager_tool as sm, skill_usage, skills_sync
from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin

CONTENT = "---\nname: shipped-name\ndescription: Use when testing bundled skill ownership.\n---\n\nOriginal instructions.\n"


def _package(directory: Path, content: str = CONTENT):
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(content, encoding="utf-8")
    (directory / "references").mkdir()
    (directory / "references/upstream.md").write_text("Original reference.\n", encoding="utf-8")
    return directory


@pytest.fixture
def installed(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("skills:\n  write_approval: false\n", encoding="utf-8")
    source = tmp_path / "bundled"
    shipped = _package(source / "general/example")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_BUNDLED_SKILLS", str(source))
    assert "shipped-name" in skills_sync.sync_skills(quiet=True)["copied"]
    return home, shipped, home / "skills/general/example"


def _apply(**op):
    return json.loads(sm.skill_manage(**op))


def _patch(name="example"):
    return {"action": "patch", "name": name, "old_string": "Original instructions.",
            "new_string": "Local lesson."}


@pytest.mark.parametrize("name", ["example", "general/example", "shipped-name"])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("operation", [
    {"action": "patch", "old_string": "Original instructions.", "new_string": "Local lesson."},
    {"action": "write_file", "file_path": "SKILL.md", "file_content": CONTENT.replace("Original", "Local")},
    {"action": "patch", "file_path": "references/upstream.md", "old_string": "Original", "new_string": "Local"},
    {"action": "write_file", "file_path": "references/local.md", "file_content": "Local addition."},
    {"action": "remove_file", "file_path": "references/upstream.md"},
    {"action": "delete"},
])
def test_default_protects_shipped_package_without_changing_it(installed, name, batch, operation):
    home, _, local = installed
    before = skills_sync.dir_hash(local)
    op = {**operation, "name": name}
    result = _apply(action="", name="", operations=[op]) if batch else _apply(**op)
    assert result.get("staged") is True, result
    assert skills_sync.dir_hash(local) == before
    record = write_approval.get_pending(write_approval.SKILLS, result["pending_id"])
    assert "future upstream updates" in record["summary"]
    assert "supporting references" in record["summary"]
    assert "separate local skill" in record["summary"]
    assert "skills.bundled_write_approval" in result["message"]


@pytest.mark.parametrize("global_gate, bundled_gate, staged", [(False, False, False), (True, False, True),
                                                               (False, True, True)])
def test_explicit_option_and_global_gate_are_independent(installed, global_gate, bundled_gate, staged):
    home, _, local = installed
    (home / "config.yaml").write_text(
        f"skills:\n  write_approval: {str(global_gate).lower()}\n"
        f"  bundled_write_approval: {str(bundled_gate).lower()}\n", encoding="utf-8")
    result = _apply(**_patch())
    assert result["success"], result
    assert bool(result.get("staged")) == staged
    assert ("Original instructions." if staged else "Local lesson.") in (local / "SKILL.md").read_text()


def test_other_owners_still_mutable_and_profile_scope_is_live(installed, tmp_path, monkeypatch):
    home, _, local = installed
    other = _package(home / "skills/custom/example", CONTENT.replace("shipped-name", "custom-name"))
    hub = _package(home / "skills/community/hubbed", CONTENT.replace("shipped-name", "hubbed"))
    (home / "skills/.hub").mkdir(exist_ok=True)
    (home / "skills/.hub/lock.json").write_text(
        json.dumps({"installed": {"hubbed": {"install_path": "community/hubbed"}}}))
    assert _apply(**_patch("custom/example")).get("staged") is not True
    assert _apply(**_patch("hubbed")).get("staged")
    assert "Local lesson." in (other / "SKILL.md").read_text()
    assert "Original instructions." in (hub / "SKILL.md").read_text()

    second = tmp_path / "second"
    custom = _package(second / "skills/general/example")
    (second / "config.yaml").write_text("skills:\n  write_approval: false\n", encoding="utf-8")
    for profile, expected in ((home, True), (second, False), (home, True)):
        monkeypatch.setenv("HERMES_HOME", str(profile))
        result = _apply(**_patch("general/example"))
        assert result["success"], result
        assert bool(result.get("staged")) == expected
    assert "Local lesson." in (custom / "SKILL.md").read_text()
    assert "Original instructions." in (local / "SKILL.md").read_text()


def test_mixed_batch_approved_replay_and_updates(installed):
    home, upstream, local = installed
    personal = _package(home / "skills/personal", CONTENT.replace("shipped-name", "personal"))
    ops = [_patch("personal"), {k: v for k, v in _patch().items() if k != "name"},
           {"action": "patch", "name": "shipped-name", "old_string": "Local lesson.",
            "new_string": "Reviewed lesson."}]
    result = _apply(action="", name="general/example", operations=ops)
    assert result.get("staged"), result
    assert "Original instructions." in (personal / "SKILL.md").read_text()
    assert (local / "SKILL.md").read_text() == CONTENT
    pending = write_approval.get_pending(write_approval.SKILLS, result["pending_id"])
    preview = write_approval.skill_pending_diff(pending)
    assert "-Local lesson." in preview and "+Reviewed lesson." in preview

    # Background package edits hit the same gate; no autonomous write or reset occurs.
    token = set_current_write_origin(BACKGROUND_REVIEW)
    try:
        background = _apply(**_patch())
    finally:
        reset_current_write_origin(token)
    assert background.get("staged"), background
    assert (local / "SKILL.md").read_text() == CONTENT

    (upstream / "SKILL.md").write_text(CONTENT + "\nUpstream v2.\n", encoding="utf-8")
    (upstream / "references/new.md").write_text("New upstream reference.\n", encoding="utf-8")
    assert "shipped-name" in skills_sync.sync_skills(quiet=True)["updated"]
    assert (local / "references/new.md").exists()
    assert "Upstream v2." in (local / "SKILL.md").read_text()

    approved = json.loads(sm.apply_skill_pending(pending["payload"], origin=pending["origin"]))
    assert approved["success"], approved
    assert "Reviewed lesson." in (local / "SKILL.md").read_text()
    assert "Local lesson." in (personal / "SKILL.md").read_text()
    assert "Upstream v2." in (local / "SKILL.md").read_text()
    (upstream / "SKILL.md").write_text(CONTENT + "\nUpstream v3.\n", encoding="utf-8")
    (upstream / "references/v3.md").write_text("Another reference.\n", encoding="utf-8")
    assert "shipped-name" in skills_sync.sync_skills(quiet=True)["user_modified"]
    assert not (local / "references/v3.md").exists()
    assert "Reviewed lesson." in (local / "SKILL.md").read_text()


def test_existing_lock_cannot_be_bypassed_by_staging_or_approved_replay(installed):
    _, _, local = installed
    result = _apply(**_patch())
    assert result.get("staged")
    pending = write_approval.get_pending(write_approval.SKILLS, result["pending_id"])
    assert skill_usage.set_locked("example", True)
    denied = _apply(**_patch())
    assert not denied["success"] and not denied.get("staged")
    approved = json.loads(sm.apply_skill_pending(pending["payload"], origin=pending["origin"]))
    assert not approved["success"]
    assert (local / "SKILL.md").read_text() == CONTENT


def test_invalid_config_does_not_opt_out_and_new_default_is_true(installed):
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    home, _, local = installed
    assert DEFAULT_CONFIG["skills"]["bundled_write_approval"] is True
    (home / "config.yaml").write_text("skills:\n  bundled_write_approval: typo\n", encoding="utf-8")
    assert _apply(**_patch()).get("staged")
    assert (local / "SKILL.md").read_text() == CONTENT


def test_confirmed_hub_owner_at_old_bundled_path_follows_hub_policy(installed):
    home, _, local = installed
    (home / "skills/.hub").mkdir(exist_ok=True)
    (home / "skills/.hub/lock.json").write_text(
        json.dumps({"installed": {"example": {"install_path": "general/example"}}}))
    result = _apply(**_patch())
    assert result["staged"] and "skills.hub_write_approval" in result["message"]
    assert "Bundled package" not in result["gist"]
    assert (local / "SKILL.md").read_text() == CONTENT


@pytest.mark.parametrize("flag,global_gate,stage", [("false", False, False), ("false", True, True),
                                                   ("true", False, True), ("typo", False, True)])
def test_hub_mixed_batch_and_approved_replay(installed, flag, global_gate, stage):
    home, _, _ = installed
    (home / "config.yaml").write_text(
        f"skills:\n  bundled_write_approval: false\n  hub_write_approval: {flag}\n  write_approval: {global_gate}\n")
    folder = _package(home / "skills/team/member", CONTENT.replace("shipped-name", "member"))
    other = _package(home / "skills/personal", CONTENT.replace("shipped-name", "personal"))
    (home / "skills/.hub").mkdir(exist_ok=True)
    (home / "skills/.hub/lock.json").write_text(json.dumps({"installed": {"member": {"install_path": "team/member"}}}))
    ops = [_patch("personal"), dict(action="remove_file", name="team/member", file_path="references/upstream.md")]
    result = _apply(action="", name="member", operations=ops)
    assert bool(result.get("staged")) == stage, result
    ref = folder / "references/upstream.md"
    if stage:
        assert ref.exists() and "Local lesson." not in (other / "SKILL.md").read_text()
        pending = write_approval.get_pending(write_approval.SKILLS, result["pending_id"])
        if flag != "false":
            assert "reinstalling" in result["gist"]
        assert json.loads(sm.apply_skill_pending(pending["payload"], origin=pending["origin"]))["success"]
    assert not ref.exists() and "Local lesson." in (other / "SKILL.md").read_text()
