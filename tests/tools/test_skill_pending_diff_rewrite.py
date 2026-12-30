"""/skills diff must preview a full-rewrite patch (``patch`` + ``content``) as the rewrite
approval applies, not as an empty-anchor find-and-replace that "would fail"."""
import json

import pytest

OLD = "---\nname: probe\ndescription: Probe skill.\n---\n# Probe\nold body\n"
NEW = OLD.replace("old body", "NEW body")


@pytest.fixture
def gated_home(tmp_path, monkeypatch):
    (tmp_path / "skills" / "probe").mkdir(parents=True)
    (tmp_path / "skills" / "probe" / "SKILL.md").write_text(OLD, encoding="utf-8")
    (tmp_path / "config.yaml").write_text("skills:\n  write_approval: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def test_explicit_empty_replacement_is_not_a_full_rewrite(gated_home):
    from approval import write_approval as wa
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    # As an older version staged it: skill_manage refuses this shape now.
    record = wa.stage_write(wa.SKILLS, {"action": "patch", "name": "probe", "content": NEW, "new_string": ""},
                            summary="s", origin="foreground")
    preview = handle_pending_subcommand(wa.SKILLS, ["diff", record["id"]])
    assert "would fail" in preview and "rewrite 'probe'" not in preview
    assert handle_pending_subcommand(wa.SKILLS, ["approve", record["id"]]).startswith("Approved 0")
    assert (gated_home / "skills" / "probe" / "SKILL.md").read_text(encoding="utf-8") == OLD


@pytest.mark.parametrize("invalid", [{"content": "no frontmatter"}, {"old_string": "old body"}])
def test_preview_warns_about_rejected_patch(gated_home, invalid):
    from approval import write_approval as wa
    from hermes_cli.write_approval_commands import handle_pending_subcommand

    record = wa.stage_write(wa.SKILLS, {"action": "patch", "name": "probe", **invalid}, summary="s", origin="foreground")
    preview = handle_pending_subcommand(wa.SKILLS, ["diff", record["id"]])
    assert "would fail" in preview and "-old body" not in preview
    assert handle_pending_subcommand(wa.SKILLS, ["approve", record["id"]]).startswith("Approved 0")
    assert (gated_home / "skills" / "probe" / "SKILL.md").read_text(encoding="utf-8") == OLD


@pytest.mark.parametrize("batched", [False, True])
def test_full_rewrite_preview_matches_what_approval_writes(gated_home, batched):
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from approval import write_approval as wa
    from tools.skill_manager_tool import skill_manage

    op = {"action": "patch", "name": "probe", "content": NEW}
    follow = {"action": "patch", "name": "probe", "old_string": "NEW body", "new_string": "final body"}
    staged = json.loads(skill_manage(action="", name="", operations=[op, follow]) if batched
                        else skill_manage(action="patch", name="probe", content=NEW))
    assert staged.get("staged"), staged

    preview = handle_pending_subcommand(wa.SKILLS, ["diff", staged["pending_id"]]) or ""
    assert "would fail" not in preview
    assert "-old body" in preview and "+NEW body" in preview

    if batched:
        assert "-NEW body" in preview and "+final body" in preview
    result = handle_pending_subcommand(wa.SKILLS, ["approve", staged["pending_id"]])
    assert result.startswith("Approved 1")
    expected = NEW.replace("NEW body", "final body") if batched else NEW
    assert (gated_home / "skills" / "probe" / "SKILL.md").read_text(encoding="utf-8") == expected
