"""Skill sync keeps user edits and tells the updater's user how to inspect them."""

from tools import skills_sync
from hermes_cli.update_cmd_maint import _print_bundled_skills_sync_report


def test_bundled_sync_report_shows_recovered_provenance(monkeypatch, capsys):
    from hermes_cli import update_cmd_maint as maint

    monkeypatch.setattr(
        skills_sync,
        "sync_skills",
        lambda quiet=True: {
            "copied": [],
            "updated": [],
            "baselined": ["restored"],
            "user_modified": [],
            "cleaned": [],
            "relocated": [],
        },
    )
    maint._print_bundled_skills_sync_report()
    out = capsys.readouterr().out
    assert "1 provenance recorded: restored" in out
    assert "Skills are up to date" not in out


def test_profile_sync_status_reports_recoveries_for_opted_out_profiles():
    from hermes_cli.update_cmd_maint import _profile_skill_sync_status

    status = _profile_skill_sync_status({"skipped_opt_out": True, "baselined": ["restored"]})
    assert status == "opted out (--no-skills) — ✓1 recorded"
    assert _profile_skill_sync_status({"skipped_opt_out": True, "baselined": []}) == "opted out (--no-skills)"
    assert "✓1 recorded" in _profile_skill_sync_status({"baselined": ["restored"]})


def test_kept_skill_edits_have_an_actionable_update_report(tmp_path, monkeypatch, capsys):
    bundled = tmp_path / "bundled"
    source = bundled / "example/SKILL.md"
    source.parent.mkdir(parents=True)
    source.write_text("---\nname: example\ndescription: fixture\n---\nOriginal\n", encoding="utf-8")
    installed = tmp_path / "skills"
    monkeypatch.setattr(skills_sync, "SKILLS_DIR", installed)
    monkeypatch.setattr(skills_sync, "MANIFEST_FILE", installed / ".manifest.json")
    monkeypatch.setattr(skills_sync, "_get_bundled_dir", lambda: bundled)
    monkeypatch.setattr(skills_sync, "_get_optional_dir", lambda: tmp_path / "optional")
    monkeypatch.setattr("agent.skill_utils.get_external_skills_dirs", list)

    _print_bundled_skills_sync_report()
    user_skill = installed / "example/SKILL.md"
    assert user_skill.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")
    assert "list-modified" not in capsys.readouterr().out
    user_skill.write_text("My local instructions\n", encoding="utf-8")
    source.write_text(source.read_text(encoding="utf-8") + "Upstream revision\n", encoding="utf-8")

    _print_bundled_skills_sync_report()
    out = capsys.readouterr().out
    assert "1 user-modified (kept)" in out
    assert "hermes skills list-modified" in out
    assert user_skill.read_text(encoding="utf-8") == "My local instructions\n"