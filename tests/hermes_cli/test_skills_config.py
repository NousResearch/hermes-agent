"""Tests for hermes_cli/skills_config.py and skills_tool disabled filtering."""
from unittest.mock import patch


# ---------------------------------------------------------------------------
# get_disabled_skills
# ---------------------------------------------------------------------------

class TestGetDisabledSkills:
    def test_null_skills_section(self):
        """``skills:`` with no value (YAML null) must not crash (#13026)."""
        from hermes_cli.skills_config import get_disabled_skills
        assert get_disabled_skills({"skills": None}) == set()
        assert get_disabled_skills({"skills": None}, platform="telegram") == set()




# ---------------------------------------------------------------------------
# save_disabled_skills
# ---------------------------------------------------------------------------

class TestSaveDisabledSkills:
    @patch("hermes_cli.skills_config.save_config")
    def test_saves_global_sorted(self, mock_save):
        from hermes_cli.skills_config import save_disabled_skills
        config = {}
        save_disabled_skills(config, {"skill-z", "skill-a"})
        assert config["skills"]["disabled"] == ["skill-a", "skill-z"]
        mock_save.assert_called_once()

    @patch("hermes_cli.skills_config.save_config")
    def test_platform_save_excludes_global_disabled(self, mock_save):
        from hermes_cli.skills_config import save_disabled_skills
        # skills_command reads the UNION (global | platform) and passes it back
        # here. Only the platform-specific delta may be persisted — the global
        # disable must NOT be copied into the platform_disabled list, or it
        # stays pinned there even after a later global re-enable.
        config = {"skills": {"disabled": ["global-skill"]}}
        save_disabled_skills(config, {"global-skill", "tg-skill"}, platform="telegram")
        assert config["skills"]["platform_disabled"]["telegram"] == ["tg-skill"]
        assert config["skills"]["disabled"] == ["global-skill"]
        mock_save.assert_called_once()

    @patch("hermes_cli.skills_config.save_config")
    def test_platform_re_enable_after_global_reenable(self, mock_save):
        from hermes_cli.skills_config import get_disabled_skills, save_disabled_skills
        # Disable a skill globally, then configure telegram (which reads the
        # union and saves it back).
        config = {"skills": {"disabled": ["global-skill"]}}
        union = get_disabled_skills(config, platform="telegram")  # {"global-skill"}
        save_disabled_skills(config, union, platform="telegram")
        # Now re-enable the skill globally. Because the platform list only holds
        # its delta (empty here), the effective telegram set clears too.
        config["skills"]["disabled"] = []
        assert get_disabled_skills(config, platform="telegram") == set()

    @patch("hermes_cli.skills_config.save_config")
    def test_platform_save_keeps_platform_only_disables(self, mock_save):
        from hermes_cli.skills_config import save_disabled_skills
        config = {
            "skills": {
                "disabled": ["global-skill"],
                "platform_disabled": {"telegram": ["old"]},
            }
        }
        save_disabled_skills(
            config, {"global-skill", "tg-skill", "other-platform"}, platform="telegram"
        )
        assert config["skills"]["disabled"] == ["global-skill"]
        assert config["skills"]["platform_disabled"]["telegram"] == [
            "other-platform",
            "tg-skill",
        ]


# ---------------------------------------------------------------------------
# _is_skill_disabled
# ---------------------------------------------------------------------------

class TestIsSkillDisabled:


    @patch("hermes_cli.config.load_config")
    def test_platform_disabled(self, mock_load):
        mock_load.return_value = {"skills": {
            "disabled": ["a/one"],
            "platform_disabled": {"telegram": ["tg-skill"]}
        }}
        from tools.skills_tool import _is_skill_disabled
        assert _is_skill_disabled("tg-skill", platform="telegram") is True
        # Any of several identifiers (declared name, duplicate's load path) disables.
        assert _is_skill_disabled("other", "tg-skill", platform="telegram") is True
        assert _is_skill_disabled("dup-demo", "a/one", platform="cli") is True
        assert _is_skill_disabled("other", "x", platform="telegram") is False



    @patch("hermes_cli.config.load_config")
    @patch.dict("os.environ", {"HERMES_PLATFORM": "discord"})
    def test_env_var_platform(self, mock_load):
        mock_load.return_value = {"skills": {
            "platform_disabled": {"discord": ["discord-skill"]}
        }}
        from tools.skills_tool import _is_skill_disabled
        assert _is_skill_disabled("discord-skill") is True


# ---------------------------------------------------------------------------
# get_disabled_skill_names — explicit platform param & env var fallback
# ---------------------------------------------------------------------------

class TestGetDisabledSkillNames:
    """Tests for agent.skill_utils.get_disabled_skill_names."""

    def test_explicit_platform_param(self, tmp_path, monkeypatch):
        """Explicit platform= parameter should resolve per-platform list."""
        config = tmp_path / "config.yaml"
        config.write_text(
            "skills:\n"
            "  disabled:\n"
            "    - global-skill\n"
            "  platform_disabled:\n"
            "    telegram:\n"
            "      - tg-only-skill\n"
        )
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.delenv("HERMES_PLATFORM", raising=False)
        monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)

        from agent.skill_utils import get_disabled_skill_names
        result = get_disabled_skill_names(platform="telegram")
        assert result == {"tg-only-skill", "global-skill"}

    def test_session_platform_env_var(self, tmp_path, monkeypatch):
        """HERMES_SESSION_PLATFORM should be used when HERMES_PLATFORM is unset."""
        config = tmp_path / "config.yaml"
        config.write_text(
            "skills:\n"
            "  disabled:\n"
            "    - global-skill\n"
            "  platform_disabled:\n"
            "    discord:\n"
            "      - discord-skill\n"
        )
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.delenv("HERMES_PLATFORM", raising=False)
        monkeypatch.setenv("HERMES_SESSION_PLATFORM", "discord")

        from agent.skill_utils import get_disabled_skill_names
        result = get_disabled_skill_names()
        assert result == {"discord-skill", "global-skill"}

    def test_hermes_platform_takes_precedence(self, tmp_path, monkeypatch):
        """HERMES_PLATFORM should win over HERMES_SESSION_PLATFORM."""
        config = tmp_path / "config.yaml"
        config.write_text(
            "skills:\n"
            "  platform_disabled:\n"
            "    telegram:\n"
            "      - tg-skill\n"
            "    discord:\n"
            "      - discord-skill\n"
        )
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("HERMES_PLATFORM", "telegram")
        monkeypatch.setenv("HERMES_SESSION_PLATFORM", "discord")

        from agent.skill_utils import get_disabled_skill_names
        result = get_disabled_skill_names()
        assert result == {"tg-skill"}


# ---------------------------------------------------------------------------
# find_all_skills — disabled filtering
# ---------------------------------------------------------------------------

class TestFindAllSkillsFiltering:
    @patch("tools.skills_tool._get_disabled_skill_names", return_value={"my-skill"})
    @patch("tools.skills_tool.skill_matches_platform", return_value=True)
    def test_disabled_skill_excluded(self, mock_platform, mock_disabled, tmp_path, monkeypatch):
        skill_dir = tmp_path / "my-skill"
        skill_dir.mkdir()
        skill_md = skill_dir / "SKILL.md"
        skill_md.write_text("---\nname: my-skill\ndescription: A test skill\n---\nContent")
        # Point SKILLS_DIR at the real tempdir so iter_skill_index_files
        # (which uses os.walk) can actually find the file.
        import tools.skills_tool as _st
        import agent.skill_utils as _su
        monkeypatch.setattr(_st, "SKILLS_DIR", tmp_path)
        monkeypatch.setattr(_su, "get_external_skills_dirs", list)
        from tools.skills_tool import find_all_skills
        skills = find_all_skills()
        assert not any(s["name"] == "my-skill" for s in skills)


# ---------------------------------------------------------------------------
# _get_categories
# ---------------------------------------------------------------------------

class TestGetCategories:
    def test_none_becomes_uncategorized(self):
        from hermes_cli.skills_config import _get_categories
        skills = [{"name": "a", "category": None, "description": ""}]
        assert "uncategorized" in _get_categories(skills)


class TestRevokedSkillsInPicker:
    def test_revoked_skills_shown_only_as_notices_outside_pickers(self, monkeypatch, capsys):
        from hermes_cli import skills_config as sc

        notice_twin = "Revoked skill 'twin' will not load: Sample retired."
        notice_other = "Revoked skill 'otheros' will not load: Sample retired."
        rows = [
            {"name": "twin", "category": "archive", "description": "Retired copy", "revoked": notice_twin},
            {"name": "otheros", "category": "archive", "description": "Retired os", "revoked": notice_other},
            {"name": "twin", "category": "work", "description": "Current copy"},
            {"name": "normal", "category": "work", "description": "Regular skill"},
        ]
        saved = []
        monkeypatch.setattr(sc, "_list_all_skills", lambda: list(rows))
        monkeypatch.setattr(sc, "load_config", dict)
        monkeypatch.setattr(sc, "save_config", lambda cfg: saved.append(cfg))

        for mode, expected_labels in (
            ("1", ["twin  (work)  —  Current copy", "normal  (work)  —  Regular skill"]),
            ("2", ["work (2 skills)"]),
        ):
            seen_labels = []

            def checklist(_title, labels, pre_selected, **_kw):
                seen_labels.extend(labels)
                return set(pre_selected)

            with (
                patch("builtins.input", side_effect=["", mode]),
                patch("hermes_cli.curses_ui.curses_checklist", checklist),
            ):
                sc.skills_command()

            out = capsys.readouterr().out
            assert seen_labels == expected_labels
            assert "Retired copy" not in " ".join(seen_labels)
            assert "archive" not in " ".join(seen_labels)
            assert notice_twin in out and notice_other in out
            assert saved == []

        # Only revoked skills installed: print notices and do not open the picker.
        monkeypatch.setattr(sc, "_list_all_skills", lambda: rows[:2])
        with (
            patch("builtins.input", side_effect=AssertionError("should not prompt")),
            patch("hermes_cli.curses_ui.curses_checklist", side_effect=AssertionError("should not open")),
        ):
            sc.skills_command()
        only_out = capsys.readouterr().out
        assert notice_twin in only_out and notice_other in only_out

    def test_individual_picker_preserves_hidden_disabled_names_and_cancel_saves_nothing(self, monkeypatch, capsys):
        from hermes_cli import skills_config as sc

        rows = [
            {"name": "revoked-hidden", "category": "archive", "description": "Bad", "revoked": "Revoked notice"},
            {"name": "alpha", "category": "work", "description": "First"},
            {"name": "beta", "category": "work", "description": "Second"},
        ]
        monkeypatch.setattr(sc, "_list_all_skills", lambda: list(rows))

        # Global: Esc/cancel with hidden disabled names saves nothing.
        saved = []
        monkeypatch.setattr(sc, "load_config", lambda: {"skills": {"disabled": ["revoked-hidden", "ghost", "beta"]}})
        monkeypatch.setattr(sc, "save_config", lambda cfg: saved.append(cfg))
        with (
            patch("hermes_cli.skills_config._select_platform", return_value=None),
            patch("builtins.input", return_value="1"),
            patch("hermes_cli.curses_ui.curses_checklist", lambda _t, _l, pre, **kw: set(kw["cancel_returns"])),
        ):
            sc.skills_command()
        assert saved == []
        assert "No changes." in capsys.readouterr().out

        # Global: disabling alpha keeps hidden disabled names and counts only visible rows.
        with (
            patch("hermes_cli.skills_config._select_platform", return_value=None),
            patch("builtins.input", return_value="1"),
            patch("hermes_cli.curses_ui.curses_checklist", lambda _t, _l, _pre, **_kw: set()),
        ):
            sc.skills_command()
        assert len(saved) == 1
        assert saved[0]["skills"]["disabled"] == ["alpha", "beta", "ghost", "revoked-hidden"]
        assert "0 enabled, 2 disabled" in capsys.readouterr().out

        # Per-platform: Esc saves nothing, and toggling preserves both global and platform hidden names.
        saved.clear()
        monkeypatch.setattr(
            sc,
            "load_config",
            lambda: {
                "skills": {
                    "disabled": ["global-hidden"],
                    "platform_disabled": {"telegram": ["tg-hidden", "revoked-hidden"]},
                },
            },
        )
        with (
            patch("hermes_cli.skills_config._select_platform", return_value="telegram"),
            patch("builtins.input", return_value="1"),
            patch("hermes_cli.curses_ui.curses_checklist", lambda _t, _l, pre, **kw: set(kw["cancel_returns"])),
        ):
            sc.skills_command()
        assert saved == []
        assert "No changes." in capsys.readouterr().out

        with (
            patch("hermes_cli.skills_config._select_platform", return_value="telegram"),
            patch("builtins.input", return_value="1"),
            patch("hermes_cli.curses_ui.curses_checklist", lambda _t, _l, _pre, **_kw: {1}),
        ):
            sc.skills_command()
        assert len(saved) == 1
        assert saved[0]["skills"]["disabled"] == ["global-hidden"]
        assert saved[0]["skills"]["platform_disabled"]["telegram"] == [
            "alpha", "global-hidden", "revoked-hidden", "tg-hidden",
        ]
        assert "1 enabled, 1 disabled" in capsys.readouterr().out
