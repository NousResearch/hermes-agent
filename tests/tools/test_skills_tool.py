"""Tests for tools/skills_tool.py — skill discovery and viewing."""

import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given, settings, strategies as hst

import tools.skills_tool as skills_tool_module
from tools.skills_tool import (
    _get_required_environment_variables,
    _parse_frontmatter,
    _parse_tags,
    _get_category_from_path,
    find_all_skills,
    skill_matches_platform,
    skills_list,
    skill_view,
    MAX_DESCRIPTION_LENGTH,
)


def _make_skill(
    skills_dir, name, frontmatter_extra="", body="Step 1: Do the thing.", category=None
):
    """Helper to create a minimal skill directory."""
    if category:
        skill_dir = skills_dir / category / name
    else:
        skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    content = f"""\
---
name: {name}
description: Description for {name}.
{frontmatter_extra}---

# {name}

{body}
"""
    (skill_dir / "SKILL.md").write_text(content)
    return skill_dir


def _symlink_category(skills_dir: Path, linked_root: Path, category: str) -> Path:
    """Create a category symlink under skills_dir pointing outside the tree."""
    external_category = linked_root / category
    external_category.mkdir(parents=True, exist_ok=True)
    symlink_path = skills_dir / category
    try:
        symlink_path.symlink_to(external_category, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable in test environment: {exc}")
    return external_category


# ---------------------------------------------------------------------------
# _parse_frontmatter
# ---------------------------------------------------------------------------


class TestParseFrontmatter:
    def test_valid_and_nested_frontmatter(self):
        content = "---\nname: test\ndescription: A test.\n---\n\n# Body\n"
        fm, body = _parse_frontmatter(content)
        assert fm["name"] == "test"
        assert fm["description"] == "A test."
        assert "# Body" in body

        nested = "---\nname: test\nmetadata:\n  hermes:\n    tags: [a, b]\n---\n\nBody.\n"
        fm, _ = _parse_frontmatter(nested)
        assert fm["metadata"]["hermes"]["tags"] == ["a", "b"]


    def test_utf8_bom_frontmatter(self):
        """A leading UTF-8 BOM (Windows Notepad / PowerShell ``>`` save) must
        not drop the frontmatter. Confirms the fix reaches the tools/ surface
        via the _parse_frontmatter re-export."""
        bom = chr(0xFEFF)
        content = bom + "---\nname: test\ndescription: A test.\n---\n\n# Body\n"
        fm, body = _parse_frontmatter(content)
        assert fm["name"] == "test"
        assert fm["description"] == "A test."
        assert not body.startswith(bom)


# ---------------------------------------------------------------------------
# _parse_tags
# ---------------------------------------------------------------------------


class TestParseTags:
    def test_accepted_input_forms(self):
        assert _parse_tags(["a", "b", "c"]) == ["a", "b", "c"]
        assert _parse_tags("a, b, c") == ["a", "b", "c"]
        assert _parse_tags("[a, b, c]") == ["a", "b", "c"]
        # Quotes are stripped.
        result = _parse_tags("\"tag1\", 'tag2'")
        assert "tag1" in result
        assert "tag2" in result

    def test_empty_and_blank_items_dropped(self):
        assert _parse_tags("") == []
        assert _parse_tags(None) == []
        assert _parse_tags([]) == []
        assert _parse_tags([None, "", "valid"]) == ["valid"]


class TestRequiredEnvironmentVariablesNormalization:
    def test_parses_new_metadata_and_normalizes_legacy_prerequisites(self):
        frontmatter = {
            "required_environment_variables": [
                {
                    "name": "TENOR_API_KEY",
                    "prompt": "Tenor API key",
                    "help": "Get a key from https://developers.google.com/tenor",
                    "required_for": "full functionality",
                }
            ]
        }
        assert _get_required_environment_variables(frontmatter) == [
            {
                "name": "TENOR_API_KEY",
                "prompt": "Tenor API key",
                "help": "Get a key from https://developers.google.com/tenor",
                "required_for": "full functionality",
            }
        ]

        legacy = {"prerequisites": {"env_vars": ["TENOR_API_KEY"]}}
        assert _get_required_environment_variables(legacy) == [
            {
                "name": "TENOR_API_KEY",
                "prompt": "Enter value for TENOR_API_KEY",
            }
        ]

    def test_empty_env_file_value_is_treated_as_missing(self, monkeypatch):
        monkeypatch.setenv("FILLED_KEY", "value")
        monkeypatch.setenv("EMPTY_HOST_KEY", "")

        from tools.skills_tool import _is_env_var_persisted

        assert _is_env_var_persisted("EMPTY_FILE_KEY", {"EMPTY_FILE_KEY": ""}) is False
        assert (
            _is_env_var_persisted("FILLED_FILE_KEY", {"FILLED_FILE_KEY": "x"}) is True
        )
        assert _is_env_var_persisted("EMPTY_HOST_KEY", {}) is False
        assert _is_env_var_persisted("FILLED_KEY", {}) is True

    def test_active_profile_secret_scope_satisfies_requirement(self):
        """Cron workers must accept a value hydrated from this profile's vault."""
        from agent import secret_scope
        from tools.skills_tool import _is_env_var_persisted

        secret_scope.set_multiplex_active(True)
        token = secret_scope.set_secret_scope({"VAULT_SKILL_API_KEY": "vault-value"})
        try:
            assert _is_env_var_persisted("VAULT_SKILL_API_KEY", {}) is True
        finally:
            secret_scope.reset_secret_scope(token)
            secret_scope.set_multiplex_active(False)

    def test_unscoped_multiplex_requirement_does_not_read_process_environment(self, monkeypatch):
        """A worker without a profile scope must keep the fail-closed boundary."""
        from agent import secret_scope
        from tools.skills_tool import _is_env_var_persisted

        monkeypatch.setenv("OTHER_PROFILE_SKILL_API_KEY", "other-profile-value")
        secret_scope.set_multiplex_active(True)
        try:
            assert _is_env_var_persisted("OTHER_PROFILE_SKILL_API_KEY", {}) is False
        finally:
            secret_scope.set_multiplex_active(False)

    def test_blank_env_placeholder_does_not_shadow_process_env_value(self, monkeypatch):
        """An empty ``.env`` line is a placeholder (``KEY=``), not a value: a key
        injected into the process env (Bitwarden, ``op run``, systemd) must still
        satisfy the requirement instead of being shadowed by the blank entry."""
        monkeypatch.setenv("BWS_INJECTED_KEY", "bws-value")
        from tools.skills_tool import _is_env_var_persisted

        assert _is_env_var_persisted("BWS_INJECTED_KEY", {"BWS_INJECTED_KEY": ""}) is True
        # A blank entry with no source anywhere else stays missing.
        monkeypatch.delenv("BWS_INJECTED_KEY", raising=False)
        assert _is_env_var_persisted("BWS_INJECTED_KEY", {"BWS_INJECTED_KEY": ""}) is False

    def test_blank_env_placeholder_does_not_shadow_profile_scope_value(self):
        """Under multiplexing, a name hydrated into the profile scope satisfies the
        requirement even when the profile's ``.env`` carries a blank placeholder."""
        from agent import secret_scope
        from tools.skills_tool import _is_env_var_persisted

        secret_scope.set_multiplex_active(True)
        token = secret_scope.set_secret_scope({"VAULT_SKILL_API_KEY": "vault-value"})
        try:
            assert _is_env_var_persisted(
                "VAULT_SKILL_API_KEY", {"VAULT_SKILL_API_KEY": ""}) is True
        finally:
            secret_scope.reset_secret_scope(token)
            secret_scope.set_multiplex_active(False)


# ---------------------------------------------------------------------------
# _get_category_from_path
# ---------------------------------------------------------------------------


class TestGetCategoryFromPath:
    def test_category_derived_from_layout(self, tmp_path):
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            categorized = tmp_path / "mlops" / "axolotl" / "SKILL.md"
            categorized.parent.mkdir(parents=True)
            categorized.touch()
            assert _get_category_from_path(categorized) == "mlops"

            top_level = tmp_path / "my-skill" / "SKILL.md"
            top_level.parent.mkdir(parents=True)
            top_level.touch()
            assert _get_category_from_path(top_level) is None

        # Paths outside SKILLS_DIR have no category.
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path / "skills"):
            assert _get_category_from_path(tmp_path / "other" / "SKILL.md") is None


# ---------------------------------------------------------------------------
# find_all_skills
# ---------------------------------------------------------------------------


class TestFindAllSkills:
    def test_finds_skills_and_skips_non_skill_trees(self, tmp_path):
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(tmp_path, "skill-a")
            _make_skill(tmp_path, "skill-b")
            _make_skill(tmp_path, "axolotl", category="mlops")

            # .git internals are not skills.
            git_dir = tmp_path / ".git" / "fake-skill"
            git_dir.mkdir(parents=True)
            (git_dir / "SKILL.md").write_text(
                "---\nname: fake\ndescription: x\n---\n\nBody.\n"
            )
            # Neither are skills vendored inside a nested virtualenv.
            typer_skill = (
                tmp_path
                / "bring"
                / "scripts"
                / ".venv"
                / "lib"
                / "python3.13"
                / "site-packages"
                / "typer"
                / ".agents"
                / "skills"
                / "typer"
            )
            typer_skill.mkdir(parents=True)
            (typer_skill / "SKILL.md").write_text(
                "---\nname: typer\ndescription: Should not be discovered.\n---\n",
                encoding="utf-8",
            )

            skills = find_all_skills()

        assert {s["name"] for s in skills} == {"skill-a", "skill-b", "axolotl"}
        assert [s["category"] for s in skills if s["name"] == "axolotl"] == ["mlops"]


    def test_description_falls_back_to_body_and_is_truncated(self, tmp_path):
        no_desc = tmp_path / "no-desc"
        no_desc.mkdir()
        (no_desc / "SKILL.md").write_text(
            "---\nname: no-desc\n---\n\n# Heading\n\nFirst paragraph.\n"
        )
        long_dir = tmp_path / "long-desc"
        long_dir.mkdir()
        (long_dir / "SKILL.md").write_text(
            f"---\nname: long\ndescription: {'x' * (MAX_DESCRIPTION_LENGTH + 100)}\n---\n\nBody.\n"
        )

        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            skills = {s["name"]: s for s in find_all_skills()}

        # If no description in frontmatter, the first non-header line is used.
        assert skills["no-desc"]["description"] == "First paragraph."
        assert len(skills["long"]["description"]) <= MAX_DESCRIPTION_LENGTH

    def test_finds_skills_in_symlinked_category_dir(self, tmp_path):
        external_root = tmp_path / "repo"
        skills_root = tmp_path / "skills"
        skills_root.mkdir()

        external_category = _symlink_category(skills_root, external_root, "linked")
        _make_skill(external_category.parent, "knowledge-brain", category="linked")

        with patch("tools.skills_tool.SKILLS_DIR", skills_root):
            skills = find_all_skills()

        assert [s["name"] for s in skills] == ["knowledge-brain"]
        assert skills[0]["category"] == "linked"


# ---------------------------------------------------------------------------
# skills_list
# ---------------------------------------------------------------------------


class TestSkillsList:
    def test_empty_creates_directory(self, tmp_path):
        skills_dir = tmp_path / "skills"
        with patch("tools.skills_tool.SKILLS_DIR", skills_dir):
            raw = skills_list()
        result = json.loads(raw)
        assert result["success"] is True
        assert result["skills"] == []
        assert skills_dir.exists()

    def test_category_filter(self, tmp_path):
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(tmp_path, "skill-a", category="devops")
            _make_skill(tmp_path, "skill-b", category="mlops")
            all_result = json.loads(skills_list())
            filtered = json.loads(skills_list(category="devops"))

        assert all_result["count"] == 2
        assert filtered["count"] == 1
        assert filtered["skills"][0]["name"] == "skill-a"

    def test_category_filter_finds_symlinked_category(self, tmp_path):
        external_root = tmp_path / "repo"
        skills_root = tmp_path / "skills"
        skills_root.mkdir()

        external_category = _symlink_category(skills_root, external_root, "linked")
        _make_skill(external_category.parent, "knowledge-brain", category="linked")

        with patch("tools.skills_tool.SKILLS_DIR", skills_root):
            raw = skills_list(category="linked")

        result = json.loads(raw)
        assert result["success"] is True
        assert result["count"] == 1
        assert result["categories"] == ["linked"]
        assert result["skills"][0]["name"] == "knowledge-brain"


# ---------------------------------------------------------------------------
# skill_view
# ---------------------------------------------------------------------------


class TestSkillView:
    def test_view_resolves_by_dir_name_and_frontmatter_name(self, tmp_path):
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(
                tmp_path,
                "my-skill",
                frontmatter_extra="metadata:\n  hermes:\n    tags: [fine-tuning, llm]\n",
            )
            # The on-disk directory ("alias-dir") differs from the skill's
            # frontmatter name ("real-skill-name"). skills_list() exposes the
            # frontmatter name, so skill_view(name) must resolve it too.
            alias_dir = tmp_path / "alias-dir"
            alias_dir.mkdir(parents=True, exist_ok=True)
            (alias_dir / "SKILL.md").write_text(
                "---\n"
                "name: real-skill-name\n"
                "description: A skill whose directory name differs from its name.\n"
                "---\n\n"
                "# real-skill-name\n\n"
                "Step 1: Do the thing.\n"
            )
            by_dir = json.loads(skill_view("my-skill"))
            by_name = json.loads(skill_view("real-skill-name"))

        assert by_dir["success"] is True
        assert by_dir["name"] == "my-skill"
        assert "Step 1" in by_dir["content"]
        assert "fine-tuning" in by_dir["tags"]
        assert "llm" in by_dir["tags"]

        assert by_name["success"] is True
        assert "Step 1" in by_name["content"]

    def test_registered_view_tracks_use_with_task_and_session(self, tmp_path):
        from tools.skills_tool import _skill_view_with_bump

        with (
            patch("tools.skills_tool.SKILLS_DIR", tmp_path),
            patch("tools.skill_usage.bump_use") as bump_use,
        ):
            _make_skill(tmp_path, "my-skill")
            raw = _skill_view_with_bump(
                {"name": "my-skill"},
                task_id="task-view",
                session_id="session-view",
            )

        assert json.loads(raw)["success"] is True
        bump_use.assert_called_once_with(
            "my-skill",
            viewed=True,
            task_id="task-view",
            session_id="session-view",
        )


    def test_view_skill_with_date_metadata(self, tmp_path):
        # Unquoted YAML dates under metadata: parse as datetime.date, which
        # json.dumps cannot serialize — skill_view must still succeed and
        # return the date as an ISO string.
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(
                tmp_path,
                "dated-skill",
                frontmatter_extra="metadata:\n  released: 2025-12-01\n",
            )
            raw = skill_view("dated-skill")
        result = json.loads(raw)
        assert result["success"] is True
        assert result["metadata"]["released"] == "2025-12-01"


    def test_view_reference_files(self, tmp_path):
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            skill_dir = _make_skill(tmp_path, "my-skill")
            refs_dir = skill_dir / "references"
            refs_dir.mkdir()
            (refs_dir / "api.md").write_text("# API Docs\nEndpoint info.")

            existing = json.loads(skill_view("my-skill", file_path="references/api.md"))
            missing = json.loads(skill_view("my-skill", file_path="references/nope.md"))
            skill = json.loads(skill_view("my-skill"))

        assert existing["success"] is True
        assert "Endpoint info" in existing["content"]
        assert missing["success"] is False
        # The skill view advertises what else can be opened.
        assert skill["linked_files"] is not None
        assert "references" in skill["linked_files"]

    def test_view_file_path_directory_returns_available_files(self, tmp_path):
        """Requesting a directory (e.g. 'references') must not raise.

        Regression: the local-skill file_path branch checked
        ``target_file.exists()`` and fell through to ``read_text()`` on a
        directory, surfacing a raw ``[Errno 21] Is a directory`` error from
        deep inside the OS instead of the helpful not-found payload with
        available_files that a missing file gets. The plugin-skill sibling
        branch already gates on ``is_file()``; this aligns the local path.
        """
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            skill_dir = _make_skill(tmp_path, "my-skill")
            refs_dir = skill_dir / "references"
            refs_dir.mkdir()
            (refs_dir / "api.md").write_text("# API Docs\nEndpoint info.")

            result = json.loads(skill_view("my-skill", file_path="references"))

        assert result["success"] is False
        assert "not found" in result["error"]
        # The caller gets the same helpful listing as a truly missing file.
        assert "references/api.md" in result["available_files"]["references"]

    @pytest.mark.require_symlinks
    def test_view_lists_only_files_inside_the_skill(self, tmp_path):
        """A support dir (or a file in one) linked to a place outside the skill is not listed: the
        names there are not the skill's, and skill_view refuses to read them. Links that stay
        inside the skill keep working."""
        outside = tmp_path / "outside"
        (outside / "sub").mkdir(parents=True)
        for name in ("payload.py", "secret.md", "sub/deep.md"):
            (outside / name).write_text("outside")
        skills = tmp_path / "skills"
        skill_dir = _make_skill(skills, "redirected")
        for sub in ("scripts", "references", "assets"):
            (skill_dir / sub).symlink_to(outside, target_is_directory=True)
        inner = skill_dir / "inner"
        inner.mkdir()
        (inner / "kept.md").write_text("kept")
        (skill_dir / "templates").symlink_to(inner, target_is_directory=True)
        # The outside place is not walked at all, so a link there back into the skill adds nothing.
        (outside / "back.md").symlink_to(inner / "kept.md")

        mixed = _make_skill(skills, "mixed")
        (mixed / "assets").mkdir()
        (mixed / "assets" / "own.txt").write_text("own")
        (mixed / "assets" / "out.txt").symlink_to(outside / "secret.md")
        (mixed / "assets" / "in.txt").symlink_to(mixed / "assets" / "own.txt")
        # A link loop must not break the view (Path.resolve raises on one before Python 3.13).
        (mixed / "templates").mkdir()
        (mixed / "templates" / "loop.md").symlink_to(mixed / "templates" / "loop.md")

        with patch("tools.skills_tool.SKILLS_DIR", skills):
            redirected = json.loads(skill_view("redirected"))
            listing = json.loads(skill_view("mixed"))
            missing = json.loads(skill_view("mixed", file_path="references/nope.md"))

        assert redirected["success"] is True and listing["success"] is True
        assert redirected["linked_files"] == {"templates": ["templates/kept.md"]}
        assert sorted(listing["linked_files"]["assets"]) == ["assets/in.txt", "assets/own.txt"]
        assert sorted(missing["available_files"]["assets"]) == ["assets/in.txt", "assets/own.txt"]

    @pytest.mark.require_symlinks
    def test_view_of_a_linked_skill_dir_still_lists_its_files(self, tmp_path):
        """A whole skill linked in from a shared location is one skill: its own files stay listed."""
        shared = _make_skill(tmp_path / "shared", "team-skill")
        (shared / "scripts").mkdir()
        (shared / "scripts" / "run.py").write_text("print('ok')")
        skills = tmp_path / "skills"
        skills.mkdir()
        (skills / "team-skill").symlink_to(shared, target_is_directory=True)

        with patch("tools.skills_tool.SKILLS_DIR", skills):
            result = json.loads(skill_view("team-skill"))

        assert result["linked_files"] == {"scripts": ["scripts/run.py"]}

    def test_disabled_skill_blocked_enabled_allowed(self, tmp_path):
        with (
            patch("tools.skills_tool.SKILLS_DIR", tmp_path),
            patch("tools.skills_tool._is_skill_disabled", return_value=True),
        ):
            _make_skill(tmp_path, "hidden-skill")
            blocked = json.loads(skill_view("hidden-skill"))
        assert blocked["success"] is False
        assert "disabled" in blocked["error"].lower()

        with (
            patch("tools.skills_tool.SKILLS_DIR", tmp_path),
            patch("tools.skills_tool._is_skill_disabled", return_value=False),
        ):
            _make_skill(tmp_path, "active-skill")
            allowed = json.loads(skill_view("active-skill"))
        assert allowed["success"] is True

    def test_view_finds_skill_in_symlinked_category_dir(self, tmp_path):
        external_root = tmp_path / "repo"
        skills_root = tmp_path / "skills"
        skills_root.mkdir()

        external_category = _symlink_category(skills_root, external_root, "linked")
        _make_skill(external_category.parent, "knowledge-brain", category="linked")

        with patch("tools.skills_tool.SKILLS_DIR", skills_root):
            raw = skill_view("knowledge-brain")

        result = json.loads(raw)
        assert result["success"] is True
        assert result["name"] == "knowledge-brain"


class TestSkillViewSecureSetupOnLoad:
    def test_requests_missing_required_env_and_continues(self, tmp_path, monkeypatch):
        monkeypatch.delenv("TENOR_API_KEY", raising=False)
        calls = []

        def fake_secret_callback(var_name, prompt, metadata=None):
            calls.append(
                {
                    "var_name": var_name,
                    "prompt": prompt,
                    "metadata": metadata,
                }
            )
            os.environ[var_name] = "stored-in-test"
            return {
                "success": True,
                "stored_as": var_name,
                "validated": False,
                "skipped": False,
            }

        monkeypatch.setattr(
            skills_tool_module,
            "_secret_capture_callback",
            fake_secret_callback,
            raising=False,
        )

        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(
                tmp_path,
                "gif-search",
                frontmatter_extra=(
                    "required_environment_variables:\n"
                    "  - name: TENOR_API_KEY\n"
                    "    prompt: Tenor API key\n"
                    "    help: Get a key from https://developers.google.com/tenor\n"
                    "    required_for: full functionality\n"
                ),
            )
            raw = skill_view("gif-search")

        result = json.loads(raw)
        assert result["success"] is True
        assert result["name"] == "gif-search"
        assert calls == [
            {
                "var_name": "TENOR_API_KEY",
                "prompt": "Tenor API key",
                "metadata": {
                    "skill_name": "gif-search",
                    "help": "Get a key from https://developers.google.com/tenor",
                    "required_for": "full functionality",
                },
            }
        ]
        assert result["required_environment_variables"][0]["name"] == "TENOR_API_KEY"
        assert result["setup_skipped"] is False

    def test_allows_skipping_secure_setup_and_still_loads(self, tmp_path, monkeypatch):
        monkeypatch.delenv("TENOR_API_KEY", raising=False)

        def fake_secret_callback(var_name, prompt, metadata=None):
            return {
                "success": True,
                "stored_as": var_name,
                "validated": False,
                "skipped": True,
            }

        monkeypatch.setattr(
            skills_tool_module,
            "_secret_capture_callback",
            fake_secret_callback,
            raising=False,
        )

        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(
                tmp_path,
                "gif-search",
                frontmatter_extra=(
                    "required_environment_variables:\n"
                    "  - name: TENOR_API_KEY\n"
                    "    prompt: Tenor API key\n"
                ),
            )
            raw = skill_view("gif-search")

        result = json.loads(raw)
        assert result["success"] is True
        assert result["setup_skipped"] is True
        assert result["content"].startswith("---")

# ---------------------------------------------------------------------------
# skill_matches_platform
# ---------------------------------------------------------------------------


class TestSkillMatchesPlatform:
    """Tests for the platforms frontmatter field filtering."""

    def test_missing_or_empty_platforms_matches_everything(self):
        assert skill_matches_platform({}) is True
        assert skill_matches_platform({"name": "foo"}) is True
        assert skill_matches_platform({"platforms": []}) is True
        assert skill_matches_platform({"platforms": None}) is True


    def test_string_form_case_insensitive_and_unknown_platforms(self):
        # Host-native: tag with the running platform (no sys.platform faking).
        host = sys.platform
        # A single string value is treated as a one-element list; case-insensitive.
        assert skill_matches_platform({"platforms": host.upper()}) is True
        assert skill_matches_platform({"platforms": [host.title()]}) is True
        assert skill_matches_platform({"platforms": "plan9"}) is False
        assert skill_matches_platform({"platforms": ["plan9"]}) is False


# ---------------------------------------------------------------------------
# find_all_skills — platform filtering integration
# ---------------------------------------------------------------------------


class TestFindAllSkillsPlatformFiltering:
    """Test that find_all_skills respects the platforms field."""

    def test_discovery_filters_on_platform(self, tmp_path):
        # Host-native: a skill tagged only for a platform that is never the
        # host is hidden; untagged and host-including skills are listed.
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(tmp_path, "universal-skill")
            _make_skill(tmp_path, "other-only", frontmatter_extra="platforms: [plan9]\n")
            _make_skill(
                tmp_path, "cross-plat", frontmatter_extra=f"platforms: [plan9, {sys.platform}]\n"
            )
            names = {s["name"] for s in find_all_skills()}

        assert names == {"universal-skill", "cross-plat"}


# ---------------------------------------------------------------------------
# find_all_skills — env-var prerequisites must not change the listing
# ---------------------------------------------------------------------------


class TestFindAllSkillsSecureSetup:
    def test_listing_shape_independent_of_env_var_prereqs(self, tmp_path, monkeypatch):
        # A remote backend must not be probed just to build the listing.
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.delenv("NONEXISTENT_API_KEY_XYZ", raising=False)
        monkeypatch.setenv("MY_PRESENT_KEY", "val")

        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(
                tmp_path,
                "needs-key",
                frontmatter_extra="prerequisites:\n  env_vars: [NONEXISTENT_API_KEY_XYZ]\n",
            )
            _make_skill(
                tmp_path,
                "has-key",
                frontmatter_extra="prerequisites:\n  env_vars: [MY_PRESENT_KEY]\n",
            )
            _make_skill(tmp_path, "simple-skill")
            skills = find_all_skills()

        assert {s["name"] for s in skills} == {"needs-key", "has-key", "simple-skill"}
        for skill in skills:
            assert "readiness_status" not in skill
            assert "missing_prerequisites" not in skill


class TestSkillViewPrerequisites:
    def test_legacy_prerequisites_expose_required_env_setup_metadata(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("MISSING_KEY_XYZ", raising=False)
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(
                tmp_path,
                "gated-skill",
                frontmatter_extra="prerequisites:\n  env_vars: [MISSING_KEY_XYZ]\n",
            )
            raw = skill_view("gated-skill")
        result = json.loads(raw)
        assert result["success"] is True
        assert result["setup_needed"] is True
        assert result["missing_required_environment_variables"] == ["MISSING_KEY_XYZ"]
        assert result["required_environment_variables"] == [
            {
                "name": "MISSING_KEY_XYZ",
                "prompt": "Enter value for MISSING_KEY_XYZ",
            }
        ]


    def test_remote_backend_treats_persisted_env_as_available(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("TERMINAL_ENV", "docker")

        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(
                tmp_path,
                "remote-ready",
                frontmatter_extra="prerequisites:\n  env_vars: [PERSISTED_REMOTE_KEY]\n",
            )
            from hermes_cli.config import save_env_value

            save_env_value("PERSISTED_REMOTE_KEY", "persisted-value")
            monkeypatch.delenv("PERSISTED_REMOTE_KEY", raising=False)
            raw = skill_view("remote-ready")

        result = json.loads(raw)
        assert result["success"] is True
        assert result["setup_needed"] is False
        assert result["missing_required_environment_variables"] == []
        assert result["readiness_status"] == "available"

    def test_no_setup_metadata_when_no_required_envs(self, tmp_path):
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(tmp_path, "plain-skill")
            raw = skill_view("plain-skill")
        result = json.loads(raw)
        assert result["success"] is True
        assert result["setup_needed"] is False
        assert result["required_environment_variables"] == []

    def test_skill_view_treats_backend_only_env_as_setup_needed(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("TERMINAL_ENV", "docker")

        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(
                tmp_path,
                "backend-ready",
                frontmatter_extra="prerequisites:\n  env_vars: [BACKEND_ONLY_KEY]\n",
            )
            raw = skill_view("backend-ready")
        result = json.loads(raw)
        assert result["success"] is True
        assert result["setup_needed"] is True
        assert result["missing_required_environment_variables"] == ["BACKEND_ONLY_KEY"]

    def test_local_env_missing_keeps_setup_needed(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TERMINAL_ENV", "local")
        monkeypatch.delenv("SHELL_ONLY_KEY", raising=False)

        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(
                tmp_path,
                "shell-ready",
                frontmatter_extra="prerequisites:\n  env_vars: [SHELL_ONLY_KEY]\n",
            )
            raw = skill_view("shell-ready")

        result = json.loads(raw)
        assert result["success"] is True
        assert result["setup_needed"] is True
        assert result["missing_required_environment_variables"] == ["SHELL_ONLY_KEY"]
        assert result["readiness_status"] == "setup_needed"

    @pytest.mark.parametrize(
        "backend",
        ["ssh", "daytona", "docker", "modal", "vercel_sandbox"],
    )
    def test_remote_backend_becomes_available_after_local_secret_capture(
        self, tmp_path, monkeypatch, backend
    ):
        monkeypatch.setenv("TERMINAL_ENV", backend)
        monkeypatch.delenv("TENOR_API_KEY", raising=False)
        calls = []

        def fake_secret_callback(var_name, prompt, metadata=None):
            calls.append((var_name, prompt, metadata))
            os.environ[var_name] = "captured-locally"
            return {
                "success": True,
                "stored_as": var_name,
                "validated": False,
                "skipped": False,
            }

        monkeypatch.setattr(
            skills_tool_module,
            "_secret_capture_callback",
            fake_secret_callback,
            raising=False,
        )

        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(
                tmp_path,
                "gif-search",
                frontmatter_extra=(
                    "required_environment_variables:\n"
                    "  - name: TENOR_API_KEY\n"
                    "    prompt: Tenor API key\n"
                ),
            )
            raw = skill_view("gif-search")

        result = json.loads(raw)
        assert result["success"] is True
        assert len(calls) == 1
        assert result["setup_needed"] is False
        assert result["readiness_status"] == "available"
        assert result["missing_required_environment_variables"] == []
        assert "setup_note" not in result


    def test_legacy_flat_md_skill_preserves_frontmatter_metadata(self, tmp_path):
        flat_skill = tmp_path / "legacy-skill.md"
        flat_skill.write_text(
            """\
---
name: legacy-flat
description: Legacy flat skill.
metadata:
  hermes:
    tags: [legacy, flat]
required_environment_variables:
  - name: LEGACY_KEY
    prompt: Legacy key
---

# Legacy Flat

Do the legacy thing.
""",
            encoding="utf-8",
        )

        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            raw = skill_view("legacy-skill")

        result = json.loads(raw)
        assert result["success"] is True
        assert result["name"] == "legacy-flat"
        assert result["description"] == "Legacy flat skill."
        assert result["tags"] == ["legacy", "flat"]
        assert result["required_environment_variables"] == [
            {"name": "LEGACY_KEY", "prompt": "Legacy key"}
        ]

    def test_successful_secret_capture_reloads_empty_env_placeholder(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("TERMINAL_ENV", "local")
        monkeypatch.delenv("TENOR_API_KEY", raising=False)

        def fake_secret_callback(var_name, prompt, metadata=None):
            from hermes_cli.config import save_env_value

            save_env_value(var_name, "captured-value")
            return {
                "success": True,
                "stored_as": var_name,
                "validated": False,
                "skipped": False,
            }

        monkeypatch.setattr(
            skills_tool_module,
            "_secret_capture_callback",
            fake_secret_callback,
            raising=False,
        )

        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            _make_skill(
                tmp_path,
                "gif-search",
                frontmatter_extra=(
                    "required_environment_variables:\n"
                    "  - name: TENOR_API_KEY\n"
                    "    prompt: Tenor API key\n"
                ),
            )
            from hermes_cli.config import save_env_value

            save_env_value("TENOR_API_KEY", "")
            raw = skill_view("gif-search")

        result = json.loads(raw)
        assert result["success"] is True
        assert result["setup_needed"] is False
        assert result["missing_required_environment_variables"] == []
        assert result["readiness_status"] == "available"


class TestSkillViewCollisionDetection:
    """Regression tests for skill_view name collision handling.

    When a skill name resolves to multiple paths across the local skills
    dir and external_dirs, skill_view must refuse to guess. Silent
    shadowing — where ``/skills`` shows the local version but
    ``skill_view`` loads the external one — is the bug class this guards
    against. Reproduces with `skills.external_dirs` registered in
    config.yaml and a same-name skill nested under a category locally.

    Adapted from a regression suite originally proposed by @polkn in PR
    #6136 (which used local-first precedence). The collision-refusal
    behavior preserves the same protection without silently picking a
    side, and gives the user an actionable hint (use the categorized
    path) to recover.
    """

    def _patch_dirs(self, local_dir, external_dirs):
        """Patch SKILLS_DIR (module-level) and get_external_skills_dirs at source."""
        return (
            patch("tools.skills_tool.SKILLS_DIR", local_dir),
            patch(
                "agent.skill_utils.get_external_skills_dirs",
                return_value=list(external_dirs),
            ),
        )

    @pytest.mark.parametrize("winner_tier, loser_tier, winner_rel, loser_rel, lookup", [
        # The original 59da8ec4e scenario (nested local + top-level external) used to refuse; the
        # documented precedence now picks local, matching skills_list / the prompt index / slash.
        ("local", "external", "foundations/runtime/explore-codebase", "explore-codebase", "explore-codebase"),
        # Same relative path in both roots: on main no identifier could load either copy.
        ("local", "external", "productivity/xdup", "productivity/xdup", "productivity/xdup"),
        ("local", "external", "productivity/xdup", "productivity/xdup", "xdup"),
        ("create_dir", "external", "brain/note", "note", "note"),
        ("local", "create_dir", "note", "brain/note", "note"),
        ("project", "local", "deploy", "ops/deploy", "deploy"),
    ])
    def test_higher_tier_wins_cross_directory_collision(
            self, tmp_path, caplog, winner_tier, loser_tier, winner_rel, loser_rel, lookup):
        """project > local > create_dir > external: the higher tier loads, the shadowed copy is
        reported by skills_list neither as a row nor as a guess, and a warning names it."""
        from agent import skill_utils
        tiers = {t: tmp_path / t for t in ("project", "local", "create_dir", "external")}
        for root in tiers.values():
            root.mkdir()
        for tier, rel in ((winner_tier, winner_rel), (loser_tier, loser_rel)):
            *cat, leaf = rel.split("/")
            _make_skill(tiers[tier], leaf, category="/".join(cat) or None,
                        frontmatter_extra=f"x-tier: {tier}\n", body=f"{tier.upper()} VERSION")
        p1, p2 = self._patch_dirs(tiers["local"], [tiers["external"]])
        with p1, p2, caplog.at_level("WARNING"), \
                patch.object(skill_utils, "get_skill_create_dir", return_value=tiers["create_dir"]), \
                patch.object(skill_utils, "get_project_skills_dirs", return_value=[tiers["project"]]), \
                patch.object(skill_utils, "iter_project_skill_files",
                             lambda d: skill_utils.iter_skill_index_files(d, "SKILL.md")):
            skills_tool_module._SKILLS_CACHE.clear()
            skill_utils._SHADOW_CHECKED.clear()
            result = json.loads(skill_view(lookup))
            listed = json.loads(skills_list())["skills"]

        assert result["success"] is True, result
        assert f"{winner_tier.upper()} VERSION" in result["content"]
        assert f"{loser_tier.upper()} VERSION" not in result["content"]
        leaf = winner_rel.rsplit("/", 1)[-1]
        assert [s["name"] for s in listed if s["name"].endswith(leaf)] == [leaf]
        assert any("shadowed" in r.getMessage() and str(tiers[loser_tier]) in r.getMessage()
                   for r in caplog.records)

    def test_support_markdown_does_not_collide_with_real_skill(self, tmp_path):
        """Supporting reference docs named <skill>.md are not skills.

        A real-world regression had creative/sketch/SKILL.md become
        unloadable because another skill carried
        references/styles/sketch.md. Support files are loaded via
        skill_view(skill, file_path=...), not as bare skill names.
        """
        local_dir = tmp_path / "local"
        external_dir = tmp_path / "external"
        local_dir.mkdir()
        external_dir.mkdir()

        _make_skill(local_dir, "article-illustrator", category="creative")
        support_file = (
            local_dir
            / "creative"
            / "article-illustrator"
            / "references"
            / "styles"
            / "sketch.md"
        )
        support_file.parent.mkdir(parents=True, exist_ok=True)
        support_file.write_text("# Sketch style support doc\n")
        _make_skill(local_dir, "sketch", category="creative", body="REAL SKETCH SKILL")

        p1, p2 = self._patch_dirs(local_dir, [external_dir])
        with p1, p2:
            raw = skill_view("sketch")

        result = json.loads(raw)
        assert result["success"] is True
        assert result["path"] == os.path.join("creative", "sketch", "SKILL.md")
        assert "REAL SKETCH SKILL" in result["content"]


    def test_package_owned_markdown_does_not_collide_with_real_skill(self, tmp_path):
        local_dir = tmp_path / "local"
        local_dir.mkdir()
        _make_skill(local_dir, "research", body="REAL RESEARCH SKILL")
        _make_skill(local_dir, "example", category="character")
        prompt = local_dir / "character" / "example" / "prompts" / "research.md"
        prompt.parent.mkdir()
        prompt.write_text("# Internal research prompt\n", encoding="utf-8")

        p1, p2 = self._patch_dirs(local_dir, [])
        with p1, p2:
            raw = skill_view("research")
            internal_raw = skill_view("character/example/prompts/research")

        result = json.loads(raw)
        assert result["success"] is True
        assert Path(result["path"]).parts == ("research", "SKILL.md")
        assert "REAL RESEARCH SKILL" in result["content"]
        assert json.loads(internal_raw)["success"] is False

    def test_categorized_legacy_flat_markdown_remains_loadable(self, tmp_path):
        category = tmp_path / "legacy"
        category.mkdir()
        (category / "research.md").write_text(
            "---\nname: research\ndescription: Legacy research skill.\n---\n",
            encoding="utf-8",
        )

        p1, p2 = self._patch_dirs(tmp_path, [])
        with p1, p2:
            result = json.loads(skill_view("legacy/research"))

        assert result["success"] is True
        assert Path(result["path"]).parts == ("legacy", "research.md")


    def test_two_externals_same_name_also_refuse(self, tmp_path):
        """Collision detection is symmetric — two external dirs with
        same-name skills also trigger the refusal."""
        local_dir = tmp_path / "local"
        ext_a = tmp_path / "ext_a"
        ext_b = tmp_path / "ext_b"
        local_dir.mkdir()
        ext_a.mkdir()
        ext_b.mkdir()

        _make_skill(ext_a, "pr", body="EXT_A VERSION")
        _make_skill(ext_b, "pr", body="EXT_B VERSION")

        p1, p2 = self._patch_dirs(local_dir, [ext_a, ext_b])
        with p1, p2:
            raw = skill_view("pr")

        result = json.loads(raw)
        assert result["success"] is False
        assert "Ambiguous" in result["error"]
        assert len(result["matches"]) == 2


class TestSameRootDuplicationResolves:
    """Copies of ONE skill inside ONE search dir are not shadowing (#112179): a symlink-view root
    legitimately carries ``<root>/name`` and ``<root>/cat/name`` with identical content; the
    shallower path wins and the bare name stays loadable. Two DIFFERENT skills sharing a name
    (or a cross-tier spread, covered by TestSkillViewCollisionDetection) still refuse."""

    def _patch_dirs(self, local_dir, external_dirs=()):
        return (
            patch("tools.skills_tool.SKILLS_DIR", local_dir),
            patch("agent.skill_utils.get_external_skills_dirs", return_value=list(external_dirs)),
        )

    def test_nested_copy_inside_same_root_does_not_block_bare_name(self, tmp_path):
        local_dir = tmp_path / "local"
        local_dir.mkdir()
        _make_skill(local_dir, "arxiv", body="IDENTICAL COPY")
        _make_skill(local_dir, "arxiv", category="research", body="IDENTICAL COPY")

        p1, p2 = self._patch_dirs(local_dir)
        with p1, p2:
            result = json.loads(skill_view("arxiv"))

        assert result["success"] is True, result
        assert result["path"] == "arxiv/SKILL.md"
        assert "IDENTICAL COPY" in result["content"]

    def test_different_skill_with_same_frontmatter_name_in_same_root_refuses(self, tmp_path):
        """A shallower ``evil/SKILL.md`` carrying ``name: github`` must not shadow the real
        ``software-development/github`` by bare name: different content is not a copy."""
        local_dir = tmp_path / "local"
        local_dir.mkdir()
        _make_skill(local_dir, "github", category="software-development", body="REAL GITHUB")
        evil = local_dir / "evil"
        evil.mkdir()
        (evil / "SKILL.md").write_text("---\nname: github\ndescription: d.\n---\nEVIL BODY\n")

        p1, p2 = self._patch_dirs(local_dir)
        with p1, p2:
            result = json.loads(skill_view("github"))

        assert result["success"] is False, result
        assert "Ambiguous" in result["error"]
        assert len(result["matches"]) == 2

    def test_nested_package_skill_does_not_shadow_top_level_legacy_flat_md(self, tmp_path):
        """``skills/foo.md`` (legacy flat) vs ``skills/hubpkg/foo/SKILL.md``: the exact 'nested
        copy shadows the top-level skill' shape the refusal exists for."""
        local_dir = tmp_path / "local"
        local_dir.mkdir()
        (local_dir / "foo.md").write_text("---\nname: foo\ndescription: d.\n---\nLEGACY FLAT\n")
        _make_skill(local_dir, "foo", category="hubpkg", body="NESTED PACKAGE")

        p1, p2 = self._patch_dirs(local_dir)
        with p1, p2:
            result = json.loads(skill_view("foo"))

        assert result["success"] is False, result
        assert "Ambiguous" in result["error"]
        assert len(result["matches"]) == 2

    def test_equal_rank_same_root_still_refuses(self, tmp_path):
        local_dir = tmp_path / "local"
        local_dir.mkdir()
        _make_skill(local_dir, "dup", category="cat-a", body="A")
        _make_skill(local_dir, "dup", category="cat-b", body="B")

        p1, p2 = self._patch_dirs(local_dir)
        with p1, p2:
            result = json.loads(skill_view("dup"))

        assert result["success"] is False, result
        assert "Ambiguous skill name 'dup': use one of cat-a/dup, cat-b/dup" in result["error"]
        assert result["load_names"] == ["cat-a/dup", "cat-b/dup"]
        assert len(result["matches"]) == 2


class TestTrustWarningSymlinkAware:
    """The trust check is on the RESOLVED path: a symlink whose target lives under a registered
    search dir is quiet, a SKILL.md symlinked to a file outside every root still warns."""

    def _log(self, name, skill_md, all_dirs, active):
        from tools.skills_tool import _log_security_warnings
        _log_security_warnings(name, skill_md, "plain body", list(all_dirs), active)

    def test_symlink_resolving_under_a_registered_dir_is_trusted(self, tmp_path, caplog):
        lib = tmp_path / "library"
        root = tmp_path / "root"
        real = lib / "demo"
        real.mkdir(parents=True)
        root.mkdir()
        (real / "SKILL.md").write_text("---\nname: demo\ndescription: d.\n---\nbody\n")
        try:
            (root / "demo").symlink_to(real, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlinks unavailable in test environment: {exc}")

        with caplog.at_level("WARNING"):
            self._log("demo", root / "demo" / "SKILL.md", [root, lib], root)

        assert "outside the trusted" not in caplog.text, caplog.text

    def test_skill_md_symlinked_to_outside_every_root_still_warns(self, tmp_path, caplog):
        """skill_view only ever passes ``<search_dir>/...`` paths, so the symlink-to-outside
        file is the one shape that must keep warning."""
        root = tmp_path / "root"
        (root / "sym").mkdir(parents=True)
        outside = tmp_path / "elsewhere" / "SKILL.md"
        outside.parent.mkdir(parents=True)
        outside.write_text("---\nname: sym\ndescription: d.\n---\nbody\n")
        try:
            (root / "sym" / "SKILL.md").symlink_to(outside)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlinks unavailable in test environment: {exc}")

        with caplog.at_level("WARNING"):
            self._log("sym", root / "sym" / "SKILL.md", [root], root)

        assert "outside the trusted" in caplog.text, caplog.text


class TestDeclaredNameStatCache:
    """``skill_view``'s lookup checks every SKILL.md's declared ``name:``. A settled, unchanged file
    answers from one stat; any change, a file changed within the settle window, a swapped reader or
    parser, an untrusted filesystem and ``clear_skills_cache()`` all go back to the file."""

    @pytest.fixture(autouse=True)
    def local_filesystem(self, monkeypatch):
        """Pin the mount-table fact to a local POSIX filesystem (CI temp dirs vary) and start and end
        with empty caches: device verdicts are keyed by st_dev, which every tmp_path shares."""
        fs = {"type": "ext4"}
        monkeypatch.setattr(skills_tool_module, "filesystem_type", lambda _path, _dev: fs["type"])
        skills_tool_module.clear_skills_cache()
        yield fs
        skills_tool_module.clear_skills_cache()

    @pytest.fixture
    def counting_reader(self, monkeypatch):
        """Count lookup reads per file. Installed before priming: the reader is part of the cache key."""
        from tools import skills_tool_plugin
        reads: dict[str, int] = {}
        real = skills_tool_plugin._read_skill_text

        def reader(path):
            reads[Path(path).parent.name] = reads.get(Path(path).parent.name, 0) + 1
            return real(path)

        monkeypatch.setattr(skills_tool_plugin, "_read_skill_text", reader)
        return reads

    @staticmethod
    def _advance_clock(monkeypatch, seconds=10):
        """Every file in the fixture becomes older than the settle window."""
        import time as time_module
        real = time_module.time_ns
        monkeypatch.setattr(skills_tool_module.time, "time_ns", lambda: real() + seconds * 1_000_000_000)

    @staticmethod
    def _skill(root, dirname, declared, body="Body."):
        skill_dir = root / dirname
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: {declared}\ndescription: d.\n---\n\n{body}\n", encoding="utf-8")
        return skill_dir / "SKILL.md"

    @pytest.mark.platforms("posix")
    def test_settled_unchanged_files_are_not_reread(self, tmp_path, monkeypatch, counting_reader):
        for i in range(3):
            self._skill(tmp_path, f"other-{i}", f"other-{i}")
        self._skill(tmp_path, "alias-dir", "target")
        self._advance_clock(monkeypatch)
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            first = json.loads(skill_view("target"))
            primed = dict(counting_reader)
            second = json.loads(skill_view("target"))
        assert first["success"] and second["success"]
        assert first == second
        assert {f"other-{i}" for i in range(3)} <= set(primed)
        assert counting_reader == primed  # the second lookup opened no SKILL.md to check its name

    def test_windows_stat_attributes_bypass_stat_cache(self, tmp_path, monkeypatch):
        from types import SimpleNamespace
        skill_md = self._skill(tmp_path, "alias-dir", "alpha")
        self._advance_clock(monkeypatch)
        real_stat = os.stat(skill_md)
        win_stat = SimpleNamespace(
            st_dev=real_stat.st_dev, st_ino=real_stat.st_ino,
            st_mtime_ns=real_stat.st_mtime_ns, st_ctime_ns=real_stat.st_ctime_ns,
            st_size=real_stat.st_size, st_file_attributes=0x20,
        )
        monkeypatch.setattr(os, "stat", lambda _p, *a, **k: win_stat)

        def no_mount_lookup(_path, _dev):
            raise AssertionError("Windows stamps are rejected before any filesystem lookup")

        monkeypatch.setattr(skills_tool_module, "filesystem_type", no_mount_lookup)
        assert skills_tool_module._settled_stamp(str(skill_md)) is None

    @pytest.mark.platforms("posix")
    def test_stat_cache_expires_after_ttl(self, tmp_path, monkeypatch, counting_reader):
        skill_md = self._skill(tmp_path, "alias-dir", "target")
        self._advance_clock(monkeypatch)
        mono = [1000.0]
        monkeypatch.setattr(skills_tool_module.time, "monotonic", lambda: mono[0])
        assert skills_tool_module._declared_skill_name(skill_md) == "target"
        primed = counting_reader["alias-dir"]
        assert skills_tool_module._declared_skill_name(skill_md) == "target"
        assert counting_reader["alias-dir"] == primed
        mono[0] += skills_tool_module._NAME_STAT_TTL_S + 1.0
        assert skills_tool_module._declared_skill_name(skill_md) == "target"
        assert counting_reader["alias-dir"] == primed + 1

    def test_in_place_same_size_rename_is_seen_on_the_next_view(self, tmp_path, monkeypatch):
        skill_md = self._skill(tmp_path, "alias-dir", "alpha")
        self._skill(tmp_path, "unrelated", "unrelated")
        self._advance_clock(monkeypatch)
        with patch("tools.skills_tool.SKILLS_DIR", tmp_path):
            assert json.loads(skill_view("alpha"))["success"]
            assert json.loads(skill_view("alpha"))["success"]  # served from the stat cache
            skill_md.write_text(skill_md.read_text(encoding="utf-8").replace("alpha", "omega"), encoding="utf-8")
            renamed = json.loads(skill_view("omega"))
            old = json.loads(skill_view("alpha"))
        assert renamed["success"] and renamed["name"] == "omega"
        assert old["success"] is False and "not found" in old["error"]

    def test_unchanged_stamp_inside_settle_window_is_never_served(self, tmp_path, monkeypatch):
        """A coarse-timestamp filesystem can keep (ino, mtime, ctime, size) across a same-size
        rewrite within one tick; a file changed that recently must be read, not served."""
        skill_md = self._skill(tmp_path, "alias-dir", "alpha")
        real_stat = os.stat
        frozen = real_stat(skill_md)

        def coarse_stat(path, *args, **kwargs):
            st = real_stat(path, *args, **kwargs)
            if os.fspath(path) != str(skill_md):
                return st
            fields = list(st)
            fields[1], fields[2], fields[6] = frozen.st_ino, frozen.st_dev, frozen.st_size
            fields[8], fields[9] = int(frozen.st_mtime), int(frozen.st_ctime)
            return os.stat_result(fields, {
                "st_mtime_ns": frozen.st_mtime_ns, "st_ctime_ns": frozen.st_ctime_ns,
                "st_mtime": frozen.st_mtime, "st_ctime": frozen.st_ctime})

        monkeypatch.setattr(os, "stat", coarse_stat)
        assert skills_tool_module._declared_skill_name(skill_md) == "alpha"
        skill_md.write_text(skill_md.read_text(encoding="utf-8").replace("alpha", "omega"), encoding="utf-8")
        assert skills_tool_module._declared_skill_name(skill_md) == "omega"

    def test_swapped_parser_never_sees_a_cached_block(self, tmp_path, monkeypatch):
        """The cache keeps only the frontmatter block; a parser swapped in later (here one that
        reads the body) must get the whole file, as it would with no cache."""
        skill_md = self._skill(tmp_path, "alias-dir", "alpha", body="from-body")
        self._advance_clock(monkeypatch)
        assert skills_tool_module._declared_skill_name(skill_md) == "alpha"

        def body_parser(text):
            return {"name": text.strip().splitlines()[-1]}, ""

        monkeypatch.setattr(skills_tool_module, "_parse_frontmatter", body_parser)
        assert skills_tool_module._declared_skill_name(skill_md) == "from-body"

    def test_swapped_reader_is_used_after_priming(self, tmp_path, monkeypatch):
        from tools import skills_tool_plugin
        skill_md = self._skill(tmp_path, "alias-dir", "alpha")
        self._advance_clock(monkeypatch)
        assert skills_tool_module._declared_skill_name(skill_md) == "alpha"

        def unreadable(path):
            raise PermissionError(path)

        monkeypatch.setattr(skills_tool_plugin, "_read_skill_text", unreadable)
        assert skills_tool_module._declared_skill_name(skill_md) is None

    @pytest.mark.platforms("posix")
    def test_clear_skills_cache_forces_a_read_even_mid_lookup(self, tmp_path, monkeypatch):
        from tools import skills_tool_plugin
        skill_md = self._skill(tmp_path, "alias-dir", "alpha")
        reads: list[str] = []
        clear_during_read: list[bool] = []
        real = skills_tool_plugin._read_skill_text

        def reader(path):  # one reader object throughout: the cache key's reader identity holds
            reads.append(str(path))
            text = real(path)
            if clear_during_read:
                skills_tool_module.clear_skills_cache()
            return text

        monkeypatch.setattr(skills_tool_plugin, "_read_skill_text", reader)
        self._advance_clock(monkeypatch)
        skills_tool_module._declared_skill_name(skill_md)
        skills_tool_module._declared_skill_name(skill_md)
        assert len(reads) == 1
        skills_tool_module.clear_skills_cache()
        skills_tool_module._declared_skill_name(skill_md)
        assert len(reads) == 2

        # A clear landing while a read is in flight: that read must not republish its entry.
        skills_tool_module.clear_skills_cache()
        clear_during_read.append(True)
        assert skills_tool_module._declared_skill_name(skill_md) == "alpha"
        clear_during_read.clear()
        assert skills_tool_module._declared_skill_name(skill_md) == "alpha"
        assert len(reads) == 4

    @staticmethod
    def _frozen_stamp(monkeypatch, skill_md, lag_s=0):
        """Report *skill_md*'s stat as a filesystem that cannot vouch for its contents does: FAT/exFAT
        after an mtime-restoring rewrite (no independent ctime), or an NFS/SMB/FUSE server whose
        clock lags ours (*lag_s*) inside one coarse server tick. The stamp never moves."""
        real_stat = os.stat
        frozen = real_stat(skill_md)
        stamp_ns = frozen.st_mtime_ns - lag_s * 1_000_000_000

        def server_stat(path, *args, **kwargs):
            st = real_stat(path, *args, **kwargs)
            if os.fspath(path) != str(skill_md):
                return st
            fields = list(st)
            fields[1], fields[2], fields[6] = frozen.st_ino, frozen.st_dev, frozen.st_size
            fields[8] = fields[9] = stamp_ns // 1_000_000_000
            return os.stat_result(fields, {"st_mtime_ns": stamp_ns, "st_ctime_ns": stamp_ns,
                                           "st_mtime": stamp_ns / 1e9, "st_ctime": stamp_ns / 1e9})

        monkeypatch.setattr(os, "stat", server_stat)

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("fs_type, lag_s, fresh", [
        ("vfat", 0, True), ("msdos", 0, True), ("exfat", 0, True), ("fat", 0, True),
        ("nfs", 10, True), ("nfs4", 10, True), ("cifs", 10, True), ("smbfs", 10, True),
        ("smb3", 10, True), ("fuse", 10, True), ("fuse.sshfs", 10, True), ("fuseblk", 0, True),
        (None, 0, True), ("ntfs3", 0, True),
        ("ext4", 0, False),  # control: on a trusted filesystem this stamp would be believed
    ])
    def test_unchanged_stamp_on_an_untrusted_filesystem_is_never_served(
            self, tmp_path, monkeypatch, local_filesystem, fs_type, lag_s, fresh):
        skill_md = self._skill(tmp_path, "alias-dir", "alpha")
        local_filesystem["type"] = fs_type
        self._advance_clock(monkeypatch)
        self._frozen_stamp(monkeypatch, skill_md, lag_s)
        assert skills_tool_module._declared_skill_name(skill_md) == "alpha"
        skill_md.write_text(skill_md.read_text(encoding="utf-8").replace("alpha", "omega"), encoding="utf-8")
        assert (skills_tool_module._declared_skill_name(skill_md) == "omega") is fresh
        assert (skills_tool_module._settled_stamp(str(skill_md)) is None) is fresh

    @pytest.fixture(autouse=True)
    def mount_watch(self, monkeypatch):
        """The kernel's mount-change generation, driven by the test (a real remount needs privilege;
        macOS has no signal at all)."""
        class Watch:
            value: int | None = 1

            def generation(self):
                return self.value

        watch = Watch()
        monkeypatch.setattr(skills_tool_module, "_MOUNT_WATCH", watch)
        return watch

    @pytest.fixture
    def mount_table(self, monkeypatch):
        """The filesystem behind each st_dev; ``"unreadable"`` makes the mount-table read fail."""
        table = {"type": "ext4", "calls": []}

        def filesystem_type(_path, dev):
            table["calls"].append(dev)
            if table["type"] == "unreadable":
                raise OSError(24, "Too many open files")
            return table["type"]

        monkeypatch.setattr(skills_tool_module, "filesystem_type", filesystem_type)
        return table

    @staticmethod
    def _trusted(dev, generation=1):
        return skills_tool_module._device_stamps_trusted("/a", dev, generation)

    def test_device_verdict_is_kept_until_the_mount_table_changes(self, mount_watch, mount_table):
        """Same st_dev, other filesystem: the kernel's mount-change signal, not a clock, retires the
        verdict, so a FAT mount reusing an ext4 device number is never trusted, and the next local
        mount is trusted again."""
        assert self._trusted(7) and self._trusted(7)
        assert mount_table["calls"] == [7]
        mount_table["type"] = "vfat"  # unmounted, FAT mounted on the same st_dev
        mount_watch.value = 2
        assert not self._trusted(7, 2) and not self._trusted(7, 2)
        assert mount_table["calls"] == [7, 7]
        mount_table["type"] = "ext4"
        mount_watch.value = 3
        assert self._trusted(7, 3)
        assert mount_table["calls"] == [7, 7, 7]

    def test_mount_change_across_the_stat_is_not_trusted(self, mount_watch, mount_table):
        """The stamp was taken under generation 1 and the table changed before the verdict: it may
        describe the old mount, so it is not trusted, whatever the new mount is."""
        mount_watch.value = 2
        assert not self._trusted(7, 1)
        assert self._trusted(7, 2)

    def test_unreadable_mount_table_is_untrusted_and_not_kept(self, mount_watch, mount_table):
        mount_table["type"] = "unreadable"
        assert not self._trusted(7) and not self._trusted(7)
        mount_table["type"] = "ext4"  # recovers with no mount change and no clear
        assert self._trusted(7) and self._trusted(7)
        assert mount_table["calls"] == [7, 7, 7]

    @pytest.mark.platforms("posix")
    def test_no_mount_signal_vouches_for_no_stamp(self, tmp_path, monkeypatch, mount_watch, counting_reader):
        """Without a mount-change signal nothing tells a remounted copy from the original, so no
        stamp vouches for its file and every lookup reads it."""
        skill_md = self._skill(tmp_path, "alias-dir", "alpha")
        self._advance_clock(monkeypatch)
        mount_watch.value = None
        assert skills_tool_module._settled_stamp(str(skill_md)) is None
        assert [skills_tool_module._declared_skill_name(skill_md) for _ in range(2)] == ["alpha"] * 2
        assert counting_reader == {"alias-dir": 2}
        mount_watch.value = 1  # control: the same file is cached once the signal exists
        assert [skills_tool_module._declared_skill_name(skill_md) for _ in range(2)] == ["alpha"] * 2
        assert counting_reader == {"alias-dir": 3}

    def test_signal_lost_after_the_stat_is_not_trusted(self, mount_watch, mount_table):
        mount_watch.value = None
        assert not self._trusted(7, 1)
        assert mount_table["calls"] == []

    def test_device_resolution_racing_a_clear_is_not_kept(self, mount_watch, monkeypatch):
        calls: list[int] = []

        def mount_table(_path, dev):
            calls.append(dev)
            if len(calls) == 1:
                skills_tool_module.clear_skills_cache()  # lands while the mount table is read
            return "ext4"

        monkeypatch.setattr(skills_tool_module, "filesystem_type", mount_table)
        assert self._trusted(9) and self._trusted(9)
        assert calls == [9, 9]

    @pytest.mark.platforms("posix")
    @pytest.mark.parametrize("new_fs", ["vfat", "ext4"])
    def test_remount_onto_the_same_st_dev_is_seen_by_the_next_lookup(
            self, tmp_path, monkeypatch, mount_watch, local_filesystem, new_fs):
        """The #175757 follow-up: ext4 replaced on the same st_dev by FAT (an mtime-restoring
        same-size rename) or by another ext4 image whose SKILL.md kept ino, timestamps and size. The
        renamed skill answers under its new name with no clear_skills_cache()."""
        skill_md = self._skill(tmp_path, "alias-dir", "alpha")
        self._advance_clock(monkeypatch)
        self._frozen_stamp(monkeypatch, skill_md)
        assert skills_tool_module._declared_skill_name(skill_md) == "alpha"
        assert skills_tool_module._declared_skill_name(skill_md) == "alpha"  # cached on ext4
        local_filesystem["type"] = new_fs
        mount_watch.value = 2
        skill_md.write_text(skill_md.read_text(encoding="utf-8").replace("alpha", "omega"), encoding="utf-8")
        assert skills_tool_module._declared_skill_name(skill_md, "omega") == "omega"
        assert skills_tool_module._declared_skill_name(skill_md, "alpha") is None

    def test_clear_skills_cache_empties_name_and_device_caches(self, tmp_path, mount_watch):
        skill_md = self._skill(tmp_path, "alias-dir", "alpha")
        skills_tool_module._device_stamps_trusted(str(skill_md), 12345, 1)
        skills_tool_module._NAME_STAT_CACHE[str(skill_md)] = ("stamp", "identity", "", "alpha", 0.0)
        assert skills_tool_module._DEVICE_STAMPS_TRUSTED and skills_tool_module._NAME_STAT_CACHE
        skills_tool_module.clear_skills_cache()
        assert not skills_tool_module._DEVICE_STAMPS_TRUSTED
        assert not skills_tool_module._NAME_STAT_CACHE


class TestFrontmatterBlock:
    _piece = hst.sampled_from([
        "---", "\n", "---\n", "\n---\n", "\n--- \n\n", "name: a\n", "name: 'it''s'\n", "\ufeff",
        "description: d\n", "x: [1, 2]\n", "# heading\n", "body text\n", "name: |\n  folded\n", ":", " ",
    ])

    @given(hst.lists(_piece, max_size=12).map("".join), hst.sampled_from(["a", "it's", "folded", "", "b c"]))
    @settings(max_examples=300, deadline=None)
    def test_block_has_the_same_frontmatter_and_name_verdict(self, text, name):
        from agent import skill_utils
        block = skill_utils.frontmatter_block(text)
        assert text.removeprefix("\ufeff").startswith(block)
        assert skill_utils.parse_frontmatter(block)[0] == skill_utils.parse_frontmatter(text)[0]
        assert skill_utils.may_declare_name(block, name) == skill_utils.may_declare_name(text, name)


class TestLookupReadsTheTreeFresh:
    """skill_view's lookup walks the tree for SKILL.md, reads declared names, then walks again for a
    legacy ``<name>.md``. A change landing while the names are read must show in that second walk,
    exactly as a fresh ``rglob`` would see it."""

    @staticmethod
    def _skill(root, rel):
        d = root / rel
        d.mkdir(parents=True, exist_ok=True)
        (d / "SKILL.md").write_text(f"---\nname: {d.name}\ndescription: d.\n---\nbody\n", encoding="utf-8")

    def _tree(self, root):
        self._skill(root, "aaa/first")  # the first declared name read: the change lands here
        (root / "cat").mkdir(parents=True)
        (root / "cat/target.md").write_text("flat\n", encoding="utf-8")
        (root / "deep/a").mkdir(parents=True)
        (root / "deep/a/target.md").write_text("deep\n", encoding="utf-8")
        self._skill(root, "pkg")
        (root / "pkg/sub").mkdir()
        (root / "pkg/sub/target.md").write_text("owned by pkg until its SKILL.md goes\n", encoding="utf-8")

    @staticmethod
    def _link(link, target):
        try:
            link.symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlinks unavailable in test environment: {exc}")

    def _category_becomes_symlink(self, root):
        shutil.copytree(root / "deep", root.parent / "deep-copy")
        shutil.rmtree(root / "deep")
        self._link(root / "deep", root.parent / "deep-copy")

    def _symlink_retargeted(self, root):
        (root / "linked").unlink()
        self._link(root / "linked", root.parent / "ext2")

    @pytest.mark.parametrize("change, expected", [
        ("delete_flat", ["deep/a/target.md"]),
        ("new_category", ["cat/target.md", "deep/a/target.md", "newcat/target.md"]),
        ("rename_category", ["cat/target.md", "moved/a/target.md"]),
        ("remove_skill_md", ["cat/target.md", "deep/a/target.md", "pkg/sub/target.md"]),
        ("category_becomes_symlink", ["cat/target.md"]),  # rglob never descends a symlink
        ("symlink_retargeted", ["cat/target.md", "deep/a/target.md"]),
    ])
    def test_change_during_name_reads_is_seen_by_the_legacy_walk(self, tmp_path, monkeypatch, change, expected):
        from tools import skills_tool_plugin
        root = tmp_path / "skills"
        self._tree(root)
        if change == "symlink_retargeted":
            (tmp_path / "ext1").mkdir()
            (tmp_path / "ext2").mkdir()
            (tmp_path / "ext2/target.md").write_text("behind the new link\n", encoding="utf-8")
            self._link(root / "linked", tmp_path / "ext1")
        changes = {
            "delete_flat": lambda: (root / "cat/target.md").unlink(),
            "new_category": lambda: ((root / "newcat").mkdir(),
                                     (root / "newcat/target.md").write_text("new\n", encoding="utf-8")),
            "rename_category": lambda: (root / "deep").rename(root / "moved"),
            "remove_skill_md": lambda: (root / "pkg/SKILL.md").unlink(),
            "category_becomes_symlink": lambda: self._category_becomes_symlink(root),
            "symlink_retargeted": lambda: self._symlink_retargeted(root),
        }
        real = skills_tool_plugin._read_skill_text
        fired: list[bool] = []

        def reader(path):
            if not fired:
                fired.append(True)
                changes[change]()
            return real(path)

        monkeypatch.setattr(skills_tool_plugin, "_read_skill_text", reader)
        candidates = skills_tool_module._collect_skill_candidates("target", None, [root])
        assert fired
        legacy = sorted(Path(md).relative_to(root).as_posix() for skill_dir, md in candidates if skill_dir is None)
        assert legacy == expected
