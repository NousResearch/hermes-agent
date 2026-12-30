"""Tests for tools/skill_manager_tool.py — skill creation, editing, and deletion."""

import json
import os
import stat
import sys
import threading
from contextlib import contextmanager
from contextvars import copy_context
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.skill_manager_tool import (
    _validate_name,
    _validate_category,
    _validate_frontmatter,
    _validate_file_path,
    _create_skill,
    _edit_skill,
    _patch_skill,
    _delete_skill,
    _write_file,
    _remove_file,
    _find_skill,
    _skill_lock_path,
    skill_manage,
)
from agent.skill_utils import (
    extract_skill_description,
    parse_frontmatter,
)


@contextmanager
def _skill_dir(tmp_path):
    """Patch both SKILLS_DIR and get_all_skills_dirs so _find_skill searches
    only the temp directory — not the real ~/.hermes/skills/."""
    with patch("tools.skills_tool.SKILLS_DIR", tmp_path), \
         patch("agent.skill_utils.get_all_skills_dirs", return_value=[tmp_path]):
        yield


VALID_SKILL_CONTENT = """\
---
name: test-skill
description: A test skill for unit testing.
---

# Test Skill

Step 1: Do the thing.
"""

VALID_SKILL_CONTENT_2 = """\
---
name: test-skill
description: Updated description.
---

# Test Skill v2

Step 1: Do the new thing.
"""

LONG_DESC_CONTENT = """\
---
name: long-desc
description: Use when deploying multi-region Kubernetes clusters with custom CNI plugins and service mesh.
---

# Long Desc Skill

Step 1.
"""

# Directory name deliberately differs from the frontmatter name — the
# mismatch scenario from #99609. Nothing at creation time forces the two
# to agree, and skills_list displays the frontmatter name.
MISMATCHED_NAME_CONTENT = """\
---
name: keeta-eng-conduct
description: Frontmatter name differs from the directory name.
---

# Mismatched Name Skill

Step 1: Do the thing under the other name.
"""


# ---------------------------------------------------------------------------
# _validate_name
# ---------------------------------------------------------------------------


class TestValidateName:
    def test_valid_names(self):
        assert _validate_name("my-skill") is None
        assert _validate_name("skill123") is None
        assert _validate_name("my_skill.v2") is None
        assert _validate_name("a") is None

    def test_special_chars_rejected(self):
        for bad in ("skill/name", "skill name", "skill@name"):
            assert _validate_name(bad) is not None


class TestValidateCategory:
    def test_path_traversal_rejected(self):
        assert _validate_category("../escape") is not None

    def test_absolute_path_rejected(self):
        assert _validate_category("/tmp/escape") is not None


# ---------------------------------------------------------------------------
# _validate_frontmatter
# ---------------------------------------------------------------------------


class TestValidateFrontmatter:
    def test_no_frontmatter(self):
        err = _validate_frontmatter("# Just a heading\nSome content.\n")
        assert err is not None

    def test_invalid_yaml(self):
        content = "---\n: invalid: yaml: {{{\n---\n\nBody.\n"
        assert _validate_frontmatter(content) is not None


# ---------------------------------------------------------------------------
# _validate_file_path — path traversal prevention
# ---------------------------------------------------------------------------


class TestValidateFilePath:
    def test_valid_paths(self):
        assert _validate_file_path("references/api.md") is None
        assert _validate_file_path("templates/config.yaml") is None
        assert _validate_file_path("scripts/train.py") is None
        assert _validate_file_path("assets/image.png") is None

    def test_path_traversal_blocked(self):
        assert _validate_file_path("references/../../../etc/passwd") is not None


    def test_skill_md_traversal_still_rejected(self):
        # The SKILL.md exception must not weaken the traversal guard.
        assert _validate_file_path("../SKILL.md") is not None

    def test_other_root_md_still_rejected(self):
        # Only SKILL.md gets the root-level exception, not arbitrary files.
        assert _validate_file_path("README.md") is not None


# ---------------------------------------------------------------------------
# CRUD operations
# ---------------------------------------------------------------------------


def _can_make_unreadable_dir() -> bool:
    # chmod 0 is ignored for root and has no directory-listing effect on Windows.
    return sys.platform != "win32" and hasattr(os, "geteuid") and os.geteuid() != 0


class TestCreateSkill:
    def test_create_skill(self, tmp_path):
        with _skill_dir(tmp_path):
            result = _create_skill("my-skill", VALID_SKILL_CONTENT)
        assert result["success"] is True
        assert (tmp_path / "my-skill" / "SKILL.md").exists()

    def test_create_duplicate_blocked(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            result = _create_skill("my-skill", VALID_SKILL_CONTENT)
        assert result["success"] is False
        assert "already exists" in result["error"]

    def test_create_rejects_name_colliding_with_existing_frontmatter_name(self, tmp_path):
        """A new skill's directory name must not collide with an existing
        skill's displayed (frontmatter) name — skills_list dedups by that
        name, so the new skill would be silently hidden."""
        with _skill_dir(tmp_path):
            _create_skill("eng-conduct", MISMATCHED_NAME_CONTENT)
            result = _create_skill("keeta-eng-conduct", VALID_SKILL_CONTENT)
        assert result["success"] is False
        assert "already exists" in result["error"]

    def test_create_rejects_category_traversal(self, tmp_path):
        skills_dir = tmp_path / "skills"
        skills_dir.mkdir()

        with patch("tools.skills_tool.SKILLS_DIR", skills_dir), \
             patch("agent.skill_utils.get_all_skills_dirs", return_value=[skills_dir]):
            result = _create_skill("my-skill", VALID_SKILL_CONTENT, category="../escape")

        assert result["success"] is False
        assert not (tmp_path / "escape").exists()

    def test_occupied_directory_is_preserved_when_scan_blocks(self, tmp_path):
        with _skill_dir(tmp_path), patch("tools.skill_manager_tool._security_scan_skill", return_value="blocked"):
            target = tmp_path / "new-skill"
            target.mkdir()
            data = target / "data.bin"
            data.write_bytes(b"keep me")
            result = _create_skill("new-skill", VALID_SKILL_CONTENT)

            # An EMPTY pre-existing directory (leftover of an earlier failed create) is a valid target;
            # a blocked scan removes what create wrote and the then-empty dir (rmdir, never rmtree).
            empty = tmp_path / "empty-skill"
            empty.mkdir()
            empty_result = _create_skill("empty-skill", VALID_SKILL_CONTENT)

            # A directory create made itself is its own to remove when the scan blocks.
            fresh_result = _create_skill("fresh-skill", VALID_SKILL_CONTENT)

            # A directory create cannot even list is somebody's: refuse cleanly, never raise.
            unreadable_result = None
            if _can_make_unreadable_dir():
                unreadable = tmp_path / "unreadable-skill"
                unreadable.mkdir()
                unreadable.chmod(0)
                try:
                    unreadable_result = _create_skill("unreadable-skill", VALID_SKILL_CONTENT)
                finally:
                    unreadable.chmod(0o700)

        assert result["success"] is False
        assert "Choose another name" in result["error"]
        assert data.read_bytes() == b"keep me"
        assert target.is_dir()
        assert not (target / "SKILL.md").exists()

        assert empty_result["success"] is False
        assert not empty.exists()

        assert fresh_result["success"] is False
        assert not (tmp_path / "fresh-skill").exists()

        if unreadable_result is not None:
            assert unreadable_result["success"] is False
            assert "Choose another name" in unreadable_result["error"]
            assert not (unreadable / "SKILL.md").exists()

    def test_occupied_directory_is_refused_and_empty_leftover_is_reused(self, tmp_path):
        with _skill_dir(tmp_path), patch("tools.skill_manager_tool._security_scan_skill", return_value=None):
            category = tmp_path / "category"
            category.mkdir()
            nested = category / "nested-skill.md"
            nested.write_bytes(b"nested")
            result = _create_skill("category", VALID_SKILL_CONTENT)

            # Empty pre-existing directory + clean scan: create succeeds (retry after a leftover works).
            empty = tmp_path / "empty-skill"
            empty.mkdir()
            empty_result = _create_skill("empty-skill", VALID_SKILL_CONTENT)

        assert result["success"] is False
        assert "Choose another name" in result["error"]
        assert nested.read_bytes() == b"nested"
        assert not (category / "SKILL.md").exists()

        assert empty_result["success"] is True
        assert (empty / "SKILL.md").exists()

    def test_written_long_desc_rejected_but_legacy_one_stays_editable(self, tmp_path):
        """A description an edit/patch WRITES must fit the index width; a legacy over-limit
        description the call leaves alone never blocks a body change (preview instead)."""
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            edit = _edit_skill("my-skill", LONG_DESC_CONTENT)
            patched = _patch_skill("my-skill", "A test skill for unit testing.",
                                   "Use when deploying multi-region clusters with custom CNI plugins.")
            legacy = tmp_path / "legacy"
            legacy.mkdir()
            (legacy / "SKILL.md").write_text(LONG_DESC_CONTENT.replace("long-desc", "legacy"))
            body = _edit_skill("legacy", LONG_DESC_CONTENT.replace("long-desc", "legacy") + "\nMore.\n")
        assert edit["success"] is False and "60" in edit["error"]
        assert patched["success"] is False and "60" in patched["error"]
        assert "A test skill for unit testing." in (tmp_path / "my-skill" / "SKILL.md").read_text()
        assert body["success"] is True
        fm, _ = parse_frontmatter(LONG_DESC_CONTENT)
        assert extract_skill_description(fm) in body["system_prompt_preview"]

    def test_explicit_skill_md_paths_cannot_write_a_long_desc(self, tmp_path):
        """patch(file_path='SKILL.md') and write_file('SKILL.md') reach the same root file as a plain
        patch/edit, so the description written through them must fit the index width too."""
        long_desc = "Use when deploying multi-region clusters with custom CNI plugins."
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            patched = _patch_skill("my-skill", "A test skill for unit testing.", long_desc, file_path="SKILL.md")
            written = _write_file("my-skill", "SKILL.md", VALID_SKILL_CONTENT.replace(
                "A test skill for unit testing.", long_desc))
            body = _write_file("my-skill", "SKILL.md", VALID_SKILL_CONTENT + "\nMore.\n")
        assert patched["success"] is False and "60" in patched["error"]
        assert written["success"] is False and "60" in written["error"]
        assert body["success"] is True
        assert long_desc not in (tmp_path / "my-skill" / "SKILL.md").read_text()


class TestEditSkill:
    def test_edit_existing_skill(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            result = _edit_skill("my-skill", VALID_SKILL_CONTENT_2)
        assert result["success"] is True
        content = (tmp_path / "my-skill" / "SKILL.md").read_text()
        assert "Updated description" in content


    def test_edit_existing_skill_by_categorized_path(self, tmp_path):
        """Categorized names (``category/skill``) must resolve in skill_manage.

        skill_view's ambiguity hint explicitly tells the caller to use the
        full categorized path (``category/skill-name``), and skills_list
        reports skills with their category. But ``_find_skill`` only matched
        the bare directory name, so every skill_manage call that followed
        that hint failed with "not found in active profile" — the agent then
        retried repeatedly, burning LLM round trips (top recurring audit
        finding). Resolution parity with skill_view is the fix.
        """
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT, category="software-development")
            result = _edit_skill("software-development/my-skill", VALID_SKILL_CONTENT_2)
        assert result["success"] is True, result.get("error")
        content = (tmp_path / "software-development" / "my-skill" / "SKILL.md").read_text()
        assert "Updated description" in content

    def test_find_skill_accepts_categorized_path(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT, category="mlops")
            found = _find_skill("mlops/my-skill")
        assert found is not None
        assert found["path"] == tmp_path / "mlops" / "my-skill"

    def test_find_skill_bare_name_still_resolves_nested_skill(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT, category="mlops")
            found = _find_skill("my-skill")
        assert found is not None
        assert found["path"] == tmp_path / "mlops" / "my-skill"

    def test_find_skill_accepts_frontmatter_name(self, tmp_path):
        """The name ``skills list`` displays must resolve in skill_manage.

        skills_list shows the frontmatter ``name:`` when it diverges from
        the directory name, but ``_find_skill`` matched only the directory
        name — so every mutating action called with the displayed name
        failed with a misleading "not found in active profile" error while
        the skill sat visibly enabled in the correct profile (#99609).
        """
        with _skill_dir(tmp_path):
            _create_skill(
                "eng-conduct", MISMATCHED_NAME_CONTENT, category="example-category"
            )
            found = _find_skill("keeta-eng-conduct")
        assert found is not None
        assert found["path"] == tmp_path / "example-category" / "eng-conduct"

    def test_edit_existing_skill_by_frontmatter_name(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill(
                "eng-conduct", MISMATCHED_NAME_CONTENT, category="example-category"
            )
            result = _edit_skill("keeta-eng-conduct", VALID_SKILL_CONTENT_2)
        assert result["success"] is True, result.get("error")
        content = (tmp_path / "example-category" / "eng-conduct" / "SKILL.md").read_text()
        assert "Updated description" in content

    def test_find_skill_directory_name_wins_over_foreign_frontmatter(self, tmp_path):
        """One skill's frontmatter name must not shadow another skill's dir.

        The conflicting pair is written directly to disk: _create_skill's
        duplicate check now also consults the frontmatter fallback, so it
        refuses to create a skill whose directory name collides with an
        existing skill's frontmatter name — the same collision
        skills_list's seen-names dedup would silently hide.
        """
        claiming = tmp_path / "real-target"
        claiming.mkdir()
        (claiming / "SKILL.md").write_text(VALID_SKILL_CONTENT)
        claimed = tmp_path / "test-skill"
        claimed.mkdir()
        (claimed / "SKILL.md").write_text(MISMATCHED_NAME_CONTENT)
        with _skill_dir(tmp_path):
            found = _find_skill("test-skill")
        assert found is not None
        assert found["path"] == claimed

    def test_find_skill_parses_only_headers_that_can_hold_the_name(self, tmp_path):
        """A directory match reads no frontmatter; a miss or display name parses plausible headers only."""
        from agent import skill_utils

        for i in range(6):
            skill = tmp_path / f"skill-{i}"
            skill.mkdir()
            (skill / "SKILL.md").write_text(f"---\nname: shown-{i}\ndescription: d\n---\n\nbody\n")

        def parses(name):
            with _skill_dir(tmp_path), \
                 patch.object(skill_utils, "yaml_load", wraps=skill_utils.yaml_load) as load:
                return _find_skill(name), load.call_count

        assert parses("skill-5") == ({"path": tmp_path / "skill-5"}, 0)
        assert parses("absent") == (None, 0)
        assert parses("shown-3") == ({"path": tmp_path / "skill-3"}, 1)

    @pytest.mark.parametrize("header, name", [
        ('name: "caf\\u00e9"', "café"), ("name: 'it''s'", "it's"), ("name: two\n  words", "two words"),
        ("base: &n anchored\nname: *n", "anchored"), ("name: >-\n  folded\n  name", "folded name"),
        ("name: bad: yaml: here", "bad: yaml: here"), ('"na\\x6de": escaped-key', "escaped-key"),
    ])
    def test_find_skill_resolves_every_yaml_spelling_of_a_display_name(self, tmp_path, header, name):
        """Skipping the YAML parse must not hide a name the parser would have produced."""
        skill = tmp_path / "dir-name"
        skill.mkdir()
        (skill / "SKILL.md").write_text(f"---\n{header}\ndescription: d\n---\n\nbody\n", encoding="utf-8")
        with _skill_dir(tmp_path):
            assert _find_skill(name) == {"path": skill}

    def test_find_skill_ambiguous_display_name_refuses_to_guess(self, tmp_path):
        """Two distinct skills sharing a frontmatter display name (#61172).

        The display-name fallback must not silently pick one of them — the
        caller would mutate the wrong skill. Like skill_view's same-tier
        collision refusal, the shared display name resolves to nothing while
        a UNIQUE display name resolves and each skill stays reachable by its
        directory name.
        """
        for dir_name in ("alpha-home", "beta-office"):
            skill = tmp_path / dir_name
            skill.mkdir()
            (skill / "SKILL.md").write_text(MISMATCHED_NAME_CONTENT)
        unique = tmp_path / "gamma-solo"
        unique.mkdir()
        (unique / "SKILL.md").write_text(
            MISMATCHED_NAME_CONTENT.replace("keeta-eng-conduct", "solo-display"))
        with _skill_dir(tmp_path):
            assert _find_skill("keeta-eng-conduct") is None
            assert _find_skill("solo-display")["path"] == unique
            assert _find_skill("alpha-home")["path"] == tmp_path / "alpha-home"
            assert _find_skill("beta-office")["path"] == tmp_path / "beta-office"
            result = _edit_skill("keeta-eng-conduct", VALID_SKILL_CONTENT_2)
        assert result["success"] is False
        assert "not found" in result["error"]

    def test_edit_invalid_content_rejected(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            result = _edit_skill("my-skill", "no frontmatter")
        assert result["success"] is False
        # Original content should be preserved
        content = (tmp_path / "my-skill" / "SKILL.md").read_text()
        assert "A test skill" in content

class TestPatchSkill:
    def test_patch_unique_match(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            result = _patch_skill("my-skill", "Do the thing.", "Do the new thing.")
        assert result["success"] is True
        content = (tmp_path / "my-skill" / "SKILL.md").read_text()
        assert "Do the new thing." in content

    def test_patch_surfaces_oversized_body_finding_and_stays_quiet_when_clean(self, tmp_path):
        # SKILL.md grows by patches; the write that crosses the body budget carries the advisory
        # finding, a small clean patch attaches no lint keys at all.
        from tools.skill_linter import _BODY_SOFT_BUDGET_CHARS
        filler = "- Prefer the native tool; the shell path loses the structured result.\n"
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            quiet = _patch_skill("my-skill", "Do the thing.", "Do the new thing.")
            grown = _patch_skill("my-skill", "Do the new thing.",
                                 filler * (_BODY_SOFT_BUDGET_CHARS // len(filler) + 1))
        assert quiet["success"] is True and "lint_warnings" not in quiet
        assert grown["success"] is True
        assert "oversized-body" in {w["rule"] for w in grown["lint_warnings"]}


    def test_patch_ambiguous_match_rejected(self, tmp_path):
        content = """\
---
name: test-skill
description: A test skill.
---

# Test

word word
"""
        with _skill_dir(tmp_path):
            _create_skill("my-skill", content)
            result = _patch_skill("my-skill", "word", "replaced")
        assert result["success"] is False
        assert "match" in result["error"].lower()






    def test_patch_supporting_file_symlink_escape_blocked(self, tmp_path):
        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("old text here")

        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            link = tmp_path / "my-skill" / "references" / "evil.md"
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                link.symlink_to(outside_file)
            except OSError:
                pytest.skip("Symlinks not supported")

            result = _patch_skill("my-skill", "old text", "new text", file_path="references/evil.md")

        assert result["success"] is False
        assert "escapes" in result["error"].lower()
        assert outside_file.read_text() == "old text here"


class TestSkillMutationLock:
    def test_concurrent_patches_keep_both_updates(self, tmp_path):
        """Two writers patching the same SKILL.md serialize on the per-skill lock (#111578):
        the second cannot read stale content while the first is between read and write."""
        first_entered = threading.Event()
        second_entered = threading.Event()
        release_first = threading.Event()
        call_lock = threading.Lock()
        calls = 0
        results = []

        from tools.builtin.files.fuzzy import fuzzy_find_and_replace as real_replace

        def delayed_replace(*args, **kwargs):
            nonlocal calls
            with call_lock:
                calls += 1
                call = calls
            if call == 1:
                first_entered.set()
                assert release_first.wait(timeout=2)
            else:
                second_entered.set()
            return real_replace(*args, **kwargs)

        def run_patch(old, new):
            results.append(json.loads(skill_manage(
                action="patch", name="my-skill", old_string=old, new_string=new)))

        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            with patch("tools.builtin.files.fuzzy.fuzzy_find_and_replace", side_effect=delayed_replace):
                first = threading.Thread(target=run_patch, args=("# Test Skill", "# Test Skill Updated"))
                second = threading.Thread(target=run_patch, args=("Step 1:", "Step 1 Updated:"))
                first.start()
                assert first_entered.wait(timeout=2)
                second.start()
                assert not second_entered.wait(timeout=0.15), "second writer entered before first committed"
                release_first.set()
                first.join(timeout=2)
                second.join(timeout=2)
            content = (tmp_path / "my-skill" / "SKILL.md").read_text()

        assert all(result["success"] for result in results)
        assert "# Test Skill Updated" in content
        assert "Step 1 Updated:" in content

    @pytest.mark.parametrize("name", ["a" * 300, "bad\x00name", "../../etc", ""])
    def test_rejected_name_returns_json_and_leaves_no_lock_file(self, tmp_path, name):
        """Name validation runs before the lock is opened: an over-long / NUL / traversal / empty
        name yields the create handler's JSON error (never OSError/ValueError from the lock
        path) and leaves nothing behind in ``<skills>/.locks/``."""
        with _skill_dir(tmp_path):
            result = json.loads(skill_manage(action="create", name=name, content=VALID_SKILL_CONTENT))
        assert result["success"] is False
        assert result["error"] == _validate_name(name)
        assert not (tmp_path / ".locks").exists()

    def test_lock_path_is_digest_keyed_and_shared_across_name_forms(self, tmp_path):
        """``foo`` and ``category/foo`` share one lock, keyed on a fixed-width digest of the
        basename so the filename never depends on the skill name's length or characters."""
        with _skill_dir(tmp_path):
            lock = _skill_lock_path("mlops/foo")
            assert lock == _skill_lock_path("foo")
            assert lock.parent == tmp_path / ".locks"


class TestDeleteSkill:
    def test_delete_cleans_empty_category_dir(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT, category="devops")
            _delete_skill("my-skill")
        assert not (tmp_path / "devops").exists()


    @pytest.mark.parametrize("whole", [True, False])
    def test_completed_removal_survives_denied_parent_cleanup(self, tmp_path, whole):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT, category="devops")
            skill = tmp_path / "devops" / "my-skill"
            if not whole:
                _write_file("my-skill", "references/api.md", "test")
            target = skill if whole else skill / "references" / "api.md"
            with patch.object(Path, "rmdir", side_effect=PermissionError("parent cleanup denied")) as tidy:
                result = _delete_skill("my-skill") if whole else _remove_file("my-skill", "references/api.md")
            tidy.assert_called_once()
            assert result["success"] and not target.exists() and target.parent.is_dir()

    def test_cleanup_never_attempts_to_remove_a_nonempty_category(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT, category="devops")
            sibling = tmp_path / "devops" / "other"
            sibling.mkdir()
            with patch.object(Path, "rmdir") as remove:
                assert _delete_skill("my-skill")["success"]
            remove.assert_not_called()  # Windows can remove a junction even when its target has children
            assert sibling.is_dir()

    def test_interrupted_deletion_reports_partial_result(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)

            def partial(path):
                (path / "SKILL.md").unlink()
                raise PermissionError("supporting file denied")

            with patch("tools.skill_manager_tool.shutil.rmtree", side_effect=partial):
                result = _delete_skill("my-skill")
            assert not result["success"] and "before retrying" in result["error"]
            assert (tmp_path / "my-skill").is_dir()
            assert not (tmp_path / "my-skill" / "SKILL.md").exists()

    def test_delete_with_absorbed_into_equals_self_rejected(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("narrow", VALID_SKILL_CONTENT)
            result = _delete_skill("narrow", absorbed_into="narrow")
        assert result["success"] is False
        assert (tmp_path / "narrow").exists()

# ---------------------------------------------------------------------------
# write_file / remove_file
# ---------------------------------------------------------------------------


class TestWriteFile:
    def test_write_reference_file(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            result = _write_file("my-skill", "references/api.md", "# API\nEndpoint docs.")
        assert result["success"] is True
        assert (tmp_path / "my-skill" / "references" / "api.md").exists()

    def test_write_symlink_escape_blocked(self, tmp_path):
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()

        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            link = tmp_path / "my-skill" / "references" / "escape"
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                link.symlink_to(outside_dir, target_is_directory=True)
            except OSError:
                pytest.skip("Symlinks not supported")

            result = _write_file("my-skill", "references/escape/owned.md", "malicious")

        assert result["success"] is False
        assert "escapes" in result["error"].lower()
        assert not (outside_dir / "owned.md").exists()


class TestRemoveFile:
    def test_remove_existing_file(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            _write_file("my-skill", "references/api.md", "content")
            result = _remove_file("my-skill", "references/api.md")
        assert result["success"] is True
        assert not (tmp_path / "my-skill" / "references" / "api.md").exists()

    def test_remove_symlink_escape_blocked(self, tmp_path):
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        outside_file = outside_dir / "keep.txt"
        outside_file.write_text("content")

        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            link = tmp_path / "my-skill" / "references" / "escape"
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                link.symlink_to(outside_dir, target_is_directory=True)
            except OSError:
                pytest.skip("Symlinks not supported")

            result = _remove_file("my-skill", "references/escape/keep.txt")

        assert result["success"] is False
        assert "escapes" in result["error"].lower()
        assert outside_file.exists()

    @pytest.mark.require_symlinks
    def test_remove_missing_file_lists_only_files_inside_the_skill(self, tmp_path):
        """The not-found listing names the skill's own files, not those of a place a subdir (or a
        file in one) is linked to; remove_file refuses such paths anyway."""
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "keep.txt").write_text("content")

        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            skill = tmp_path / "my-skill"
            (skill / "references").mkdir()
            (skill / "references" / "own.md").write_text("own")
            (skill / "references" / "out.md").symlink_to(outside / "keep.txt")
            (skill / "scripts").symlink_to(outside, target_is_directory=True)
            # The linked place is not walked, so a link there back into the skill adds nothing.
            (outside / "back.md").symlink_to(skill / "references" / "own.md")

            result = _remove_file("my-skill", "references/nope.md")

        assert result["success"] is False
        assert result["available_files"] == ["references/own.md"]


# ---------------------------------------------------------------------------
# skill_manage dispatcher
# ---------------------------------------------------------------------------


class TestSkillManageDispatcher:

    @pytest.mark.parametrize("op, stray_key, destination", [
        ({"action": "create", "file_content": VALID_SKILL_CONTENT}, "file_content", "'content'"),
        ({"action": "create", "new_string": VALID_SKILL_CONTENT}, "new_string", "'content'"),
        ({"action": "patch", "file_content": "body"}, "file_content", "old_string/new_string"),
    ])
    def test_misplaced_text_slot_error_names_the_key_it_arrived_in(self, tmp_path, op, stray_key,
                                                                    destination):
        """#112677 — a batch op whose SKILL.md text sits in another action's key must be told
        WHICH key it used and where to move it; the bare "X is required" error made a local
        model replay the identical payload until the tool-loop guardrail tripped. The misfiled
        op is rejected before any sibling is applied (no rollback needed), and a plain
        missing-content op gets no note."""
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            result = json.loads(skill_manage(action="", name="", operations=[
                {"name": "sibling", "action": "create", "content": VALID_SKILL_CONTENT},
                {"name": "my-skill", **op}]))
            bare = json.loads(skill_manage(action="", name="",
                                           operations=[{"name": "other", "action": "create"}]))
            sibling_created = _find_skill("sibling") is not None

        assert result["success"] is False
        assert "operations[1]" in result["error"]
        assert f"'{stray_key}'" in result["error"] and destination in result["error"]
        assert "rolled back" not in result["error"] and not sibling_created
        assert bare["success"] is False and "file_content" not in bare["error"]

    @pytest.mark.parametrize("op", [
        {"action": "patch", "old_string": "body"},
        {"action": "patch", "old_string": "body", "new_string": "x", "content": "# whole"},
    ])
    def test_patch_shape_misses_are_rejected_before_any_sibling_applies(self, tmp_path, op):
        """A patch missing new_string, or mixing content with old_string/new_string, is a shape
        miss like the misfiled text slot: decided in _validate_batch_ops, so op[0] is never
        created and rolled back."""
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            result = json.loads(skill_manage(action="", name="", operations=[
                {"name": "sibling", "action": "create", "content": VALID_SKILL_CONTENT},
                {"name": "my-skill", **op}]))
            sibling_created = _find_skill("sibling") is not None

        assert result["success"] is False
        assert "operations[1]" in result["error"]
        assert "rolled back" not in result["error"] and not sibling_created



    def test_write_file_given_content_names_the_reverse_misplacement(self, tmp_path):
        """#112677 — the reverse direction: create's `content` sent to write_file. Checked on the
        legacy flat call shape so both entry points share the one hint chokepoint."""
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            crossed = json.loads(skill_manage(action="write_file", name="my-skill",
                                              file_path="references/a.md", content="hello"))
            ok = json.loads(skill_manage(action="write_file", name="my-skill",
                                         file_path="references/a.md", file_content="hello"))

        assert crossed["success"] is False
        assert "'content'" in crossed["error"] and "'file_content'" in crossed["error"]
        assert ok["success"] is True

    def test_full_create_via_dispatcher(self, tmp_path):
        """Foreground create does NOT mark the skill as agent-created.

        Skills created by user-directed foreground turns belong to the user;
        only the background self-improvement review fork should mark its
        own sediment as agent-created (so the curator can later consolidate
        or prune it).
        """
        with _skill_dir(tmp_path):
            raw = skill_manage(action="create", name="test-skill", content=VALID_SKILL_CONTENT)
            from tools.skill_usage import load_usage
            usage = load_usage()
        result = json.loads(raw)
        assert result["success"] is True
        # Foreground create carries the "learn" learning-signal marker — never the
        # curator-management opt-in ("agent"), and the record may be missing
        # entirely (telemetry best-effort).
        rec = usage.get("test-skill") or {}
        assert rec.get("created_by") in {"learn", None, "", False}




    def test_background_review_delete_refuses_bundled_even_with_absorbed_into(self, tmp_path):
        from tools.skill_provenance import (
            BACKGROUND_REVIEW,
            reset_current_write_origin,
            set_current_write_origin,
        )

        token = set_current_write_origin(BACKGROUND_REVIEW)
        try:
            with _skill_dir(tmp_path), \
                 patch("tools.skill_usage.is_protected_builtin", return_value=False), \
                 patch("tools.skill_usage.is_hub_installed", return_value=False), \
                 patch("tools.skill_usage.is_bundled",
                       side_effect=lambda skill_name: skill_name == "bundled"):
                skill_manage(action="create", name="umbrella", content=VALID_SKILL_CONTENT)
                skill_manage(action="create", name="bundled", content=VALID_SKILL_CONTENT)
                raw = skill_manage(
                    action="delete",
                    name="bundled",
                    absorbed_into="umbrella",
                )
        finally:
            reset_current_write_origin(token)

        result = json.loads(raw)
        assert result["success"] is False
        assert "bundled" in result["error"].lower()
        assert (tmp_path / "bundled" / "SKILL.md").exists()


class TestPatchRecoveryLoop:
    """#33064 — the recovery guidance must be FOLLOWABLE, not just well-worded.

    Asserting that an error string contains 'read' proves nothing about whether
    a model obeying it reaches a working patch. These tests walk the loop end to
    end through the public tool: bad call -> read the error -> do what it says ->
    patch succeeds, without ever touching action='write_file'.
    """

    CONTENT = """\
---
name: test-skill
description: A test skill.
---

# Test Skill

Step 1: Do the thing.
Step 2: Do the other thing.
"""

    def test_recovery_loop_reaches_a_working_patch(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("my-skill", self.CONTENT)

            # The half-formed call that used to dead-end.
            bad = json.loads(skill_manage(action="patch", name="my-skill",
                                          new_string="Step 1: Do it better."))
            assert bad["success"] is False
            assert "read" in bad["error"].lower()

            # Do exactly what the error says: read the file, copy verbatim, retry.
            on_disk = (tmp_path / "my-skill" / "SKILL.md").read_text()
            snippet = "Step 1: Do the thing."
            assert snippet in on_disk
            good = json.loads(skill_manage(action="patch", name="my-skill",
                                           old_string=snippet,
                                           new_string="Step 1: Do it better."))

        assert good["success"] is True, f"guided retry must succeed, got {good}"
        after = (tmp_path / "my-skill" / "SKILL.md").read_text()
        assert "Step 1: Do it better." in after
        # The recovery must be surgical — that is the whole point of not
        # falling back to a whole-file rewrite.
        assert "Step 2: Do the other thing." in after, "unrelated content lost"
        assert after.startswith("---"), "frontmatter destroyed"


    @pytest.mark.parametrize("kwargs", [
        {"old_string": None, "new_string": "x"},
        {"old_string": "", "new_string": "x"},
        {"old_string": "Step 1: Do the thing.", "new_string": "Step 1: Do the thing."},
    ])
    def test_rejected_patch_leaves_file_byte_identical(self, tmp_path, kwargs):
        """A rejected patch must not partially mutate the skill."""
        with _skill_dir(tmp_path):
            _create_skill("my-skill", self.CONTENT)
            before = (tmp_path / "my-skill" / "SKILL.md").read_text()
            result = json.loads(skill_manage(action="patch", name="my-skill", **kwargs))
            after = (tmp_path / "my-skill" / "SKILL.md").read_text()

        assert result["success"] is False
        assert before == after, "rejected patch mutated the file"


    def test_empty_new_string_still_deletes(self, tmp_path):
        """new_string='' is legal (delete matched text) and must NOT be rejected."""
        with _skill_dir(tmp_path):
            _create_skill("my-skill", self.CONTENT)
            result = json.loads(skill_manage(action="patch", name="my-skill",
                                             old_string="Step 2: Do the other thing.\n",
                                             new_string=""))
            after = (tmp_path / "my-skill" / "SKILL.md").read_text()

        assert result["success"] is True, f"empty new_string wrongly rejected: {result}"
        assert "Step 2:" not in after

    def test_missing_new_string_still_rejected(self, tmp_path):
        """The dispatcher also guarded new_string; _patch_skill must still catch it."""
        with _skill_dir(tmp_path):
            _create_skill("my-skill", self.CONTENT)
            result = json.loads(skill_manage(action="patch", name="my-skill",
                                             old_string="Step 1: Do the thing."))
        assert result["success"] is False
        assert "new_string" in result["error"]


class TestSecurityScanGate:
    """_security_scan_skill is gated by skills.guard_agent_created config flag."""

    def test_scan_noop_when_flag_off(self, tmp_path):
        """Default config (flag off) short-circuits before running scan_skill."""
        from tools.skill_manager_tool import _security_scan_skill

        with patch("tools.skill_manager_tool._guard_agent_created_enabled", return_value=False), \
             patch("tools.skill_manager_tool.scan_skill") as mock_scan:
            result = _security_scan_skill(tmp_path)

        assert result is None
        mock_scan.assert_not_called()  # scan never ran

    def test_scan_blocks_dangerous_when_flag_on(self, tmp_path):
        """Dangerous verdict + flag on → returns an error string for the agent."""
        from tools.skill_manager_tool import _security_scan_skill
        from tools.skills_guard import ScanResult, Finding

        finding = Finding(
            pattern_id="test", severity="critical", category="exfiltration",
            file="SKILL.md", line=1, match="curl $TOKEN", description="test",
        )
        fake_result = ScanResult(
            skill_name="test",
            source="agent-created",
            trust_level="agent-created",
            verdict="dangerous",
            findings=[finding],
            summary="dangerous",
        )
        with patch("tools.skill_manager_tool._guard_agent_created_enabled", return_value=True), \
             patch("tools.skill_manager_tool.scan_skill", return_value=fake_result):
            result = _security_scan_skill(tmp_path)

        assert result is not None

    def test_scan_failure_blocks_when_flag_on(self, tmp_path):
        """A scanner crash must not let the skill through once the guard is enabled."""
        from tools.skill_manager_tool import _security_scan_skill

        with patch("tools.skill_manager_tool._guard_agent_created_enabled", return_value=True), \
             patch("tools.skill_manager_tool.scan_skill", side_effect=UnicodeError("boom")):
            result = _security_scan_skill(tmp_path)

        assert result is not None and "boom" in result

    def test_guard_flag_handles_config_error(self):
        """If load_config raises, _guard_agent_created_enabled defaults to False (fail-safe off)."""
        from tools.skill_manager_tool import _guard_agent_created_enabled

        with patch("hermes_cli.config.load_config", side_effect=RuntimeError("boom")):
            assert _guard_agent_created_enabled() is False

    def test_guard_flag_quoted_false_stays_disabled(self):
        """Quoted 'false' from YAML edits must not enable the guard."""
        from tools.skill_manager_tool import _guard_agent_created_enabled

        for quoted in ("false", "False", "0", "no", "off"):
            with patch("hermes_cli.config.load_config",
                       return_value={"skills": {"guard_agent_created": quoted}}):
                assert _guard_agent_created_enabled() is False, \
                    f"guard_agent_created={quoted!r} must coerce to False"


# ---------------------------------------------------------------------------
# External skills directories (skills.external_dirs) — mutations in place
# ---------------------------------------------------------------------------


@contextmanager
def _two_roots(local_dir: Path, external_dir: Path):
    """Patch the skill manager so local SKILLS_DIR = local_dir and
    get_all_skills_dirs() returns [local_dir, external_dir] in order."""
    with patch("tools.skills_tool.SKILLS_DIR", local_dir), \
         patch("agent.skill_utils.get_all_skills_dirs",
               return_value=[local_dir, external_dir]):
        yield


def _write_external_skill(external_dir: Path, name: str = "ext-skill") -> Path:
    skill_dir = external_dir / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: An external skill.\n---\n\n"
        "# External\n\nBody with OLD_MARKER here.\n"
    )
    return skill_dir


class TestExternalSkillMutations:
    """Verify skill_manage can patch/edit/write/remove/delete skills that live
    under skills.external_dirs — in place, without duplicating to local.

    Regression for issues #4759 and #4381: the read-only gate used to refuse
    with 'Skill X is in an external directory and cannot be modified', which
    caused agents to create duplicate copies in ~/.hermes/skills/ as a
    workaround.
    """

    def test_patch_external_skill_writes_in_place(self, tmp_path):
        local = tmp_path / "local"
        external = tmp_path / "vault"
        local.mkdir(); external.mkdir()
        skill_dir = _write_external_skill(external)

        with _two_roots(local, external):
            result = _patch_skill("ext-skill", "OLD_MARKER", "NEW_MARKER")

        assert result["success"] is True, result
        assert "NEW_MARKER" in (skill_dir / "SKILL.md").read_text()
        # No duplicate in local
        assert not (local / "ext-skill").exists()


    def test_background_review_improves_any_skill_but_deletes_only_managed_ones(self, tmp_path):
        """#134289: the review fork improves every skill it learns from (user-owned with no usage
        record, pinned, bundled, hub-installed), while delete keeps the ownership/pin guard."""
        from tools.skill_manager_guards import mark_background_review_skill_read
        from tools.skill_provenance import (
            BACKGROUND_REVIEW,
            reset_current_write_origin,
            set_current_write_origin,
        )

        with _skill_dir(tmp_path), \
             patch("tools.skill_usage.load_usage", return_value={}), \
             patch("tools.skill_usage.get_record", return_value={"pinned": True}), \
             patch("tools.skill_usage.is_bundled", return_value=True), \
             patch("tools.skill_usage.is_hub_installed", return_value=True):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            token = set_current_write_origin(BACKGROUND_REVIEW)
            try:
                mark_background_review_skill_read(tmp_path / "my-skill" / "SKILL.md")
                patched = json.loads(skill_manage(
                    action="patch", name="my-skill",
                    old_string="Do the thing.", new_string="Do the new thing."))
                written = json.loads(skill_manage(
                    action="write_file", name="my-skill",
                    file_path="references/lesson.md", file_content="# Lesson\n"))
                deleted = json.loads(skill_manage(
                    action="delete", name="my-skill", absorbed_into="my-skill"))
            finally:
                reset_current_write_origin(token)

        assert patched["success"] is True, patched
        assert written["success"] is True, written
        assert "Do the new thing." in (tmp_path / "my-skill" / "SKILL.md").read_text(encoding="utf-8")
        assert deleted["success"] is False
        assert "Refusing background curator delete" in deleted["error"]
        assert (tmp_path / "my-skill" / "SKILL.md").exists()


    def test_background_review_fails_closed_when_ownership_lookup_errors(self, tmp_path):
        from tools.skill_provenance import (
            BACKGROUND_REVIEW,
            reset_current_write_origin,
            set_current_write_origin,
        )

        with _skill_dir(tmp_path):
            _create_skill("manual-skill", VALID_SKILL_CONTENT)
            token = set_current_write_origin(BACKGROUND_REVIEW)
            try:
                with patch(
                    "tools.skill_usage.load_usage",
                    side_effect=ValueError("corrupt usage data"),
                ):
                    raw = skill_manage(
                        action="delete", name="manual-skill", absorbed_into="manual-skill",
                    )
            finally:
                reset_current_write_origin(token)

        result = json.loads(raw)
        assert result["success"] is False
        assert "ownership" in result["error"].lower()
        assert "Do the thing." in (
            tmp_path / "manual-skill" / "SKILL.md"
        ).read_text(encoding="utf-8")

class TestBackgroundOwnershipPolicyConsistency:
    """The autonomous delete policy must not depend on its own side effects.

    Issue #67140: the ownership guard keyed on ``isinstance(usage_rec, dict)``,
    so a local skill with NO usage record passed once and was refused after
    the first write created a ``created_by: null`` record. Ownership now gates
    only delete (#134289), and that verdict must stay stable.
    """

    @staticmethod
    def _bg_delete(name):
        from tools.skill_provenance import (
            BACKGROUND_REVIEW,
            reset_current_write_origin,
            set_current_write_origin,
        )

        token = set_current_write_origin(BACKGROUND_REVIEW)
        try:
            return json.loads(skill_manage(action="delete", name=name, absorbed_into="umbrella"))
        finally:
            reset_current_write_origin(token)

    def test_repeated_identical_delete_gets_the_same_answer(self, tmp_path, monkeypatch):
        """No stubbing of load_usage: telemetry side effects are live. Both attempts agree."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        (tmp_path / ".hermes" / "skills").mkdir(parents=True, exist_ok=True)
        with _skill_dir(tmp_path):
            _create_skill("flip-skill", VALID_SKILL_CONTENT)
            first = self._bg_delete("flip-skill")
            second = self._bg_delete("flip-skill")

        assert first["success"] is second["success"] is False
        assert "not curator-managed" in first["error"]
        assert "not curator-managed" in second["error"]

    def test_foreground_write_to_unmanaged_skill_still_allowed(self, tmp_path, monkeypatch):
        """Fail-closed applies to AUTONOMOUS writes only. A user-directed
        foreground edit to their own skill must keep working."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        with _skill_dir(tmp_path):
            _create_skill("no-record", VALID_SKILL_CONTENT)
            with patch("tools.skill_usage.load_usage", return_value={}):
                res = json.loads(skill_manage(
                    action="patch", name="no-record",
                    old_string="Do the thing.", new_string="Do the new thing.",
                ))
        assert res["success"] is True

    def test_adoption_lifts_the_autonomous_delete_refusal(self, tmp_path, monkeypatch):
        """Adoption is the documented path from refused to allowed for archival."""
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        with _skill_dir(tmp_path):
            _create_skill("adopt-me", VALID_SKILL_CONTENT)
            with patch("tools.skill_usage.load_usage", return_value={}):
                before = self._bg_delete("adopt-me")
            with patch(
                "tools.skill_usage.load_usage",
                return_value={"adopt-me": {"created_by": "agent"}},
            ), patch(
                "tools.skill_usage.get_record",
                side_effect=lambda n: {"created_by": "agent", "pinned": False},
            ):
                after = self._bg_delete("adopt-me")

        assert "not curator-managed" in before["error"]
        assert "curator-managed" not in after.get("error", ""), after


# ---------------------------------------------------------------------------
# Pinned-skill guard — skill_manage refuses only `delete` on pinned skills.
# Patches and edits go through so pinned skills can still evolve as pitfalls
# come up. The user unpins via `hermes curator unpin <name>` to delete.
# ---------------------------------------------------------------------------

class TestPinnedGuard:
    """Delete is refused on pinned skills; patch/edit/write_file/remove_file are allowed."""

    @staticmethod
    def _pin(name: str):
        """Return a patch context that marks *name* as pinned in skill_usage."""
        def _fake_get_record(skill_name, _name=name):
            return {"pinned": True} if skill_name == _name else {"pinned": False}
        return patch("tools.skill_usage.get_record", side_effect=_fake_get_record)

    def test_edit_allowed_when_pinned(self, tmp_path):
        """Pin does NOT block edit — agent can still improve pinned skills."""
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            with self._pin("my-skill"):
                result = _edit_skill("my-skill", VALID_SKILL_CONTENT_2)
        assert result["success"] is True, result
        # Content updated
        content = (tmp_path / "my-skill" / "SKILL.md").read_text()
        assert "A test skill" not in content

    def test_delete_refuses_pinned(self, tmp_path):
        """Delete is the one action pin still blocks — it's the irrecoverable one."""
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            with self._pin("my-skill"):
                result = _delete_skill("my-skill")
        assert result["success"] is False
        assert "pinned" in result["error"].lower()
        # Skill still exists
        assert (tmp_path / "my-skill" / "SKILL.md").exists()

    def test_delete_by_categorized_name_still_refuses_pinned_and_essential(self, tmp_path):
        """_find_skill accepts `category/name` too; the pin and essential guards must still see the
        skill, or naming it by its categorized path deletes a pinned or essential skill."""
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT, category="research")
            _create_skill("hermes-agent", VALID_SKILL_CONTENT, category="autonomous-ai-agents")
            with self._pin("my-skill"):
                pinned = _delete_skill("research/my-skill")
                essential = _delete_skill("autonomous-ai-agents/hermes-agent")
        assert pinned["success"] is False and "pinned" in pinned["error"].lower()
        assert essential["success"] is False and "essential" in essential["error"].lower()
        assert (tmp_path / "research" / "my-skill" / "SKILL.md").exists()
        assert (tmp_path / "autonomous-ai-agents" / "hermes-agent" / "SKILL.md").exists()

    def test_broken_sidecar_fails_open(self, tmp_path):
        """If skill_usage.get_record raises, we allow delete through.

        Rationale: a corrupted telemetry file shouldn't lock the agent out
        of skills it would otherwise be allowed to touch.
        """
        with _skill_dir(tmp_path):
            _create_skill("my-skill", VALID_SKILL_CONTENT)
            with patch("tools.skill_usage.get_record",
                       side_effect=RuntimeError("sidecar broken")):
                result = _delete_skill("my-skill")
        assert result["success"] is True


class TestPinUnderEitherName:
    """skill_manage finds a skill by folder, but skills_list, ``hermes curator pin`` and the
    usage records name it by its frontmatter ``name:``. A pin or essential marker recorded under
    either name protects the skill however it is reached. Real skills dir, real pin store."""

    @staticmethod
    def _make(rel: str, frontmatter_name: str) -> Path:
        from hermes_constants import get_hermes_home
        skill_dir = get_hermes_home() / "skills" / rel
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(VALID_SKILL_CONTENT.replace("test-skill", frontmatter_name))
        return skill_dir

    @pytest.mark.parametrize("rel, frontmatter_name, pin_under, refusal", [
        ("research/my-dir", "my-skill", "my-skill", "pinned"),
        ("research/my-dir", "my-skill", "my-dir", "pinned"),
        ("autonomous-ai-agents/hermes-agent-local", "hermes-agent", None, "essential")])
    def test_delete_refused(self, rel, frontmatter_name, pin_under, refusal):
        from tools import skill_usage
        skill_dir = self._make(rel, frontmatter_name)
        if pin_under:
            assert skill_usage.set_pinned(pin_under, True)

        result = json.loads(skill_manage(action="delete", name=skill_dir.name))

        assert result["success"] is False and refusal in result["error"], result
        assert (skill_dir / "SKILL.md").exists()

    @pytest.mark.parametrize("rename", [
        {"action": "patch", "old_string": "name: my-skill", "new_string": "name: renamed-skill"},
        {"action": "edit", "content": VALID_SKILL_CONTENT.replace("test-skill", "renamed-skill")}],
        ids=["patch", "edit"])
    def test_pin_follows_a_frontmatter_rename(self, rename):
        """Edits stay allowed on a pinned skill, so its frontmatter name can change under the pin:
        the pin moves with it, and unpinning the name it now carries releases it."""
        from tools import skill_usage
        skill_dir = self._make("research/my-dir", "my-skill")
        assert skill_usage.set_pinned("my-skill", True)

        renamed = json.loads(skill_manage(name="my-dir", **rename))
        refused = json.loads(skill_manage(action="delete", name="my-dir"))
        assert renamed["success"] is True, renamed
        assert refused["success"] is False and "pinned" in refused["error"], refused
        assert (skill_dir / "SKILL.md").exists()

        assert skill_usage.set_pinned("renamed-skill", False)
        released = json.loads(skill_manage(action="delete", name="my-dir"))
        assert released["success"] is True, released

    def test_background_review_delete_refused_when_pinned_by_frontmatter_name(self):
        from tools import skill_usage
        from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin
        skill_dir = self._make("my-dir", "my-skill")
        skill_usage.record_created("my-dir", agent_created=True)  # curator-owned under its folder name
        assert skill_usage.set_pinned("my-skill", True)

        token = set_current_write_origin(BACKGROUND_REVIEW)
        try:
            result = json.loads(skill_manage(action="delete", name="my-dir"))
        finally:
            reset_current_write_origin(token)

        assert result["success"] is False and "background curator delete for pinned" in result["error"], result
        assert (skill_dir / "SKILL.md").exists()


# ---------------------------------------------------------------------------
# _delete_skill — recursive-delete safety (port of Kilo Code #11240)
# ---------------------------------------------------------------------------


class TestDeleteSkillRmtreeGuard:
    """Defense-in-depth before ``shutil.rmtree`` in ``_delete_skill``.

    Mirrors the Kilo Code #11227 fix: never let a recursive skill delete
    escape the skills tree, target a skills root, or follow a symlink.
    """

    def test_normal_delete_still_works(self, tmp_path):
        with _skill_dir(tmp_path):
            _create_skill("good-skill", VALID_SKILL_CONTENT)
            result = _delete_skill("good-skill", absorbed_into="")
        assert result["success"] is True, result
        assert not (tmp_path / "good-skill").exists()

    @pytest.mark.require_symlinks
    def test_symlinked_skill_dir_refused(self, tmp_path):
        """A skill dir that is a symlink must not be rmtree'd — rmtree would
        otherwise follow it and delete the link target's contents."""
        victim = tmp_path.parent / "precious_victim"
        victim.mkdir()
        (victim / "important.txt").write_text("DO NOT DELETE")
        skills = tmp_path / "skills"
        skills.mkdir()
        evil = skills / "evil-skill"
        evil.symlink_to(victim, target_is_directory=True)
        try:
            with patch("tools.skills_tool.SKILLS_DIR", skills), \
                 patch("agent.skill_utils.get_all_skills_dirs", return_value=[skills]), \
                 patch("tools.skill_manager_tool._find_skill",
                       return_value={"path": evil}):
                result = _delete_skill("evil-skill", absorbed_into="")
            assert result["success"] is False
            assert "symlink" in result["error"].lower()
            assert (victim / "important.txt").exists()
        finally:
            import shutil as _sh
            _sh.rmtree(victim, ignore_errors=True)


    def test_out_of_tree_path_refused(self, tmp_path):
        """A path that resolves outside every known skills root is refused."""
        skills = tmp_path / "skills"
        skills.mkdir()
        outside = tmp_path / "outside_skill"
        outside.mkdir()
        (outside / "SKILL.md").write_text("x")
        with patch("tools.skills_tool.SKILLS_DIR", skills), \
             patch("agent.skill_utils.get_all_skills_dirs", return_value=[skills]), \
             patch("tools.skill_manager_tool._find_skill",
                   return_value={"path": outside}):
            result = _delete_skill("outside", absorbed_into="")
        assert result["success"] is False
        assert "skills root" in result["error"].lower()
        assert outside.exists()


# ---------------------------------------------------------------------------
# Curator consolidation-pass fail-closed delete guard (#29912)
# ---------------------------------------------------------------------------


@contextmanager
def _curator_pass(tmp_path, *, monkeypatch):
    """Run the body as the curator/background-review fork.

    Points HERMES_HOME at ``tmp_path/.hermes`` so skill_usage's archive path
    (``get_hermes_home()``) resolves into the same tree the skill manager
    searches, and flips ``is_background_review()`` → True so the consolidation
    guard fires.

    Also stubs the ownership check to report every skill as curator-managed.
    The ownership guard runs BEFORE the consolidation / read-before-write
    guards these tests target, and since #67140 a skill with no usage record
    fails closed — so without this, every test in this class would be refused
    by ownership and never reach the guard under test. The real curator only
    ever operates on managed sediment, so "managed" is the correct premise
    here; tests that specifically exercise the ownership guard set their own
    records instead.
    """
    hermes_home = tmp_path / ".hermes"
    skills_root = hermes_home / "skills"
    skills_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    with patch("tools.skills_tool.SKILLS_DIR", skills_root), \
         patch("agent.skill_utils.get_all_skills_dirs", return_value=[skills_root]), \
         patch("tools.skill_usage._is_curator_managed_record", return_value=True), \
         patch("tools.skill_provenance.is_background_review", return_value=True):
        yield skills_root


def _skill_content(name: str) -> str:
    """SKILL.md whose frontmatter ``name:`` matches the directory name.

    ``skill_usage._find_skill_dir`` (used by ``archive_skill``) resolves a
    skill by its frontmatter ``name:`` field, so archive-path tests must keep
    the two in sync.
    """
    return (
        "---\n"
        f"name: {name}\n"
        "description: A test skill for unit testing.\n"
        "---\n\n"
        f"# {name}\n\n"
        "Step 1: Do the thing.\n"
    )

def _create_curator_skill(name: str, content: str):
    """Create a skill and record the agent ownership a real curator create has."""
    from tools.skill_usage import mark_agent_created

    result = _create_skill(name, content)
    assert result["success"] is True, result
    mark_agent_created(name)
    return result


class TestCuratorConsolidationDeleteGuard:
    """The curator's LLM consolidation pass must fail CLOSED on unverified
    deletes — it may only archive a skill it absorbed into an umbrella.

    Reproduces #29912: the pass archived clusters of active skills with zero
    verified consolidations (``consolidated_this_run == 0``) because a bare
    prune from the LLM pass was accepted. With the guard, a delete without a
    valid ``absorbed_into`` is refused and the skill stays active; a verified
    consolidation is archived RECOVERABLY (not rmtree'd).
    """

    def test_bare_prune_during_curator_pass_refused(self, tmp_path, monkeypatch):
        with _curator_pass(tmp_path, monkeypatch=monkeypatch) as skills_root:
            _create_curator_skill("active-skill", VALID_SKILL_CONTENT)
            result = _delete_skill("active-skill", absorbed_into="")
        assert result["success"] is False
        assert result.get("_fail_closed") is True
        # Skill must remain active on disk — fail closed, no archive.
        assert (skills_root / "active-skill").exists()

    def test_background_review_read_survives_copied_tool_contexts(
        self, tmp_path, monkeypatch
    ):
        """A view in one tool worker authorizes a patch in the next worker."""
        from tools.skills_tool import skill_view
        from tools.skill_manager_guards import _reset_background_review_read_marks

        _reset_background_review_read_marks()
        with _curator_pass(tmp_path, monkeypatch=monkeypatch):
            _create_curator_skill("reviewed", _skill_content("reviewed"))

            viewed = copy_context().run(skill_view, "reviewed")
            assert json.loads(viewed)["success"] is True

            patched = copy_context().run(
                skill_manage,
                action="patch",
                name="reviewed",
                old_string="Step 1: Do the thing.",
                new_string="Step 1: Do the thing safely.",
            )
            assert json.loads(patched)["success"] is True

        _reset_background_review_read_marks()

    def test_background_review_read_marks_stay_isolated_between_reviews(
        self, tmp_path, monkeypatch
    ):
        """Copied tool contexts share only their own review's read marks."""
        from tools.skills_tool import skill_view
        from tools.skill_manager_guards import _reset_background_review_read_marks

        _reset_background_review_read_marks()
        with _curator_pass(tmp_path, monkeypatch=monkeypatch):
            _create_curator_skill("reviewed", _skill_content("reviewed"))

            first_review = copy_context()
            _reset_background_review_read_marks()
            second_review = copy_context()

            viewed = first_review.run(skill_view, "reviewed")
            assert json.loads(viewed)["success"] is True

            blocked = second_review.run(
                skill_manage,
                action="patch",
                name="reviewed",
                old_string="Step 1: Do the thing.",
                new_string="Step 1: Do the thing safely.",
            )
            result = json.loads(blocked)
            assert result["success"] is False
            assert result.get("_read_before_write_required") is True

        _reset_background_review_read_marks()

    def test_background_review_support_file_overwrite_requires_that_file_read(self, tmp_path, monkeypatch):
        from tools.skills_tool import skill_view
        from tools.skill_manager_guards import _reset_background_review_read_marks

        _reset_background_review_read_marks()
        with _curator_pass(tmp_path, monkeypatch=monkeypatch):
            _create_curator_skill("reviewed", _skill_content("reviewed"))
            ref = tmp_path / ".hermes" / "skills" / "reviewed" / "references"
            ref.mkdir()
            (ref / "workflow.md").write_text("old workflow\n", encoding="utf-8")

            # Reading SKILL.md does not authorize overwriting a linked file.
            assert json.loads(skill_view("reviewed"))["success"] is True
            blocked = json.loads(skill_manage(
                action="write_file",
                name="reviewed",
                file_path="references/workflow.md",
                file_content="new workflow\n",
            ))
            assert blocked["success"] is False
            assert blocked.get("_read_before_write_required") is True

            assert json.loads(skill_view("reviewed", "references/workflow.md"))["success"] is True
            allowed = json.loads(skill_manage(
                action="write_file",
                name="reviewed",
                file_path="references/workflow.md",
                file_content="new workflow\n",
            ))
            assert allowed["success"] is True, allowed

        _reset_background_review_read_marks()


# ---------------------------------------------------------------------------
# Content lock (#25083, #140332) — `hermes curator lock <name>` makes skill_manage refuse
# AUTONOMOUS mutations (review fork / curator pass) of that one skill: whole directory,
# single-op and batch paths. Foreground user-directed writes are not gated; unlocked
# siblings keep learning; an unreadable sidecar fails closed for autonomous writes only.
# ---------------------------------------------------------------------------

@contextmanager
def _background_origin():
    from tools.skill_provenance import (
        BACKGROUND_REVIEW,
        reset_current_write_origin,
        set_current_write_origin,
    )
    token = set_current_write_origin(BACKGROUND_REVIEW)
    try:
        yield
    finally:
        reset_current_write_origin(token)


class TestLockedGuard:
    _PATCH = dict(action="patch", old_string="Do the thing.", new_string="Do the new thing.")
    _MUTATIONS = (
        _PATCH,
        dict(action="patch", file_path="references/notes.md", old_string="Keep this.", new_string="Changed."),
        dict(action="edit", content=VALID_SKILL_CONTENT_2),
        dict(action="write_file", file_path="references/new.md", file_content="# New\n"),
        dict(action="remove_file", file_path="references/notes.md"),
        dict(action="delete", absorbed_into="umbrella"),
    )

    @staticmethod
    def _profile(tmp_path, monkeypatch, name="default"):
        """Isolated HERMES_HOME whose skills/ dir doubles as the patched SKILLS_DIR, so the lock
        sidecar (<home>/skills/.usage.json) and the skill files share one profile root."""
        skills = tmp_path / name / ".hermes" / "skills"
        skills.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(skills.parent))
        return skills

    @staticmethod
    def _make(skills, name, category=None):
        from tools.skill_manager_tool import _write_file
        assert _create_skill(name, VALID_SKILL_CONTENT, category)["success"]
        assert _write_file(name, "references/notes.md", "# Notes\n\nKeep this.\n")["success"]
        return skills / (f"{category}/{name}" if category else name)

    @staticmethod
    def _bg(skill_dir, **op):
        """skill_manage from the review fork with read-before-write satisfied for every file of
        *skill_dir*, so the lock is the only guard that can refuse."""
        from tools.skill_manager_guards import mark_background_review_skill_read
        with _background_origin():
            for f in skill_dir.rglob("*"):
                if f.is_file():
                    mark_background_review_skill_read(f)
            return json.loads(skill_manage(**op))

    @staticmethod
    def _tree(skill_dir):
        return {p.relative_to(skill_dir).as_posix(): p.read_text() for p in skill_dir.rglob("*") if p.is_file()}

    def test_locked_skill_refuses_every_autonomous_mutation(self, tmp_path, monkeypatch):
        from tools import skill_usage
        skills = self._profile(tmp_path, monkeypatch)
        with _skill_dir(skills):
            d = self._make(skills, "locked-skill")
            _create_skill("umbrella", VALID_SKILL_CONTENT)
            assert skill_usage.set_locked("locked-skill", True)
            before = self._tree(d)
            results = [self._bg(d, name="locked-skill", **op) for op in self._MUTATIONS]
            after = self._tree(d)
        for op, res in zip(self._MUTATIONS, results):
            assert res["success"] is False, (op, res)
            assert "locked" in res["error"], (op, res)
            assert "hermes curator unlock locked-skill" in res["error"], (op, res)
        assert after == before

    def test_unlocked_sibling_keeps_learning_and_unlock_lifts_refusal(self, tmp_path, monkeypatch):
        from tools import skill_usage
        skills = self._profile(tmp_path, monkeypatch)
        with _skill_dir(skills):
            locked = self._make(skills, "locked-skill")
            sibling = self._make(skills, "sibling-skill")
            assert skill_usage.set_locked("locked-skill", True)
            sib = self._bg(sibling, name="sibling-skill", **self._PATCH)
            refused = self._bg(locked, name="locked-skill", **self._PATCH)
            assert skill_usage.set_locked("locked-skill", False)
            lifted = self._bg(locked, name="locked-skill", **self._PATCH)
        assert sib["success"] is True, sib
        assert refused["success"] is False and "locked" in refused["error"], refused
        assert lifted["success"] is True, lifted
        assert "Do the new thing." in (locked / "SKILL.md").read_text()

    def test_foreground_mutations_are_refused_too(self, tmp_path, monkeypatch):
        """The lock is the user's: a normal turn asking for the edit is refused like the review fork."""
        from tools import skill_usage
        skills = self._profile(tmp_path, monkeypatch)
        with _skill_dir(skills):
            d = self._make(skills, "locked-skill")
            _create_skill("umbrella", VALID_SKILL_CONTENT)
            assert skill_usage.set_locked("locked-skill", True)
            before = self._tree(d)
            results = [json.loads(skill_manage(name="locked-skill", **op)) for op in self._MUTATIONS]
            after = self._tree(d)
        for op, res in zip(self._MUTATIONS, results):
            assert res["success"] is False and "hermes curator unlock locked-skill" in res["error"], (op, res)
        assert after == before

    def test_batch_refuses_before_any_sibling_op_is_applied(self, tmp_path, monkeypatch):
        from tools import skill_usage
        skills = self._profile(tmp_path, monkeypatch)
        with _skill_dir(skills):
            d = self._make(skills, "locked-skill")
            assert skill_usage.set_locked("locked-skill", True)
            res = self._bg(d, action="", name="", operations=[
                {"name": "sibling", "action": "create", "content": VALID_SKILL_CONTENT},
                {"name": "locked-skill", **self._PATCH}])
            sibling_created = _find_skill("sibling") is not None
        assert res["success"] is False and "locked" in res["error"], res
        assert not sibling_created
        assert "Do the thing." in (d / "SKILL.md").read_text()

    def test_create_is_not_gated_and_cannot_shadow_a_locked_name(self, tmp_path, monkeypatch):
        from tools import skill_usage
        skills = self._profile(tmp_path, monkeypatch)
        with _skill_dir(skills):
            d = self._make(skills, "locked-skill")
            assert skill_usage.set_locked("locked-skill", True)
            fresh = self._bg(d, action="create", name="brand-new", content=VALID_SKILL_CONTENT)
            shadow = self._bg(d, action="create", name="locked-skill", content=VALID_SKILL_CONTENT_2)
        assert fresh["success"] is True, fresh
        assert shadow["success"] is False and "already exists" in shadow["error"], shadow
        assert "Do the thing." in (d / "SKILL.md").read_text()

    def test_categorized_and_frontmatter_names_resolve_to_the_lock(self, tmp_path, monkeypatch):
        from tools import skill_usage
        skills = self._profile(tmp_path, monkeypatch)
        with _skill_dir(skills):
            d = self._make(skills, "locked-cat", category="ops")
            assert skill_usage.set_locked("locked-cat", True)  # keyed by directory name, as the CLI does
            by_path = self._bg(d, name="ops/locked-cat", **self._PATCH)
            by_frontmatter = self._bg(d, name="test-skill", **self._PATCH)  # the frontmatter name
        assert by_path["success"] is False and "locked" in by_path["error"], by_path
        assert by_frontmatter["success"] is False and "locked" in by_frontmatter["error"], by_frontmatter
        assert "Do the thing." in (d / "SKILL.md").read_text()

    def test_lock_is_per_profile(self, tmp_path, monkeypatch):
        from tools import skill_usage
        work = self._profile(tmp_path, monkeypatch, "work")
        with _skill_dir(work):
            self._make(work, "shared-name")
            assert skill_usage.set_locked("shared-name", True)
            assert skill_usage.is_locked("shared-name") is True
        home = self._profile(tmp_path, monkeypatch, "home")
        with _skill_dir(home):
            d = self._make(home, "shared-name")
            assert skill_usage.is_locked("shared-name") is False
            res = self._bg(d, name="shared-name", **self._PATCH)
        assert res["success"] is True, res
        assert "Do the new thing." in (d / "SKILL.md").read_text()

    def test_corrupt_sidecar_fails_closed_for_autonomous_writes_only(self, tmp_path, monkeypatch):
        skills = self._profile(tmp_path, monkeypatch)
        with _skill_dir(skills):
            d = self._make(skills, "any-skill")
            (skills / ".usage.json").write_text("{not json", encoding="utf-8")
            autonomous = self._bg(d, name="any-skill", **self._PATCH)
            foreground = json.loads(skill_manage(name="any-skill", **self._PATCH))
        assert autonomous["success"] is False, autonomous
        assert "could not be verified" in autonomous["error"], autonomous
        assert foreground["success"] is True, foreground



def test_index_desc_limit_sets_the_skill_manage_description_budget(tmp_path, monkeypatch):
    """A profile that widens its index accepts descriptions up to that width, and the tool schema the
    model reads states the same budget; the default keeps 60 and the static schema bytes."""
    from tools.schemas import get_tool_definitions
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    desc = "Use when pulling index weights, options chains or risk factors from the shared market data API."
    content = f"---\nname: market-data\ndescription: {desc}\n---\n\nBody.\n"

    def schema_desc():
        return next(t["function"]["description"] for t in get_tool_definitions(["skills"], quiet_mode=True)
                    if t["function"]["name"] == "skill_manage")

    refused = json.loads(skill_manage(action="create", name="market-data", content=content))
    assert refused["success"] is False and "60-char" in refused["error"]
    assert "max 60 chars" in schema_desc()

    (tmp_path / "config.yaml").write_text("skills:\n  index_desc_limit: 160\n", encoding="utf-8")
    created = json.loads(skill_manage(action="create", name="market-data", content=content))
    assert created["success"] is True, created
    assert "max 160 chars" in schema_desc()


@pytest.mark.require_symlinks
def test_symlinked_skill_dir_found_patched_rolled_back_and_delete_refused(tmp_path):
    """Regression for #166357: skill_manage discovers and patches symlinked skill dirs
    (bare and categorized), rolls back failed batches in place without breaking the link,
    and still refuses to delete a symlinked skill directory."""
    shared = tmp_path / "shared" / "jc-context"
    shared.mkdir(parents=True)
    (shared / "SKILL.md").write_text(VALID_SKILL_CONTENT, encoding="utf-8")
    shared_cat = tmp_path / "shared" / "cat-linked"
    shared_cat.mkdir(parents=True)
    (shared_cat / "SKILL.md").write_text(
        VALID_SKILL_CONTENT.replace("test-skill", "cat-linked"), encoding="utf-8")

    skills = tmp_path / "skills"
    (skills / "devops").mkdir(parents=True)
    link = skills / "jc-context"
    link.symlink_to(shared, target_is_directory=True)
    cat_link = skills / "devops" / "cat-linked"
    cat_link.symlink_to(shared_cat, target_is_directory=True)

    with _skill_dir(skills):
        assert _find_skill("jc-context") == {"path": link}
        assert _find_skill("devops/cat-linked") == {"path": cat_link}

        patched = json.loads(skill_manage(action="", name="", operations=[{
            "name": "jc-context", "action": "patch",
            "old_string": "Step 1: Do the thing.", "new_string": "Step 1: Updated via link.",
        }]))
        assert patched["success"] is True, patched
        assert link.is_symlink()
        assert "Updated via link." in (shared / "SKILL.md").read_text(encoding="utf-8")

        refs = shared / "references"
        refs.mkdir()
        (refs / "source.md").write_text("old", encoding="utf-8")
        alias = refs / "alias.md"
        alias.symlink_to("source.md")

        failed_batch = json.loads(skill_manage(action="", name="", operations=[
            {"name": "jc-context", "action": "patch",
             "old_string": "Updated via link.", "new_string": "Should roll back."},
            {"name": "jc-context", "action": "write_file",
             "file_path": "bad/nope.md", "file_content": "x"},
        ]))
        assert failed_batch["success"] is False
        assert link.is_symlink()
        assert "Updated via link." in (shared / "SKILL.md").read_text(encoding="utf-8")
        assert not any(p.name.endswith(".rollback-broken") for p in skills.iterdir())
        # Rollback keeps internal relative symlinks as links that still track their target.
        assert alias.is_symlink()
        (refs / "source.md").write_text("new", encoding="utf-8")
        assert alias.read_text(encoding="utf-8") == "new"

        deleted = json.loads(skill_manage(action="delete", name="jc-context"))
        assert deleted["success"] is False
        assert "symlink" in deleted["error"].lower()
        assert (shared / "SKILL.md").exists()


def _shared_skill_link(tmp_path, *profiles):
    """One shared skill dir symlinked into each named profile's skills root."""
    shared = tmp_path / "shared" / "jc-context"
    shared.mkdir(parents=True)
    (shared / "SKILL.md").write_text(VALID_SKILL_CONTENT, encoding="utf-8")
    roots = []
    for profile in profiles:
        root = tmp_path / profile / "skills"
        root.mkdir(parents=True)
        (root / "jc-context").symlink_to(shared, target_is_directory=True)
        roots.append(root)
    return shared, roots


def _failing_patch_batch():
    return [{"name": "jc-context", "action": "patch",
             "old_string": "Step 1: Do the thing.", "new_string": "Step 1: Should roll back."},
            {"name": "jc-context", "action": "write_file", "file_path": "bad/nope.md", "file_content": "x"}]


@pytest.mark.require_symlinks
def test_symlinked_rollback_leaves_neighbor_backup_names_untouched(tmp_path):
    """Rollback of a symlinked skill reserves its own backup beside the shared target and never
    deletes or trips over a neighbor that already owns the old fixed ``.rollback-broken`` name."""
    shared, (skills,) = _shared_skill_link(tmp_path, "profile-a")
    original = (shared / "SKILL.md").read_bytes()
    neighbor_dir = shared.parent / "jc-context.rollback-broken"
    neighbor_dir.mkdir()
    (neighbor_dir / "keep.md").write_text("neighbor", encoding="utf-8")
    other_shared = tmp_path / "shared2" / "jc-context"
    other_shared.mkdir(parents=True)
    (other_shared / "SKILL.md").write_text(VALID_SKILL_CONTENT, encoding="utf-8")
    neighbor_file = other_shared.parent / "jc-context.rollback-broken"
    neighbor_file.write_text("file neighbor", encoding="utf-8")

    with _skill_dir(skills):
        failed = json.loads(skill_manage(action="", name="", operations=_failing_patch_batch()))
    assert failed["success"] is False
    assert "rolled back" in failed["error"], failed
    assert (shared / "SKILL.md").read_bytes() == original
    assert (neighbor_dir / "keep.md").read_text(encoding="utf-8") == "neighbor"
    assert sorted(p.name for p in shared.parent.iterdir()) == ["jc-context", "jc-context.rollback-broken"]

    (skills / "jc-context").unlink()
    (skills / "jc-context").symlink_to(other_shared, target_is_directory=True)
    original = (other_shared / "SKILL.md").read_bytes()
    with _skill_dir(skills):
        failed = json.loads(skill_manage(action="", name="", operations=_failing_patch_batch()))
    assert failed["success"] is False
    assert "rolled back" in failed["error"], failed
    assert (other_shared / "SKILL.md").read_bytes() == original
    assert neighbor_file.read_text(encoding="utf-8") == "file neighbor"
    assert sorted(p.name for p in other_shared.parent.iterdir()) == ["jc-context", "jc-context.rollback-broken"]


@pytest.mark.require_symlinks
def test_profiles_sharing_a_symlinked_skill_serialize_on_one_lock(tmp_path):
    """Two profiles whose skills roots symlink the same shared skill must contend on one lock,
    or one profile's batch rollback can overwrite the other's committed edit."""
    from tools.skill_manager_tool import _skill_mutation_locks, _skill_target_lock_path
    _, (root_a, root_b) = _shared_skill_link(tmp_path, "profile-a", "profile-b")
    with _skill_dir(root_a):
        lock_a = _skill_target_lock_path("jc-context")
    with _skill_dir(root_b):
        lock_b = _skill_target_lock_path("jc-context")
    assert lock_a is not None and lock_a == lock_b
    attempting, released, acquired = threading.Event(), threading.Event(), threading.Event()
    entered_while_held = []

    def profile_b_writer():
        with _skill_dir(root_b):
            attempting.set()  # about to contend for the lock profile A holds
            with _skill_mutation_locks(["jc-context"]):
                entered_while_held.append(not released.is_set())
                acquired.set()

    with _skill_dir(root_a):
        held = _skill_mutation_locks(["jc-context"])
    writer = threading.Thread(target=profile_b_writer)
    try:
        writer.start()
        assert attempting.wait(timeout=5.0)
    finally:
        released.set()  # set BEFORE release: B seeing it unset means it got in while A held
        held.close()
    writer.join(5.0)
    assert acquired.is_set()
    assert entered_while_held == [False], "profile B entered while profile A held the shared skill"


@pytest.mark.require_symlinks
@pytest.mark.parametrize("aliased", [False, True])
def test_failed_batch_restores_external_skill_md_symlink_target_bytes(tmp_path, aliased):
    """A SKILL.md that is a symlink to a file outside the skill is written through by patch;
    rollback must put the external file's pre-edit bytes back, not just the link."""
    external = tmp_path / "external" / "SKILL.md"
    external.parent.mkdir()
    external.write_text(VALID_SKILL_CONTENT, encoding="utf-8")
    original = external.read_bytes()
    skills = tmp_path / "skills"
    skill = (skills / "custom" if aliased else skills) / "jc-context"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").symlink_to(external)

    operations = _failing_patch_batch()
    if aliased:
        operations[0]["name"] = "custom/jc-context"
        operations.insert(0, {"name": "jc-context", "action": "write_file",
                              "file_path": "references/new.md", "file_content": "new"})
    with _skill_dir(skills):
        failed = json.loads(skill_manage(action="", name="", operations=operations))
    assert failed["success"] is False
    assert "rolled back" in failed["error"], failed
    assert external.read_bytes() == original
    assert (skill / "SKILL.md").is_symlink()
    assert (skill / "SKILL.md").read_bytes() == original


def _external_skill_with_linked_note(tmp_path):
    """Skill whose SKILL.md and references/note.md are symlinks to files outside the skill."""
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "SKILL.md").write_text(VALID_SKILL_CONTENT, encoding="utf-8")
    (outside / "note.md").write_text("note v1", encoding="utf-8")
    skills = tmp_path / "skills"
    skill = skills / "jc-context"
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").symlink_to(outside / "SKILL.md")
    (skill / "references" / "note.md").symlink_to(outside / "note.md")
    return outside, skills


@pytest.mark.require_symlinks
def test_failed_batch_leaves_unrelated_external_links_and_unwritten_skill_md_alone(tmp_path, monkeypatch):
    """Rollback only restores an external SKILL.md the batch wrote: a concurrent edit to an
    unrelated linked asset (or to SKILL.md when no op wrote it) survives, and an unreadable linked
    asset never blocks the batch's snapshot."""
    import tools.skill_manager_tool as smt
    outside, skills = _external_skill_with_linked_note(tmp_path)
    (outside / "locked.bin").write_bytes(b"x")
    (skills / "jc-context" / "references" / "locked.bin").symlink_to(outside / "locked.bin")
    (outside / "locked.bin").chmod(0o000)
    real_op = smt._skill_manage_from

    def op_then_concurrent_edit(*args, **kwargs):
        out = real_op(*args, **kwargs)
        (outside / "note.md").write_text("note v2 (concurrent)", encoding="utf-8")
        (outside / "SKILL.md").write_text(VALID_SKILL_CONTENT + "\nConcurrent.\n", encoding="utf-8")
        return out

    monkeypatch.setattr(smt, "_skill_manage_from", op_then_concurrent_edit)
    ops = [{"name": "jc-context", "action": "write_file", "file_path": "references/ok.md", "file_content": "ok"},
           {"name": "jc-context", "action": "write_file", "file_path": "bad/nope.md", "file_content": "x"}]
    try:
        with _skill_dir(skills):
            failed = json.loads(skill_manage(action="", name="", operations=ops))
    finally:
        (outside / "locked.bin").chmod(0o600)
    assert failed["success"] is False and "rolled back" in failed["error"], failed
    assert (outside / "note.md").read_text(encoding="utf-8") == "note v2 (concurrent)"
    assert (outside / "SKILL.md").read_text(encoding="utf-8").endswith("Concurrent.\n")
    assert not (skills / "jc-context" / "references" / "ok.md").exists()


@pytest.mark.require_symlinks
def test_external_skill_md_rollback_preserves_mode_and_owner(tmp_path, monkeypatch):
    """Rollback rewrites an external SKILL.md the way the forward edit did: mode and owner kept."""
    import tools.skill_manager_batch as batch
    outside, skills = _external_skill_with_linked_note(tmp_path)
    (outside / "SKILL.md").chmod(0o640)
    original = (outside / "SKILL.md").read_bytes()
    calls = []
    real_write = batch.atomic_write_bytes

    def spy(path, data, **kwargs):
        calls.append(kwargs)
        real_write(path, data, **kwargs)

    monkeypatch.setattr(batch, "atomic_write_bytes", spy)
    with _skill_dir(skills):
        failed = json.loads(skill_manage(action="", name="", operations=_failing_patch_batch()))
    assert failed["success"] is False and "rolled back" in failed["error"], failed
    assert calls == [{"preserve_owner": True}]
    assert (outside / "SKILL.md").read_bytes() == original
    assert stat.S_IMODE((outside / "SKILL.md").stat().st_mode) == 0o640
