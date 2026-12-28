"""Pin: one skill reached by several spellings is one duplicate-detection target.

v1.1.0 resolves a skill by folder name, ``category/folder`` path or the frontmatter display
name, all reaching one directory. The duplicate guard keyed on the raw ``op["name"]``, so the
same text could be staged twice under two spellings of one skill.
"""

from pathlib import Path

import pytest

from tools import skill_manager_guards as guards
from tools import skills_tool

_SPELLINGS = ("axolotl", "03-fantasy/axolotl", "Axolotl Fine-Tuning")


@pytest.fixture
def skill_dir(monkeypatch):
    """A fake skills tree in which three spellings resolve to one directory."""
    canonical = Path("/skills/03-fantasy/axolotl")

    monkeypatch.setattr(skills_tool, "skill_search_dirs", lambda: ([(0, Path("/skills"))], Path("/skills")))

    def locate_skill(name, local_category_name, roots):
        if name in _SPELLINGS:
            return None, canonical, canonical / "SKILL.md"
        return {"error": f"Skill '{name}' not found"}, None, None

    monkeypatch.setattr(skills_tool, "locate_skill", locate_skill)
    return canonical


def test_three_spellings_of_one_skill_are_one_target(skill_dir):
    targets = {guards._norm_target({"name": spelling}) for spelling in _SPELLINGS}

    assert targets == {(str(skill_dir), "SKILL.md")}


def test_an_unresolvable_name_keeps_its_normalised_spelling(skill_dir):
    """A create in flight is not on disk; the guard must neither crash nor refuse the write."""
    assert guards._norm_target({"name": "not-on-disk-yet"}) == ("not-on-disk-yet", "SKILL.md")


def test_a_name_whose_user_does_not_exist_does_not_escape_the_guard(skill_dir):
    """``expanduser()`` raises RuntimeError for ``~nosuchuser``; a guard that lets it out turns a
    malformed name into a failed write rather than a refused one."""
    assert guards._canonical_skill("~nosuchuser/axolotl") == "~nosuchuser/axolotl"


def test_the_notice_quotes_the_spelling_not_the_resolved_directory(skill_dir):
    """The key is a host path; the model is what reads the message."""
    ops = [{"name": "03-formatting/axolotl"}]

    assert guards._spelled_skill(ops, str(skill_dir)) == "03-formatting/axolotl"


def test_two_spellings_in_one_call_fall_back_to_the_canonical_key(skill_dir):
    """With no single spelling to quote, the canonical key stands in rather than one arbitrarily."""
    ops = [{"name": "axolotl"}, {"name": "03-formatting/axolotl"}]

    assert guards._spelled_skill(ops, str(skill_dir)) == str(skill_dir)


def test_the_file_target_nests_under_the_canonical_skill(skill_dir):
    target = guards._norm_target({"name": "03-fantasy/axolotl", "file_path": "/references/api.md"})

    assert target == (str(skill_dir), "references/api.md")


def test_an_op_without_a_name_keys_on_the_empty_skill(skill_dir):
    """``_payload_ops`` bakes the call-level name in, but a stale staged record may not have one."""
    assert guards._norm_target({}) == ("", "SKILL.md")
