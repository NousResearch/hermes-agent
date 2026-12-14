"""Settling, exclusion, cycle-safety, and inode-dedup contracts for skill tree signatures.

Regression tests for #163930 and #165447:
- Non-skill files (images, logs, temp artifacts) and excluded directories (``__pycache__``,
  ``.git``, ``.locks``) inside a skills tree must not perturb ``_skills_scan_signature``.
- Symlink cycles inside a skills root must terminate without revisiting ancestor inodes.
- ``root_signature_memo`` must walk symlinked aliases of the same physical skills root once.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import tools.skills_tool as st


def _make_skill(root, name, body="Do the thing."):
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        f"---\nname: {name}\ndescription: Description for {name}.\n---\n\n{body}\n",
        encoding="utf-8",
    )
    return skill_dir


def test_non_skill_file_and_excluded_dir_churn_do_not_move_signature(tmp_path):
    """Writing non-skill artifacts or creating excluded dirs must not invalidate the signature,
    while adding/editing a real skill still moves it."""
    skills = tmp_path / "skills"
    skill_dir = _make_skill(skills / "cat", "alpha")

    baseline = st._skills_scan_signature([skills], set())

    # Non-skill files inside the skill and category dirs + explicit dir mtime bumps.
    (skill_dir / "preview.png").write_bytes(b"\x89PNG\r\n")
    (skill_dir / "debug.log").write_text("noise\n", encoding="utf-8")
    (skills / "cat" / ".DS_Store").write_bytes(b"junk")
    os.utime(skill_dir, ns=(10**18, 10**18))
    os.utime(skills / "cat", ns=(10**18, 10**18))

    # Excluded dirs (__pycache__, .git, .locks) created and populated.
    for excluded in ("__pycache__", ".git", ".locks"):
        d = skill_dir / excluded
        d.mkdir()
        (d / "artifact").write_text("volatile", encoding="utf-8")

    after_noise = st._skills_scan_signature([skills], set())
    assert after_noise == baseline

    # Editing SKILL.md or installing a new skill MUST move the signature.
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(skill_md.read_text(encoding="utf-8") + "\nExtra step.\n", encoding="utf-8")
    after_edit = st._skills_scan_signature([skills], set())
    assert after_edit != baseline

    _make_skill(skills / "cat", "beta")
    after_install = st._skills_scan_signature([skills], set())
    assert after_install != after_edit


def test_symlink_cycle_in_skills_tree_terminates_without_revisiting_ancestors(tmp_path):
    """A symlink pointing back to an ancestor directory must not be re-walked to max depth."""
    root = tmp_path / "skills"
    child = root / "nested"
    child.mkdir(parents=True)
    try:
        (child / "loop").symlink_to(root, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    sig: list = []
    st._dir_tree_signature(str(root), sig)

    # Only root and root/nested should be visited — never root/nested/loop -> root -> ...
    assert len(sig) == 2


def test_root_signature_memo_deduplicates_symlinked_root_aliases(tmp_path, monkeypatch):
    """Two scopes referencing the same physical skills root via a symlink walk it only once."""
    real_root = tmp_path / "shared_skills"
    _make_skill(real_root, "alpha")
    alias_root = tmp_path / "profile_skills"
    try:
        alias_root.symlink_to(real_root, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    walked: list[str] = []
    original = st._dir_tree_signature

    def counting(path, sig, depth=st._SIGNATURE_MAX_DEPTH):
        walked.append(str(path))
        return original(path, sig, depth)

    monkeypatch.setattr(st, "_dir_tree_signature", counting)

    with st.root_signature_memo():
        st._skills_scan_signature([real_root, alias_root], set())

    assert len(walked) == 1

    # Alias signature must stay identical whether walked alone or after real_root in the same pass.
    with st.root_signature_memo():
        alias_alone = st._skills_scan_signature([alias_root], set())
    with st.root_signature_memo():
        st._skills_scan_signature([real_root], set())
        alias_after_real = st._skills_scan_signature([alias_root], set())
    assert alias_after_real == alias_alone


def test_atomic_same_size_mtime_preserving_skill_md_replace_moves_signature(tmp_path):
    """shutil.copy2/copytree atomic replacement keeping the same size and mtime still invalidates."""
    skills = tmp_path / "skills"
    skill_dir = _make_skill(skills / "cat", "alpha", body="AAAA")
    skill_md = skill_dir / "SKILL.md"
    orig_st = os.stat(skill_md)
    baseline = st._skills_scan_signature([skills], set())

    staged = skill_dir / "SKILL.md.tmp"
    staged.write_text(skill_md.read_text(encoding="utf-8").replace("AAAA", "BBBB"), encoding="utf-8")
    os.utime(staged, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
    assert staged.stat().st_size == orig_st.st_size
    os.replace(staged, skill_md)

    after_replace = st._skills_scan_signature([skills], set())
    assert after_replace != baseline


def test_renaming_an_external_root_moves_signature_and_refreshes_command_paths(tmp_path, monkeypatch):
    """Moving a configured external root (``skills.external_dirs`` updated, files untouched) keeps
    every root-relative stamp equal, so the root path itself must be part of the signature: the
    published command map and the catalog cache must not keep pointing at the deleted location."""
    import agent.skill_commands as sc
    from agent.skill_utils import TIER_EXTERNAL, TIER_LOCAL

    local = tmp_path / "home" / "skills"
    local.mkdir(parents=True)
    old_ext = tmp_path / "ext-old"
    _make_skill(old_ext, "alpha")
    roots = [(TIER_LOCAL, local), (TIER_EXTERNAL, old_ext)]
    monkeypatch.setattr(st, "skill_search_dirs", lambda: (list(roots), local))
    monkeypatch.setattr(sc, "_skill_commands_by_key", {})
    monkeypatch.setattr(sc, "_skill_commands_sig_by_key", {})
    monkeypatch.setattr(sc, "_scope_recency", {})
    st.clear_skills_cache()

    before_sig = st._skills_scan_signature([local, old_ext], set())
    with st.root_signature_memo():
        before_memo_sig = st._skills_scan_signature([local, old_ext], set())
    first = sc.get_skill_commands()
    assert first["/alpha"]["skill_md_path"].startswith(str(old_ext))

    new_ext = tmp_path / "ext-new"
    os.rename(old_ext, new_ext)
    roots[1] = (TIER_EXTERNAL, new_ext)

    assert st._skills_scan_signature([local, new_ext], set()) != before_sig
    with st.root_signature_memo():
        assert st._skills_scan_signature([local, new_ext], set()) != before_memo_sig
    refreshed = sc.get_skill_commands()
    assert refreshed["/alpha"]["skill_md_path"].startswith(str(new_ext))
    assert Path(refreshed["/alpha"]["skill_md_path"]).is_file()


def test_symlinked_alias_signatures_are_walk_order_independent(tmp_path):
    """The memo shares one root-relative walk across aliases; each alias's own signature must be
    the same whether it is signed alone, before, or after the physical root in a pass."""
    real_root = tmp_path / "shared_skills"
    _make_skill(real_root, "alpha")
    alias_root = tmp_path / "profile_skills"
    try:
        alias_root.symlink_to(real_root, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlinks unavailable: {exc}")

    with st.root_signature_memo():
        real_alone = st._skills_scan_signature([real_root], set())
    with st.root_signature_memo():
        alias_alone = st._skills_scan_signature([alias_root], set())
    with st.root_signature_memo():
        alias_first = st._skills_scan_signature([alias_root], set())
        real_second = st._skills_scan_signature([real_root], set())
    with st.root_signature_memo():
        real_first = st._skills_scan_signature([real_root], set())
        alias_second = st._skills_scan_signature([alias_root], set())

    assert alias_first == alias_second == alias_alone
    assert real_first == real_second == real_alone
    assert alias_alone == st._skills_scan_signature([alias_root], set())
    assert real_alone == st._skills_scan_signature([real_root], set())
    # Distinct configured paths stay distinguishable even though they share one physical tree.
    assert alias_alone != real_alone


def test_dir_sig_cache_skips_scandir_on_unchanged_dirs_and_detects_nested_changes(tmp_path, monkeypatch):
    """Per-directory mtime cache skips os.scandir on unchanged dirs while still catching
    nested skill additions and in-place SKILL.md edits."""
    skills = tmp_path / "skills"
    _make_skill(skills / "cat", "alpha", body="v1")
    st.clear_skills_cache()

    scandir_calls = 0
    orig_scandir = os.scandir

    def counting_scandir(path):
        nonlocal scandir_calls
        scandir_calls += 1
        return orig_scandir(path)

    monkeypatch.setattr(st.os, "scandir", counting_scandir)

    first = st._skills_scan_signature([skills], set())
    assert scandir_calls > 0

    scandir_calls = 0
    second = st._skills_scan_signature([skills], set())
    assert second == first
    assert scandir_calls == 0

    # Nested skill install: root mtime does not change, only cat's mtime changes.
    _make_skill(skills / "cat", "beta", body="v1")
    third = st._skills_scan_signature([skills], set())
    assert third != second
    assert scandir_calls > 0

    # In-place SKILL.md edit: directory mtime may not move, SKILL.md stat still detects it.
    scandir_calls = 0
    skill_md = skills / "cat" / "alpha" / "SKILL.md"
    skill_md.write_text(skill_md.read_text(encoding="utf-8") + "\nextra-content\n", encoding="utf-8")
    fourth = st._skills_scan_signature([skills], set())
    assert fourth != third
    assert scandir_calls == 0
