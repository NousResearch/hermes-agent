"""Runtime-environment gates survive disk and in-process skill-index reuse.

An ``environments:`` tag is an offer-time relevance gate: the verdict must come
from the runtime, not from whichever process first wrote the disk snapshot or
whichever build first filled the in-process cache.
"""

import json

import pytest

from agent import skill_utils


def _write_skill(root, name, extra=""):
    skill = root / "devops" / name / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(f"---\nname: {name}\ndescription: {name} instructions.\n{extra}---\nBody.\n", encoding="utf-8")


def test_cache_records_the_verdict_used_to_render(tmp_path, monkeypatch):
    pb, skills, active = _setup(tmp_path, monkeypatch, "kanban")
    _write_skill(skills, "kanban-guide", "environments: [kanban]\n")
    render = pb._render_skills_index

    def flip_during_render(*args):
        active["kanban"] = True
        return render(*args)

    monkeypatch.setattr(pb, "_render_skills_index", flip_during_render)
    try:
        assert "kanban-guide: " not in pb._build_skills_system_prompt_inner(skills, [], None, None, None)
        assert "kanban-guide: " in pb._build_skills_system_prompt_inner(skills, [], None, None, None)
    finally:
        pb.clear_skills_system_prompt_cache(clear_snapshot=True)


def test_edit_while_scanning_does_not_stamp_old_conditions_as_current(tmp_path, monkeypatch):
    pb, skills, _ = _setup(tmp_path, monkeypatch, "kanban")
    _write_skill(skills, "guide", "environments: [kanban]\n")
    parse = pb._parse_skill_file

    def edit_after_read(path, *args):
        row = parse(path, *args)
        if path.parent.name == "guide" and row[1].get("environments"):
            path.write_text(path.read_text(encoding="utf-8").replace("environments: [kanban]\n", ""), encoding="utf-8")
        return row

    monkeypatch.setattr(pb, "_parse_skill_file", edit_after_read)
    try:
        pb._build_skills_system_prompt_inner(skills, [], None, None, None)
        pb.clear_skills_system_prompt_cache()
        assert "- guide: " in pb._build_skills_system_prompt_inner(skills, [], None, None, None)
    finally:
        pb.clear_skills_system_prompt_cache(clear_snapshot=True)


def _roots(tier, tmp_path, skills):
    """``(root, extra_roots)`` for a skill tier; only the local tier is the skills dir itself."""
    root = skills if tier == "local" else tmp_path / f"{tier}-skills"
    return root, {"local": [], "external": [(skill_utils.TIER_EXTERNAL, root)],
                  "project": [(skill_utils.TIER_PROJECT, root)]}[tier]


@pytest.mark.parametrize("present_at_manifest", [True, False])
@pytest.mark.parametrize("what, tier", [
    *(("skill", tier) for tier in ("local", "external", "project")), ("root", "external"), ("root", "project"),
    *(pytest.param("alias", tier, marks=pytest.mark.require_symlinks) for tier in ("local", "external", "project")),
])
def test_path_moved_during_scan_and_restored_is_not_cached(tmp_path, monkeypatch, tier, present_at_manifest, what):
    """A skill directory, a whole root, or a second link to a listed skill, moved out (or in) after the
    file versions were read and put back after the build, leaves the same versions as before. Neither
    cache may keep an index that does not match them. One moved in after the walk waits for the next walk."""
    pb, skills, _ = _setup(tmp_path, monkeypatch, "kanban")
    root, roots = _roots(tier, tmp_path, skills)
    _write_skill(root, "moved-guide")
    skill = root / "devops" / "moved-guide"
    slot, parked = {"skill": skill, "root": root, "alias": root / "other" / "alias"}[what], tmp_path / "parked"
    if what == "alias":
        slot.parent.mkdir()
        slot.symlink_to(skill, target_is_directory=True)

    def move():
        src, dst = (slot, parked) if slot.exists() else (parked, slot)
        src.rename(dst)

    def build():
        return pb._build_skills_system_prompt_inner(skills, roots, None, None, None)

    if not present_at_manifest:
        move()
    expected = build()
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    manifest, fired = pb._build_skills_manifest, []

    def move_after_manifest(path, *args):
        result = manifest(path, *args)
        if path == root and not fired:
            fired.append(True)
            move()
        return result

    try:
        monkeypatch.setattr(pb, "_build_skills_manifest", move_after_manifest)
        assert (build() != expected) == present_at_manifest
        assert fired
        move()  # restore the tree the versions describe
        assert build() == expected  # same process: LRU
        pb.clear_skills_system_prompt_cache()
        assert build() == expected  # restart: disk snapshot
    finally:
        pb.clear_skills_system_prompt_cache(clear_snapshot=True)


@pytest.mark.require_symlinks
@pytest.mark.parametrize("tier", ["local", "external", "project"])
@pytest.mark.parametrize("link", ["dangling", "upward"])
def test_unchanged_tree_with_an_odd_link_is_still_cached(tmp_path, monkeypatch, tier, link):
    """A SKILL.md link whose target is gone, or a link to an enclosing directory that also holds
    skills, is a steady state: the second build parses nothing."""
    pb, skills, _ = _setup(tmp_path, monkeypatch, "kanban")
    root, roots = _roots(tier, tmp_path, skills)
    _write_skill(root, "guide")
    if link == "dangling":
        (root / "devops" / "gone").mkdir()
        (root / "devops" / "gone" / "SKILL.md").symlink_to(tmp_path / "deleted" / "SKILL.md")
    else:
        _write_skill(tmp_path / "sibling", "outside-guide")
        (root / "up").symlink_to(tmp_path, target_is_directory=True)
    parse, parsed = pb._parse_skill_file, []
    monkeypatch.setattr(pb, "_parse_skill_file", lambda path, *args: parsed.append(path) or parse(path, *args))

    def build():
        return pb._build_skills_system_prompt_inner(skills, roots, None, None, None)

    try:
        first = build()
        assert parsed
        parsed.clear()
        assert build() == first and not parsed  # LRU
        pb.clear_skills_system_prompt_cache()
        assert build() == first
        assert not [path for path in parsed if path.is_relative_to(skills)]  # disk snapshot
    finally:
        pb.clear_skills_system_prompt_cache(clear_snapshot=True)


def _setup(tmp_path, monkeypatch, tag):
    from agent import prompt_builder as pb

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(pb, "get_disabled_skill_names", lambda *_: set())
    skills = tmp_path / "skills"
    _write_skill(skills, "plain-guide")
    active = {tag: False}
    monkeypatch.setitem(skill_utils._ENV_DETECTORS, tag, lambda: active[tag])
    monkeypatch.setattr(skill_utils, "_ENV_DETECT_CACHE", {})
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    return pb, skills, active


def test_snapshot_build_matches_cold_scan_for_environment_gated_skill(tmp_path, monkeypatch):
    pb, skills, _ = _setup(tmp_path, monkeypatch, "s6")  # s6 stays inactive
    _write_skill(skills, "s6-guide", "environments: [s6]\n")
    _write_skill(skills, "blank-guide", "environments: ['']\n")  # no active tag: the cold scan hides it
    try:
        cold = pb._build_skills_system_prompt_inner(skills, [], None, None, None)
        assert "s6-guide" not in cold and "blank-guide" not in cold and "plain-guide" in cold
        pb.clear_skills_system_prompt_cache()  # keep the disk snapshot, drop the in-process LRU
        assert pb._build_skills_system_prompt_inner(skills, [], None, None, None) == cold

        # A snapshot written before entries carried ``environments`` (version 5) is rebuilt, not read as ungated.
        from agent.skills_prompt_config import _read_snapshot, _write_snapshot

        path = pb._skills_prompt_snapshot_path()
        legacy = _read_snapshot(path)
        legacy["version"] = 5
        for entry in legacy["skills"]:
            entry.pop("environments", None)
        _write_snapshot(path, legacy)
        pb.clear_skills_system_prompt_cache()
        assert pb._build_skills_system_prompt_inner(skills, [], None, None, None) == cold
    finally:
        pb.clear_skills_system_prompt_cache(clear_snapshot=True)


@pytest.mark.parametrize("tier", ["local", "external", "project"])
def test_environment_verdict_is_reevaluated_on_every_build(tmp_path, monkeypatch, tier):
    """``kanban`` is deliberately not memoized (its verdict is context-dependent), so a same-argument
    rebuild in one process must follow it in both directions, through the snapshot AND the LRU, for
    every skill tier (project and external skills are not in the snapshot)."""
    pb, skills, active = _setup(tmp_path, monkeypatch, "kanban")
    extra = tmp_path / f"{tier}-skills"
    _write_skill(skills if tier == "local" else extra, "kanban-guide", "environments: [kanban]\n")
    roots = {"local": [], "external": [(skill_utils.TIER_EXTERNAL, extra)],
             "project": [(skill_utils.TIER_PROJECT, extra)]}[tier]
    try:
        def listed(on):
            active["kanban"] = on
            return "kanban-guide: " in pb._build_skills_system_prompt_inner(skills, roots, None, None, None)

        assert [listed(on) for on in (False, True, False)] == [False, True, False]
        assert pb._load_skills_snapshot(skills) is not None
        pb.clear_skills_system_prompt_cache()  # a later process: disk snapshot, empty LRU
        assert [listed(on) for on in (False, True, False)] == [False, True, False]
    finally:
        pb.clear_skills_system_prompt_cache(clear_snapshot=True)
