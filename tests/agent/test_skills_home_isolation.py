"""Profile-scoped OpenClaw discovery, including mixed roots and warm prompts."""

import json

import pytest


def _write_skill(root, name):
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: A sample skill\n---\n\n# {name}\n", encoding="utf-8",
    )
    return directory


def _configure(home, *external, allow=False, **options):
    settings = {"external_dirs": [str(d) for d in external], **options}
    if allow:
        settings["allow_openclaw_external_dirs"] = True
    (home / "config.yaml").write_text(json.dumps({"skills": settings}), encoding="utf-8")


def _listed():
    from tools.skills_tool import skills_list

    result = json.loads(skills_list())
    assert result["success"], result
    return {row["name"] for row in result["skills"]}


def test_openclaw_sharing_requires_profile_opt_in(tmp_path, monkeypatch):
    from tools.skills_tool import skill_view

    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    foreign = tmp_path / ".openclaw" / "skills"
    skill = _write_skill(foreign, "foreign-only")
    assert "foreign-only" not in _listed()
    _configure(home, foreign)
    assert "foreign-only" not in _listed()
    assert not json.loads(skill_view("foreign-only"))["success"]
    _configure(home, foreign, allow=True)
    assert "foreign-only" in _listed()
    assert json.loads(skill_view("foreign-only"))["success"]
    assert not json.loads(skill_view(str(skill)))["success"]


@pytest.fixture
def mixed(tmp_path, monkeypatch):
    home = tmp_path / ".openclaw"
    monkeypatch.setenv("HERMES_HOME", str(home))
    external = tmp_path / "shared"
    _write_skill(home / "skills", "foreign-only")
    _write_skill(external, "shared-only")
    _configure(home, external)
    return home, external


def test_skipped_local_keeps_first_external_skill_and_mount(mixed):
    from terminal_backends.credential_files import _skill_dir_roots
    from tools import skill_usage

    home, external = mixed
    assert _listed() & {"shared-only", "foreign-only"} == {"shared-only"}
    assert skill_usage.is_external_only("shared-only")
    assert "shared-only" in skill_usage._external_skill_names()
    assert "foreign-only" not in skill_usage.list_unmanaged_skill_names()
    mounts = dict(_skill_dir_roots("/sandbox"))
    assert home / "skills" not in mounts
    assert mounts[external.resolve()] == "/sandbox/external_skills/0"


def test_disabling_local_with_warm_prompt_does_not_walk_it(mixed, monkeypatch):
    from agent import prompt_builder as pb

    home, external = mixed
    _configure(home, external, allow=True)
    try:
        warm = pb.build_skills_system_prompt()
        assert "foreign-only" in warm and "shared-only" in warm
        _configure(home, external)
        walked = []
        tree = pb.skill_tree

        def record(root):
            walked.append(root)
            return tree(root)

        monkeypatch.setattr(pb, "skill_tree", record)
        prompt = pb.build_skills_system_prompt()
        assert "foreign-only" not in prompt and "shared-only" in prompt
        assert home / "skills" not in walked
    finally:
        pb.clear_skills_system_prompt_cache(clear_snapshot=True)


def test_markers_do_not_claim_unrelated_descendants(tmp_path, monkeypatch):
    from agent.skill_utils import get_external_skills_dirs

    user = tmp_path / "user"
    home = user / ".hermes"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("pathlib.Path.home", lambda: user)
    shared = user / "shared"
    outside = tmp_path / "other" / "team" / "skills"
    owned = tmp_path / "custom" / "skills"
    for root in (shared, outside, owned):
        root.mkdir(parents=True)
    for marker in (user / "openclaw.json", outside.parent.parent / "clawdbot.json", owned.parent / "moltbot.json"):
        marker.write_text("{}", encoding="utf-8")
    _configure(home, owned, shared, outside)
    assert get_external_skills_dirs() == [shared.resolve(), outside.resolve()]


def test_hidden_root_keeps_external_ownership_and_cannot_reenter_via_create_dir(tmp_path, monkeypatch):
    from tools.skill_manager_tool import skill_manage
    from tools.skill_usage import is_curation_eligible

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    foreign = tmp_path / ".openclaw" / "skills"
    skill = _write_skill(foreign, "foreign-only")
    _configure(home, foreign, create_dir=str(foreign))
    assert not is_curation_eligible("foreign-only", skill)
    assert "foreign-only" not in _listed()
    content = "---\nname: new-skill\ndescription: Use for testing creation.\n---\n\n# Test\n"
    result = json.loads(skill_manage("create", "new-skill", content=content))
    assert not result["success"] and "allow_openclaw_external_dirs" in result["error"]
    assert not (foreign / "new-skill").exists()
    _configure(home, foreign, create_dir=str(foreign), allow=True)
    assert "foreign-only" in _listed()


def test_blocked_absolute_name_does_not_redirect_to_same_named_external_skill(mixed):
    from agent.skill_utils import normalize_skill_lookup_name
    from tools.skills_tool import skill_view

    home, external = mixed
    _write_skill(external, "foreign-only")
    identifier = str(home / "skills" / "foreign-only")
    assert not json.loads(skill_view(normalize_skill_lookup_name(identifier)))["success"]
    assert json.loads(skill_view("foreign-only"))["success"]


def _link(link, target):
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlinks unavailable: {exc}")


def test_trusted_project_link_respects_profile_sharing(tmp_path, monkeypatch):
    from terminal_backends.credential_files import _skill_dir_roots

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".agents").mkdir()
    monkeypatch.chdir(repo)
    foreign = tmp_path / ".openclaw" / "skills"
    _write_skill(foreign, "foreign-only")
    _link(repo / ".agents" / "skills", foreign)
    for allowed in (True, False):
        _configure(home, allow=allowed, trusted_project_dirs=[str(repo)])
        assert ("foreign-only" in _listed()) == allowed
        assert (foreign.resolve() in dict(_skill_dir_roots("/sandbox"))) == allowed


@pytest.mark.parametrize("link_kind", ["root", "directory", "file"])
def test_linked_skill_visibility_follows_config_without_restart(tmp_path, monkeypatch, link_kind):
    from agent.prompt_builder import build_skills_system_prompt
    from tools.skills_tool import skill_view

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    foreign = tmp_path / ".openclaw" / "skills"
    skill = _write_skill(foreign, "foreign-only")
    local = home / "skills"
    if link_kind == "root":
        _link(local, foreign)
    else:
        local.mkdir()
        if link_kind == "directory":
            _link(local / "foreign-only", skill)
        else:
            (local / "foreign-only").mkdir()
            _link(local / "foreign-only" / "SKILL.md", skill / "SKILL.md")
    for allowed in (True, False, True):
        _configure(home, allow=allowed)
        assert ("foreign-only" in _listed()) == allowed
        assert ("foreign-only" in build_skills_system_prompt()) == allowed
        assert json.loads(skill_view("foreign-only"))["success"] == allowed


def test_create_in_linked_category_respects_profile_sharing(tmp_path, monkeypatch):
    from tools.skill_manager_tool import skill_manage

    home = tmp_path / ".hermes"
    local = home / "skills"
    local.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    foreign = tmp_path / ".openclaw" / "skills"
    foreign.mkdir(parents=True)
    _link(local / "shared", foreign)
    content = "---\nname: new-skill\ndescription: Use for testing creation.\n---\n\n# Test\n"
    for allowed in (False, True):
        _configure(home, allow=allowed)
        result = json.loads(skill_manage("create", "new-skill", content=content, category="shared"))
        assert result["success"] == allowed, result
        assert (foreign / "new-skill" / "SKILL.md").exists() == allowed
