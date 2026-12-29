import pytest

from agent import skill_utils
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


def test_skill_roots_use_owning_profile_home(tmp_path, monkeypatch):
    process_home = tmp_path / "process"
    profile_home = tmp_path / "profile"
    (profile_home / "external").mkdir(parents=True)
    (profile_home / "config.yaml").write_text(
        "skills:\n  create_dir: ${HERMES_HOME}/created\n"
        "  external_dirs:\n    - ${HERMES_HOME}/external\n", encoding="utf-8"
    )
    monkeypatch.setenv("HERMES_HOME", str(process_home))
    token = set_hermes_home_override(profile_home)
    try:
        assert skill_utils.get_skill_create_dir() == (profile_home / "created").resolve()
        assert skill_utils.get_external_skills_dirs() == [(profile_home / "external").resolve()]
    finally:
        reset_hermes_home_override(token)
        skill_utils._external_dirs_cache_clear()


def test_unresolved_skill_paths_are_not_used(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("UNSET_SKILL_ROOT", raising=False)
    (tmp_path / "config.yaml").write_text(
        "skills:\n  create_dir: ${UNSET_SKILL_ROOT}/created\n", encoding="utf-8"
    )
    assert skill_utils.get_skill_create_dir() is None


def test_scoped_path_reference_does_not_use_process_value(tmp_path, monkeypatch):
    from agent import secret_scope

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("SKILL_ROOT", str(tmp_path / "process"))
    (tmp_path / "config.yaml").write_text(
        "skills:\n  create_dir: ${SKILL_ROOT}/created\n", encoding="utf-8"
    )
    token = secret_scope.set_secret_scope({"SKILL_ROOT": str(tmp_path / "profile")})
    try:
        assert skill_utils.get_skill_create_dir() == (tmp_path / "profile" / "created").resolve()
    finally:
        secret_scope.reset_secret_scope(token)


def test_external_path_reference_refreshes(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (tmp_path / "config.yaml").write_text(
        "skills:\n  external_dirs:\n    - ${SKILL_ROOT}\n", encoding="utf-8"
    )
    monkeypatch.setenv("SKILL_ROOT", str(first))
    assert skill_utils.get_external_skills_dirs() == [first.resolve()]
    monkeypatch.setenv("SKILL_ROOT", str(second))
    # The new value must apply from the cached entries, without another config read.
    monkeypatch.setattr(skill_utils, "_skills_cfg", lambda: pytest.fail("config re-read on cache hit"))
    assert skill_utils.get_external_skills_dirs() == [second.resolve()]
    monkeypatch.delenv("SKILL_ROOT")
    assert skill_utils.get_external_skills_dirs() == []
