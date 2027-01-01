"""The skills prompt index re-derives while a ``filter_skill_visible`` callback is registered.

The LRU key does not know about hook registration, so a filtered index must be flagged
uncacheable: callbacks can change while registered (or go away entirely) between builds
that share a key. The v9 snapshot persists the full parsed frontmatter per entry so the
hook keeps working on a warm start; older snapshots are ignored and rebuilt.
"""

import json
import sys

import pytest

import hermes_cli.plugins as plugins_mod
from agent import prompt_builder as pb


def _make_skill(skills_dir, name, frontmatter_extra="", body="Step 1."):
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Description for {name}.\n{frontmatter_extra}---\n\n# {name}\n\n{body}\n"
    )
    return skill_dir


class _ManagerStub:
    """Minimal PluginManager double: hooks only, no discovery.

    ``invoke_hook`` iterates the registered LIST (``self._hooks[hook_name]``) like the real
    dispatch does, so tests register callbacks inside a list.
    """

    def __init__(self):
        self._hooks = {}

    def discover_and_load(self, force=False):
        pass  # module-level discover_plugins() calls this on the stubbed manager

    def has_hook(self, hook_name):
        return bool(self._hooks.get(hook_name))

    def invoke_hook(self, hook_name, **kwargs):
        results = []
        for cb in self._hooks.get(hook_name, []):
            ret = cb(**kwargs)
            if ret is not None:
                results.append(ret)
        return results


class _SurfaceHide:
    """Hides the skill named *target*; records every consultation."""

    def __init__(self, target):
        self.target = target
        self.calls = 0

    def __call__(self, skill_name="", frontmatter=None, session_info=None, **_):
        self.calls += 1
        return False if skill_name == self.target else None


@pytest.fixture()
def index_env(tmp_path, monkeypatch):
    """Stubbed manager + ``build_skills_system_prompt(skills_dir_override=<tmp>/skills)``."""
    skills = tmp_path / "skills"
    skills.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)  # keep cwd/project skill roots out of the build
    monkeypatch.setattr(pb, "_skills_prompt_snapshot_path", lambda: tmp_path / ".skills_prompt_snapshot.json")
    manager = _ManagerStub()
    monkeypatch.setattr(plugins_mod, "_plugin_manager", manager)
    monkeypatch.setattr(plugins_mod, "_plugin_managers_by_home", {})
    pb.clear_skills_system_prompt_cache()
    yield skills, manager
    pb.clear_skills_system_prompt_cache()


class TestRebuildWhileCallbackRegistered:
    def test_flip_and_unregister_change_the_index_without_clearing_the_cache(self, index_env):
        skills, manager = index_env
        _make_skill(skills, "cache-proof-skill")

        def build():
            return pb.build_skills_system_prompt(skills_dir_override=skills)

        hide = _SurfaceHide("cache-proof-skill")
        # Registered inside a list: the stub iterates manager._hooks[hook_name].
        manager._hooks["filter_skill_visible"] = [hide]
        assert "cache-proof-skill" not in build()
        assert hide.calls > 0

        # Flip the registered callback to keep: same files, same LRU key, NO cache clear.
        manager._hooks["filter_skill_visible"] = [_SurfaceHide("something-else")]
        assert "cache-proof-skill" in build()

        # Unregister entirely: back to the unfiltered index.
        del manager._hooks["filter_skill_visible"]
        assert "cache-proof-skill" in build()

    def test_index_cached_before_registration_is_not_served_after(self, index_env):
        skills, manager = index_env
        _make_skill(skills, "late-filter-skill")
        # No callback yet: this build is cached under the ordinary key.
        assert "late-filter-skill" in pb.build_skills_system_prompt(skills_dir_override=skills)
        # A plugin registers a filter afterwards — same files, same key, cache NOT cleared.
        manager._hooks["filter_skill_visible"] = [_SurfaceHide("late-filter-skill")]
        assert "late-filter-skill" not in pb.build_skills_system_prompt(skills_dir_override=skills)
        # And the filtered result is not served once the plugin unloads.
        del manager._hooks["filter_skill_visible"]
        assert "late-filter-skill" in pb.build_skills_system_prompt(skills_dir_override=skills)


class TestSnapshotFrontmatter:
    def test_v9_snapshot_persists_frontmatter_and_serves_a_filtered_warm_start(self, index_env):
        skills, manager = index_env
        _make_skill(skills, "plain-skill")
        _make_skill(skills, "snap-hidden", frontmatter_extra="skill_surface:\n  - desktop\n")
        assert "snap-hidden" in pb.build_skills_system_prompt(skills_dir_override=skills)

        snapshot = json.loads((skills.parent / ".skills_prompt_snapshot.json").read_text(encoding="utf-8"))
        assert snapshot["version"] == 9 == pb._SKILLS_SNAPSHOT_VERSION
        entry = next(e for e in snapshot["skills"] if e["frontmatter_name"] == "snap-hidden")
        assert entry["frontmatter"].get("skill_surface") == ["desktop"]

        # Warm start: the LRU is dropped but the snapshot survives, and the hook still sees
        # the persisted frontmatter.
        manager._hooks["filter_skill_visible"] = [_SurfaceHide("snap-hidden")]
        pb.clear_skills_system_prompt_cache()
        out = pb.build_skills_system_prompt(skills_dir_override=skills)
        assert "snap-hidden" not in out
        assert "plain-skill" in out

    def test_version8_snapshot_is_ignored_and_rebuilt(self, index_env):
        skills, manager = index_env
        _make_skill(skills, "plain-skill")
        _make_skill(skills, "snap-hidden", frontmatter_extra="skill_surface:\n  - desktop\n")
        pb.build_skills_system_prompt(skills_dir_override=skills)

        snap_path = skills.parent / ".skills_prompt_snapshot.json"
        snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
        assert snapshot["version"] == 9
        snapshot["version"] = 8  # roll the file back to the previous format ...
        for entry in snapshot["skills"]:
            entry.pop("frontmatter", None)  # ... which persisted no frontmatter
        snap_path.write_text(json.dumps(snapshot), encoding="utf-8")

        pb.clear_skills_system_prompt_cache()
        manager._hooks["filter_skill_visible"] = [_SurfaceHide("snap-hidden")]
        out = pb.build_skills_system_prompt(skills_dir_override=skills)
        assert "snap-hidden" not in out  # rebuilt from disk: the hook saw the real frontmatter
        assert json.loads(snap_path.read_text(encoding="utf-8"))["version"] == 9  # and re-persisted


@pytest.mark.platforms("any")
class TestStockGatesUnchanged:
    def test_disabled_and_platform_mismatched_stay_hidden_with_and_without_filter(self, index_env, monkeypatch):
        skills, manager = index_env
        _make_skill(skills, "gated-skill")
        other_platform = "linux" if sys.platform == "win32" else "windows"
        _make_skill(skills, "other-platform", frontmatter_extra=f"platforms: [{other_platform}]\n")
        monkeypatch.setattr(pb, "get_disabled_skill_names", lambda *a, **k: {"gated-skill"})
        for hooks in ({}, {"filter_skill_visible": [_SurfaceHide("nothing-matches-this")]}):
            manager._hooks = dict(hooks)
            pb.clear_skills_system_prompt_cache()
            out = pb.build_skills_system_prompt(skills_dir_override=skills)
            assert "gated-skill" not in out
            assert "other-platform" not in out
