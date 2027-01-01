"""Regression tests for the ``filter_skill_visible`` plugin hook (#125257).

A plugin that knows which skills the current runtime surface can execute must be able to
hide an incompatible skill BEFORE the model ever sees it offered — in the system-prompt
skills index AND in ``skills_list``. ``None``/``True`` (no opinion) and hook errors keep
the skill visible; stock gates still apply first, so a plugin can only ADD hiding, and
hiding a resolved winner removes the name instead of exposing a lower-tier copy.
"""

import json
import sys

import pytest

import hermes_cli.plugins as plugins_mod
from agent import prompt_builder as pb
from agent import skill_utils
from agent.skill_utils import skill_visibility_veto
from hermes_constants import get_hermes_home
from tools import skills_tool
from tools.skills_tool import find_all_skills, skills_list


def _make_skill(skills_dir, name, frontmatter_extra="", body="Step 1."):
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Description for {name}.\n{frontmatter_extra}---\n\n# {name}\n\n{body}\n"
    )
    return skill_dir


class _ManagerStub:
    """Minimal PluginManager double: hooks + the plugin-skill registry, no discovery.

    ``invoke_hook`` iterates the registered LIST (``self._hooks[hook_name]``) like the real
    dispatch does, so tests register callbacks inside a list.
    """

    def __init__(self):
        self._hooks = {}
        self._plugin_skills = {}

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

    def list_plugin_skill_metadata(self):
        return [
            {
                "name": qualified, "description": str(entry.get("description", "")),
                "category": "plugin", "frontmatter": dict(entry.get("frontmatter", {})),
            }
            for qualified, entry in sorted(self._plugin_skills.items())
        ]


def _install_manager(monkeypatch, manager):
    # Patch the resolver itself (every caller imports it lazily from this module) plus BOTH
    # slots: get_plugin_manager() is keyed per resolved home, and a build's skills_dir_override
    # resolves a different key than the ambient home — only the resolver patch covers both.
    monkeypatch.setattr(plugins_mod, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(plugins_mod, "_plugin_manager", manager)
    monkeypatch.setattr(plugins_mod, "_plugin_managers_by_home", {})


class _SurfaceHide:
    """Hides skills whose *hidden_key* frontmatter tag names *hidden_value*; else no opinion."""

    def __init__(self, hidden_key="skill_surface", hidden_value="desktop"):
        self.seen = []
        self._key = hidden_key
        self._value = hidden_value

    def __call__(self, skill_name="", frontmatter=None, session_info=None, **_):
        self.seen.append({"skill_name": skill_name, "frontmatter": frontmatter or {},
                          "session_info": session_info or {}})
        tags = (frontmatter or {}).get(self._key)
        tags = [tags] if isinstance(tags, str) else (tags or [])
        return False if self._value in tags else None


@pytest.fixture()
def hook_manager(monkeypatch):
    manager = _ManagerStub()
    _install_manager(monkeypatch, manager)
    return manager


@pytest.fixture()
def skills_dir(monkeypatch):
    """The isolated home's skills dir (HERMES_HOME is per-test sandboxed by conftest).

    Both surfaces share it: the prompt index is built with ``skills_dir_override`` (its parent
    is the same home, so the whole test resolves ONE plugin-manager cache key).
    """
    skills = get_hermes_home() / "skills"
    skills.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(skills.parent)  # keep cwd/project skill roots out of the build
    monkeypatch.setattr(pb, "_skills_prompt_snapshot_path",
                        lambda: skills.parent / ".skills_prompt_snapshot.json")
    skills_tool.clear_skills_cache()
    pb.clear_skills_system_prompt_cache()
    yield skills
    skills_tool.clear_skills_cache()
    pb.clear_skills_system_prompt_cache()


def _build(skills):
    return pb.build_skills_system_prompt(skills_dir_override=skills)


# ---------------------------------------------------------------------------
# skill_visibility_veto — the shared listener
# ---------------------------------------------------------------------------


class TestSkillVisibilityVeto:
    def test_returns_none_without_hook(self, monkeypatch):
        _install_manager(monkeypatch, _ManagerStub())
        assert skill_visibility_veto() is None

    def test_no_opinion_never_hides(self, hook_manager, monkeypatch):
        for no_opinion in (None, True):
            monkeypatch.setitem(hook_manager._hooks, "filter_skill_visible",
                                [lambda **_: no_opinion])
            veto = skill_visibility_veto()
            assert veto is not None
            assert veto("desktop-only", {"skill_surface": ["desktop"]}) is False

    def test_callback_receives_name_frontmatter_session_info(self, hook_manager):
        cb = _SurfaceHide()
        hook_manager._hooks["filter_skill_visible"] = [cb]
        veto = skill_visibility_veto()
        assert veto is not None
        assert veto("s1", {"name": "s1", "skill_surface": ["desktop"]}) is True
        assert len(cb.seen) == 1
        assert cb.seen[0]["skill_name"] == "s1"
        assert cb.seen[0]["frontmatter"].get("skill_surface") == ["desktop"]
        assert {"platform", "profile_name", "cwd"} <= set(cb.seen[0]["session_info"])


# ---------------------------------------------------------------------------
# skills_list / find_all_skills listing path
# ---------------------------------------------------------------------------


class TestFindAllSkills:
    def test_hook_hides_tagged_skill_from_model_facing_listing(self, hook_manager, skills_dir):
        hook_manager._hooks["filter_skill_visible"] = [_SurfaceHide()]
        _make_skill(skills_dir, "plain-skill")
        _make_skill(skills_dir, "desktop-only", frontmatter_extra="skill_surface:\n  - desktop\n")
        names = {s["name"] for s in find_all_skills(model_facing=True)}
        assert names == {"plain-skill"}

    @pytest.mark.parametrize("no_opinion", [None, True])
    def test_no_opinion_keeps_the_listing(self, hook_manager, skills_dir, no_opinion):
        _make_skill(skills_dir, "plain-skill")
        _make_skill(skills_dir, "desktop-only", frontmatter_extra="skill_surface:\n  - desktop\n")
        hook_manager._hooks["filter_skill_visible"] = [lambda **_: no_opinion]
        assert {s["name"] for s in find_all_skills(model_facing=True)} == {"plain-skill", "desktop-only"}

    def test_default_callers_keep_the_full_catalog(self, hook_manager, skills_dir):
        """Configuration / command-discovery callers pass no model_facing flag: even a
        hide-everything callback must not change what they list."""
        _make_skill(skills_dir, "plain-skill")
        hook_manager._hooks["filter_skill_visible"] = [lambda **_: False]
        assert {s["name"] for s in find_all_skills()} == {"plain-skill"}
        assert {s["name"] for s in find_all_skills(model_facing=True)} == set()

    def test_skills_list_hides_tagged_skill(self, hook_manager, skills_dir):
        _make_skill(skills_dir, "plain-skill")
        _make_skill(skills_dir, "desktop-only", frontmatter_extra="skill_surface:\n  - desktop\n")
        payload = json.loads(skills_list())
        assert {s["name"] for s in payload["skills"]} == {"plain-skill", "desktop-only"}
        hook_manager._hooks["filter_skill_visible"] = [_SurfaceHide()]
        payload = json.loads(skills_list())
        assert {s["name"] for s in payload["skills"]} == {"plain-skill"}

    def test_raising_callback_fails_open(self, hook_manager, skills_dir):
        calls = []

        def boom(**_):
            calls.append(1)
            raise RuntimeError("boom")

        # Registered inside a list: the stub iterates manager._hooks[hook_name].
        hook_manager._hooks["filter_skill_visible"] = [boom]
        _make_skill(skills_dir, "plain-skill")
        _make_skill(skills_dir, "desktop-only", frontmatter_extra="skill_surface:\n  - desktop\n")
        try:
            listed = {s["name"] for s in find_all_skills(model_facing=True)}
            assert listed == {"plain-skill", "desktop-only"}
            out = _build(skills_dir)
            assert "plain-skill" in out and "desktop-only" in out
        finally:
            pb.clear_skills_system_prompt_cache()
        assert calls  # the callback was actually consulted before failing open


# ---------------------------------------------------------------------------
# system-prompt skills index path
# ---------------------------------------------------------------------------


class TestSkillsSystemPromptIndex:
    def test_false_hides_none_and_true_keep(self, hook_manager, skills_dir):
        _make_skill(skills_dir, "plain-skill")
        _make_skill(skills_dir, "desktop-only", frontmatter_extra="skill_surface:\n  - desktop\n")
        hook_manager._hooks["filter_skill_visible"] = [_SurfaceHide()]
        out = _build(skills_dir)
        assert "plain-skill" in out
        assert "desktop-only" not in out
        for no_opinion in (None, True):
            hook_manager._hooks["filter_skill_visible"] = [lambda **_: no_opinion]
            pb.clear_skills_system_prompt_cache()
            out = _build(skills_dir)
            assert "desktop-only" in out
            assert "plain-skill" in out


# ---------------------------------------------------------------------------
# plugin-registered skills (ctx.register_skill -> "demo:thing")
# ---------------------------------------------------------------------------


class TestPluginRegisteredSkill:
    def _register(self, manager):
        manager._plugin_skills["demo:thing"] = {
            "plugin": "demo", "bare_name": "thing", "description": "Demo thing.",
            "frontmatter": {"name": "thing", "skill_surface": ["desktop"]},
        }

    def test_hidden_from_both_surfaces_when_hook_hides_it(self, hook_manager, skills_dir):
        self._register(hook_manager)
        hook_manager._hooks["filter_skill_visible"] = [_SurfaceHide()]
        _make_skill(skills_dir, "plain-skill")
        index = _build(skills_dir)
        assert "plain-skill" in index and "demo:thing" not in index
        payload = json.loads(skills_list())
        assert {s["name"] for s in payload["skills"]} == {"plain-skill"}

    def test_listed_when_no_callback_registered(self, monkeypatch, skills_dir):
        manager = _ManagerStub()
        _install_manager(monkeypatch, manager)
        self._register(manager)
        _make_skill(skills_dir, "plain-skill")
        index = _build(skills_dir)
        assert "demo:thing" in index
        payload = json.loads(skills_list())
        assert "demo:thing" in {s["name"] for s in payload["skills"]}


# ---------------------------------------------------------------------------
# duplicate precedence: hiding the winner removes the NAME, never exposes the lower tier
# ---------------------------------------------------------------------------


class TestDuplicatePrecedence:
    def _two_tier_setup(self, skills):
        ext = skills.parent / "ext"
        ext.mkdir()
        _make_skill(skills, "dup-skill", frontmatter_extra="copy: local\n")
        _make_skill(ext, "dup-skill", frontmatter_extra="copy: external\n")
        (skills.parent / "config.yaml").write_text(f"skills:\n  external_dirs:\n    - {ext}\n")
        skill_utils._external_dirs_cache_clear()

    def test_prompt_index_name_disappears_entirely(self, hook_manager, skills_dir):
        skills = skills_dir
        self._two_tier_setup(skills)
        try:
            # Without the filter the higher-tier (local) copy is listed, the shadowed one is not.
            assert "dup-skill" in _build(skills)
            # Register a no-opinion listener first: an index written before any callback was
            # registered may be reused once, so the filtered build below must run while one is.
            hook_manager._hooks["filter_skill_visible"] = [_SurfaceHide(hidden_key="copy", hidden_value="never")]
            pb.clear_skills_system_prompt_cache()
            assert "dup-skill" in _build(skills)
            # Hiding ONLY the higher-tier copy must remove the name — not fall through to the
            # lower-tier (external) copy, which the catalog already resolved as shadowed.
            hide_local = _SurfaceHide(hidden_key="copy", hidden_value="local")
            hook_manager._hooks["filter_skill_visible"] = [hide_local]
            out = _build(skills)
            assert "dup-skill" not in out
            assert {call["skill_name"] for call in hide_local.seen} == {"dup-skill"}
        finally:
            skill_utils._external_dirs_cache_clear()

    def test_find_all_skills_name_disappears_entirely(self, hook_manager, skills_dir):
        skills = skills_dir
        self._two_tier_setup(skills)
        try:
            names = [s["name"] for s in find_all_skills(model_facing=True)]
            assert names == ["dup-skill"]  # resolved winner only, listed once
            hide_local = _SurfaceHide(hidden_key="copy", hidden_value="local")
            hook_manager._hooks["filter_skill_visible"] = [hide_local]
            names = [s["name"] for s in find_all_skills(model_facing=True)]
            assert "dup-skill" not in names
        finally:
            skill_utils._external_dirs_cache_clear()


# ---------------------------------------------------------------------------
# stock gates unchanged
# ---------------------------------------------------------------------------


@pytest.mark.platforms("any")
class TestStockGatesUnchanged:
    def test_disabled_and_platform_mismatched_stay_hidden_with_and_without_filter(
        self, hook_manager, skills_dir, monkeypatch
    ):
        skills = skills_dir
        _make_skill(skills, "gated-skill")
        other_platform = "linux" if sys.platform == "win32" else "windows"
        _make_skill(skills, "other-platform", frontmatter_extra=f"platforms: [{other_platform}]\n")
        monkeypatch.setattr(pb, "get_disabled_skill_names", lambda *a, **k: {"gated-skill"})
        for hooks in ({}, {"filter_skill_visible": [_SurfaceHide(hidden_key="never", hidden_value="matches")]}):
            hook_manager._hooks = dict(hooks)
            pb.clear_skills_system_prompt_cache()
            out = _build(skills)
            assert "gated-skill" not in out
            assert "other-platform" not in out
