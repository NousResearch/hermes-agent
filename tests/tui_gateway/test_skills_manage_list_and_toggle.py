"""Tests: ``skills.manage`` list details / include_disabled and the enable / disable actions.

The gateway used to answer ``list`` with enabled names only — no descriptions, no way to see a
disabled skill, and no write action at all, so a WebSocket client could not do what
``GET /api/skills`` + ``PUT /api/skills/toggle`` do over REST (#168849).
"""

import pytest
import hermes_yaml as yaml

from tui_gateway import server


def _write_skill(skills_dir, name, description="test skill", category=None):
    d = skills_dir / category / name if category else skills_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\n", encoding="utf-8")


def _call(params, rid=1):
    return server._methods["skills.manage"](rid, params)


def _ok(params):
    resp = _call(params)
    assert "error" not in resp, resp["error"]
    return resp["result"]


def _disabled(home):
    return ((yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")) or {})
            .get("skills") or {}).get("disabled") or []


@pytest.fixture
def home(_isolate_hermes_home):
    """Isolated HERMES_HOME with one categorized and one uncategorized skill."""
    from hermes_cli import banner
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    (home / "skills").mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    _write_skill(home / "skills", "alpha-skill", "alpha description", category="tools")
    _write_skill(home / "skills", "beta-skill", "beta description")
    banner._available_skills_cache = None
    yield home
    banner._available_skills_cache = None


@pytest.fixture
def profiles(home, monkeypatch):
    """``home`` plus one named profile ``bot`` holding its own copy of ``alpha-skill``."""
    from hermes_cli import profiles as profiles_mod

    root = home / "profiles"
    bot = root / "bot"
    (bot / "skills").mkdir(parents=True, exist_ok=True)
    (bot / "config.yaml").write_text("{}\n", encoding="utf-8")
    _write_skill(bot / "skills", "alpha-skill", "alpha description", category="tools")
    monkeypatch.setattr(profiles_mod, "_get_default_hermes_home", lambda: home)
    monkeypatch.setattr(profiles_mod, "_get_profiles_root", lambda: root)
    return {"default": home, "bot": bot}


# ─── list shapes ──────────────────────────────────────────────────────────────────────────────

def test_list_default_shape_stays_category_to_names(home):
    """No flags: the cached category → names shape existing clients already parse."""
    result = _ok({"action": "list"})

    assert "rows" not in result
    assert result["skills"]["tools"] == ["alpha-skill"]
    assert "beta-skill" in result["skills"]["general"]


def test_details_returns_description_and_enabled_state(home):
    """``details`` answers live rows — the ``GET /api/skills`` parity clients asked for."""
    rows = {r["name"]: r for r in _ok({"action": "list", "details": True})["rows"]}

    assert rows["alpha-skill"] == {
        "name": "alpha-skill", "description": "alpha description",
        "category": "tools", "enabled": True,
    }
    assert rows["beta-skill"]["enabled"] is True


def test_details_omits_disabled_skills_unless_asked(home):
    """A disabled skill is out of the default listing but comes back with ``include_disabled``,
    carrying the ``enabled: false`` the names-only shape cannot express."""
    assert _ok({"action": "disable", "name": "alpha-skill"})["enabled"] is False

    live = [r["name"] for r in _ok({"action": "list", "details": True})["rows"]]
    assert "alpha-skill" not in live

    rows = {r["name"]: r for r in _ok({"action": "list", "details": True, "include_disabled": True})["rows"]}
    assert rows["alpha-skill"]["enabled"] is False
    assert rows["beta-skill"]["enabled"] is True


def test_include_disabled_also_works_on_the_names_shape(home):
    """Without ``details`` the flag only widens the category → names listing."""
    _ok({"action": "disable", "name": "alpha-skill"})

    assert "alpha-skill" not in _ok({"action": "list"})["skills"].get("tools", [])
    widened = _ok({"action": "list", "include_disabled": True})["skills"]
    assert widened["tools"] == ["alpha-skill"]


# ─── enable / disable ────────────────────────────────────────────────────────────────────────

def test_disable_then_enable_round_trips_through_config(home):
    """The actions write the same ``skills.disabled`` set ``PUT /api/skills/toggle`` writes."""
    assert _ok({"action": "disable", "name": "beta-skill"}) == {"name": "beta-skill", "enabled": False}
    assert _disabled(home) == ["beta-skill"]

    assert _ok({"action": "enable", "name": "beta-skill"}) == {"name": "beta-skill", "enabled": True}
    assert _disabled(home) == []


def test_disable_is_idempotent(home):
    _ok({"action": "disable", "name": "beta-skill"})
    assert _ok({"action": "disable", "name": "beta-skill"})["enabled"] is False
    assert _disabled(home) == ["beta-skill"]


def test_unknown_skill_is_an_error_and_writes_nothing(home):
    resp = _call({"action": "disable", "name": "no-such-skill"})

    assert resp["error"]["code"] == 4065
    assert "no-such-skill" in resp["error"]["message"]
    assert _disabled(home) == []


def test_essential_skill_cannot_be_disabled(home):
    """``save_disabled_skills`` drops essential names silently; the RPC says so instead of
    answering ``enabled: true`` for a request it did not honour."""
    resp = _call({"action": "disable", "name": "hermes-agent"})

    assert resp["error"]["code"] == 4066
    assert _disabled(home) == []


def test_missing_name_is_a_required_param_error(home):
    assert _call({"action": "enable"})["error"] == {"code": 4063, "message": "name required"}


def test_toggle_targets_the_named_profile_only(profiles):
    """profiles are islands: the write lands in ``bot``'s config and ``bot``'s listing, and the
    launch profile stays untouched."""
    assert _ok({"action": "disable", "name": "alpha-skill", "profile": "bot"})["enabled"] is False

    assert _disabled(profiles["bot"]) == ["alpha-skill"]
    assert _disabled(profiles["default"]) == []

    bot_rows = _ok({"action": "list", "details": True, "include_disabled": True, "profile": "bot"})["rows"]
    assert {r["name"]: r["enabled"] for r in bot_rows}["alpha-skill"] is False
    own_rows = _ok({"action": "list", "details": True})["rows"]
    assert {r["name"]: r["enabled"] for r in own_rows}["alpha-skill"] is True
