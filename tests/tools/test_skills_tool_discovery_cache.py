"""Regression tests for the find_all_skills discovery cache (#58985 salvage).

Covers the cache-signature fix layered on the cherry-picked contributor
commit: the original keyed the cache on the max mtime of only the TOP-LEVEL
scan dirs, so adding/removing a skill inside a category subdir (which bumps
the category dir's mtime, not the root's) served a stale list indefinitely.
The signature now covers roots + immediate children (mirroring
hermes_cli/profiles.py::_count_skills) plus the disabled-set, with a short
TTL bounding in-place SKILL.md edit staleness.
"""

import time

import pytest

import tools.skills_tool as st


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch, tmp_path):
    """Isolate every test: clear the module cache and point the scan at
    an empty external-dirs list + a tmp skills root."""
    st._SKILLS_CACHE.clear()
    monkeypatch.setattr(st, "_skills_dir", lambda: tmp_path / "skills")
    monkeypatch.setattr(
        "agent.skill_utils.get_external_skills_dirs", list
    )
    monkeypatch.setattr(st, "_get_disabled_skill_names", lambda: set())
    yield
    st._SKILLS_CACHE.clear()


def _write_skill(root, category, name, description="a skill"):
    d = root / "skills" / category / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n# {name}\n",
        encoding="utf-8",
    )
    return d


def test_cache_hit_serves_copies_not_cache_objects(tmp_path):
    """Callers mutate the returned dicts (web_server annotates
    s['enabled']/s['usage']) — the cache must hand out per-call copies."""
    _write_skill(tmp_path, "cat-a", "skill-one")
    first = st.find_all_skills()
    assert [s["name"] for s in first] == ["skill-one"]

    # Mutate what the first caller got; the next (cached) call must be clean.
    first[0]["enabled"] = False
    first.append({"name": "junk"})

    second = st.find_all_skills()
    assert [s["name"] for s in second] == ["skill-one"]
    assert "enabled" not in second[0], "cache poisoned by caller mutation"
    assert second is not first


def test_disabled_and_full_views_cached_separately(tmp_path, monkeypatch):
    _write_skill(tmp_path, "cat-a", "skill-one")
    _write_skill(tmp_path, "cat-a", "skill-two")
    monkeypatch.setattr(st, "_get_disabled_skill_names", lambda: {"skill-two"})

    filtered = sorted(s["name"] for s in st.find_all_skills())
    everything = sorted(s["name"] for s in st.find_all_skills(skip_disabled=True))
    assert filtered == ["skill-one"]
    assert everything == ["skill-one", "skill-two"]


def test_cached_listing_follows_kanban_selection_on_every_tier(tmp_path, monkeypatch):
    """A Kanban-gated skill must appear/disappear with the Kanban selection without a
    cache clear, on the local tier and on an external tier alike."""
    import json

    from tools.kanban_toolset_context import scoped_kanban_toolset_selection as kanban

    ext = tmp_path / "ext"
    monkeypatch.setattr("agent.skill_utils.get_external_skills_dirs", lambda: [ext])
    for root, name in ((tmp_path / "skills", "local-task"), (ext, "ext-task")):
        d = root / "review" / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d\nenvironments: [kanban]\n---\n", encoding="utf-8")

    def listed():
        return sorted(s["name"] for s in json.loads(st.skills_list())["skills"])

    with kanban([]):
        off = listed()
        with kanban(["kanban"]):
            on = listed()
        again = listed()
    assert (off, on, again) == ([], ["ext-task", "local-task"], [])


@pytest.mark.parametrize("before", [False, True])
def test_one_listing_gives_equivalent_kanban_gates_one_answer(tmp_path, monkeypatch, before):
    """A Kanban change in the middle of building (or revalidating) a listing must not show one
    Kanban-gated skill and hide another; the next call then follows the new state."""
    import agent.skill_utils as su

    gates = {"plain": "[kanban]", "scalar": "' Kanban '", "mixed": "[kanban, s6]"}
    for name, gate in gates.items():
        d = tmp_path / "skills" / "review" / name
        d.mkdir(parents=True)
        (d / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d\nenvironments: {gate}\n---\n", encoding="utf-8")
    monkeypatch.setitem(su._ENV_DETECT_CACHE, "s6", False)
    state = {"on": before, "flip": True}

    def detect():
        answer = state["on"]
        if state["flip"]:  # the selection changes right after the first reading
            state.update(on=not answer, flip=False)
        return answer

    monkeypatch.setitem(su._ENV_DETECTORS, "kanban", detect)

    def listed():
        return sorted(s["name"] for s in st.find_all_skills())

    shown = {True: sorted(gates), False: []}
    assert listed() == shown[before]  # flips mid-build
    state["flip"] = True
    assert listed() == shown[not before]  # flips back mid-revalidation
    assert listed() == shown[before]
