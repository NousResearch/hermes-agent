"""A catalog rebuild resolves the category roots once, not once per SKILL.md.

``_skill_catalog`` derives each row's category from its path relative to the local skills dir or a
``skills.external_dirs`` entry. Resolving those roots per row stat'ed config.yaml for every skill;
the roots are now read once per rebuild, and a config change still lands on the next call.
"""

import os

import tools.skills_tool as st
from agent import skill_utils


def _skill(root, *parts):
    d = root.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\nname: {parts[-1]}\ndescription: d\n---\n# x\n", encoding="utf-8")


def _categories():
    st._SKILLS_CACHE.clear()
    return {s["name"]: s["category"] for s in st._skill_catalog(skip_disabled=True, include_hidden=True)}


def _write_config(home, *external):
    home.mkdir(parents=True, exist_ok=True)
    lines = "".join(f"    - {p}\n" for p in external)
    (home / "config.yaml").write_text(f"skills:\n  external_dirs:\n{lines}" if external else "skills: {}\n")
    # Defeat same-second mtime equality so the config cache sees the rewrite.
    os.utime(home / "config.yaml", ns=(0, os.stat(home / "config.yaml").st_mtime_ns + 10**9))


def test_external_dir_lookups_do_not_scale_with_skill_count(tmp_path, monkeypatch):
    home = tmp_path / "home"
    local, ext = home / "skills", tmp_path / "ext"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _write_config(home, ext)
    _skill(ext, "ops", "e0")
    calls = []
    real = skill_utils.get_external_skills_dirs
    monkeypatch.setattr(skill_utils, "get_external_skills_dirs", lambda: calls.append(1) or real())

    counts = []
    for n in (1, 40):
        for i in range(n):
            _skill(local, "cat", f"s{i}")
        calls.clear()
        _categories()
        counts.append(len(calls))
    assert counts[0] == counts[1], f"external-dir lookups grew with skill count: {counts}"


def test_categories_for_shallow_external_and_changed_config(tmp_path, monkeypatch):
    home = tmp_path / "home"
    local, ext_a, ext_b = home / "skills", tmp_path / "ext-a", tmp_path / "ext-b"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _skill(local, "top")                       # shallow: no category
    _skill(local, "mlops", "axolotl")
    _skill(ext_a, "flat")                      # shallow external
    _skill(ext_a, "devops", "deploy")
    _skill(ext_b, "research", "arxiv")
    _skill(ext_b, "deep", "nest", "inner")     # nested: first path part wins

    _write_config(home, ext_a)
    assert _categories() == {"top": None, "axolotl": "mlops", "flat": None, "deploy": "devops"}

    _write_config(home, ext_b)  # config change between rebuilds picks up the new roots
    assert _categories() == {"top": None, "axolotl": "mlops", "arxiv": "research", "inner": "deep"}
