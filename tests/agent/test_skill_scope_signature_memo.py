"""The change watcher's skills signature walks each root once per pass, not once per scope.

The gateway signs every scope a session published commands for on one poll
(``agent.skill_commands.published_scopes_signature``), and the scopes of one profile share that
profile's skills root, so the same tree was walked once per scope (#146538, #160281).
"""

from __future__ import annotations

import agent.skill_commands as sc
import tools.skills_tool as st


def _make_skill(skills_dir, name):
    skill_dir = skills_dir / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Description for {name}.\n---\n\nDo the thing.\n", encoding="utf-8")


def _publish_scopes(monkeypatch, tmp_path, count):
    home = tmp_path / "profile"
    root = home / "skills"
    root.mkdir(parents=True)
    _make_skill(root, "alpha")
    monkeypatch.setattr(sc, "_skill_commands_by_key", {("local", str(home), f"/repo/{i}"): {} for i in range(count)})
    monkeypatch.setattr(sc, "_skill_commands_sig_by_key", {})
    monkeypatch.setattr(sc, "_scope_recency", {})
    monkeypatch.setattr(st, "skill_search_dirs", lambda: ([(0, root)], root))
    return root


def test_published_scopes_signature_walks_a_shared_root_once(monkeypatch, tmp_path):
    root = _publish_scopes(monkeypatch, tmp_path, 6)
    walked: list[str] = []
    original = st._dir_tree_signature

    def counting(path, sig, depth=st._SIGNATURE_MAX_DEPTH):
        walked.append(str(path))
        return original(path, sig, depth)

    monkeypatch.setattr(st, "_dir_tree_signature", counting)
    signature = sc.published_scopes_signature()

    assert len(signature) == 7  # the ambient scope plus the six published ones
    assert walked.count(str(root)) == 1


def test_a_skill_installed_between_passes_still_moves_the_signature(monkeypatch, tmp_path):
    root = _publish_scopes(monkeypatch, tmp_path, 3)
    before = sc.published_scopes_signature()
    assert sc.published_scopes_signature() == before
    _make_skill(root, "beta")

    assert sc.published_scopes_signature() != before


def test_published_scopes_signature_prefers_most_recently_used_scopes_past_cap(monkeypatch, tmp_path):
    home = tmp_path / "profile"
    root = home / "skills"
    root.mkdir(parents=True)
    _make_skill(root, "alpha")
    total = sc._MAX_WATCHED_SCOPES + 10
    keys = [("local", str(home), f"/repo/{i:03d}") for i in range(total)]
    monkeypatch.setattr(sc, "_skill_commands_by_key", {k: {} for k in keys})
    monkeypatch.setattr(sc, "_skill_commands_sig_by_key", {})
    # Oldest keys are /repo/000..009; newest are /repo/010..041.
    monkeypatch.setattr(sc, "_scope_recency", {k: None for k in keys})
    monkeypatch.setattr(st, "skill_search_dirs", lambda: ([(0, root)], root))

    signature = sc.published_scopes_signature()
    watched_projects = {project for _h, project, _s in signature if project is not None}
    assert len(watched_projects) == sc._MAX_WATCHED_SCOPES
    assert f"/repo/{total - 1:03d}" in watched_projects
    assert "/repo/000" not in watched_projects
