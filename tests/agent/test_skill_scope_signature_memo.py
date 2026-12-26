"""The change watcher's skills signature walks each root once per pass, not once per scope.

The gateway signs every scope a session published commands for on one poll
(``agent.skill_commands.published_scopes_signature``), and the scopes of one profile share that
profile's skills root, so the same tree was walked once per scope (#146538, #160281).
"""

from __future__ import annotations

import json

import agent.skill_commands as sc
import tools.skills_tool as st
from hermes_constants import get_hermes_home
from tools import skill_revocation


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


def _hub_install(root, name):
    lock = root / ".hub" / "lock.json"
    lock.parent.mkdir(exist_ok=True)
    lock.write_text(json.dumps({"version": 1, "installed": {
        name: {"source": "github", "identifier": f"invented/pack/{name}", "install_path": name}}}), encoding="utf-8")


def _revoke(home):
    saved = home / "cache" / "revoked-skills.json"
    saved.parent.mkdir(exist_ok=True)
    saved.write_text(json.dumps({"revoked": [{"repo": "invented/pack", "reason": "test", "date": "2026-12-24"}]}),
                     encoding="utf-8")


def test_a_pass_checks_a_shared_root_for_revoked_installs_once_per_home(monkeypatch, tmp_path):
    """One check per home that reads the root, however many repos are open: a second profile's own list
    still decides for that profile, and a skill revoked between passes moves the signature."""
    shared = tmp_path / "shared"
    _make_skill(shared, "alpha")
    _hub_install(shared, "alpha")
    homes = [tmp_path / "one", tmp_path / "two"]
    for home in homes:
        (home / "skills").mkdir(parents=True)
    monkeypatch.setattr(sc, "_skill_commands_by_key",
                        {("local", str(home), f"/repo/{i}"): {} for home in homes for i in range(4)})
    monkeypatch.setattr(sc, "_skill_commands_sig_by_key", {})
    monkeypatch.setattr(sc, "_scope_recency", {})
    monkeypatch.setattr(st, "_skills_dir", lambda: get_hermes_home() / "skills")
    monkeypatch.setattr(st, "skill_search_dirs", lambda: ([(0, shared)], shared))
    looked_up = []
    original = skill_revocation._Installed.notice

    def counting(self, skill_md):
        looked_up.append((str(self.home), str(skill_md)))
        return original(self, skill_md)

    monkeypatch.setattr(skill_revocation._Installed, "notice", counting)
    before = sc.published_scopes_signature()
    assert {home for home, _path in looked_up} >= {str(home) for home in homes}
    assert len(looked_up) == len(set(looked_up))

    _revoke(homes[1])
    after = sc.published_scopes_signature()
    moved = {home for (home, _p, old), (_h, _q, new) in zip(before, after, strict=True) if old[1] != new[1]}
    named = {home for home, _p, sig in after if any(str(shared / "alpha") in str(item) for item in sig[1])}
    assert moved == named == {str(homes[1])}
