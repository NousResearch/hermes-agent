"""A staged skill write pins exactly what it will write, and every writer shares its locks.

Approval replays a staged skill write only when the targets it was reviewed against are
unchanged. The pin must name the real target (a categorized skill, a full rewrite sent as
``patch`` with a stray ``file_path``, a delete's whole tree), and a direct editor (the
dashboard) must not land between the replay's check and its write.
"""

import json
import threading
from pathlib import Path

import pytest

SKILL_MD = "---\nname: {name}\ndescription: Fixture.\n---\n\n- cache in /srv/a\n"


@pytest.fixture
def skills_root(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    (home / "skills" / "fixtures" / "fixture-deploy" / "references").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    import hermes_cli.config as cfg
    c = cfg.load_config()
    c.setdefault("skills", {})["write_approval"] = True
    cfg.save_config(c)
    skill = home / "skills" / "fixtures" / "fixture-deploy"
    (skill / "SKILL.md").write_text(SKILL_MD.format(name="fixture-deploy"), encoding="utf-8")
    (skill / "references" / "notes.md").write_text("notes\n", encoding="utf-8")
    return skill


def test_batch_preview_follows_full_rewrite_then_patch(skills_root):
    from approval import write_approval as wa
    name = "fixture-deploy"
    rewrite = dict(action="patch", name=name, file_path="references/notes.md",
                   content=SKILL_MD.format(name=name).replace("/srv/a", "/srv/b"))
    follow = dict(action="patch", name=name, old_string="/srv/b", new_string="/srv/c")
    diff = wa.skill_pending_diff({"payload": {"action": "batch", "operations": [rewrite, follow]}})
    first, second = diff.split("## op 2/2")
    assert "rewrite" in first and "notes.md" not in first and "+- cache in /srv/b" in first
    assert "-- cache in /srv/b" in second and "+- cache in /srv/c" in second


def _stage(**kwargs):
    from approval import write_approval as wa
    from tools.skill_manager_tool import skill_manage
    staged = json.loads(skill_manage(**kwargs))
    assert staged.get("staged"), staged
    return wa.get_pending(wa.SKILLS, staged["pending_id"])["payload"]


@pytest.mark.parametrize("stage_kwargs, later_change", [
    # categorized name: the pin must resolve the skill, not split "fixtures" off as a name
    (dict(action="patch", name="fixtures/fixture-deploy", old_string="/srv/a", new_string="/srv/z"),
     ("SKILL.md", "- never prune on Fridays\n")),
    # full rewrite via patch: it writes SKILL.md whatever file_path says
    (dict(action="patch", name="fixture-deploy", file_path="references/notes.md",
          content=SKILL_MD.format(name="fixture-deploy") + "- rewritten\n"),
     ("SKILL.md", "- never prune on Fridays\n")),
    # delete removes the whole tree: a supporting-file edit after staging must block it
    (dict(action="delete", name="fixture-deploy"), ("references/notes.md", "added later\n")),
])
def test_approve_refuses_when_the_real_target_changed(skills_root, stage_kwargs, later_change):
    from tools.skill_manager_tool import apply_skill_pending
    payload = _stage(**stage_kwargs)
    rel, extra = later_change
    target = skills_root / rel
    corrected = target.read_text(encoding="utf-8") + extra
    target.write_text(corrected, encoding="utf-8")

    out = json.loads(apply_skill_pending(payload))
    assert out["success"] is False and "changed since this write was staged" in out["error"], out
    assert target.read_text(encoding="utf-8") == corrected

    # Unchanged since staging (re-staged against the current tree) applies normally.
    assert json.loads(apply_skill_pending(_stage(**stage_kwargs)))["success"] is True


def test_dashboard_edit_waits_for_the_replay_locks(skills_root):
    """The editor's full rewrite takes the same locks approval replay holds across its check."""
    from tools.skill_manager_tool import _edit_skill, _skill_mutation_locks
    held, release, done = threading.Event(), threading.Event(), threading.Event()

    def replay_window():
        with _skill_mutation_locks(["fixture-deploy"]):
            held.set()
            release.wait(10)

    t = threading.Thread(target=replay_window)
    t.start()
    assert held.wait(5)
    edited = SKILL_MD.format(name="fixture-deploy") + "- dashboard edit\n"
    editor = threading.Thread(target=lambda: (_edit_skill("fixture-deploy", edited), done.set()))
    editor.start()
    try:
        assert not done.wait(2), "dashboard edit landed inside the replay's locked window"
        assert "dashboard edit" not in (Path(skills_root) / "SKILL.md").read_text(encoding="utf-8")
    finally:
        release.set()
        t.join(10)
        editor.join(10)
    assert done.is_set() and "dashboard edit" in (skills_root / "SKILL.md").read_text(encoding="utf-8")
