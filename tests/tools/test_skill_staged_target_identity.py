"""A staged skill write pins exactly what it will write, and every writer shares its locks.

Approval replays a staged skill write only when the targets it was reviewed against are
unchanged. The pin must name the real target (a categorized skill, a full rewrite sent as
``patch`` with a stray ``file_path``, a delete's whole tree), and a direct editor (the
dashboard) must not land between the replay's check and its write.
"""

import json
import os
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


@pytest.mark.parametrize("gate", [True, False])
def test_review_write_never_replaces_an_edit_made_after_it_read_the_skill(skills_root, gate):
    """LIFE-054: a review reads a skill, another session (Desktop) edits it, then the review writes
    its rewrite of the text it read. Staged or applied directly, the edit is kept; an untouched
    skill the review read the same way (control) still gets its write."""
    import hermes_cli.config as cfg
    from approval import write_approval as wa
    from tools.skill_manager_guards import _reset_background_review_read_marks
    from tools.skill_manager_tool import _edit_skill, apply_skill_pending, skill_manage
    from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin
    from tools.skills_tool import skill_view
    c = cfg.load_config()
    c["skills"]["write_approval"] = gate
    cfg.save_config(c)
    control = skills_root.parent / "fixture-control" / "SKILL.md"
    control.parent.mkdir()
    control.write_text(SKILL_MD.format(name="fixture-control"), encoding="utf-8")
    corrected = SKILL_MD.format(name="fixture-deploy") + "- Desktop correction: cache moved to /srv/b\n"

    token = set_current_write_origin(BACKGROUND_REVIEW)
    _reset_background_review_read_marks()
    try:
        for name in ("fixture-deploy", "fixture-control"):
            assert json.loads(skill_view(name))["success"]
        desktop = []  # another session (own thread, foreground origin) saves meanwhile
        t = threading.Thread(target=lambda: desktop.append(_edit_skill("fixture-deploy", corrected)))
        t.start()
        t.join(10)
        assert desktop and desktop[0]["success"], desktop
        stale = json.loads(skill_manage(action="patch", name="fixture-deploy",
                                        content=SKILL_MD.format(name="fixture-deploy") + "- review rewrite\n"))
        ctrl = json.loads(skill_manage(action="patch", name="fixture-control",
                                       old_string="/srv/a", new_string="/srv/control"))
    finally:
        _reset_background_review_read_marks()
        reset_current_write_origin(token)

    assert stale["success"] is False and "after this review read it" in stale["error"], stale
    assert ctrl["success"] is True, ctrl
    for rec in wa.list_pending(wa.SKILLS):  # approving whatever was staged applies only the control
        assert json.loads(apply_skill_pending(rec["payload"], origin=BACKGROUND_REVIEW))["success"]
    assert (skills_root / "SKILL.md").read_text(encoding="utf-8") == corrected
    assert "/srv/control" in control.read_text(encoding="utf-8")


@pytest.mark.parametrize("gate", [True, False])
def test_review_write_never_recreates_a_file_renamed_after_it_read_it(skills_root, gate):
    """A review reads references/notes.md, another session renames it, then the review writes the
    old path. Staged or direct, the rename is kept and the old path is not recreated; a new file the
    review never read still lands, and a foreground write to the old path is unaffected."""
    import hermes_cli.config as cfg
    from approval import write_approval as wa
    from tools.skill_manager_guards import _reset_background_review_read_marks
    from tools.skill_manager_tool import apply_skill_pending, skill_manage
    from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin
    from tools.skills_tool import skill_view
    c = cfg.load_config()
    c["skills"]["write_approval"] = gate
    cfg.save_config(c)
    old, renamed = skills_root / "references" / "notes.md", skills_root / "references" / "renamed.md"

    token = set_current_write_origin(BACKGROUND_REVIEW)
    _reset_background_review_read_marks()
    try:
        assert json.loads(skill_view("fixture-deploy", file_path="references/notes.md"))["success"]
        old.rename(renamed)  # another session moves the file the review just read
        stale = json.loads(skill_manage(action="write_file", name="fixture-deploy",
                                        file_path="references/notes.md", file_content="stale review\n"))
        fresh = json.loads(skill_manage(action="write_file", name="fixture-deploy",
                                        file_path="references/new.md", file_content="new\n"))
    finally:
        _reset_background_review_read_marks()
        reset_current_write_origin(token)

    assert stale["success"] is False and "moved or removed" in stale["error"], stale
    assert fresh["success"] is True, fresh
    for rec in wa.list_pending(wa.SKILLS):
        assert json.loads(apply_skill_pending(rec["payload"], origin=BACKGROUND_REVIEW))["success"]
    assert not old.exists() and renamed.read_text(encoding="utf-8") == "notes\n"
    assert (skills_root / "references" / "new.md").read_text(encoding="utf-8") == "new\n"
    fg = json.loads(skill_manage(action="write_file", name="fixture-deploy",
                                 file_path="references/notes.md", file_content="foreground\n"))
    if fg.get("staged"):
        fg = json.loads(apply_skill_pending(wa.get_pending(wa.SKILLS, fg["pending_id"])["payload"]))
    assert fg["success"] is True and old.read_text(encoding="utf-8") == "foreground\n", fg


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


def test_approve_patches_a_root_skill_md_linked_outside_the_skill(skills_root, tmp_path):
    """A root SKILL.md may link outside the skill dir (the write follows the link); its pin resolves
    the way the write does, so approval applies. A supporting-file link out stays refused."""
    from tools.skill_manager_tool import apply_skill_pending
    shared = tmp_path / "shared" / "SKILL.md"
    shared.parent.mkdir()
    shared.write_text(SKILL_MD.format(name="fixture-deploy"), encoding="utf-8")
    (skills_root / "SKILL.md").unlink()
    try:
        (skills_root / "SKILL.md").symlink_to(shared)
        (skills_root / "references" / "out.md").symlink_to(tmp_path / "shared" / "SKILL.md")
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks not supported")

    payload = _stage(action="patch", name="fixture-deploy", old_string="/srv/a", new_string="/srv/b")
    assert json.loads(apply_skill_pending(payload))["success"] is True
    assert "/srv/b" in shared.read_text(encoding="utf-8") and (skills_root / "SKILL.md").is_symlink()

    escaped = _stage(action="patch", name="fixture-deploy", file_path="references/out.md",
                     old_string="/srv/b", new_string="/srv/x")
    assert json.loads(apply_skill_pending(escaped))["success"] is False
    assert "/srv/x" not in shared.read_text(encoding="utf-8")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_delete_staging_refuses_a_named_pipe_without_opening_it(skills_root):
    """A FIFO in the skill tree is refused when a delete is staged, instead of the digest blocking
    on it forever; the skill itself still reads."""
    from approval import write_approval as wa
    from tools.skill_manager_tool import skill_manage
    from tools.skills_tool import skill_view
    fifo = skills_root / "references" / "pipe"
    os.mkfifo(fifo)
    out = []
    def check_versions():
        from tools.skill_manager_guards import _disk_version
        out.append(json.loads(skill_manage(action="delete", name="fixture-deploy")))
        out.append(_disk_version(fifo))

    t = threading.Thread(target=check_versions, daemon=True)
    t.start()
    t.join(5)
    if t.is_alive():  # release the blocked reader so the run can finish, then fail
        os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        t.join(5)
        pytest.fail("skill version check blocked opening a named pipe")
    assert out[1] == "unreadable"
    assert out[0]["success"] is False and not out[0].get("staged"), out
    assert "references/pipe" in out[0]["error"], out
    assert wa.list_pending(wa.SKILLS) == []
    assert json.loads(skill_view("fixture-deploy"))["success"] is True
