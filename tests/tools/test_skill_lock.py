"""A user skill lock holds on every agent write path: write_file, patch and terminal.

skill_manage's side lives in test_skill_manager_tool.py::TestLockedGuard.
"""

import contextlib
import importlib
import json
import os
import signal
import sys

import pytest


@pytest.fixture
def locked_home(tmp_path, monkeypatch):
    home = tmp_path / "hh"
    skills = home / "skills"
    for rel, display in (("ops/locked-skill", "locked-skill"), ("ops/free-skill", "free-skill"),
                         ("training/accelerate", "huggingface-accelerate")):
        (skills / rel / "scripts").mkdir(parents=True)
        (skills / rel / "SKILL.md").write_text(f"---\nname: {display}\ndescription: x\n---\nbody\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    from tools import skill_usage
    assert skill_usage.set_locked("locked-skill", True)
    return home


def test_file_tools_refuse_a_locked_skill_and_its_record(locked_home):
    from tools.builtin.files.tool import patch_tool, write_file_tool
    locked = locked_home / "skills/ops/locked-skill/SKILL.md"
    free = locked_home / "skills/ops/free-skill/SKILL.md"
    before = locked.read_text()

    refused = [json.loads(write_file_tool(str(locked), "replaced\n")),
               json.loads(patch_tool(path=str(locked), old_string="body", new_string="changed")),
               json.loads(write_file_tool(str(locked.parent / "references/new.md"), "x\n")),
               json.loads(write_file_tool(str(locked_home / "skills/.usage.json"), "{}\n"))]
    allowed = json.loads(patch_tool(path=str(free), old_string="body", new_string="changed"))

    for res in refused:
        assert "locked" in res["error"], res
    assert locked.read_text() == before
    assert "error" not in allowed, allowed
    assert "changed" in free.read_text()


@pytest.mark.parametrize("command, blocked", [
    ("echo x > {L}/SKILL.md", True),
    ("sed -i s/a/b/ {L}/SKILL.md", True),
    ("cd {L} && echo x > SKILL.md", True),
    ("rm -rf {H}/skills/ops", True),
    ("unlink {L}/SKILL.md", True),
    ("unlink '{H}/photo [1].jpg'", False),
    ("git -C {L} checkout -- .", True),
    ("bash -c 'cp /etc/hosts {L}/SKILL.md'", True),
    ("python3 -c \"open('{L}/SKILL.md','w').write('x')\"", True),
    ("echo {{}} > {H}/skills/.usage.json", True),
    ("hermes curator unlock locked-skill", True),
    ("echo checking\nsed -i s/body/x/ {L}/SKILL.md", True),
    ("sudo -u root rm -rf {L}", True),
    ("cd {L} && (cd /) ; echo x > SKILL.md", True),
    ("cp -t {L} {H}/SKILL.md", True),
    ("cp --target-directory={L} {H}/SKILL.md", True),
    ("cp -r {H}/locked-skill {H}/skills/ops", True),
    ("tar xf {H}/a.tar -C {H}/skills/ops", True),
    ("sed -i s/body/x/ {H}/skills/ops/*/SKILL.md", True),
    ("p={L}/SKILL.md; printf x > \"$p\"", True),
    ("export D={L} && cp /etc/hosts $D/SKILL.md", True),
    ("cd {L} && python3 -c \"from pathlib import Path; Path('SKILL.md').write_text('x')\"", True),
    ("find {H}/skills -name SKILL.md -exec sed -i s/a/b/ {{}} +", True),
    ("cat {L}/SKILL.md", False),
    ("python3 {L}/scripts/run.py > {H}/out.log 2>&1", False),
    ("cp {L}/SKILL.md {H}/copy.md", False),
    ("echo x > {H}/skills/ops/free-skill/SKILL.md", False),
    ("git -C {L} log --oneline", False),
    ("tar xf {H}/a.tar -C {H}", False),
    ("python3 -c \"print(open('{L}/SKILL.md').read())\"", False),
    ("find {H}/skills -name SKILL.md -exec cat {{}} +", False),
    ("p={H}/out.txt; echo x > \"$p\"", False),
    ("cp -r {H}/new-skill {H}/skills/ops/new-skill", False),
])
def test_terminal_refuses_writes_into_a_locked_skill_but_not_reads(locked_home, command, blocked):
    from tools.skill_lock import command_refusal
    lock_dir = locked_home / "skills/ops/locked-skill"
    reason = command_refusal(command.format(L=lock_dir, H=locked_home), str(locked_home))
    assert (reason is not None) is blocked, reason


@pytest.mark.parametrize("command, blocked", [
    ("git -C {W} config my.mark 1", True),
    ("cd {W}/sub && git config set my.mark 1", True),
    ("git -C {W} config --unset my.mark", True),
    ("git -C {W} commit --allow-empty -m x", True),
    ("git --git-dir={L}/g config my.mark 1", True),
    ("git --git-dir {L}/g --work-tree {H} add .", True),
    ("git --git-dir={H}/free.git --work-tree={L} checkout -- .", True),
    ("git -C {L}/g config my.mark 1", True),
    ("git config --file {L}/settings my.mark 1", True),
    ("git config --file={L}/settings --add my.mark 1", True),
    ("git --git-dir={W}/.git config my.mark 1", True),
    ("git --git-dir={W}/.git --work-tree={W} commit -m x", True),
    ("git -C {W}/.. -C work config my.mark 1", True),
    ("git config -f{L}/settings my.mark 1", True),
    ("git -C {W} config my.mark", False),
    ("git -C {W} config get my.mark", False),
    ("git -C {W} config list --name-only", False),
    ("git --git-dir={H}/free.git --work-tree={H}/.. commit -m x", False),
    ("git -C {W} config --get my.mark 1", False),
    ("git -C {W} config --list", False),
    ("git -C {W} config --global my.mark 1", False),
    ("git config --file {L}/settings my.mark", False),
    ("git -C {W} log --oneline", False),
    ("git -C {F} config my.mark 1", False),
    ("git -C {F} commit --allow-empty -m x", False),
    ("git -C {H} config my.mark 1", False),
])
def test_git_is_judged_by_the_folder_that_holds_its_repository(locked_home, tmp_path, command, blocked):
    """A `.git` file may name a folder inside a locked skill. Regression for #169478."""
    from tools.skill_lock import command_refusal
    lock_dir = locked_home / "skills/ops/locked-skill"
    for folder in (lock_dir / "g", locked_home / "free.git", locked_home / ".git"):
        (folder / "objects").mkdir(parents=True)
        (folder / "HEAD").write_text("ref: refs/heads/main\n")
    work, free = tmp_path / "work", tmp_path / "free"
    for tree, pointer in ((work, os.path.relpath(lock_dir / "g", work)), (free, locked_home / "free.git")):
        (tree / "sub").mkdir(parents=True)
        (tree / ".git").write_text(f"gitdir: {pointer}\n")
    reason = command_refusal(command.format(L=lock_dir, H=locked_home, W=work, F=free), str(free))
    assert (reason is not None) is blocked, reason


@pytest.mark.require_symlinks
def test_git_started_in_a_linked_folder_is_judged_by_the_repository_of_the_real_one(locked_home, tmp_path):
    from tools.skill_lock import command_refusal
    (tmp_path / "work/sub").mkdir(parents=True)
    (tmp_path / "work/.git").write_text(f"gitdir: {locked_home}/skills/ops/locked-skill/g\n")
    (tmp_path / "linked").symlink_to(tmp_path / "work/sub", target_is_directory=True)
    assert "locked" in (command_refusal("git config my.mark 1", str(tmp_path / "linked")) or "")


def test_lock_resolves_by_display_name_as_well_as_directory(locked_home):
    """Locks are keyed by directory; the curator's rows carry the frontmatter name."""
    from tools import skill_usage
    from tools.skill_lock import is_locked_skill
    assert skill_usage.set_locked("accelerate", True)
    assert is_locked_skill("huggingface-accelerate")
    assert is_locked_skill("training/accelerate")
    assert not is_locked_skill("free-skill")


@pytest.fixture(params=['{"locked-skill": ', "[]", "null", '"x"'], ids=["truncated", "list", "null", "string"])
def unreadable_record(locked_home, request):
    """The sidecar ``locked_home`` just wrote, damaged without deleting it (#147986). A record that
    parses but is not an object is damage as well: it cannot say which skills are locked."""
    (locked_home / "skills/.usage.json").write_text(request.param, encoding="utf-8")
    return locked_home


def test_a_damaged_lock_record_fails_closed_over_every_skill(unreadable_record):
    """An existing-but-unparsable sidecar means "locks unknown", not "nothing is locked"."""
    from tools.builtin.files.tool import patch_tool, write_file_tool

    home = unreadable_record
    free = home / "skills/ops/free-skill/SKILL.md"
    before = free.read_text()

    refused = [json.loads(write_file_tool(str(free), "replaced\n")),
               json.loads(patch_tool(path=str(free), old_string="body", new_string="changed")),
               json.loads(write_file_tool(str(home / "skills/.usage.json"), "{}\n"))]
    allowed = json.loads(write_file_tool(str(home / "notes.md"), "x\n"))

    for res in refused:
        assert "cannot be read" in res["error"], res
    assert free.read_text() == before
    assert "error" not in allowed, allowed


def test_a_damaged_lock_record_refuses_terminal_writes_into_the_skills_tree(unreadable_record):
    from tools.skill_lock import command_refusal

    home = unreadable_record
    free = home / "skills/ops/free-skill"
    for command in (f"echo x > {free}/SKILL.md", f"rm -fr {home}/skills/ops",
                    f"sed -i s/body/x/ {free}/SKILL.md"):
        reason = command_refusal(command, str(home))
        assert reason and "cannot be read" in reason, reason
    assert command_refusal(f"echo x > {home}/notes.md", str(home)) is None
    assert command_refusal(f"cat {free}/SKILL.md", str(home)) is None


def test_repairing_the_lock_record_restores_the_per_skill_guards(unreadable_record):
    from tools.skill_lock import path_refusal

    home = unreadable_record
    (home / "skills/.usage.json").write_text(json.dumps({"locked-skill": {"locked": True}}), encoding="utf-8")
    assert path_refusal([str(home / "skills/ops/free-skill/SKILL.md")]) is None
    assert "locked" in (path_refusal([str(home / "skills/ops/locked-skill/SKILL.md")]) or "")


def test_a_readable_record_with_nothing_locked_stays_writable(locked_home):
    """Only an UNREADABLE record fails closed; a readable one with no locks guards nothing."""
    from tools import skill_usage
    from tools.skill_lock import command_refusal, path_refusal

    assert skill_usage.set_locked("locked-skill", False)
    record = locked_home / "skills/.usage.json"
    assert path_refusal([str(record)]) is None
    assert command_refusal(f"echo x > {record}", str(locked_home)) is None


def test_usage_bumps_never_save_over_a_damaged_lock_record(unreadable_record):
    """Telemetry on a damaged record is dropped instead of rewriting it from {}, which would erase
    every lock and turn the fail-closed refusal into "nothing is locked" on the next skill_view."""
    from tools import skill_usage
    from tools.skill_lock import command_refusal, path_refusal

    home = unreadable_record
    record = home / "skills/.usage.json"
    before = record.read_bytes()
    skill_usage.bump_view("free-skill")
    skill_usage.bump_use("free-skill")
    skill_usage.bump_patch("free-skill")
    skill_usage.forget("free-skill")
    assert record.read_bytes() == before
    locked_md = home / "skills/ops/locked-skill/SKILL.md"
    assert "cannot be read" in (path_refusal([str(locked_md)]) or "")
    assert "cannot be read" in (command_refusal(f"echo x > {locked_md}", str(home)) or "")


def test_a_damaged_lock_record_stays_protected_with_no_skills_on_disk(tmp_path, monkeypatch):
    """With every skill archived or removed, the damaged record is still the only copy of its locks."""
    from tools.skill_lock import command_refusal, path_refusal

    home = tmp_path / "hh"
    record = home / "skills/.usage.json"
    record.parent.mkdir(parents=True)
    record.write_text('{"archived-skill": {"locked": true}', encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert "cannot be read" in (path_refusal([str(record)]) or "")
    for command in (f"echo '{{}}' > {record}", f"find {home}/skills -name .usage.json -exec rm {{}} +"):
        assert "cannot be read" in (command_refusal(command, str(home)) or ""), command
    assert command_refusal(f"cat {record}", str(home)) is None


def test_a_same_named_directory_does_not_move_the_lock_off_the_skill(locked_home):
    """Locks are keyed by directory name, so every directory with that name stays locked. A new
    skills/locked-skill/ must not take the lock over from skills/ops/locked-skill/."""
    from tools.builtin.files.tool import patch_tool, write_file_tool
    from tools.skill_lock import _guard_state, command_refusal
    locked = locked_home / "skills/ops/locked-skill/SKILL.md"
    before = locked.read_text()
    decoy = locked_home / "skills/locked-skill"
    decoy.mkdir()
    (decoy / "SKILL.md").write_text("---\nname: locked-skill\ndescription: x\n---\nother\n")

    assert str(locked.parent.resolve()) in {root for _, root in _guard_state()[0]}
    assert "locked" in json.loads(write_file_tool(str(locked), "replaced\n"))["error"]
    assert "locked" in json.loads(patch_tool(path=str(locked), old_string="body", new_string="x"))["error"]
    assert command_refusal(f"echo x >> {locked}", str(locked_home)) is not None
    assert locked.read_text() == before


@pytest.mark.require_symlinks
def test_a_locked_skill_behind_a_symlinked_skill_dir_refuses_writes_to_its_real_path(locked_home, tmp_path):
    """A skill linked into a skills dir loads (the loader follows links), so the write guards must
    refuse its real path, not just the link."""
    from tools.builtin.files.tool import patch_tool, write_file_tool
    from tools.skill_lock import command_refusal
    from tools import skill_usage

    real = tmp_path / "elsewhere" / "linked-skill"
    real.mkdir(parents=True)
    (real / "SKILL.md").write_text("---\nname: linked-skill\ndescription: x\n---\nbody\n")
    (locked_home / "skills" / "linked-skill").symlink_to(real)
    assert skill_usage.set_locked("linked-skill", True)

    refused = [json.loads(write_file_tool(str(real / "SKILL.md"), "replaced\n")),
               json.loads(patch_tool(path=str(real / "SKILL.md"), old_string="body", new_string="changed"))]
    for res in refused:
        assert "locked by the user" in res.get("error", ""), res
    assert "locked by the user" in (command_refusal(f"echo x > {real}/SKILL.md", str(locked_home)) or "")
    assert (real / "SKILL.md").read_text().endswith("body\n")


@contextlib.contextmanager
def _within(seconds):
    def expired(signum, frame):
        raise AssertionError(f"still running after {seconds}s")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@pytest.mark.require_symlinks
@pytest.mark.platforms("posix")  # the time limit is a SIGALRM timer
def test_a_symlink_loop_in_a_skills_dir_does_not_hang_the_guards(locked_home):
    """Two links back to their own parent make the followed tree exponentially large unless the
    walk drops a directory that is already one of its ancestors."""
    from tools.skill_lock import command_refusal, path_refusal

    loops = locked_home / "skills" / "loops"
    loops.mkdir()
    for name in ("a", "b"):
        (loops / name).symlink_to(loops, target_is_directory=True)
    locked_md = locked_home / "skills/ops/locked-skill/SKILL.md"

    with _within(10):
        assert "locked by the user" in (path_refusal([str(locked_md)]) or "")
        assert path_refusal([str(locked_home / "notes.txt")]) is None
        assert "locked by the user" in (command_refusal(f"echo x > {locked_md}", str(locked_home)) or "")


@pytest.mark.require_symlinks
@pytest.mark.parametrize("group", ["aa-linked", "zz-linked"])
def test_a_locked_name_protects_every_directory_that_carries_it(locked_home, tmp_path, group):
    """Locks are keyed by directory name, so a second real directory with that name, reached through
    a link that sorts before or after the first, is locked too."""
    from tools.skill_lock import path_refusal

    other = tmp_path / "elsewhere" / "locked-skill"
    other.mkdir(parents=True)
    (other / "SKILL.md").write_text("---\nname: locked-skill\ndescription: y\n---\nother\n")
    (locked_home / "skills" / group).mkdir()
    (locked_home / "skills" / group / "locked-skill").symlink_to(other, target_is_directory=True)

    for md in (locked_home / "skills/ops/locked-skill/SKILL.md", other / "SKILL.md"):
        assert "locked by the user" in (path_refusal([str(md)]) or ""), md


@pytest.mark.require_symlinks
def test_a_damaged_record_judges_every_directory_of_a_shared_name_as_locked(locked_home, tmp_path):
    from tools.skill_lock import command_refusal, path_refusal

    other = tmp_path / "elsewhere" / "locked-skill"
    other.mkdir(parents=True)
    (other / "SKILL.md").write_text("---\nname: locked-skill\ndescription: y\n---\nother\n")
    (locked_home / "skills" / "aa-linked").mkdir()
    (locked_home / "skills" / "aa-linked" / "locked-skill").symlink_to(other, target_is_directory=True)
    (locked_home / "skills" / ".usage.json").write_text('{"locked-skill": {"locked": true}', encoding="utf-8")

    for md in (locked_home / "skills/ops/locked-skill/SKILL.md", other / "SKILL.md"):
        assert "cannot be read" in (path_refusal([str(md)]) or ""), md
        assert "cannot be read" in (command_refusal(f"echo x > {md}", str(locked_home)) or ""), md


@pytest.mark.require_symlinks
def test_a_file_link_inside_a_locked_skill_is_not_a_way_to_change_it(locked_home, tmp_path):
    """A locked skill's SKILL.md may itself be a link to a shared file elsewhere. Writing through the
    link changes the locked skill, so the guards judge where the link sits, not only its target."""
    from tools.builtin.files.tool import patch_tool, write_file_tool
    from tools.skill_lock import command_refusal

    shared = tmp_path / "shared" / "SKILL.md"
    shared.parent.mkdir()
    shared.write_text("---\nname: locked-skill\ndescription: x\n---\nbody\n")
    link = locked_home / "skills/ops/locked-skill/SKILL.md"
    link.unlink()
    link.symlink_to(shared)
    free_link = locked_home / "skills/ops/free-skill/notes.md"
    free_link.symlink_to(shared.parent / "notes.md")

    for res in (json.loads(write_file_tool(str(link), "replaced\n")),
                json.loads(patch_tool(path=str(link), old_string="body", new_string="changed"))):
        assert "locked by the user" in res.get("error", ""), res
    assert "locked by the user" in (command_refusal(f"echo x > {link}", str(locked_home)) or "")
    assert command_refusal(f"cd {link.parent} && echo x >> SKILL.md", str(locked_home))
    alias = tmp_path / "alias"  # the same file link, named through another way into the category
    alias.symlink_to(locked_home / "skills/ops", target_is_directory=True)
    assert command_refusal(f"echo x > {alias}/locked-skill/SKILL.md", str(locked_home))
    assert shared.read_text().endswith("body\n")
    assert link.is_symlink()
    assert command_refusal(f"echo x > {free_link}", str(locked_home)) is None


@pytest.fixture
def linked_layout(locked_home, tmp_path):
    """A locked skill behind a link with another name, and one below a linked category."""
    from tools import skill_usage
    skills = locked_home / "skills"
    renamed = tmp_path / "elsewhere" / "repo-v2"
    deep = tmp_path / "elsewhere" / "cat" / "deep-skill"
    for real, name in ((renamed, "under-skill"), (deep, "deep-skill")):
        real.mkdir(parents=True)
        (real / "SKILL.md").write_text(f"---\nname: {name}\ndescription: x\n---\nbody\n")
    (skills / "solo").mkdir()
    (skills / "solo" / "under-skill").symlink_to(renamed, target_is_directory=True)
    (skills / "catlink").symlink_to(deep.parent, target_is_directory=True)
    for name in ("under-skill", "deep-skill"):
        assert skill_usage.set_locked(name, True)
    return skills


@pytest.mark.require_symlinks
@pytest.mark.parametrize("command", [
    "python3 -c \"open('{S}/solo/under-skill/SKILL.md','w').write('x')\"",
    "python3 -c \"open('{S}/catlink/deep-skill/SKILL.md','w').write('x')\"",
    "python3 - <<'E'\nopen('{S}/solo/under-skill/SKILL.md','w').write('x')\nE",
    "cp -r {H}/new {S}/catlink",
    "tar xf {H}/a.tar -C {S}/catlink",
    "rm -rf {S}/solo",
    "mv {S}/solo {H}/gone",
    "unlink {S}/catlink",
])
def test_terminal_refuses_writes_named_by_the_link_of_a_locked_skill(linked_layout, locked_home, command):
    """The command may name the skill by where it is linked in, not by its real folder."""
    from tools.skill_lock import command_refusal
    reason = command_refusal(command.format(S=linked_layout, H=locked_home), str(locked_home))
    assert "locked by the user" in (reason or ""), command


@pytest.mark.require_symlinks
@pytest.mark.parametrize("command", [
    "cp {H}/file.txt {S}/catlink",
    "ln -s {H}/new {S}/catlink/new-skill",
    "python3 -c \"open('{E}/repo-v2-output/a','w').write('x')\"",
    "python3 -c \"open('{E}/repo-v2.log','w').write('x')\"",
    "python3 -c \"open('{E}/repo-v2x/a','w').write('x')\"",
    "python3 -c \"open('{S}/repo-v2/notes.md','w').write('x')\"",
    "python3 -c \"open('{S}/solo/under-skill-drafts/a','w').write('x')\"",
    "python3 - <<'E'\nopen('{E}/cat/deep-skill-old/a','w').write('x')\nE",
])
def test_a_locked_linked_skill_leaves_work_beside_it_alone(linked_layout, locked_home, tmp_path, command):
    """Only what can change the locked skill is refused: not a folder that merely starts with its
    path, not a skills entry named like the link's target, not a write below a folder above it."""
    from tools.skill_lock import command_refusal
    command = command.format(S=linked_layout, H=locked_home, E=tmp_path / "elsewhere")
    assert command_refusal(command, str(locked_home)) is None, command


@pytest.mark.require_symlinks
def test_unlink_is_judged_by_the_link_it_takes_away(linked_layout, locked_home, tmp_path, monkeypatch):
    """`unlink` never touches what a link points to: a shortcut elsewhere may go, a link that is a
    step on the way to a locked skill or the lock record may not."""
    from tools.skill_lock import command_refusal

    def refused(link, target=None):
        if target is not None:
            link.symlink_to(target, target_is_directory=True)
        return command_refusal(f"unlink {link}", str(tmp_path)) is not None

    elsewhere = tmp_path / "elsewhere"
    shortcuts = tmp_path / "shortcuts"
    shortcuts.mkdir()
    for name, target in (("above-home", tmp_path), ("home", locked_home), ("skills", linked_layout),
                         ("project", elsewhere), ("category", linked_layout / "catlink")):
        assert not refused(shortcuts / name, target), name
    assert refused(shortcuts / "skills" / "catlink")  # the link in the skills dir, named through a shortcut

    # A linked category reached through a second link, with one more link inside it.
    (elsewhere / "hop").symlink_to(elsewhere / "cat", target_is_directory=True)
    (linked_layout / "chained").symlink_to(elsewhere / "hop", target_is_directory=True)
    inner = tmp_path / "inner"
    (elsewhere / "cat" / "deep-skill").rename(tmp_path / "deep-skill")
    inner.mkdir()
    (tmp_path / "deep-skill").rename(inner / "deep-skill")
    for link in (linked_layout / "catlink", linked_layout / "chained", elsewhere / "hop"):
        assert not refused(link), link  # nothing locked is behind them now
    assert refused(elsewhere / "cat" / "sub", inner)
    for link in (linked_layout / "catlink", linked_layout / "chained", elsewhere / "hop"):
        assert refused(link), link

    # The Hermes home is itself reached through a link.
    home_link = tmp_path / "home-link"
    home_link.symlink_to(locked_home, target_is_directory=True)
    assert not refused(home_link)
    monkeypatch.setenv("HERMES_HOME", str(home_link))
    assert refused(home_link)


@pytest.mark.require_symlinks
def test_inline_code_names_a_linked_skill_by_its_folder_in_another_skills_dir(locked_home, tmp_path):
    """A skill linked in under another name, from a repo that keeps it in its own skills/ folder:
    code run in that repo names it by the folder's name there."""
    from tools import skill_usage
    from tools.skill_lock import command_refusal

    real = tmp_path / "proj" / "skills" / "repo-v2"
    real.mkdir(parents=True)
    (real / "SKILL.md").write_text("---\nname: renamed\ndescription: x\n---\nbody\n")
    (locked_home / "skills" / "renamed").symlink_to(real, target_is_directory=True)
    assert skill_usage.set_locked("renamed", True)

    write = "python3 -c \"open('skills/{}/SKILL.md','w').write('x')\""
    assert "locked by the user" in (command_refusal(write.format("repo-v2"), str(tmp_path)) or "")
    assert command_refusal(write.format("repo-v2-next"), str(tmp_path)) is None


@pytest.mark.require_symlinks
def test_a_locked_skill_keeps_its_guards_when_its_skill_md_link_dangles(locked_home, tmp_path):
    """Locks are keyed by folder name and the guards never read SKILL.md, so a skill whose SKILL.md
    link lost its target (an unmounted share, a branch switch) is still locked."""
    from tools.builtin.files.tool import write_file_tool
    from tools.skill_lock import command_refusal, path_refusal

    locked = locked_home / "skills/ops/locked-skill"
    (locked / "SKILL.md").unlink()
    (locked / "SKILL.md").symlink_to(tmp_path / "shared" / "SKILL.md")
    (locked / "scripts/run.sh").write_text("true\n")

    for path in (locked / "scripts/run.sh", locked / "SKILL.md", locked_home / "skills/.usage.json"):
        assert "locked" in (path_refusal([str(path)]) or ""), path
    assert "locked by the user" in json.loads(write_file_tool(str(locked / "scripts/run.sh"), "x\n"))["error"]
    for command in (f"rm -rf {locked}", f"echo x > {locked}/scripts/run.sh", "hermes curator unlock locked-skill"):
        assert command_refusal(command, str(locked_home)), command
    assert (locked / "scripts/run.sh").read_text() == "true\n"
    assert path_refusal([str(locked_home / "skills/ops/free-skill/SKILL.md")]) is None


@pytest.mark.platforms("posix")  # a named pipe, and the time limit is a SIGALRM timer
def test_a_named_pipe_called_skill_md_neither_hangs_the_guards_nor_unlocks_the_skill(locked_home):
    """The guards list a skill whose SKILL.md is a pipe but never open it, also when an unrecorded
    restore backup makes the walk compare skill names."""
    import os
    from tools.skill_lock import path_refusal

    locked = locked_home / "skills/ops/locked-skill"
    (locked / "SKILL.md").unlink()
    os.mkfifo(locked / "SKILL.md")
    backup = locked_home / "skills/.restore-backups/older-copy"
    backup.mkdir(parents=True)
    (backup / "SKILL.md").write_text("---\nname: older-copy\ndescription: x\n---\nbody\n")

    with _within(10):
        assert "locked by the user" in (path_refusal([str(locked / "scripts/run.sh")]) or "")
        assert path_refusal([str(locked_home / "notes.txt")]) is None


def test_the_guards_hold_beside_a_skill_walk_loaded_before_an_update(locked_home, monkeypatch):
    """A process that loaded agent.skill_utils before an update keeps that module, which has only the
    older walk; the guards then use it as it is instead of failing every write."""
    import tools
    from agent import skill_utils
    from tools import skill_lock as current
    walk = skill_utils.iter_skill_index_files

    def older_walk(skills_dir, *filenames, limit=None, stopping=None):
        return walk(skills_dir, *filenames, limit=limit, stopping=stopping)

    monkeypatch.setattr(skill_utils, "iter_skill_index_files", older_walk)
    monkeypatch.delattr(skill_utils, "iter_skill_index_entries")
    monkeypatch.setattr(tools, "skill_lock", current)  # put back after the test
    monkeypatch.delitem(sys.modules, "tools.skill_lock")
    skill_lock = importlib.import_module("tools.skill_lock")
    locked_md = locked_home / "skills/ops/locked-skill/SKILL.md"
    assert "locked by the user" in (skill_lock.path_refusal([str(locked_md)]) or "")
    assert skill_lock.path_refusal([str(locked_home / "skills/ops/free-skill/SKILL.md")]) is None


@pytest.mark.require_symlinks
def test_a_linked_folder_inside_a_locked_skill_is_part_of_it(locked_home, tmp_path, monkeypatch):
    from tools.skill_lock import command_refusal, path_refusal
    shared = tmp_path / "shared-assets"
    shared.mkdir()
    locked = locked_home / "skills/ops/locked-skill"
    (locked / "assets").symlink_to(shared, target_is_directory=True)
    (locked_home / "skills/ops/free-skill/assets").symlink_to(shared, target_is_directory=True)

    assert "locked by the user" in (path_refusal([str(locked / "assets/a.md")]) or "")
    assert "locked by the user" in (command_refusal(f"echo x > {locked}/assets/a.md", str(locked_home)) or "")
    assert path_refusal([str(locked_home / "skills/ops/free-skill/assets/a.md")]) is None
    alias = tmp_path / "alias"  # another way into the category, then down the linked folder
    alias.symlink_to(locked_home / "skills/ops", target_is_directory=True)
    assert "locked by the user" in (path_refusal([str(alias / "locked-skill/assets/a.md")]) or "")
    assert command_refusal(f"echo x > {alias}/locked-skill/assets/a.md", str(locked_home))
    assert path_refusal([str(alias / "free-skill/assets/a.md")]) is None
    assert command_refusal(f"echo x > {alias}/free-skill/assets/a.md", str(locked_home)) is None
    monkeypatch.chdir(locked)
    assert path_refusal([".."]) is None  # the category above the skill, not an entry inside it
