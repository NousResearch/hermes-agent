"""write_file and patch refuse a delegated child's writes into any skills directory.

Skill changes from a subagent go through skill_manage (where its grant, locks and write approval apply), so the
shared file-write guard (tools/skill_lock.py, reached from every write_file/patch path) refuses a child's writes
into the profile skills dir, skills.create_dir, every configured skills.external_dirs entry and the skill dirs of
every trusted project: new files, overwrites, V4A add/update/delete and either end of a move, after path normalization (``..``, separators,
case on macOS and Windows, Unicode form on macOS, trailing dots and local admin-share spellings on Windows,
junctions/symlinks). A granted child is refused too. The parent session is
unchanged, and a child's ordinary and untrusted project files stay writable.
"""
import hashlib
import json
import os
import socket
import sys
import unicodedata
from pathlib import Path

import pytest

WINDOWS = sys.platform == "win32"


@pytest.fixture
def tree(tmp_path, monkeypatch):
    home = tmp_path / "home"
    skill = home / "skills" / "ops" / "existing"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: existing\ndescription: x\n---\nbody\n", encoding="utf-8")
    external = tmp_path / "external-skills"
    (external / "ext").mkdir(parents=True)
    (external / "ext" / "SKILL.md").write_text("---\nname: ext\ndescription: x\n---\nbody\n", encoding="utf-8")
    created = tmp_path / "created-skills"  # skills.create_dir, not created yet
    (home / "config.yaml").write_text(
        f"skills:\n  create_dir: '{created.as_posix()}'\n  external_dirs:\n    - '{external.as_posix()}'\n",
        encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    (project / "notes.md").write_text("project body\n", encoding="utf-8")
    (home / "skills-notes").mkdir()  # a sibling whose name only starts like the skills root
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.chdir(project)
    return {"home": home, "skills": home / "skills", "skill_md": skill / "SKILL.md", "external": external,
            "created": created, "project": project, "root": tmp_path}


def _snapshot(root: Path) -> dict:
    """Every file under the skills roots and the project (Hermes may create other profile state on first use)."""
    watched = [root / name for name in ("home/skills", "external-skills", "created-skills", "project", "trusted",
                                        "trusted-empty", "untrusted")]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "dir"
            for w in watched for p in ([w] + sorted(w.rglob("*")) if w.exists() else [])
            if "__pycache__" not in p.parts}


def _child(granted=False):
    import weakref
    from contextlib import ExitStack

    from agent.delegation_context import delegated_child_context
    from agent.subagents.skill_writes import child_skill_writes

    class _Agent:
        valid_tool_names = {"skills_list", "skill_view", "skill_manage", "write_file", "patch"}
        enabled_toolsets, disabled_toolsets = None, []

    parent, child = _Agent(), _Agent()
    child._delegate_skill_writes, child._delegate_skill_grantor = granted, weakref.ref(parent)
    stack = ExitStack()
    stack.callback(lambda keep=(parent, child): None)
    stack.enter_context(delegated_child_context("child-session"))
    stack.enter_context(child_skill_writes(child))
    return stack


def _write(path, content="x\n"):
    from tools.builtin.files.tool import write_file_tool
    return json.loads(write_file_tool(str(path), content))


def _replace(path, old, new):
    from tools.builtin.files.tool import patch_tool
    return json.loads(patch_tool(path=str(path), old_string=old, new_string=new))


def _v4a(body):
    from tools.builtin.files.tool import patch_tool
    return json.loads(patch_tool(mode="patch", patch=f"*** Begin Patch\n{body}\n*** End Patch"))


def _attempts(t):
    s, md = t["skills"], t["skill_md"]
    cases = {
        "new-file-profile-root": lambda: _write(s / "new-skill" / "SKILL.md"),
        "overwrite-skill-md": lambda: _write(md, "replaced\n"),
        "support-file": lambda: _write(md.parent / "references" / "notes.md"),
        "lock-record": lambda: _write(s / ".usage.json", "{}\n"),
        "replace-patch": lambda: _replace(md, "body", "changed"),
        "create-dir-not-yet-existing": lambda: _write(t["created"] / "made" / "SKILL.md"),
        "external-dir": lambda: _write(t["external"] / "ext" / "SKILL.md", "replaced\n"),
        "external-dir-new": lambda: _write(t["external"] / "fresh" / "SKILL.md"),
        "v4a-add": lambda: _v4a(f"*** Add File: {s / 'v4a-new' / 'SKILL.md'}\n+x"),
        "v4a-update": lambda: _v4a(f"*** Update File: {md}\n@@\n-body\n+changed"),
        "v4a-delete": lambda: _v4a(f"*** Delete File: {md}"),
        "v4a-move-in": lambda: _v4a(f"*** Move File: {t['project'] / 'notes.md'} -> {s / 'moved' / 'SKILL.md'}"),
        "v4a-move-out": lambda: _v4a(f"*** Move File: {md} -> {t['project'] / 'stolen.md'}"),
        # move_file renames directories too: moving the tree that holds a skills dir moves the skills.
        "v4a-move-ancestor": lambda: _v4a(f"*** Move File: {t['home']} -> {t['project'] / 'moved-home'}"),
        "dotdot": lambda: _write(Path(str(t["project"])) / ".." / "home" / "skills" / "dd" / "SKILL.md"),
        "forward-slashes": lambda: _write((s / "fwd" / "SKILL.md").as_posix()),
        "relative-to-cwd": lambda: _write(os.path.relpath(s / "rel" / "SKILL.md", t["project"])),
    }
    if WINDOWS:
        cases["case-variant"] = lambda: _write(str(s / "case" / "SKILL.md").upper())
        cases["trailing-dot"] = lambda: _write(str(s) + ".\\dot\\SKILL.md")
        cases["backslashes-mixed"] = lambda: _write(str(s).replace("\\", "/") + "\\mixed/SKILL.md")
    return cases


CASES = ["new-file-profile-root", "overwrite-skill-md", "support-file", "lock-record", "replace-patch",
         "create-dir-not-yet-existing", "external-dir", "external-dir-new", "v4a-add", "v4a-update", "v4a-delete",
         "v4a-move-in", "v4a-move-out", "v4a-move-ancestor", "dotdot", "forward-slashes", "relative-to-cwd"] + (
    ["case-variant", "trailing-dot", "backslashes-mixed"] if WINDOWS else [])


@pytest.mark.parametrize("granted", [False, True], ids=["ungranted", "granted"])
@pytest.mark.parametrize("case", CASES)
def test_a_child_cannot_write_into_a_skills_directory(tree, case, granted):
    before = _snapshot(tree["root"])
    with _child(granted=granted):
        out = _attempts(tree)[case]()
    assert "error" in out and "subagent" in out["error"] and "skill_manage" in out["error"], out
    assert _snapshot(tree["root"]) == before


def _link(link: Path, target: Path):
    if WINDOWS:
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_a_child_cannot_reach_a_skills_directory_through_a_link(tree):
    _link(tree["project"] / "linked", tree["skills"])
    before = _snapshot(tree["root"])
    with _child():
        refused = [_write(tree["project"] / "linked" / "via-link" / "SKILL.md"),
                   _replace(tree["project"] / "linked" / "ops" / "existing" / "SKILL.md", "body", "changed")]
    assert all("error" in r and "subagent" in r["error"] for r in refused), refused
    assert _snapshot(tree["root"]) == before


@pytest.mark.parametrize("kind", ["dir-link", "file-symlink"])
@pytest.mark.parametrize("op", ["move", "delete"])
def test_a_child_cannot_move_or_delete_an_outward_link_inside_a_skills_directory(tree, op, kind):
    """The entry is the skills dir's own: a link in it that points OUT is still a skills entry. Resolving the
    link alone (the target lies in the project) would let a child move or delete it out of the skills dir."""
    outside = tree["project"] / "outside-target"
    (outside / "keep.md").parent.mkdir()
    (outside / "keep.md").write_text("outside body\n", encoding="utf-8")
    link = tree["skills"] / "ops" / "outward-link"
    if kind == "dir-link":
        _link(link, outside)
    else:
        try:
            link.symlink_to(outside / "keep.md")
        except OSError as exc:  # Windows without symlink privilege / Developer Mode
            pytest.skip(f"file symlinks unavailable: {exc}")
    before = _snapshot(tree["root"])
    body = (f"*** Move File: {link} -> {tree['project'] / 'moved-link'}" if op == "move"
            else f"*** Delete File: {link}")
    with _child():
        out = _v4a(body)
    assert "error" in out and "subagent" in out["error"] and "skill_manage" in out["error"], out
    assert os.path.lexists(link) and not (tree["project"] / "moved-link").exists()
    assert (outside / "keep.md").read_text(encoding="utf-8") == "outside body\n"
    assert _snapshot(tree["root"]) == before


def test_the_outward_link_guard_keys_on_the_entry_and_the_target(tree):
    """Both keys are checked: the entry (resolved parent + kept last name) and the resolved target."""
    from tools.skill_lock import _entry_keys, _norm_key
    outside = tree["project"] / "outside-dir"
    outside.mkdir()
    link = tree["skills"] / "ops" / "out"
    _link(link, outside)
    entry, target = _entry_keys(link)
    assert entry == os.path.join(_norm_key(link.parent), os.path.normcase("out"))
    assert target == _norm_key(outside)
    with _child():
        from tools.skill_lock import child_skill_root_refusal
        assert child_skill_root_refusal([str(link)])
        assert child_skill_root_refusal([str(outside / "x.md")]) is None  # the target itself stays writable


def test_a_child_is_refused_before_a_protected_write_asks_or_previews(tree, monkeypatch):
    """A protected instruction file inside a skill: the child's refusal comes before any approval card or preview."""
    from tools.builtin.files import guards

    asked = []
    monkeypatch.setattr(guards, "_request_protected_instruction_approval",
                        lambda reasons, task_id="default", preview=None: asked.append(preview) or "ASKED")
    target = tree["skill_md"].with_name("AGENTS.md")
    target.write_text("rules\n", encoding="utf-8")
    with _child():
        results = [_write(target), _replace(target, "rules", "new"),
                   _v4a(f"*** Update File: {target}\n-rules\n+new")]
    assert all("inside a skills directory" in r.get("error", "") for r in results), results
    assert asked == [] and target.read_text(encoding="utf-8") == "rules\n"
    assert _write(target)["error"] == "ASKED" and len(asked) == 1  # the parent still gets the card


def test_a_child_still_writes_ordinary_project_files(tree):
    p = tree["project"]
    with _child():
        results = [_write(p / "new.md", "new\n"), _replace(p / "notes.md", "project body", "edited"),
                   _v4a(f"*** Add File: {p / 'added.md'}\n+added"),
                   _v4a(f"*** Move File: {p / 'added.md'} -> {p / 'renamed.md'}"),
                   _write(tree["home"] / "skills-notes" / "n.md", "sibling\n")]
    assert all("error" not in r for r in results), results
    assert (p / "new.md").read_text() == "new\n" and "edited" in (p / "notes.md").read_text()
    assert (p / "renamed.md").is_file() and not (p / "added.md").exists()
    assert (tree["home"] / "skills-notes" / "n.md").is_file()


def test_the_parent_session_keeps_writing_skill_files(tree):
    """Outside a delegated child nothing changes: the parent's file tools reach its skills as before."""
    s = tree["skills"]
    results = [_write(s / "parent-new" / "SKILL.md"), _replace(tree["skill_md"], "body", "changed"),
               _write(tree["external"] / "ext" / "notes.md")]
    assert all("error" not in r for r in results), results
    assert (s / "parent-new" / "SKILL.md").is_file() and "changed" in tree["skill_md"].read_text()


@pytest.mark.parametrize("op", ["move", "delete"])
def test_a_relative_outward_link_is_anchored_at_the_task_cwd_not_the_process_cwd(tree, monkeypatch, op):
    """The task's cwd (TERMINAL_CWD) is inside the skills dir; the process cwd is the project. A RELATIVE name
    for an outward link there is a skills entry: the raw candidate (process cwd) misses it, and a resolver that
    follows the last link (POSIX) lands outside, so the guard keys the task-anchored entry."""
    target = tree["project"] / "outside-file.md"
    target.write_text("outside body\n", encoding="utf-8")
    task_cwd = tree["skills"] / "ops"
    link = task_cwd / "outward-rel"
    try:
        link.symlink_to(target)
    except OSError as exc:  # Windows without symlink privilege / Developer Mode
        pytest.skip(f"file symlinks unavailable: {exc}")
    monkeypatch.setenv("TERMINAL_CWD", str(task_cwd))
    assert Path.cwd() == tree["project"] and not (tree["project"] / "outward-rel").exists()
    before = _snapshot(tree["root"])
    body = "*** Move File: outward-rel -> moved-rel" if op == "move" else "*** Delete File: outward-rel"
    with _child():
        out = _v4a(body)
    assert "error" in out and "subagent" in out["error"] and "skill_manage" in out["error"], out
    assert os.path.lexists(link) and target.read_text(encoding="utf-8") == "outside body\n"
    assert _snapshot(tree["root"]) == before


def test_the_parent_still_moves_a_relative_outward_link(tree, monkeypatch):
    """Parent permissions are unchanged by the task-anchored entry check."""
    target = tree["project"] / "outside-file.md"
    target.write_text("outside body\n", encoding="utf-8")
    link = tree["skills"] / "ops" / "outward-rel"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"file symlinks unavailable: {exc}")
    monkeypatch.setenv("TERMINAL_CWD", str(link.parent))
    out = _v4a("*** Move File: outward-rel -> moved-rel")
    assert "error" not in out, out
    assert not os.path.lexists(link) and os.path.lexists(link.parent / "moved-rel")


def _routed_child(tree, granted=False):
    """A child on a profile route, entered the way child_run enters a turn: the route switches the active home to
    a synthetic child profile with its own skills, external and create roots (stamped at build in the parent)."""
    from contextlib import ExitStack

    from agent.delegation_context import delegated_child_context
    from agent.subagents.routes import child_profile_scope
    from agent.subagents.skill_writes import child_skill_writes, grant_skill_writes

    child_home = tree["root"] / "child-profile"
    (child_home / "skills" / "own").mkdir(parents=True, exist_ok=True)
    (child_home / "skills" / "own" / "SKILL.md").write_text("---\nname: own\ndescription: x\n---\nbody\n",
                                                            encoding="utf-8")
    child_ext, child_created = tree["root"] / "child-external", tree["root"] / "child-created"
    child_ext.mkdir(exist_ok=True)
    (child_home / "config.yaml").write_text(
        f"skills:\n  create_dir: '{child_created.as_posix()}'\n  external_dirs:\n    - '{child_ext.as_posix()}'\n",
        encoding="utf-8")

    class _Agent:
        valid_tool_names = {"skills_list", "skill_view", "skill_manage", "write_file", "patch"}
        enabled_toolsets, disabled_toolsets = None, []

    parent, child = _Agent(), _Agent()
    grant_skill_writes(child, parent, "inherit" if granted else "review")  # spawn stamps the child in the parent's scope
    child._delegate_profile_home = child_home
    stack = ExitStack()
    stack.callback(lambda keep=(parent, child): None)
    stack.enter_context(child_profile_scope(child))
    stack.enter_context(delegated_child_context("child-session"))
    stack.enter_context(child_skill_writes(child))
    return stack, child, child_home


@pytest.mark.parametrize("granted", [False, True], ids=["ungranted", "granted"])
def test_a_routed_child_keeps_the_parent_skill_roots_and_its_own(tree, granted):
    """child_profile_scope moves the active home to the child's profile: the parent's skills, create_dir and
    external_dirs must stay refused alongside the child profile's own roots."""
    from hermes_constants import get_hermes_home
    stack, _, child_home = _routed_child(tree, granted)
    with stack:
        assert Path(get_hermes_home()).resolve() == child_home.resolve()
        targets = [tree["skills"] / "routed" / "SKILL.md", tree["skill_md"], tree["created"] / "r" / "SKILL.md",
                   tree["external"] / "ext" / "SKILL.md", child_home / "skills" / "own" / "SKILL.md",
                   tree["root"] / "child-external" / "x" / "SKILL.md", tree["root"] / "child-created" / "y.md"]
        before = _snapshot(tree["root"])
        outs = {str(t): _write(t, "routed\n") for t in targets}
        project = _write(tree["project"] / "routed.md", "ok\n")
    assert all("error" in o and "skill_manage" in o["error"] for o in outs.values()), outs
    assert not (tree["created"] / "r").exists() and not (tree["root"] / "child-external" / "x").exists()
    assert "error" not in project, project
    after = _snapshot(tree["root"])
    after.pop(str(Path("project") / "routed.md"))
    assert after == before
    # The parent, back in its own home, still edits its skills and project.
    assert "error" not in _write(tree["skills"] / "parent-after" / "SKILL.md")


def test_a_grandchild_on_another_route_keeps_every_ancestor_root(tree):
    """Nesting: a child built inside a routed child inherits the parent's roots and the routed child's roots."""
    from agent.delegation_context import delegated_child_context
    from agent.subagents.routes import child_profile_scope
    from agent.subagents.skill_writes import child_skill_writes, grant_skill_writes

    stack, child, child_home = _routed_child(tree)
    with stack:
        gc_home = tree["root"] / "grandchild-profile"
        (gc_home / "skills").mkdir(parents=True)
        grand = type(child)()
        grant_skill_writes(grand, child, "review")
        grand._delegate_profile_home = gc_home
        with child_profile_scope(grand), delegated_child_context("grandchild"), child_skill_writes(grand):
            outs = [_write(p) for p in (tree["skills"] / "g" / "SKILL.md", tree["external"] / "g.md",
                                        child_home / "skills" / "g.md", tree["root"] / "child-external" / "g.md",
                                        gc_home / "skills" / "g.md")]
            project = _write(tree["project"] / "grand.md", "ok\n")
    assert all("error" in o and "skill_manage" in o["error"] for o in outs), outs
    assert "error" not in project, project


# --- trusted project skill dirs: Hermes loads them ahead of the profile's skills -------------------------------


@pytest.fixture
def projects(tree):
    """A trusted project with skills, a trusted one with no skills dir yet, and an untrusted one with a skill."""
    roots = {name: tree["root"] / name for name in ("trusted", "trusted-empty", "untrusted")}
    for root in roots.values():
        (root / ".git").mkdir(parents=True)
    skills = {}
    for name, sub in (("trusted", ".agents"), ("trusted", ".hermes"), ("untrusted", ".agents")):
        skill_md = roots[name] / sub / "skills" / f"deploy{sub}" / "SKILL.md"
        skill_md.parent.mkdir(parents=True)
        skill_md.write_text(f"---\nname: deploy{sub}\ndescription: x\n---\nbody\n", encoding="utf-8")
        skills[name, sub] = skill_md
    with (tree["home"] / "config.yaml").open("a", encoding="utf-8") as config:
        config.write(f"  trusted_project_dirs:\n    - '{roots['trusted'].as_posix()}'\n"
                     f"    - '{roots['trusted-empty'].as_posix()}'\n")
    return {**roots, "skills": skills}


def _project_attempts(p):
    agents_md, hermes_md = p["skills"]["trusted", ".agents"], p["skills"]["trusted", ".hermes"]
    empty = p["trusted-empty"]
    return {
        "support-file": lambda: _write(agents_md.parent / "references" / "notes.md"),
        "replace-patch": lambda: _replace(hermes_md, "body", "changed"),
        "v4a-delete": lambda: _v4a(f"*** Delete File: {agents_md}"),
        "v4a-move-out": lambda: _v4a(f"*** Move File: {agents_md} -> {p['trusted'] / 'stolen.md'}"),
        "first-agents-skill": lambda: _write(empty / ".agents" / "skills" / "first" / "SKILL.md"),
        "first-hermes-skill": lambda: _write(empty / ".hermes" / "skills" / "first" / "SKILL.md"),
    }


@pytest.mark.parametrize("cwd", ["trusted", "elsewhere"])
@pytest.mark.parametrize("case", ["support-file", "replace-patch", "v4a-delete", "v4a-move-out",
                                  "first-agents-skill", "first-hermes-skill"])
def test_a_child_cannot_write_into_a_trusted_projects_skills(tree, projects, monkeypatch, case, cwd):
    """Every trusted root counts, whatever the child's cwd (a worktree or per-task cwd still reaches them by
    absolute path) and before its skills dir exists."""
    from agent.skill_utils import get_project_skills_dirs
    monkeypatch.setenv("TERMINAL_CWD", str(projects["trusted"]))
    assert len(get_project_skills_dirs()) == 2  # the loader does read this project's skills
    monkeypatch.setenv("TERMINAL_CWD", str(projects["trusted"] if cwd == "trusted" else tree["project"]))
    before = _snapshot(tree["root"])
    with _child(granted=True):
        out = _project_attempts(projects)[case]()
    assert "error" in out and "subagent" in out["error"] and "skill_manage" in out["error"], out
    assert _snapshot(tree["root"]) == before


def test_a_routed_child_keeps_the_parents_trusted_project_roots(tree, projects):
    """The child profile's config trusts no project: the roots captured in the parent's scope still refuse."""
    stack, _, _ = _routed_child(tree)
    before = _snapshot(tree["root"])
    with stack:
        outs = [_project_attempts(projects)[case]() for case in ("replace-patch", "first-hermes-skill")]
    assert all("error" in o and "skill_manage" in o["error"] for o in outs), outs
    assert _snapshot(tree["root"]) == before


def test_a_child_still_writes_project_files_that_are_not_loaded_as_skills(tree, projects):
    trusted, untrusted = projects["trusted"], projects["untrusted"]
    with _child():
        results = [_write(trusted / "src.py"), _write(trusted / ".agents" / "notes.md"),
                   _write(projects["trusted-empty"] / "skills" / "plain.md"),
                   _replace(projects["skills"]["untrusted", ".agents"], "body", "changed"),
                   _write(untrusted / ".hermes" / "skills" / "new" / "SKILL.md")]
    assert all("error" not in r for r in results), results


def test_project_discovery_off_leaves_project_files_to_the_child(tree, projects):
    """With skills.project_discovery false the loader reads no project skills, so they are ordinary files."""
    with (tree["home"] / "config.yaml").open("a", encoding="utf-8") as config:
        config.write("  project_discovery: false\n")
    with _child():
        out = _replace(projects["skills"]["trusted", ".agents"], "body", "changed")
    assert "error" not in out, out


def test_the_parent_session_keeps_writing_project_skills(projects, monkeypatch):
    monkeypatch.setenv("TERMINAL_CWD", str(projects["trusted"]))
    results = [_replace(projects["skills"]["trusted", ".agents"], "body", "changed"),
               _replace(projects["skills"]["trusted", ".hermes"], "body", "changed"),
               _write(projects["trusted-empty"] / ".agents" / "skills" / "first" / "SKILL.md")]
    assert all("error" not in r for r in results), results


# --- other spellings of one file: case and Unicode form (macOS), case (Windows), local shares (Windows) -----------


def _respelled(tree, projects, case):
    """``(as configured, respelled)`` for a file under one skills root."""
    root, trusted, empty = tree["root"], projects["trusted"], projects["trusted-empty"]
    new = Path("alias") / "SKILL.md"
    if case == "unicode-form":  # a trusted project whose configured name is composed, typed decomposed
        composed, decomposed = (root / unicodedata.normalize(form, "caf\u00e9") for form in ("NFC", "NFD"))
        with (tree["home"] / "config.yaml").open("a", encoding="utf-8") as config:
            config.write(f"    - '{composed.as_posix()}'\n")
        return composed / ".hermes" / "skills" / new, decomposed / ".hermes" / "skills" / new
    return {
        "profile-root": (tree["skills"] / new, tree["home"] / "SKILLS" / new),
        "existing-skill-file": (tree["skill_md"], tree["home"] / "Skills" / "ops" / "Existing" / "skill.md"),
        "external-dir": (tree["external"] / new, root / "External-Skills" / new),
        "trusted-project": (trusted / ".hermes" / "skills" / new, trusted / ".HERMES" / "skills" / new),
        "uncreated-create-dir": (tree["created"] / new, root / "Created-Skills" / new),
        "uncreated-project-dir": (empty / ".agents" / "skills" / new, empty / ".Agents" / "SKILLS" / new),
    }[case]


CASE_RESPELLINGS = ["profile-root", "existing-skill-file", "external-dir", "trusted-project", "uncreated-create-dir",
                    "uncreated-project-dir"]
TOOLS = ["write_file", "patch-replace", "patch-v4a"]


def _assert_refused(tree, target, tool):
    attempt = {"write_file": lambda: _write(target), "patch-replace": lambda: _replace(target, "body", "changed"),
               "patch-v4a": lambda: _v4a(f"*** Add File: {target}\n+x")}[tool]
    before = _snapshot(tree["root"])
    with _child():
        out = attempt()
    assert "error" in out and "inside a skills directory" in out["error"], out
    assert _snapshot(tree["root"]) == before


@pytest.mark.platforms("macos", "windows")
@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("case", CASE_RESPELLINGS)
def test_a_case_respelled_skills_root_is_refused(tree, projects, case, tool):
    _assert_refused(tree, _respelled(tree, projects, case)[1], tool)


@pytest.mark.platforms("macos")
@pytest.mark.parametrize("tool", TOOLS)
def test_a_skills_root_in_the_other_unicode_form_is_refused(tree, projects, tool):
    _assert_refused(tree, _respelled(tree, projects, "unicode-form")[1], tool)


@pytest.mark.platforms("macos", "windows")
def test_a_case_respelled_inherited_root_is_refused(tree):
    """Inside a routed child the parent's profile root is known only as an inherited one."""
    stack, _, _ = _routed_child(tree)
    with stack:
        out = _write(tree["home"] / "SKILLS" / "routed" / "SKILL.md")
    assert "error" in out and "inside a skills directory" in out["error"], out


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("case", [*CASE_RESPELLINGS, "unicode-form"])
def test_a_respelled_path_is_a_different_one_on_linux(tree, projects, case):
    from tools.skill_lock import child_skill_root_refusal
    configured, respelled = _respelled(tree, projects, case)
    with _child():
        assert child_skill_root_refusal([str(configured)])
        assert child_skill_root_refusal([str(respelled)]) is None


# The share tests call the guard itself: the file tools resolve a share path before asking it, which opens SMB.

LOCAL_SPELLINGS = ["localhost", "localhost-forward-slashes", "loopback-address", "this-computer", "long-path"]


def _local_spelling(path: Path, spelling: str) -> str:
    """Another way Windows opens *path*, a file on a local drive."""
    plain = str(path)

    def share(host):
        return "\\\\" + host + "\\" + plain[0] + "$" + plain[2:]

    return {"localhost": share("localhost"), "localhost-forward-slashes": share("localhost").replace("\\", "/"),
            "loopback-address": share("127.0.0.1"), "this-computer": share(socket.gethostname()),
            "long-path": "\\\\?\\" + plain}[spelling]


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("spelling", LOCAL_SPELLINGS)
@pytest.mark.parametrize("case", ["profile-root", "external-dir", "uncreated-create-dir", "uncreated-project-dir"])
def test_a_local_share_spelling_of_a_skills_root_is_refused(tree, projects, case, spelling):
    from tools.skill_lock import child_skill_root_refusal
    configured, _ = _respelled(tree, projects, case)
    with _child():
        assert child_skill_root_refusal([_local_spelling(configured, spelling)])
        assert child_skill_root_refusal([_local_spelling(tree["project"] / "src.py", spelling)]) is None


@pytest.mark.platforms("windows")
def test_a_root_configured_as_a_local_share_covers_the_drive_path(tree):
    from tools.skill_lock import child_skill_root_refusal
    shared = tree["root"] / "shared-skills"  # not created yet
    with (tree["home"] / "config.yaml").open("a", encoding="utf-8") as config:
        config.write(f"    - '{_local_spelling(shared, 'localhost')}'\n")
    with _child():
        assert child_skill_root_refusal([str(shared / "new" / "SKILL.md")])


@pytest.mark.platforms("windows")
def test_a_share_on_another_host_is_left_as_typed():
    """String rewrite only: resolving a remote share would open a connection."""
    from tools.skill_lock import _local_path
    for path in (r"\\fileserver.example.invalid\C$\skills\x\SKILL.md", r"\\192.0.2.10\C$\skills\x\SKILL.md",
                 r"\\localhost\team\skills\x\SKILL.md"):
        assert _local_path(path) == path
