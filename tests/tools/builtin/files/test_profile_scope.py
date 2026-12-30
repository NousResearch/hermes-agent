"""``file_tools.allow_cross_profile``: read_file, search_files, write_file and patch against another
profile's home, through the tool registry (#173088).

On by default. A profile that turns it off is cut off in both directions, the default profile included.
"""

import itertools
import json
import subprocess
import sys
from pathlib import Path

import pytest

from acp_adapter.edit_approval import reset_edit_approval_requester, set_edit_approval_requester
from agent.checkpoints.manager import CheckpointManager
from agent.tool_executor import _ensure_file_checkpoint
from hermes_cli.config import _validate_config_key
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from terminal_backends.local import LocalEnvironment
from tools.builtin.files import tool as file_tools
from tools.builtin.files.operations import ShellFileOperations
from tools.calls import handle_function_call
from tools.registry import registry

_SETTING = "file_tools.allow_cross_profile"
_OFF = "file_tools:\n  allow_cross_profile: false\n"
_task = itertools.count()


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """``(root, eva, bob, work)``: the default profile's home, two named profiles, a workspace outside them."""
    root, work = tmp_path / ".hermes", tmp_path / "work"
    eva, bob = root / "profiles" / "eva", root / "profiles" / "bob"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(work))
    work.mkdir()
    for home, name in ((root, "root"), (eva, "eva"), (bob, "bob")):
        (home / "memories").mkdir(parents=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
        (home / "memories" / "MEMORY.md").write_text(f"{name} note marker\n", encoding="utf-8")
    (work / "notes.md").write_text("work note marker\n", encoding="utf-8")
    return root, eva, bob, work


def _call(home: Path, tool: str, **args) -> dict:
    """*tool* dispatched in *home*'s profile scope, each call as its own task."""
    token = set_hermes_home_override(home)
    try:
        raw = registry.dispatch(tool, args, task_id=f"profile-scope-{next(_task)}")
        return raw if isinstance(raw, dict) else json.loads(raw)
    finally:
        reset_hermes_home_override(token)


def _note(home: Path) -> Path:
    return home / "memories" / "MEMORY.md"


def _refused(result: dict, leaked: str = "note marker") -> bool:
    return _SETTING in str(result.get("error")) and leaked not in json.dumps(result)


def _v4a(*sections: str) -> str:
    return "*** Begin Patch\n" + "".join(sections) + "*** End Patch\n"


def _every_tool(caller: Path, owner: Path) -> dict[str, dict]:
    """Each file tool and patch shape aimed by *caller* at *owner*'s home."""
    note = _note(owner)
    return {
        "read_file": _call(caller, "read_file", path=str(note)),
        "read_file folder": _call(caller, "read_file", path=str(owner / "memories")),
        "search_files": _call(caller, "search_files", pattern="note marker", path=str(owner / "memories")),
        "write_file": _call(caller, "write_file", path=str(owner / "new.md"), content="written\n"),
        "write_file argument": _call(caller, "write_file", path=str(owner / "new.md"), content="written\n",
                                     cross_profile=True),
        "patch replace": _call(caller, "patch", path=str(note), old_string="note", new_string="changed"),
        "patch add": _call(caller, "patch", patch=_v4a(f"*** Add File: {owner / 'added.md'}\n+written\n")),
        "patch update": _call(caller, "patch", patch=_v4a(f"*** Update File: {note}\n@@\n-x\n+y\n")),
        "patch delete": _call(caller, "patch", patch=_v4a(f"*** Delete File: {note}\n")),
        "patch move in": _call(caller, "patch", patch=_v4a(f"*** Move File: {_note(caller)} -> {owner / 'moved.md'}\n")),
        "patch move out": _call(caller, "patch", patch=_v4a(f"*** Move File: {note} -> {caller / 'taken.md'}\n")),
    }


def _assert_cut_off(caller: Path, owner: Path) -> None:
    before = sorted(p.name for p in owner.iterdir()), _note(owner).read_text(encoding="utf-8")
    own_note = _note(caller).read_text(encoding="utf-8")
    for name, result in _every_tool(caller, owner).items():
        assert _refused(result), (name, result)
    assert (sorted(p.name for p in owner.iterdir()), _note(owner).read_text(encoding="utf-8")) == before
    assert _note(caller).read_text(encoding="utf-8") == own_note and not (caller / "taken.md").exists()


def test_profiles_reach_each_other_until_one_turns_it_off(homes):
    root, eva, bob, _work = homes
    for caller, owner, name in ((root, eva, "eva"), (eva, root, "root"), (eva, bob, "bob")):
        assert f"{name} note marker" in _call(caller, "read_file", path=str(_note(owner)))["content"]
        found = _call(caller, "search_files", pattern="note marker", path=str(owner / "memories"))
        assert f"{name} note marker" in json.dumps(found) and "_omitted" not in found
        assert not _call(caller, "write_file", path=str(owner / "new.md"), content="written\n").get("error")
        assert (owner / "new.md").read_text(encoding="utf-8") == "written\n"
        assert not _call(caller, "patch", path=str(owner / "new.md"), old_string="written",
                         new_string="patched").get("error")
        assert (owner / "new.md").read_text(encoding="utf-8") == "patched\n"


def test_profile_that_turned_it_off_is_cut_off_in_both_directions(homes):
    root, eva, bob, _work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    for caller, owner in ((root, eva), (bob, eva), (eva, root), (eva, bob)):
        _assert_cut_off(caller, owner)
    # The two that left it on still reach each other.
    assert "bob note marker" in _call(root, "read_file", path=str(_note(bob)))["content"]
    assert "root note marker" in _call(bob, "read_file", path=str(_note(root)))["content"]


def test_default_profile_can_turn_it_off_too(homes):
    root, eva, bob, _work = homes
    (root / "config.yaml").write_text(_OFF, encoding="utf-8")
    _assert_cut_off(root, eva)
    _assert_cut_off(eva, root)
    assert "bob note marker" in _call(eva, "read_file", path=str(_note(bob)))["content"]


def test_own_home_and_workspace_stay_usable(homes):
    root, eva, _bob, work = homes
    for home in (root, eva):
        (home / "config.yaml").write_text(_OFF, encoding="utf-8")
    for caller, name in ((root, "root"), (eva, "eva")):
        assert f"{name} note marker" in _call(caller, "read_file", path=str(_note(caller)))["content"]
        assert not _call(caller, "write_file", path=str(caller / "own.md"), content="mine\n").get("error")
        assert not _call(caller, "patch", path=str(caller / "own.md"), old_string="mine", new_string="ours").get("error")
        assert (caller / "own.md").read_text(encoding="utf-8") == "ours\n"
        assert "work note marker" in _call(caller, "read_file", path=str(work / "notes.md"))["content"]
        assert not _call(caller, "write_file", path=str(work / f"{name}.md"), content="w\n").get("error")
        assert "work note marker" in json.dumps(_call(caller, "search_files", pattern="note marker", path=str(work)))


def test_omitted_note_names_a_profile_only_for_a_profile_row(homes):
    root, eva, _bob, _work = homes
    (root / "auth.json").write_text("note marker\n", encoding="utf-8")
    plain = _call(root, "search_files", pattern="note marker", path=str(root))
    assert plain["_omitted"].startswith("1 result(s) omitted") and "profile" not in plain["_omitted"]
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    both = _call(root, "search_files", pattern="note marker", path=str(root))
    assert both["_omitted"].startswith("2 result(s) omitted") and _SETTING in both["_omitted"]


def test_search_from_above_leaves_the_other_profiles_rows_out(homes):
    root, eva, bob, _work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    for scope, kept in ((root, root), (root / "profiles", bob)):
        for extra in ({}, {"output_mode": "files_only"}, {"output_mode": "count"}):
            found = json.dumps(_call(root, "search_files", pattern="note marker", path=str(scope), **extra))
            assert str(_note(kept)) in found and _SETTING in found, found
            assert "eva note marker" not in found and str(eva) not in found, found
        listed = json.dumps(_call(root, "search_files", pattern="MEMORY.md", target="files", path=str(scope)))
        assert str(_note(kept)) in listed and str(eva) not in listed, listed
    # The folder a search starts in counts too: the default profile's home is not the named profile's to search.
    assert _refused(_call(eva, "search_files", pattern="note marker", path=str(root)))


@pytest.mark.parametrize("name, text, pattern", [
    ("plan.md", "quarterly zebra\n", "QUARTERLY ZEBRA"),  # the case-insensitive hint
    (".plan.md", "quarterly zebra\n", "quarterly zebra"),  # the hidden-files hint
    ("calc.md", "f(x)+1\n", "f(x)+1")])                    # the literal-text hint
def test_search_hints_do_not_name_the_other_profiles_files(homes, name, text, pattern):
    root, eva, bob, work = homes
    for home in (eva, bob):
        (home / "memories" / name).write_text(text, encoding="utf-8")
    hinted = _call(root, "search_files", pattern=pattern, path=str(root / "profiles"))
    assert str(bob / "memories" / name) in hinted["warning"] and str(eva / "memories" / name) in hinted["warning"]
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    withheld = _call(root, "search_files", pattern=pattern, path=str(root / "profiles"))
    assert _SETTING in withheld["warning"] and name not in json.dumps(withheld), withheld
    # A scope with no closed home in it keeps its hints.
    assert str(bob / "memories" / name) in _call(root, "search_files", pattern=pattern, path=str(bob))["warning"]
    assert str(eva / "memories" / name) in _call(eva, "search_files", pattern=pattern, path=str(eva))["warning"]
    # Each part of a several-paths string is a scope of its own.
    joined = _call(root, "search_files", pattern=pattern, path=f"{work},{root / 'profiles'}")
    assert _SETTING in joined["warning"] and name not in json.dumps(joined), joined


def test_profile_that_turned_it_off_gets_no_notes_about_other_homes_either(homes, tmp_path):
    root, eva, _bob, _work = homes
    (root / "memories" / "plan.md").write_text("quarterly zebra\n", encoding="utf-8")
    shown = _call(eva, "search_files", pattern="quarterly zebra", path=str(tmp_path))
    assert str(root / "memories" / "plan.md") in shown["warning"]  # the hidden-files hint
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    withheld = _call(eva, "search_files", pattern="quarterly zebra", path=str(tmp_path))
    assert "plan.md" not in json.dumps(withheld), withheld


@pytest.fixture
def shell_in(homes):
    """Leaves the terminal environment that every task here shares in another folder, as another session's ``cd`` does."""
    env = file_tools._get_file_ops("default").env
    before = env.cwd

    def move(folder: Path) -> None:
        env.cwd = str(folder)

    yield move
    env.cwd = before


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("path", [
    ".", "memories", "memories,missing", "missing memories", "missing", "~/../nowhere/x y", ".,/nonexistent", ". /nonexistent",
    "{work}/gone memories"])
@pytest.mark.parametrize("pattern", ["note marker", "NOTE MARKER", "marker nowhere"])
def test_search_walks_the_folder_that_was_judged_not_the_shells(homes, shell_in, path, pattern):
    root, eva, _bob, work = homes
    path = path.format(work=work)
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    (eva / "memories" / ".hidden.md").write_text("note marker\n", encoding="utf-8")
    for folder in (eva, root):  # in the closed home, and above it where rows would be named relative to the shell's folder
        shell_in(folder)
        for extra in ({}, {"output_mode": "files_only"}, {"output_mode": "count"}, {"target": "files", "pattern": "*.md"}):
            found = json.dumps(_call(root, "search_files", **{"pattern": pattern, "path": path, **extra}))
            assert "eva note" not in found and "MEMORY.md" not in found and ".hidden.md" not in found, (folder, extra, found)
    if pattern == "note marker" and path[0] == ".":
        assert "work note marker" in json.dumps(_call(root, "search_files", pattern=pattern, path=path))
    if path == "missing":
        assert _call(root, "search_files", pattern=pattern, path=path)["error"] == "Path not found: missing"


@pytest.mark.platforms("linux")
def test_absolute_path_that_means_another_folder_in_the_shell(homes, shell_in):
    """``/proc/self/cwd`` is this process's folder when it is judged and the shell's when the shell walks it."""
    root, eva, _bob, _work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    shell_in(eva / "memories")
    for extra in ({"file_glob": "MEMORY.md"}, {"target": "files", "pattern": "MEMORY.md"}):
        found = json.dumps(_call(root, "search_files", **{"pattern": "eva note marker", "path": "/proc/self/cwd", **extra}))
        assert "MEMORY.md" not in found, found


@pytest.mark.platforms("posix")
def test_several_relative_paths_below_a_folder_with_a_comma_are_not_split_again(homes, shell_in, tmp_path, monkeypatch):
    root, eva, _bob, _work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    base = tmp_path / "x,memories"
    (base / "sub").mkdir(parents=True)
    monkeypatch.setenv("TERMINAL_CWD", str(base))
    shell_in(eva)
    assert "one path per call" in _call(root, "search_files", pattern="note marker", path="sub other")["error"]


@pytest.mark.platforms("posix")
def test_relative_search_is_unchanged_while_no_profile_turned_it_off(homes):
    root, _eva, _bob, work = homes
    assert _call(root, "search_files", pattern="note marker", path=".", output_mode="files_only")["files"] == ["./notes.md"]
    (root / "config.yaml").write_text(_OFF, encoding="utf-8")
    spelled = _call(root, "search_files", pattern="note marker", path=".", output_mode="files_only")
    assert spelled["files"] == [str(work / "notes.md")]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("backend", ["docker", "ssh"])
def test_paths_of_another_machine_are_not_judged_by_this_hosts_homes(homes, monkeypatch, backend):
    """A container keeps a profile's own files under ``/root/.hermes``, which is the default home of a host run as root."""
    root, eva, _bob, work = homes

    class ElsewhereEnv(LocalEnvironment):
        uses_host_filesystem = False

    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    ops = ShellFileOperations(ElsewhereEnv(cwd=str(work)), cwd=str(work))
    monkeypatch.setattr(file_tools, "_get_file_ops", lambda task_id="default": ops)
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.setenv("TERMINAL_CWD", str(root / "memories"))
    assert "root note marker" in _call(eva, "read_file", path=str(_note(root)))["content"]
    assert "root note marker" in json.dumps(_call(eva, "search_files", pattern="note marker", path=str(root / "memories")))
    assert not _call(eva, "write_file", path=str(root / "new.md"), content="written\n").get("error")
    spaced = work / "My Project"  # a part of its name alone would resolve into the other home
    spaced.mkdir()
    (spaced / "a.md").write_text("spaced note marker\n", encoding="utf-8")
    assert "spaced note marker" in json.dumps(_call(eva, "search_files", pattern="note marker", path=str(spaced)))


@pytest.mark.platforms("posix")
def test_editor_is_not_shown_a_file_the_tool_refuses(homes):
    root, eva, _bob, work = homes
    link = eva / "memories" / "shared.md"
    link.symlink_to(work / "notes.md")
    (work / "into.md").symlink_to(_note(eva))
    note, shown = _note(eva), []
    calls = [
        ("write_file", {"path": str(note), "content": "x\n"}), ("write_file", {"path": str(work / "into.md"), "content": "x\n"}),
        ("patch", {"path": str(note), "old_string": "note", "new_string": "changed"}),
        ("patch", {"patch": _v4a(f"*** Update File: {note}\n@@\n-eva note marker\n+x\n")}),
        ("patch", {"patch": _v4a(f"*** Delete File: {link}\n")}),
        ("patch", {"patch": _v4a(f"*** Move File: {link} -> {work / 'taken.md'}\n")}),
        ("patch", {"patch": _v4a(f"*** Move File: {work / 'notes.md'} -> {eva / 'put.md'}\n")}),
        # An empty header hides the next line from the header patterns, not from the parser that fills the diffs.
        ("patch", {"patch": _v4a(f"*** Update File:\n*** Update File: {note}\n@@\n-eva note marker\n+x\n")}),
        ("patch", {"patch": f"*** Update File: {note}\n" + _v4a()}),  # and the parser skips what the patterns find here
        ("patch", {"mode": "patch", "path": str(note), "patch": _v4a(f"*** Delete File: {work / 'notes.md'}\n")}),
    ]
    approval = set_edit_approval_requester(lambda proposal: shown.append(proposal.old_text) or False)
    home = set_hermes_home_override(root)
    try:
        handle_function_call(*calls[0], task_id="editor")
        assert shown == ["eva note marker\n"]  # nobody turned it off
        (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
        for name, args in calls:
            assert _refused(json.loads(handle_function_call(name, args, task_id="editor"))), args
        assert len(shown) == 1
        for own in (_note(root), work / "notes.md"):
            handle_function_call("write_file", {"path": str(own), "content": "x\n"}, task_id="editor")
        assert shown[1:] == ["root note marker\n", "work note marker\n"]
    finally:
        reset_hermes_home_override(home)
        reset_edit_approval_requester(approval)


def test_editor_process_from_before_an_update_still_reads(homes, monkeypatch):
    """Its loaded ``agent.display`` is older than the approval module, which it imports from disk on its first turn."""
    _root, _eva, _bob, work = homes
    monkeypatch.delattr("agent.display.edit_runs_on_local_backend")
    approval = set_edit_approval_requester(lambda proposal: False)
    try:
        result = json.loads(handle_function_call("read_file", {"path": str(work / "notes.md")}, task_id="editor"))
        assert "work note marker" in result["content"]
    finally:
        reset_edit_approval_requester(approval)


@pytest.mark.platforms("posix")
def test_editor_diff_is_judged_where_it_is_read(homes, monkeypatch):
    """The diff takes a relative path from the default task's folder, also when the call's own task stands elsewhere."""
    from tools.terminal_tool import clear_session_cwd, record_session_cwd
    root, eva, _bob, work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", str(eva / "memories"))
    shown = []
    approval = set_edit_approval_requester(lambda proposal: shown.append(proposal.old_text) or False)
    home = set_hermes_home_override(root)
    record_session_cwd("editor-child", str(work))
    try:
        result = json.loads(handle_function_call("write_file", {"path": "MEMORY.md", "content": "x\n"}, task_id="editor-child"))
        assert _refused(result) and not shown
    finally:
        clear_session_cwd("editor-child")
        reset_hermes_home_override(home)
        reset_edit_approval_requester(approval)


@pytest.mark.platforms("posix")
def test_refused_edit_leaves_no_checkpoint_of_the_other_home(homes):
    root, eva, bob, _work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    link = eva / "memories" / "up.md"  # refused for its own place; the folder it leads to holds the closed home
    link.symlink_to(root / "top.md")
    (root / "top.md").write_text("top\n", encoding="utf-8")

    class Agent:
        _checkpoint_mgr = CheckpointManager(enabled=True)

    home = set_hermes_home_override(root)
    try:
        for owner, kept in ((bob, True), (eva, False)):
            _ensure_file_checkpoint(Agent, "write_file", {"path": str(_note(owner))}, "default")
            folder = Agent._checkpoint_mgr.get_working_dir_for_path(str(_note(owner)))
            assert bool(Agent._checkpoint_mgr.list_checkpoints(folder)) is kept
        _ensure_file_checkpoint(Agent, "write_file", {"path": str(link)}, "default")
        assert not Agent._checkpoint_mgr.list_checkpoints(Agent._checkpoint_mgr.get_working_dir_for_path(str(root / "top.md")))
    finally:
        reset_hermes_home_override(home)


def test_folder_with_a_space_in_its_name_is_one_path(homes, tmp_path, monkeypatch):
    root, eva, _bob, _work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    spaced = tmp_path / "My memories"
    spaced.mkdir()
    (spaced / "a.md").write_text("spaced note marker\n", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", str(eva))  # "memories" alone would resolve into the closed home
    found = _call(root, "search_files", pattern="note marker", path=str(spaced))
    assert "spaced note marker" in json.dumps(found), found


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("extra", [{"pattern": "note marker"}, {"pattern": "MEMORY.md", "target": "files"}])
def test_skipped_folder_note_does_not_name_the_other_profiles_folders(homes, extra):
    root, eva, _bob, _work = homes
    private = eva / "memories" / "private-folder"
    private.mkdir()
    private.chmod(0)
    try:
        assert "private-folder" in json.dumps(_call(root, "search_files", path=str(root), **extra))
        (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
        assert "private-folder" not in json.dumps(_call(root, "search_files", path=str(root), **extra))
    finally:
        private.chmod(0o700)


@pytest.mark.parametrize("pattern", ["note marker", "NOTE MARKER"])
def test_several_paths_in_one_string_are_each_judged(homes, pattern):
    root, eva, bob, work = homes
    both = _call(root, "search_files", pattern="note marker", path=f"{work},{bob / 'memories'}")
    assert "work note marker" in json.dumps(both) and "bob note marker" in json.dumps(both)
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    for joined in (f"{work},{eva / 'memories'}", f"{work} {eva / 'memories'}"):
        assert _refused(_call(root, "search_files", pattern=pattern, path=joined), "MEMORY.md"), joined


@pytest.mark.platforms("posix")
def test_link_stored_in_the_other_home_is_not_deleted_or_moved(homes):
    root, eva, _bob, work = homes
    link = eva / "memories" / "shared.md"
    link.symlink_to(work / "notes.md")
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    assert _refused(_call(root, "patch", patch=_v4a(f"*** Delete File: {link}\n")))
    assert _refused(_call(root, "patch", patch=_v4a(f"*** Move File: {link} -> {root / 'taken.md'}\n")))
    assert link.is_symlink() and not (root / "taken.md").exists()


def test_setting_takes_the_profiles_own_env_reference(homes):
    root, eva, _bob, _work = homes
    (eva / "config.yaml").write_text("file_tools:\n  allow_cross_profile: ${XPROF_FILES}\n", encoding="utf-8")
    (root / ".env").write_text("XPROF_FILES=true\n", encoding="utf-8")
    assert _refused(_call(root, "read_file", path=str(_note(eva))))
    (eva / ".env").write_text("XPROF_FILES=true\n", encoding="utf-8")
    assert "eva note marker" in _call(root, "read_file", path=str(_note(eva)))["content"]


def test_both_keys_of_the_section_are_recognised():
    assert _validate_config_key("file_tools.allow_cross_profile")[0]
    assert _validate_config_key("file_tools.hosted_ocr")[0]
    assert not _validate_config_key("file_tools.allow_cross_profiles")[0]


def test_file_tools_do_not_bring_session_search_into_a_process(tmp_path):
    """A safe worker loads the file tools without ``session_search``; the setting's reader must not register it."""
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(Path(__file__).parents[4])!r})\n"
        "import tools.builtin.files.tool\n"
        "from tools.registry import registry\n"
        "print('registered' if registry.get_entry('session_search') else 'absent')\n", encoding="utf-8")
    done = subprocess.run([sys.executable, str(probe)], capture_output=True, text=True, timeout=120, check=False)
    assert done.stdout.strip().splitlines()[-1:] == ["absent"], done.stderr[-2000:]


@pytest.mark.platforms("posix")
def test_links_and_other_spellings_do_not_get_around_it(homes):
    root, eva, _bob, work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    (work / "link.md").symlink_to(_note(eva))
    (work / "folder").symlink_to(eva)
    spellings = (work / "link.md", work / "folder" / "memories" / "MEMORY.md",
                 root / "memories" / ".." / "profiles" / "eva" / "memories" / "MEMORY.md",
                 Path("..") / ".hermes" / "profiles" / "eva" / "memories" / "MEMORY.md")
    for spelling in spellings:
        assert _refused(_call(root, "read_file", path=str(spelling))), spelling
        assert _refused(_call(root, "patch", path=str(spelling), old_string="note", new_string="changed")), spelling
    assert _refused(_call(root, "write_file", path=str(work / "folder" / "new.md"), content="written\n"))
    assert "eva note marker" not in json.dumps(_call(root, "search_files", pattern="note marker", path=str(work)))
    assert _note(eva).read_text(encoding="utf-8") == "eva note marker\n" and not (eva / "new.md").exists()


@pytest.mark.platforms("posix")
def test_profile_home_linked_out_of_the_root_is_still_that_profiles(homes, tmp_path):
    root, eva, _bob, _work = homes
    (eva / "config.yaml").write_text(_OFF, encoding="utf-8")
    moved = tmp_path / "elsewhere"
    eva.rename(moved)
    eva.symlink_to(moved)
    for spelling in (_note(eva), _note(moved)):
        assert _refused(_call(root, "read_file", path=str(spelling))), spelling
    assert "eva note marker" in _call(eva, "read_file", path=str(_note(moved)))["content"]


@pytest.mark.parametrize("text", [
    "file_tools:\n  allow_cross_profile:\n", 'file_tools:\n  allow_cross_profile: "no"\n',
    "file_tools:\n  allow_cross_profile: [false]\n", "file_tools: [broken\n", "- a list\n"])
def test_unreadable_or_odd_setting_refuses(homes, text):
    root, eva, _bob, _work = homes
    (eva / "config.yaml").write_text(text, encoding="utf-8")
    assert _refused(_call(root, "read_file", path=str(_note(eva))))
    assert _refused(_call(eva, "read_file", path=str(_note(root))))


@pytest.mark.parametrize("text", [
    None, "", "file_tools:\n", "file_tools:\n  allow_cross_profile: true\n",
    'file_tools:\n  allow_cross_profile: "true"\n', "session_search:\n  allow_cross_profile: false\n"])
def test_absent_or_true_setting_allows(homes, text):
    root, eva, _bob, _work = homes
    if text is None:
        (eva / "config.yaml").unlink()
    else:
        (eva / "config.yaml").write_text(text, encoding="utf-8")
    assert "eva note marker" in _call(root, "read_file", path=str(_note(eva)))["content"]
    assert "root note marker" in _call(eva, "read_file", path=str(_note(root)))["content"]
