"""Which existing files ``write_file`` and ``patch`` replace, and that a multi-file patch is applied whole or not at
all when it moves links or files someone else owns."""

import contextlib
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.tool import patch_tool, read_file_tool, write_file_tool

pytestmark = pytest.mark.platforms("posix")
not_root = pytest.mark.skipif(getattr(os, "geteuid", lambda: 0)() == 0, reason="root may write any file")


def _j(raw):
    return json.loads(raw)


def _update(path, old="old", new="new"):
    return f"*** Update File: {path}\n@@\n-{old}\n+{new}\n"


def _move(source, target):
    return f"*** Move File: {source} -> {target}\n"


def _delete(path):
    return f"*** Delete File: {path}\n"


def _files(root):
    """Every file and link below ``root``, a link with its text."""
    return {str(p.relative_to(root)):
            f"-> {os.readlink(p)}" if p.is_symlink() else p.read_text(encoding="utf-8").strip() for p in root.rglob("*") if p.is_symlink() or p.is_file()}


def _patch(*operations, tool=True):
    """The error, or None, of a patch that first edits ``open.txt``. The patch tool follows the links in Update and
    Add paths before the patch runs; the file layer below it (``tool=False``) gets them as written."""
    patch = "*** Begin Patch\n" + _update("open.txt") + "".join(operations) + "*** End Patch"
    if tool:
        return _j(patch_tool(patch=patch, task_id="perm")).get("error")
    return ShellFileOperations(LocalEnvironment(cwd=os.getcwd()), cwd=os.getcwd()).patch_v4a(patch).error


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A project with ``open.txt`` and the folders ``a`` and ``b``, opened through a symlinked folder."""
    real, alias = tmp_path / "root", tmp_path / "alias"
    for name in ("a", "b"):
        (real / name).mkdir(parents=True)
    (real / "open.txt").write_text("old\n", encoding="utf-8")
    alias.symlink_to(real)
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(alias))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "1")
    monkeypatch.chdir(alias)
    return real


@pytest.fixture
def linked(root):
    """``a/link`` and, once moved, ``b/link`` each point to the ``target`` beside them."""
    for name in ("a", "b"):
        (root / name / "target").write_text("old\n", encoding="utf-8")
    (root / "a/link").symlink_to("target")
    return root


@pytest.fixture
def someone_elses(monkeypatch):
    """Report chosen paths as another user's, or on another file system (no root here). All else is the real answer,
    so a file that replaces one of them is this user's."""
    real_stat, faked = os.stat, {}

    def fake_stat(path, *args, **kwargs):
        st = real_stat(path, *args, **kwargs)
        fields = list(st)
        for index, value in faked.get(st.st_ino, {}).items():
            fields[index] = value
        return os.stat_result(fields) if st.st_ino in faked else st

    def mark(path, *, device=None):
        st = real_stat(path)
        faked[st.st_ino] = {stat.ST_DEV: device} if device else {stat.ST_UID: os.geteuid() + 1}

    monkeypatch.setattr(os, "stat", fake_stat)
    return mark


@not_root
@pytest.mark.parametrize("native", ["1", "0"], ids=["native", "shell"])
def test_the_read_only_refusal_names_the_file_and_the_way_out(root, monkeypatch, native):
    """It named the writer's temp file, or only "Permission denied", and offered no next step."""
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    locked = root / "locked.txt"
    locked.write_text("old\n", encoding="utf-8")
    locked.chmod(0o444)
    _j(read_file_tool(str(locked), task_id="ro"))
    for raw in (write_file_tool(str(locked), "new\n", task_id="ro"),
                patch_tool(path=str(locked), old_string="old", new_string="new", task_id="ro")):
        error = _j(raw)["error"]
        assert f"{locked} is marked read-only" in error
        assert "was not changed" in error and "chmod u+w" in error and ".hermes-tmp" not in error
    assert locked.read_text(encoding="utf-8") == "old\n"
    locked.chmod(0o644)  # the advice works
    assert "error" not in _j(patch_tool(path=str(locked), old_string="old", new_string="new", task_id="ro"))
    assert locked.read_text(encoding="utf-8") == "new\n"


@not_root
@pytest.mark.parametrize("native", ["1", "0"], ids=["native", "shell"])
def test_a_folder_that_takes_no_new_file_is_named_instead_of_the_temp(root, monkeypatch, native):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    (root / "a").chmod(0o555)
    try:
        error = _j(write_file_tool(str(root / "a/new.txt"), "x\n", task_id="perm"))["error"]
    finally:
        (root / "a").chmod(0o755)
    assert "Permission denied" in error and str(root / "a/new.txt") in error
    assert f"no file can be created in its folder {root / 'a'}" in error and ".hermes-tmp" not in error


@not_root
@pytest.mark.parametrize("native", ["1", "0"], ids=["native", "shell"])
def test_a_writable_file_in_a_folder_that_takes_no_new_file_is_edited_in_place(root, monkeypatch, native):
    """As for one file of this user's in a root-owned folder: replacing it is impossible, writing it is not."""
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    conf = root / "a/app.conf"
    conf.write_text("old, and a longer line than the new one\n", encoding="utf-8")
    conf.chmod(0o640)
    (root / "a").chmod(0o555)
    try:
        _j(read_file_tool(str(conf), task_id="perm"))
        written = _j(write_file_tool(str(conf), "old\n", task_id="perm"))
        patched = _j(patch_tool(path=str(conf), old_string="old", new_string="new", task_id="perm"))
    finally:
        (root / "a").chmod(0o755)
    assert "error" not in written and "error" not in patched, (written, patched)
    assert _files(root / "a") == {"app.conf": "new"} and stat.S_IMODE(conf.stat().st_mode) == 0o640


@not_root
def test_a_folder_named_like_the_staged_copy_keeps_modes_and_the_read_only_mark(root, monkeypatch):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    folder = root / "a/project.hermes-copy.v1"
    folder.mkdir()
    for name, mode in (("run.sh", 0o755), ("kept.txt", 0o444)):
        (folder / name).write_text("old\n", encoding="utf-8")
        (folder / name).chmod(mode)
        _j(read_file_tool(str(folder / name), task_id="perm"))
    assert "error" not in _j(write_file_tool(str(folder / "run.sh"), "new\n", task_id="perm"))
    assert "error" in _j(write_file_tool(str(folder / "kept.txt"), "new\n", task_id="perm"))
    assert stat.S_IMODE((folder / "run.sh").stat().st_mode) == 0o755
    assert (folder / "kept.txt").read_text(encoding="utf-8") == "old\n"


@not_root
@pytest.mark.parametrize("shim,ends", [
    ('case "$1" in */.hermes-copy.*) printf partial; exit 1;; esac; exec {cat} "$@"', "write failed, original restored"),
    ('case "$1" in */.hermes-copy.*) printf partial; exit 1;; */.hermes-old.*) exit 1;; esac; exec {cat} "$@"', "original saved at"),
], ids=["restored", "restore-fails-too"])
def test_a_shell_copy_that_stops_half_way_never_loses_the_original(root, monkeypatch, shim, ends):
    ops, scripts = ShellFileOperations(LocalEnvironment(cwd=str(root))), []
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    monkeypatch.setattr(ops, "_exec", lambda script, **_: scripts.append(script))
    conf, shims, staging = root / "a/app.conf", root / "bin", root / "staging"
    conf.write_text("port=8080\n", encoding="utf-8")
    for folder in (shims, staging):
        folder.mkdir()
    (shims / "cat").write_text("#!/bin/sh\n" + shim.format(cat=shutil.which("cat")) + "\n", encoding="utf-8")
    (shims / "cat").chmod(0o755)
    with contextlib.suppress(Exception):
        ops._atomic_write(str(conf), "port=9090\n")
    (root / "a").chmod(0o555)
    try:
        done = subprocess.run(["sh", "-c", scripts[0]], check=False, input="port=9090\n", capture_output=True, encoding="utf-8",
                              env={"PATH": f"{shims}:{os.environ['PATH']}", "TMPDIR": str(staging)})
    finally:
        (root / "a").chmod(0o755)
    assert done.returncode != 0 and ends in done.stdout, (done.stdout, done.stderr)
    kept = conf if "restored" in ends else Path(done.stdout.rpartition(" at ")[2])
    assert kept.read_text(encoding="utf-8") == "port=8080\n"


def _foreign(root, someone_elses, name="shared/foreign.txt"):
    path = root / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("old\n", encoding="utf-8")
    path.chmod(0o444)  # this user may not write it, as with root's 0644
    someone_elses(path)
    return path


@not_root
@pytest.mark.parametrize("folder_mode, written", [(0o755, True), (0o555, False), (0o1777, False)],
                         ids=["own-folder", "locked-folder", "sticky-folder"])
@pytest.mark.parametrize("moved", [False, True], ids=["in-place", "moved-there"])
def test_a_file_someone_else_owns_is_written_where_its_final_folder_allows_it(root, someone_elses, folder_mode, written,
                                                                               moved):
    """A container leaves root's files in the user's project. Nobody marked them read-only, so they are replaced;
    where the folder the edit happens in forbids that, the whole patch is refused up front."""
    foreign = _foreign(root, someone_elses, "a/foreign.txt" if moved else "shared/foreign.txt")
    shared = root / "shared"
    shared.mkdir(exist_ok=True)
    if folder_mode & stat.S_ISVTX:
        someone_elses(shared)
    shared.chmod(folder_mode)
    before = _files(root)
    error = _patch(_move("a/foreign.txt", "shared/foreign.txt") if moved else "", _update("shared/foreign.txt"))
    shared.chmod(0o755)
    if written:
        assert error is None and _files(root) == {"open.txt": "new", "shared/foreign.txt": "new"}
    else:
        assert "no files were modified" in error and "Permission denied" in error and "chmod" not in error
        assert _files(root) == before and foreign.exists()


@not_root
def test_a_folder_the_patch_creates_does_not_take_the_sticky_bit_above_it(root, someone_elses):
    """As in /tmp/new-project: the new folder is this user's, so the moved file can be replaced there."""
    _foreign(root, someone_elses, "a/foreign.txt")
    shared = root / "shared"
    shared.mkdir()
    someone_elses(shared)
    shared.chmod(0o1777)
    assert _patch("*** Add File: shared/new/notes\n+x\n", _move("a/foreign.txt", "shared/new/f"), _update("shared/new/f")) is None
    assert _files(root) == {"open.txt": "new", "shared/new/notes": "x", "shared/new/f": "new"}


@not_root
def test_move_from_locked_folder_refuses_entire_patch(root, someone_elses):
    source = _foreign(root, someone_elses)
    before = _files(root)
    source.parent.chmod(0o555)
    try:
        error = _patch(_move("shared/foreign.txt", "b/f"), _update("b/f"))
    finally:
        source.parent.chmod(0o755)
    assert _files(root) == before, error
    assert "no files were modified" in error


@not_root
@pytest.mark.parametrize("moved", [False, True], ids=["edited", "moved"])
def test_someone_elses_file_mounted_on_its_own_is_refused_up_front(root, someone_elses, monkeypatch, moved):
    """The folder is writable, but the kernel refuses to rename or replace a mount point."""
    from tools.builtin.files import native
    foreign = _foreign(root, someone_elses)
    monkeypatch.setattr(native, "is_mount_point", lambda path: path == str(foreign))
    before = _files(root)
    error = _patch(_move("shared/foreign.txt", "b/f") if moved else _update("shared/foreign.txt"))
    assert "no files were modified" in error and _files(root) == before


@not_root
def test_a_moved_file_does_not_depend_on_the_folder_it_leaves(root, someone_elses):
    """A sticky folder of someone else's stops this move itself, so only the check of the edit is asked here."""
    from tools.builtin.files.native import write_refusal
    foreign = _foreign(root, someone_elses)
    someone_elses(root / "shared")
    (root / "shared").chmod(0o1777)
    assert write_refusal(str(foreign)) and write_refusal(str(root / "b/f"), [str(foreign)]) is None


@not_root
@pytest.mark.parametrize("tool", ["write", "replace", "patch"])
def test_someone_elses_read_only_file_can_be_edited_twice(root, someone_elses, tool):
    """The replacement is this user's, but kept the other owner's 0444, so the second edit was refused."""
    foreign = _foreign(root, someone_elses)
    if tool == "patch":
        assert _patch(_update("shared/foreign.txt", "old", "mid"), _update("shared/foreign.txt", "mid", "new")) is None
    else:
        _j(read_file_tool(str(foreign), task_id="perm"))
        for old, new in (("old", "mid"), ("mid", "new")):
            result = _j(write_file_tool(str(foreign), new + "\n", task_id="perm") if tool == "write" else
                        patch_tool(path=str(foreign), old_string=old, new_string=new, task_id="perm"))
            assert not result.get("error"), result
    assert foreign.read_text(encoding="utf-8") == "new\n"
    assert stat.S_IMODE(foreign.stat().st_mode) == 0o644


@not_root
@pytest.mark.parametrize("target", ["b/f", "b/new/f"], ids=["existing-folder", "folder-the-patch-creates"])
@pytest.mark.parametrize("back", [False, True], ids=["one-move", "there-and-back"])
def test_a_read_only_copy_on_another_file_system_is_refused_up_front(root, someone_elses, target, back):
    """There ``mv`` leaves a 0444 copy that belongs to this user, which the edit then has to refuse."""
    _foreign(root, someone_elses)
    someone_elses(root / "b", device=1)
    before = _files(root)
    error = _patch("*** Add File: b/new/other\n+x\n", _move("shared/foreign.txt", target),
                   _move(target, "a/f") if back else "", _update("a/f" if back else target))
    assert "no files were modified" in error and "chmod u+w" in error
    assert _files(root) == before


_THROUGH_A_CHANGED_LINK = {
    "edit": [_move("a/link", "b/link"), _update("b/link")],
    "edited-before-the-move": [_update("a/link", "old", "mid"), _move("a/link", "b/link"), _update("b/link", "mid")],
    "link-to-a-moved-link": [_move("a/hop", "b/hop"), _move("a/chain", "b/chain"), _update("b/chain")],
    "same-file-through-another-link": [_update("b/other", "old", "mid"), _move("a/link", "b/link"), _update("b/link")],
    "other-link-after-the-move": [_move("a/link", "b/link"), _update("b/link", "old", "mid"), _update("b/other")],
    "delete-after-the-move": [_move("a/link", "b/link"), _delete("b/target"), _delete("b/link")],
    "second-move": [_move("a/link", "b/link"), _move("b/link", "link")],
    "path-below": [_move("a/link", "b/link"), "*** Add File: b/link/deep/file\n+x\n"],
    "unmoved-link-to-a-moved-link": [_move("a/link", "b/link"), _delete("a/to-link")],
    "unmoved-link-to-a-deleted-link": [_delete("a/link"), _delete("a/to-link")],
    "edit-of-an-unmoved-link-to-a-moved-link": [_move("a/link", "b/link"), _update("a/to-link")],
    "absolute-link-to-a-moved-link": [_move("a/absolute", "b/absolute"), _move("a/link", "b/link"),
                                      _update("b/absolute")],
}


@pytest.mark.parametrize("tool", [True, False], ids=["tool", "file-layer"])
@pytest.mark.parametrize("target", ["same-text", "other-text", "missing"])
@pytest.mark.parametrize("case", _THROUGH_A_CHANGED_LINK)
def test_a_patch_that_goes_on_through_a_link_it_changed_is_refused_whole(linked, case, target, tool):
    """What such a path reaches is only known after the move, so these stopped with half the patch on disk."""
    for link, text in {"a/hop": "target", "a/chain": "hop", "a/to-link": "link", "b/other": "target",
                       "a/absolute": str(linked / "a/link")}.items():
        (linked / link).symlink_to(text)
    operations = _THROUGH_A_CHANGED_LINK[case]
    if target == "missing" and any("b/other" in op or "b/target" in op for op in operations):
        pytest.skip("the patch itself names the missing file")
    if target == "other-text":
        (linked / "b/target").write_text("something else\n", encoding="utf-8")
    elif target == "missing":
        (linked / "b/target").unlink()
    before = _files(linked)
    error = _patch(*operations, tool=tool)
    if tool and case.startswith("edit-of-an-unmoved"):  # the tool already sent it to the file the link reached
        assert error is None and _files(linked)["a/target"] == "new"
        return
    assert "no files were modified" in (error or "") and _files(linked) == before
    if target == "same-text":
        assert "Send the move or delete first, then the rest as a second patch" in error


def test_the_advice_for_a_moved_link_works(linked):
    assert _patch(_move("a/link", "b/link")) is None
    assert _files(linked) == {"open.txt": "new", "a/target": "old", "b/target": "old", "b/link": "-> target"}
    result = _j(patch_tool(patch="*** Begin Patch\n" + _update("b/link") + "*** End Patch", task_id="perm"))
    assert not result.get("error") and _files(linked)["b/target"] == "new"


@pytest.mark.parametrize("operations, changed", [
    ([_move("a/link", "b/link"), _update("b/target")], {"b/link": "-> target", "b/target": "new"}),
    ([_update("a/link"), _move("a/link", "b/link")], {"b/link": "-> target", "a/target": "new"}),
    ([_delete("a/link"), "*** Add File: a/link\n+old\n", _update("a/link")], {"a/link": "new"}),
    ([_move("a/link", "b/link"), "*** Add File: a/link\n+old\n", _update("a/link")],
     {"a/link": "new", "b/link": "-> target"}),
], ids=["target-by-its-own-name", "edited-before-the-move", "deleted-link-becomes-a-file", "moved-link-becomes-a-file"])
def test_a_patch_that_does_not_go_through_the_changed_link_is_applied_whole(linked, operations, changed):
    before = {name: text for name, text in _files(linked).items() if name != "a/link"}
    assert _patch(*operations, tool="*** Add File: a/link\n+old\n" not in operations) is None
    assert _files(linked) == before | {"open.txt": "new"} | changed
