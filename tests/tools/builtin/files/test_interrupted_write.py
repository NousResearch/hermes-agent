"""A write whose content stops halfway leaves the existing file alone, on every shell backend, and a
whole one keeps the file's mode."""

import stat

import pytest

from hermes_cli.ssh_workspace_fs import SshWorkspaceFs, SshWorkspaceFsError
from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations


class _RemoteShell:
    """A shell backend that is not the local one; while ``cut`` is set only half of stdin arrives, then
    EOF: what the remote end sees when the connection drops."""

    timeout = 30

    def __init__(self, cwd):
        self.cwd = self._remote_home = str(cwd)
        self.cut = False
        self._bash = LocalEnvironment(cwd=self.cwd)

    def execute(self, command, cwd="", *, stdin_data=None, **kwargs):
        if self.cut and stdin_data:
            stdin_data = stdin_data[:len(stdin_data) // 2]
        # A fixed umask: under the host's own 077 every new file is private anyway.
        return self._bash.execute(f"umask 022\n{command}", cwd or self.cwd, stdin_data=stdin_data, **kwargs)


def _agent_write(shell, path, content):
    return ShellFileOperations(shell, cwd=shell.cwd).write_file(path, content).error


def _editor_save(shell, path, content):
    try:
        SshWorkspaceFs(shell).write_text(path, content, max_bytes=10_000)  # windows-footgun: ok — not a Path
    except SshWorkspaceFsError as exc:
        return exc.code


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("write", [_agent_write, _editor_save])
def test_content_cut_off_halfway_leaves_the_file_alone(tmp_path, write):
    folder = tmp_path / "project"
    folder.mkdir()
    shell, target = _RemoteShell(folder), folder / "notes.txt"
    target.write_text("old\n", encoding="utf-8")
    new = "héllo wörld\n" * 50
    shell.cut = True
    assert write(shell, str(target), new)
    assert target.read_bytes() == b"old\n"
    assert [p.name for p in folder.iterdir()] == ["notes.txt"]
    shell.cut = False
    assert not write(shell, str(target), new)
    assert target.read_bytes() == new.encode()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("write", [_agent_write, _editor_save])
@pytest.mark.parametrize("mode", [0o600, 0o755, 0o640])
def test_a_write_keeps_the_mode_of_the_file_it_replaces(tmp_path, write, mode):
    """A private file must not come back readable by others, nor a script without its exec bit."""
    shell, target = _RemoteShell(tmp_path), tmp_path / "deploy.sh"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(mode)
    assert not write(shell, str(target), "new\n")
    assert target.read_text(encoding="utf-8") == "new\n"
    assert stat.S_IMODE(target.stat().st_mode) == mode


@pytest.mark.platforms("posix")
def test_an_editor_save_over_a_link_to_a_private_file_stays_private(tmp_path):
    """The save swaps the link for a file, which holds what the private file held."""
    shell, private, link = _RemoteShell(tmp_path), tmp_path / "private.txt", tmp_path / "link.txt"
    private.write_text("old\n", encoding="utf-8")
    private.chmod(0o600)
    link.symlink_to(private)
    assert not _editor_save(shell, str(link), "new\n")
    assert link.read_text(encoding="utf-8") == "new\n"
    assert stat.S_IMODE(link.stat().st_mode) == 0o600


def _spy(shell, folder, name, script):
    """Put a program *name* first on the shell's PATH: *script*, then the real one."""
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(f'#!/bin/sh\n{script}\nPATH="$REAL_PATH" exec {name} "$@"\n', encoding="utf-8")
    (folder / name).chmod(0o755)
    run = shell.execute
    shell.execute = lambda command, *args, **kwargs: run(
        f'export REAL_PATH="${{REAL_PATH:-$PATH}}" PATH="{folder}:$PATH"\n{command}', *args, **kwargs)


@pytest.mark.platforms("posix")
def test_an_editor_save_stages_a_private_file_unreadable_to_others(tmp_path):
    """The staged copy already holds the new text, so it is private before the rename, not after."""
    shell, target, seen = _RemoteShell(tmp_path), tmp_path / "secret.txt", tmp_path / "seen"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o600)
    # wc checks the staged copy before anything else is done to it.
    _spy(shell, tmp_path / "bin", "wc", f'ls -ld "{tmp_path}"/.secret.txt.hermes-tmp-* > "{seen}"')
    assert not _editor_save(shell, str(target), "new\n")
    assert seen.read_text(encoding="utf-8").replace("S", "-").startswith("drwx------")  # S: a setgid parent


@pytest.mark.platforms("posix")
def test_an_editor_save_gives_the_file_back_to_its_owner(tmp_path):
    shell, target, seen = _RemoteShell(tmp_path), tmp_path / "notes.txt", tmp_path / "seen"
    target.write_text("old\n", encoding="utf-8")
    old = target.stat()
    _spy(shell, tmp_path / "bin", "chown", f'printf %s "$1" > "{seen}"')
    assert not _editor_save(shell, str(target), "new\n")
    assert seen.read_text(encoding="utf-8") == f"{old.st_uid}:{old.st_gid}"


@pytest.mark.platforms("posix")
def test_an_editor_save_of_a_new_file_gets_the_default_mode(tmp_path):
    shell, target = _RemoteShell(tmp_path), tmp_path / "new.txt"
    assert not _editor_save(shell, str(target), "new\n")
    assert stat.S_IMODE(target.stat().st_mode) == 0o644


@pytest.mark.platforms("posix")
def test_an_editor_save_changes_no_file_a_swapped_staging_path_leads_to(tmp_path):
    """Whoever may write to the folder can put a link where the staged copy was; a root account's chown
    and chmod must not follow it."""
    folder, other = tmp_path / "shared", tmp_path / "other.txt"
    folder.mkdir()
    other.write_text("other\n", encoding="utf-8")
    other.chmod(0o600)
    shell, target, seen = _RemoteShell(folder), folder / "notes.txt", tmp_path / "seen"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o755)
    _spy(shell, tmp_path / "bin", "wc", f"""
for p in "{folder}"/.notes.txt.hermes-tmp-*; do
  mv "$p" "{tmp_path}/moved"
  if [ -d "{tmp_path}/moved" ]; then
    mkdir "$p"
    for f in "{tmp_path}"/moved/*; do ln -s "{other}" "$p/${{f##*/}}"; done
  else ln -s "{other}" "$p"; fi
  echo swapped > "{seen}"
done""")
    assert not _editor_save(shell, str(target), "new\n")
    assert seen.exists()
    assert stat.S_IMODE(other.stat().st_mode) == 0o600
    assert other.read_text(encoding="utf-8") == "other\n"
    assert target.read_text(encoding="utf-8") == "new\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o755


@pytest.mark.platforms("posix")
def test_an_editor_save_does_not_work_in_a_folder_put_in_place_of_its_own(tmp_path):
    folder, other = tmp_path / "shared", tmp_path / "other"
    folder.mkdir()
    other.mkdir(mode=0o755)
    other.chmod(0o755)
    shell, target = _RemoteShell(folder), folder / "notes.txt"
    target.write_text("old\n", encoding="utf-8")
    _spy(shell, tmp_path / "bin", "mkdir", f'PATH="$REAL_PATH"; mkdir "$@" && rmdir "$1" && ln -s "{other}" "$1"; exit')
    assert _editor_save(shell, str(target), "new\n") == "EIO"
    assert target.read_text(encoding="utf-8") == "old\n"
    assert stat.S_IMODE(other.stat().st_mode) == 0o755
    assert not list(other.iterdir())


@pytest.mark.platforms("posix")
def test_an_editor_save_changes_nothing_in_a_filled_folder_put_in_place_of_its_own(tmp_path):
    """The account's own folder, moved there by somebody else: its "new" is not the save's to delete."""
    folder, other = tmp_path / "shared", tmp_path / "other"
    folder.mkdir()
    other.mkdir()
    other.chmod(0o755)
    (other / "new").write_text("other\n", encoding="utf-8")
    shell, target = _RemoteShell(folder), folder / "notes.txt"
    target.write_text("old\n", encoding="utf-8")
    _spy(shell, tmp_path / "bin", "mkdir", f'PATH="$REAL_PATH"; mkdir "$@" && rmdir "$1" && mv "{other}" "$1"; exit')
    assert _editor_save(shell, str(target), "new\n") == "EIO"
    assert target.read_text(encoding="utf-8") == "old\n"
    moved = next(folder.glob(".notes.txt.hermes-tmp-*"))
    assert stat.S_IMODE(moved.stat().st_mode) == 0o755
    assert (moved / "new").read_text(encoding="utf-8") == "other\n"


@pytest.mark.platforms("posix")
def test_an_editor_save_locks_a_staging_folder_that_others_may_enter(tmp_path):
    """An ACL the parent hands down can let another account in until the folder is locked."""
    folder, seen = tmp_path / "shared", tmp_path / "seen"
    folder.mkdir()
    shell, target = _RemoteShell(folder), folder / "notes.txt"
    target.write_text("old\n", encoding="utf-8")
    _spy(shell, tmp_path / "bin", "mkdir", 'PATH="$REAL_PATH"; mkdir "$@" && chmod 777 "$1"; exit')
    _spy(shell, tmp_path / "bin2", "wc", f'ls -ld "{folder}"/.notes.txt.hermes-tmp-* > "{seen}"')
    assert not _editor_save(shell, str(target), "new\n")
    assert seen.read_text(encoding="utf-8").replace("S", "-").startswith("drwx------")


def _own_nothing(shell):
    """A mount that reports one fixed owner for everything: no file is ever the account's own."""
    run = shell.execute
    shell.execute = lambda command, *args, **kwargs: run(
        f'[() {{ builtin [ "$1" != -O ] && builtin [ "$@"; }}\n{command}', *args, **kwargs)


def _no_dev_fd(shell):
    """A chroot without /proc, where /dev/fd leads nowhere."""
    run = shell.execute
    shell.execute = lambda command, *args, **kwargs: run(
        f'[() {{ builtin [ "${{@/#\\/dev\\/fd\\//{shell.cwd}/none/}}"; }}\n{command}', *args, **kwargs)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("host", [lambda shell: None, _own_nothing, _no_dev_fd])
@pytest.mark.parametrize("kind", ["file", "link", "dangling link", "link to a pipe"])
def test_an_editor_save_writes_only_to_a_file_it_created(tmp_path, host, kind):
    """Somebody puts a "new" in the staging folder after the look inside, before the save's own."""
    folder, other, seen = tmp_path / "shared", tmp_path / "other", tmp_path / "seen"
    folder.mkdir()
    shell, target = _RemoteShell(folder), folder / "notes.txt"
    target.write_text("old\n", encoding="utf-8")
    if kind != "dangling link":
        other.write_text("other\n", encoding="utf-8")
    plant = {
        "file": "echo other > new",
        "link to a pipe": f'mkfifo "{tmp_path}/pipe"; cat "{tmp_path}/pipe" > "{seen}" 2>/dev/null & ln -s "{tmp_path}/pipe" new',
    }.get(kind, f'ln -s "{other}" new')
    _spy(shell, tmp_path / "bin", "ls", f"{plant}\nexit")
    host(shell)
    assert _editor_save(shell, str(target), "text\n") == "EIO"
    assert target.read_text(encoding="utf-8") == "old\n"
    assert not target.is_symlink()
    if kind == "dangling link":
        assert not other.exists()
    else:
        assert other.read_text(encoding="utf-8") == "other\n"
    assert not seen.exists() or not seen.read_text(encoding="utf-8")


@pytest.mark.platforms("posix")
def test_an_editor_save_works_where_the_account_owns_no_file(tmp_path):
    """It saves, but gives no file away: whoever owns the staging folder could swap what is in it."""
    folder, seen = tmp_path / "mount", tmp_path / "seen"
    folder.mkdir()
    shell, target = _RemoteShell(folder), folder / "notes.txt"
    target.write_text("old\n", encoding="utf-8")
    for program in ("chown", "chmod"):
        _spy(shell, tmp_path / "bin", program, f'echo called > "{seen}"')
    _own_nothing(shell)
    assert not _editor_save(shell, str(target), "new\n")
    assert not seen.exists()
    assert target.read_text(encoding="utf-8") == "new\n"
    assert [p.name for p in folder.iterdir()] == ["notes.txt"]


@pytest.mark.platforms("posix")
def test_an_editor_save_works_without_dev_fd(tmp_path):
    shell, target = _RemoteShell(tmp_path), tmp_path / "deploy.sh"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o755)
    _no_dev_fd(shell)
    assert not _editor_save(shell, str(target), "new\n")
    assert target.read_text(encoding="utf-8") == "new\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o755


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("mode", "kept"), [(0o660, 0o660), (0o4755, 0o755)])
def test_an_editor_save_keeps_the_group_when_the_owner_cannot_be_set(tmp_path, mode, kept):
    """A colleague's file in a shared group; a set-id bit would act for another account than before."""
    shell, target, seen = _RemoteShell(tmp_path), tmp_path / "notes.txt", tmp_path / "seen"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(mode)
    _spy(shell, tmp_path / "bin", "chown", f'case "$1" in :*) printf %s "$1" > "{seen}";; *) exit 1;; esac')
    assert not _editor_save(shell, str(target), "new\n")
    assert seen.read_text(encoding="utf-8") == f":{target.stat().st_gid}"
    assert stat.S_IMODE(target.stat().st_mode) == kept


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("mode", [0o644, 0o640, 0o600])
def test_an_editor_save_keeps_readers_where_chmod_is_refused(tmp_path, mode):
    shell, target = _RemoteShell(tmp_path), tmp_path / "notes.txt"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(mode)
    _spy(shell, tmp_path / "bin", "chmod", "exit 1")
    assert not _editor_save(shell, str(target), "new\n")
    assert stat.S_IMODE(target.stat().st_mode) == mode


@pytest.mark.platforms("posix")
def test_an_editor_save_that_cannot_read_the_old_mode_changes_nothing(tmp_path):
    shell, target = _RemoteShell(tmp_path / "project"), tmp_path / "project" / "deploy.sh"
    target.parent.mkdir()
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o755)
    _spy(shell, tmp_path / "bin", "stat", "exit 1")
    assert _editor_save(shell, str(target), "new\n") == "EIO"
    assert target.read_text(encoding="utf-8") == "old\n"
    assert stat.S_IMODE(target.stat().st_mode) == 0o755
    assert [p.name for p in target.parent.iterdir()] == ["deploy.sh"]


@pytest.mark.platforms("posix")
def test_an_editor_save_over_a_link_takes_no_set_id_bit(tmp_path):
    shell, program, link = _RemoteShell(tmp_path), tmp_path / "program", tmp_path / "link.txt"
    program.write_text("old\n", encoding="utf-8")
    program.chmod(0o4755)
    link.symlink_to(program)
    assert not _editor_save(shell, str(link), "new\n")
    assert not link.is_symlink()
    assert stat.S_IMODE(link.stat().st_mode) == 0o755
    assert program.read_text(encoding="utf-8") == "old\n"


@pytest.mark.platforms("posix")
def test_an_editor_save_keeps_the_set_id_bit_of_a_plain_file(tmp_path):
    shell, target = _RemoteShell(tmp_path), tmp_path / "program"
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o4755)
    assert not _editor_save(shell, str(target), "new\n")
    assert stat.S_IMODE(target.stat().st_mode) == 0o4755


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(("first", "look", "kept"), [("link", "-L", 0o755), ("link", "*", 0o640), ("file", "*", 0o640)])
def test_an_editor_save_takes_no_set_id_bit_from_a_link_swapped_during_the_look(tmp_path, first, look, kept):
    """Whoever may write to the folder swaps a link to a set-id program and a plain file, right after the
    save followed the link (-L) or first looked at what is there."""
    folder, program, other = tmp_path / "shared", tmp_path / "program", tmp_path / "other"
    folder.mkdir()
    shell, target = _RemoteShell(folder), folder / "notes.txt"
    program.write_text("old\n", encoding="utf-8")
    program.chmod(0o4755)
    link, plain = (target, other) if first == "link" else (other, target)
    link.symlink_to(program)
    plain.write_text("old\n", encoding="utf-8")
    plain.chmod(0o640)
    _spy(shell, tmp_path / "bin", "stat", f"""
PATH="$REAL_PATH"; stat "$@"; rc=$?
case "$rc$1" in 0{look}) [ ! -e "{other}" ] || mv -f "{other}" "{target}";; esac
exit $rc""")
    assert not _editor_save(shell, str(target), "new\n")
    assert not other.is_symlink() and not other.exists()
    assert not target.is_symlink()
    assert target.read_text(encoding="utf-8") == "new\n"
    assert stat.S_IMODE(target.stat().st_mode) == kept
    assert program.read_text(encoding="utf-8") == "old\n"
