"""A write whose content stops halfway leaves the existing file alone, on every shell backend."""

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
        return self._bash.execute(command, cwd or self.cwd, stdin_data=stdin_data, **kwargs)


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
