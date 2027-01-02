"""An editor save that cannot give the new file the old one's owner or group still lands, and its
answer says which was lost: whoever read the file through it may no longer be able to."""

import os
import stat

import pytest

from hermes_cli import web_server
from hermes_cli.ssh_workspace_fs import SshWorkspaceFs
from hermes_cli.web_routers import files as file_routes
from terminal_backends.local import LocalEnvironment

pytest.importorskip("starlette.testclient")
from starlette.testclient import TestClient

pytestmark = pytest.mark.platforms("posix")

# Ids no test account has: a file of theirs cannot be given back, and a refusal is forced for root too.
OTHER_UID, OTHER_GID = 4242, 4243
CASES = [
    pytest.param(False, False, None, id="own file"),
    pytest.param(True, False, ["owner"], id="a colleague's file in a shared group"),
    pytest.param(False, True, ["group"], id="own file in a group the account has left"),
    pytest.param(True, True, ["owner", "group"], id="another account's file"),
]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return test_client


def _save(client, target, text="new\n"):
    target.write_text("old\n", encoding="utf-8")
    target.chmod(0o640)
    response = client.post("/api/fs/write-text", json={"path": str(target), "content": text})
    assert response.status_code == 200, response.text
    assert target.read_text(encoding="utf-8") == text
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    return response.json()


def _expected(target, not_kept):
    answer = {"ok": True, "path": str(target), "byteSize": 4}
    return answer | {"notKept": not_kept} if not_kept else answer


@pytest.mark.parametrize(("other_owner", "other_group", "not_kept"), CASES)
def test_a_save_on_this_host_says_which_of_owner_and_group_it_could_not_keep(
    client, tmp_path, monkeypatch, other_owner, other_group, not_kept,
):
    target, look = tmp_path / "service.conf", os.stat

    def stat_as_owned_by_others(path, *args, **kwargs):
        seen = look(path, *args, **kwargs)
        if path != target.name or "dir_fd" not in kwargs:
            return seen
        fields = list(seen)
        fields[stat.ST_UID], fields[stat.ST_GID] = (
            OTHER_UID if other_owner else seen.st_uid, OTHER_GID if other_group else seen.st_gid)
        return os.stat_result(fields)

    def refuse_other_ids(fd, uid, gid):
        if OTHER_UID == uid or OTHER_GID == gid:
            raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "stat", stat_as_owned_by_others)
    monkeypatch.setattr(os, "fchown", refuse_other_ids)
    assert _save(client, target) == _expected(target, not_kept)


class _SshMachine:
    """The SSH workspace's shell, run on this host: ``stat`` reports the saved file as owned by other
    ids, which ``chown`` refuses to set."""

    timeout = 30

    def __init__(self, cwd, target, other_owner, other_group):
        self.cwd = self._remote_home = str(cwd)
        self._bash = LocalEnvironment(cwd=self.cwd)
        tools = cwd.parent / f"{cwd.name}-bin"
        tools.mkdir()
        owner, group = OTHER_UID if other_owner else "\\1", OTHER_GID if other_group else "\\2"
        programs = {
            # Fails as the real one does: a BSD stat refuses -c, and the save then asks with -f.
            "stat": f'case "$*" in *"{target}") seen=$(PATH="$REAL_PATH" stat "$@") || exit; printf "%s\\n" "$seen" | '
                    f'sed "s/\\([0-9]*\\):\\([0-9]*\\)$/{owner}:{group}/"; exit;; esac',
            "chown": f'case "$1" in *{OTHER_UID}*|*{OTHER_GID}*) exit 1;; esac',
        }
        for name, script in programs.items():
            (tools / name).write_text(f'#!/bin/sh\n{script}\nPATH="$REAL_PATH" exec {name} "$@"\n', encoding="utf-8")
            (tools / name).chmod(0o755)
        self._path = f'export REAL_PATH="${{REAL_PATH:-$PATH}}" PATH="{tools}:$PATH"'

    def execute(self, command, cwd="", *, stdin_data=None, **kwargs):
        return self._bash.execute(f"umask 022\n{self._path}\n{command}", cwd or self.cwd, stdin_data=stdin_data, **kwargs)


@pytest.mark.parametrize(("other_owner", "other_group", "not_kept"), CASES)
def test_a_save_over_ssh_says_which_of_owner_and_group_it_could_not_keep(
    client, tmp_path, monkeypatch, other_owner, other_group, not_kept,
):
    folder = tmp_path / "project"
    folder.mkdir()
    target = folder / "service.conf"
    backend = SshWorkspaceFs(_SshMachine(folder, target, other_owner, other_group))
    monkeypatch.setattr(file_routes, "_fs_backend", lambda profile=None: backend)
    assert _save(client, target) == _expected(target, not_kept)
    assert [p.name for p in folder.iterdir()] == ["service.conf"]


def test_a_new_file_over_ssh_has_no_owner_to_keep(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    shell = _SshMachine(folder, folder / "notes.txt", True, True)
    assert SshWorkspaceFs(shell).save_text(str(folder / "new.txt"), "new\n", max_bytes=100) == (
        str(folder / "new.txt"), 4, ())


def test_a_server_from_before_the_notice_still_saves_over_ssh(tmp_path):
    """This module loads on first use: a server that started before the update calls the older
    ``write_text`` of the updated module, and unpacks two values."""
    folder = tmp_path / "project"
    folder.mkdir()
    target = folder / "notes.txt"
    target.write_text("old\n", encoding="utf-8")
    shell = _SshMachine(folder, target, True, True)
    assert SshWorkspaceFs(shell).write_text(str(target), "new\n", max_bytes=100) == (str(target), 4)  # windows-footgun: ok — not a Path
    assert target.read_text(encoding="utf-8") == "new\n"
