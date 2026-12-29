"""Scripts on a remote terminal backend get the lifecycle check that local ones get."""

import os
import random
import shlex
import subprocess

import pytest

from terminal_backends.local import _find_bash, _git_bash_bin_dirs
from tools.terminal_tool_guards import gateway_lifecycle_block

MIB = 1024 * 1024
RESTART = b"hermes gateway restart\n"


def _plain(output):
    return output


def _after_ssh_notice(output):
    return b"Warning: Permanently added 'host' (ED25519) to the list of known hosts.\r\n" + output


def _desktop_tail(output):
    """The Desktop app keeps the last 1 MiB of a command's output."""
    return output if len(output) <= MIB else b"[earlier output was cut by the Hermes Desktop app]\n" + output[-MIB:]


class _RemoteEnv:
    """A backend whose filesystem holds *files*: a real shell runs the guard's command on their content."""

    cwd = "/srv"
    setup = ""

    def __init__(self, files, store, wire):
        self.wire = wire
        self.read = []
        self.stored = {}
        for index, (path, data) in enumerate(files.items()):
            self.stored[path] = store / str(index)
            self.stored[path].write_bytes(data)

    def execute(self, command, **_kwargs):
        for path, stored in self.stored.items():
            if f"< {shlex.quote(path)}" in command:
                self.read.append(path)
                command = command.replace(f"< {shlex.quote(path)}", f"< {shlex.quote(stored.as_posix())}")
                path_dirs = os.pathsep.join([*_git_bash_bin_dirs(), os.environ["PATH"]])
                done = subprocess.run([_find_bash(), "-c", self.setup + command], stdout=subprocess.PIPE, check=False,
                                      env={**os.environ, "PATH": path_dirs})
                return {"returncode": done.returncode, "output": self.wire(done.stdout).decode("utf-8", errors="replace")}
        return {"returncode": 1, "output": ""}


@pytest.fixture
def refusal(monkeypatch, tmp_path):
    monkeypatch.setattr("gateway.systemd_scope._is_supervised_gateway_process", lambda: True)

    def _refusal(command, files, wire=_plain):
        env = _RemoteEnv(files, tmp_path, wire)
        answer = gateway_lifecycle_block(
            command=command, env=env, env_type="ssh", cwd="/srv", workdir=None, session_key="remote-test")
        assert env.read == [*files]  # the verdict is about the content, not about a failed read
        return answer
    return _refusal


@pytest.fixture
def blocked(refusal):
    def _blocked(command, files, wire=_plain):
        answer = refusal(command, files, wire)
        assert answer is None or "cannot restart, stop, or uninstall the gateway" in answer
        return answer is not None
    return _blocked


@pytest.mark.parametrize("data", [
    b"printf ok\n" + RESTART,
    b"printf ok\n\x00\n" + RESTART,
    b"#!/usr/bin/env bash\n\x00hermes gate\x00way restart\n",
    b"\xe9\x00\n" + RESTART,
    b"\xe9\xe8\xe9\xe8\n" + RESTART,
    b"hermes gateway restart  # caf\xe9\n",
    b"#!/bin/sh\n\x7fELF\x00\n" + RESTART,
])
@pytest.mark.parametrize("wire", [_plain, _after_ssh_notice, _desktop_tail])
def test_remote_script_is_scanned_past_a_nul(blocked, data, wire):
    assert blocked("bash /srv/nightly-task.sh", {"/srv/nightly-task.sh": data}, wire)


@pytest.mark.parametrize("magic", [
    b"\x7fELF\x02\x01", b"MZ\x90", b"\xcf\xfa\xed\xfe\x07", b"\xca\xfe\xba\xbe", b"\x1f\x8b\x08", b"PK\x03\x04", b"!<arch>",
])
def test_remote_binary_is_not_read_as_a_script(blocked, magic):
    for filler in (b"\x00\x00", b""):
        data = magic + filler + b"\n/dev/zero --run\n" + RESTART
        assert not blocked("/srv/bin/tool --version", {"/srv/bin/tool": data})


@pytest.mark.parametrize("wire", [_plain, _after_ssh_notice, _desktop_tail])
def test_remote_binary_over_the_scan_cap_is_skipped(blocked, wire):
    data = b"\x7fELF\x02\x01" + b"\x00\xff" * MIB
    assert not blocked("/srv/bin/tool --version", {"/srv/bin/tool": data}, wire)


_PADDING = (b"#" * 99 + b"\n") * (MIB // 100 - 1)


@pytest.mark.parametrize("data, wire", [
    (RESTART + _PADDING + b"#" * 110, _desktop_tail),  # fits the cap alone, not with the markers
    (_PADDING + RESTART, lambda output: output[:MIB // 2]),
], ids=["start-cut", "end-cut"])
def test_script_the_backend_cut_is_refused(refusal, data, wire):
    answer = refusal("bash /srv/nightly-task.sh", {"/srv/nightly-task.sh": data}, wire)
    assert answer is not None and "exceeds the scan cap" in answer


_INSTALLER = b'#!/bin/sh\nset -e\ntail -n +6 "$0" | tar xJ\n./setup.sh\nexit 0\n'


@pytest.mark.parametrize("size", [200 * 1024, 3 * MIB])
@pytest.mark.parametrize("header, runs_with", [(_INSTALLER, "bash "), (b"#!/usr/bin/env python3\nPK\x03\x04", "")])
def test_script_that_carries_an_archive_is_judged_by_its_text(refusal, header, runs_with, size):
    """A self-extracting installer or a zipapp: the archive holds text that looks like paths."""
    archive = random.Random(1).randbytes(size)
    command = f"{runs_with}/srv/tool && bash /srv/after.sh"
    assert refusal(command, {"/srv/tool": header + archive, "/srv/after.sh": b"echo ok\n"}) is None
    answer = refusal(command, {"/srv/tool": header + b"\n" + RESTART + archive})
    assert answer is not None and "cannot restart, stop, or uninstall the gateway" in answer


@pytest.mark.parametrize("stored", [b"".join(b"./part/%d.sh\n" % i for i in range(100)), _PADDING * 2], ids=["paths", "over-cap"])
def test_archive_stored_as_plain_text_is_no_reason_to_refuse(refusal, stored):
    tool = _INSTALLER + b"\x00\n" + stored
    assert refusal("bash /srv/tool", {"/srv/tool": tool}) is None
    runner = b'#!/usr/bin/env python3\n"/srv/tool.sh"\n'
    assert refusal("/srv/run", {"/srv/run": runner, "/srv/tool.sh": tool}) is None


def test_remote_script_is_scanned_where_od_is_missing(blocked, monkeypatch):
    monkeypatch.setattr(_RemoteEnv, "setup", "od() { return 127; }; ")
    assert blocked("bash /srv/nightly-task.sh", {"/srv/nightly-task.sh": b"printf ok\n\x00\n" + RESTART})


def test_remote_script_without_a_lifecycle_command_stays_allowed(blocked):
    for wire in (_plain, _after_ssh_notice, _desktop_tail):
        assert not blocked("bash /srv/nightly-task.sh", {"/srv/nightly-task.sh": b"printf a\x00b\n"}, wire)


@pytest.mark.platforms("posix")
def test_child_script_is_read_beside_its_remote_parent(blocked, tmp_path):
    """The remote directory is not resolved through this host's symlinks (`/tmp` is one on macOS)."""
    (tmp_path / "elsewhere").mkdir()
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "elsewhere")
    assert blocked(f"bash {link}/parent.sh", {f"{link}/parent.sh": b"bash child.sh\n", f"{link}/child.sh": RESTART})


@pytest.mark.platforms("windows")
def test_windows_host_reads_the_posix_path_of_the_backend(blocked):
    assert blocked("bash /srv/nightly-task.sh", {"/srv/nightly-task.sh": RESTART})
    assert blocked("bash nightly-task.sh", {"/srv/nightly-task.sh": RESTART})
    assert blocked("bash /srv/parent.sh", {"/srv/parent.sh": b"bash child.sh\n", "/srv/child.sh": RESTART})
    assert blocked("bash /srv/parent.sh", {"/srv/parent.sh": b"bash /opt/child.sh\n", "/opt/child.sh": RESTART})
