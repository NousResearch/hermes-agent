"""Scripts on a remote terminal backend get the lifecycle check that local ones get."""

import pytest

from tools.terminal_tool_guards import gateway_lifecycle_block


class _RemoteEnv:
    """A backend whose filesystem holds *files*; answers only the guard's bounded read."""

    cwd = "/srv"

    def __init__(self, files):
        self.files = files
        self.read = []

    def execute(self, command, **_kwargs):
        for path, data in self.files.items():
            if command.startswith("head -c ") and command.endswith(f" < {path}"):
                self.read.append(path)
                return {"returncode": 0, "output": data.decode("utf-8", errors="replace")}
        return {"returncode": 1, "output": ""}


@pytest.fixture
def blocked(monkeypatch):
    monkeypatch.setattr("gateway.systemd_scope._is_supervised_gateway_process", lambda: True)

    def _blocked(command, files):
        env = _RemoteEnv(files)
        refusal = gateway_lifecycle_block(
            command=command, env=env, env_type="ssh", cwd="/srv", workdir=None, session_key="remote-test")
        assert env.read == [*files]  # the verdict is about the content, not about a failed read
        assert refusal is None or "cannot restart, stop, or uninstall the gateway" in refusal
        return refusal is not None
    return _blocked


@pytest.mark.parametrize("data", [
    b"printf ok\nhermes gateway restart\n",
    b"printf ok\n\x00\nhermes gateway restart\n",
    b"#!/usr/bin/env bash\n\x00hermes gate\x00way restart\n",
    b"\xe9\x00\nhermes gateway restart\n",
    b"\xe9\xe8\xe9\xe8\nhermes gateway restart\n",
])
def test_remote_script_is_scanned_past_a_nul(blocked, data):
    assert blocked("bash /srv/nightly-task.sh", {"/srv/nightly-task.sh": data})


@pytest.mark.parametrize("magic", [
    b"\x7fELF\x02\x01", b"MZ\x90", b"\xcf\xfa\xed\xfe\x07", b"\xca\xfe\xba\xbe", b"\x1f\x8b\x08", b"PK\x03\x04", b"!<arch>",
])
def test_remote_binary_is_not_read_as_a_script(blocked, magic):
    for filler in (b"\x00\x00", b"") if magic.isascii() else (b"\x00\x00",):
        data = magic + filler + b"\n/dev/zero --run\nhermes gateway restart\n"
        assert not blocked("/srv/bin/tool --version", {"/srv/bin/tool": data})


def test_remote_script_without_a_lifecycle_command_stays_allowed(blocked):
    assert not blocked("bash /srv/nightly-task.sh", {"/srv/nightly-task.sh": b"printf a\x00b\n"})


@pytest.mark.platforms("windows")
def test_windows_host_reads_the_posix_path_of_the_backend(blocked):
    assert blocked("bash /srv/nightly-task.sh", {"/srv/nightly-task.sh": b"hermes gateway restart\n"})
    assert blocked("bash nightly-task.sh", {"/srv/nightly-task.sh": b"hermes gateway restart\n"})
