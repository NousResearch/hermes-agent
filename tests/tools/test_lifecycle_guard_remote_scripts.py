"""Scripts on a remote terminal backend get the lifecycle check that local ones get."""

import os
import random
import shlex
import subprocess
import sys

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
        self.calls = 0
        self.stored = {}
        for index, (path, data) in enumerate(files.items()):
            self.stored[path] = store / str(index)
            self.stored[path].write_bytes(data)

    def execute(self, command, **_kwargs):
        self.calls += 1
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
        env = _refusal.env = _RemoteEnv(files, tmp_path, wire)
        answer = gateway_lifecycle_block(
            command=command, env=env, env_type="ssh", cwd="/srv", workdir=None, session_key="remote-test")
        assert [*dict.fromkeys(env.read)] == [*files]  # the verdict is about the content, not about a failed read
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
    b"#\x00\nhermes gateway restart  # caf\xe9\n",
    b"#\x00\nhermes \\\n gateway restart  # caf\xe9\n",
    b"#\x00\npk'il'l python3  # caf\xe9\n",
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


def _first_128k(output):
    return output[:128 * 1024]


@pytest.mark.parametrize("data", [_PADDING + RESTART, b"echo \x00\n" + _PADDING + RESTART], ids=["text", "nul"])
def test_script_that_does_not_arrive_whole_is_refused(refusal, data):
    answer = refusal("bash /srv/nightly-task.sh", {"/srv/nightly-task.sh": data}, _first_128k)
    assert answer is not None and "exceeds the scan cap" in answer
    assert refusal("/srv/tool", {"/srv/tool": b"\x7fELF\x02\x00\n" + data}, _first_128k) is None


def test_script_that_fits_the_cap_but_not_with_the_markers_is_checked(refusal):
    script = _PADDING + b"#" * 110
    assert refusal("bash /srv/tool", {"/srv/tool": script}, _desktop_tail) is None
    answer = refusal("bash /srv/tool", {"/srv/tool": RESTART + script}, _desktop_tail)
    assert answer is not None and "cannot restart, stop, or uninstall the gateway" in answer


_INSTALLER = b'#!/bin/sh\nset -e\ntail -n +6 "$0" | tar xJ\n./setup.sh\nexit 0\n'


@pytest.mark.parametrize("wire", [_plain, _desktop_tail])
@pytest.mark.parametrize("size", [200 * 1024, MIB - 80, 3 * MIB])
@pytest.mark.parametrize("header, runs_with", [(_INSTALLER, "bash "), (b"#!/usr/bin/env python3\nPK\x03\x04", "")])
def test_script_that_carries_an_archive_is_judged_by_its_text(refusal, header, runs_with, size, wire):
    """A self-extracting installer or a zipapp: the archive holds text that looks like paths."""
    archive = random.Random(1).randbytes(size)
    command = f"{runs_with}/srv/tool && bash /srv/after.sh"
    assert refusal(command, {"/srv/tool": header + archive, "/srv/after.sh": b"echo ok\n"}, wire) is None
    answer = refusal(command, {"/srv/tool": header + b"\n" + RESTART + archive}, wire)
    assert answer is not None and "cannot restart, stop, or uninstall the gateway" in answer


@pytest.mark.parametrize("stored", [
    b"".join(b"./part/%d.sh\n" % i for i in range(100)), b"#\n" * 17000, _PADDING * 2,
], ids=["paths", "lines", "over-cap"])
def test_archive_stored_as_plain_text_is_no_reason_to_refuse(refusal, stored):
    tool = _INSTALLER + b"\x00\n" + stored
    assert refusal("bash /srv/tool", {"/srv/tool": tool}) is None
    runner = b'#!/usr/bin/env python3\n"/srv/tool.sh"\n'
    assert refusal("/srv/run", {"/srv/run": runner, "/srv/tool.sh": tool}) is None
    answer = refusal("bash /srv/tool", {"/srv/tool": RESTART + tool})
    assert answer is not None and "cannot restart, stop, or uninstall the gateway" in answer


@pytest.mark.parametrize("stored", [
    b"".join(b"\xffhermes_cli/%d.py ./part/%d.sh\n" % (i, i) for i in range(100)),
    b"".join(b"./part/%d.sh\n" % i for i in range(100)),
    b"#\n" * 16000, _PADDING[:800_000],
], ids=["hermes", "paths", "lines", "size"])
def test_archive_leaves_the_scan_limits_to_the_scripts_that_run(refusal, stored):
    script = _PADDING[:270_000]
    tool = b"bash /srv/child.sh\n" + _INSTALLER + b"\x00\n" + stored
    files = {"/srv/tool": tool, "/srv/child.sh": script, "/srv/after.sh": script + b"echo ok\n"}
    assert refusal("bash /srv/tool && bash /srv/after.sh", files) is None


@pytest.mark.parametrize("data", [b"\x00", b"\x00\xff\xfe" * 100, b"\x00\n" + _PADDING * 2], ids=["end", "archive", "over-cap"])
def test_mentioned_script_is_scanned_before_its_nul(blocked, data):
    assert blocked("cat <<'EOF'\nbash /srv/tool\nEOF", {"/srv/tool": RESTART + data})


@pytest.mark.parametrize("command", [RESTART, b"python3 - <<'EOF'\nos.system('hermes gateway restart')\nEOF\n"])
def test_command_behind_a_large_archive_is_found(blocked, command):
    assert blocked("bash /srv/tool", {"/srv/tool": _INSTALLER + b"\x00\n" + _PADDING[:800_000] + command})


def test_text_in_an_archive_is_not_taken_for_a_command(refusal):
    """Lines of unrelated files are not joined into one command, and a printed heredoc stays text."""
    printed = b"cat <<'EOF'\n" + b"." * 99 + b"\nThen run: hermes gateway restart\nEOF\n"
    apart = b"# hermes isn't up\npkill -f 'ssh'\npython gateway.py  # it's up\n"
    odd = b"it isn't\n\x00x = 1 << 3\n\x00"  # one file's quotes and `<<` say nothing about the next file
    for data in (printed, _PADDING[:200_000] + odd + printed + apart):
        assert refusal("bash /srv/tool", {"/srv/tool": _INSTALLER + b"\x00\n" + data}) is None
    header = b"#!/bin/sh\n" + printed + b"exit 0\n"
    assert refusal("bash /srv/tool", {"/srv/tool": header + b"\x00\n" + _PADDING * 2}, _desktop_tail) is None


def test_command_among_many_lines_about_hermes_is_found(blocked):
    data = b"\x00\n" + b"# hermes gateway notes, line after line\n" * 5000 + RESTART
    assert blocked("bash /srv/tool", {"/srv/tool": data})


def test_paths_in_archives_cost_few_remote_reads(refusal):
    tools = {f"/srv/tool{n}": b"#!/bin/sh\nexit 0\n\x00\n" + b"".join(b"./part%d/%d.sh\n" % (n, i) for i in range(50)) for n in range(3)}
    assert refusal("; ".join(f"bash {path}" for path in tools), tools) is None
    assert refusal.env.calls <= len(tools) * (1 + 8)


def test_scripts_named_in_data_share_its_remote_reads(refusal):
    def names(prefix):
        return b"echo \x00\n" + b"".join(b"%s%d.sh\n" % (prefix, i) for i in range(20))
    assert refusal("bash /srv/tool", {"/srv/tool": names(b"./a"), "/srv/a0.sh": names(b"./b")}) is None
    assert refusal.env.calls <= 1 + 8


def test_script_named_behind_a_nul_is_scanned(blocked):
    not_utf8 = b"".join(b"./part/%d.sh \xff\n" % i for i in range(100))
    tool = b"echo \x00\n" + not_utf8 + b"bash huge.sh\nbash child.sh\n"
    assert blocked("bash /srv/tool", {"/srv/tool": tool, "/srv/huge.sh": _PADDING * 2, "/srv/child.sh": RESTART})


def test_long_line_of_data_does_not_hide_a_command(blocked):
    data = b"\x00\xffkill" + b"x" * 70_000 + b"\n\xff; " + RESTART
    assert blocked("bash /srv/tool", {"/srv/tool": _INSTALLER + data})
    for before in (b"echo " + b"x" * (4096 - 15) + b"; ", b"echo " + b"kill " * 14_000 + b"; "):
        line = before + b"hermes gateway restart #" + b"a" * 70_000 + b"\n"
        assert blocked("bash /srv/tool", {"/srv/tool": _INSTALLER + b"\x00\n" + line})


def test_path_in_the_data_that_cannot_be_checked_is_no_reason_to_refuse(refusal, monkeypatch, tmp_path):
    (tmp_path / "local.sh").write_text("echo ok\n")
    tool = _INSTALLER + b"\x00\nbash " + str(tmp_path / "local.sh").encode() + b"\n"
    monkeypatch.setattr("cron.lifecycle_guard._reader_argv", lambda path, limit: [sys.executable, "-c", ""])
    assert refusal("bash /srv/tool; bash /srv/after.sh", {"/srv/tool": tool, "/srv/after.sh": b"echo \x00\n"}) is None
    assert "cannot restart" in refusal("bash /srv/tool; bash /srv/after.sh", {
        "/srv/tool": tool, "/srv/after.sh": b"echo \x00\nbash child.sh\n", "/srv/child.sh": RESTART})


@pytest.mark.parametrize("header", [
    b"#!/bin/sh\n#" + b" " * 90 + b"bash /dev/zero\n" + _PADDING[:80_000],  # the output is cut inside this comment
    b"#!/bin/sh\n" + b"#" * 99 + b"\n" + _PADDING[:999_900],
], ids=["comment", "repeated"])
@pytest.mark.parametrize("size", [MIB - 100, 2 * MIB])
def test_cut_script_is_put_together_again(refusal, header, size):
    installer = header + b"\x00" + random.Random(1).randbytes(size - len(header))
    assert refusal("bash /srv/tool", {"/srv/tool": installer}, _desktop_tail) is None
    answer = refusal("bash /srv/tool", {"/srv/tool": RESTART + installer}, _desktop_tail)
    assert answer is not None and "cannot restart, stop, or uninstall the gateway" in answer


def test_command_in_the_middle_of_a_cut_script_is_found(blocked):
    middle = (MIB // 2 - len(b"hermes gate")) // 100 * 100
    before = _PADDING[:middle] + b" " * (MIB // 2 - middle - len(b"hermes gate"))
    assert blocked("bash /srv/tool", {"/srv/tool": before + RESTART + _PADDING[:MIB // 2 - 60]}, _desktop_tail)


@pytest.mark.parametrize("skew", [1, 2])
def test_character_across_the_cut_of_a_script_is_kept(refusal, skew):
    """A path that is misread names a file that does not exist, and bash runs the real one."""
    line = "bash /srv/n\u20acw.sh\n".encode()
    at = MIB // 2 - skew - line.index("\u20ac".encode())
    before = _PADDING[:at // 100 * 100 - 100]
    script = before + b"#" * (at - len(before) - 1) + b"\n" + line
    script += _PADDING[:(MIB - 60 - len(script)) // 100 * 100]
    files = {"/srv/tool": script, "/srv/n\u20acw.sh": b"echo ok\n"}
    assert refusal("bash /srv/tool", files, _desktop_tail) is None
    answer = refusal("bash /srv/tool", {**files, "/srv/n\u20acw.sh": RESTART}, _desktop_tail)
    assert answer is not None and "cannot restart, stop, or uninstall the gateway" in answer


@pytest.mark.parametrize("header", [
    b"#!/usr/bin/env python3\nprint('1 << 3')\n'''it's an installer'''\n", b"#!/bin/sh\ncat <<'EOF'\nno end\n",
    b"#!/bin/sh\necho $((1 << 3))\n",
], ids=["quote", "heredoc", "shift"])
def test_what_the_header_leaves_open_does_not_make_the_archive_a_script(refusal, header):
    archive = b"#\n" * 17_000 + b"3\nthat's all; cat <<'END'\nEND\n"
    assert refusal("/srv/tool", {"/srv/tool": header + b"\x00\n" + archive}) is None


_LONG = [b"", _PADDING[:200_000]]  # data that is walked, and data too large for that


@pytest.mark.parametrize("filler", _LONG, ids=["short", "long"])
@pytest.mark.parametrize("before, after", [
    (b"label=ai.hermes.gateway\n#", b"launchctl bootout gui/501/$label\n"),
    (b"label=ai.hermes.gateway\n#", b"launchctl \\\n  bootout gui/501/$label\n"),
    (b"stop='launchctl bootout'\n#", b"$stop gui/501/ai.hermes.gateway\n"),
    (b"bash <<'EOF'\n#", RESTART + b"EOF\n"),
])
def test_command_on_both_sides_of_a_nul_is_found(blocked, before, after, filler):
    assert blocked("bash /srv/tool", {"/srv/tool": before + b"\x00\n" + filler + after})


@pytest.mark.parametrize("filler", _LONG, ids=["short", "long"])
@pytest.mark.parametrize("before, after", [
    (b"cat <<'EOF'\n", b"Then run: hermes gateway restart\nEOF\n"),
    (b"cat <<-'A' <<'B'\n", b"\tA\nhermes gateway restart\nB\n"),
    (b"cat <<'EOF'\nservice: hermes-gateway\nEOF\n", b"launchctl load com.example.plist\n"),
    (b"", b"The agent is managed by launchctl\nor systemd.\n\nRestart hermes-gateway afterwards.\n"),
    (b"grep ai.hermes.gateway notes\n#", b"grep 'launchctl bootout' notes\n"),
])
def test_text_printed_across_a_nul_is_not_a_command(blocked, before, after, filler):
    assert not blocked("bash /srv/tool", {"/srv/tool": before + b"\x00\n" + filler + after})


@pytest.mark.parametrize("other", [
    b"echo \x00\n" + b"# hermes\n" * 16_000,
    b"echo \x00\n" + b"".join(b"./part/%d.sh\n" % i for i in range(20)),
], ids=["lines", "paths"])
def test_data_of_one_script_does_not_hide_a_command_of_the_next(blocked, other):
    for data in (b"# hermes\n" * 1000 + RESTART, b"bash child.sh\n"):
        files = {"/srv/a.sh": other, "/srv/b.sh": b"echo \x00\n" + data}
        if b"child" in data:
            files["/srv/child.sh"] = RESTART
        assert blocked("bash /srv/a.sh && bash /srv/b.sh", files)


def test_data_of_one_script_is_not_a_reason_to_refuse_the_next(refusal):
    archive = b"exit 0\n\x00\ncat > /srv/after.sh <<'EOF'\n" + RESTART + b"EOF\n"
    files = {"/srv/tool": archive, "/srv/after.sh": b"echo ok\n"}
    assert refusal("bash /srv/tool && bash /srv/after.sh", files) is None


def test_data_with_too_many_lines_to_check_is_refused(refusal):
    files = {"/srv/tool": b"echo ok\n\x00\n" + b"# hermes\n" * 17_000}
    for tool in (files["/srv/tool"], b"echo \x00\n" + files["/srv/tool"]):  # with and without a line before the NUL
        answer = refusal("bash /srv/tool", {"/srv/tool": tool})
        assert answer is not None and "scan budget was exhausted" in answer
    mention = "cat <<'EOF'\nbash /srv/tool\nEOF"
    assert refusal(mention, files) is None
    # A run that follows the mention, in a script read later or by the code of a program, is still a run.
    answer = refusal("bash /srv/m.sh && bash /srv/r.sh", {
        "/srv/m.sh": mention.encode(), **files, "/srv/r.sh": b"bash /srv/tool\n"})
    assert answer is not None and "scan budget was exhausted" in answer
    code = b'#!/usr/bin/env python3\nos.system("/srv/tool.sh")\n'
    answer = refusal("/srv/run", {"/srv/run": code, "/srv/tool.sh": files["/srv/tool"]})
    assert answer is not None and "scan budget was exhausted" in answer


def test_script_before_a_nul_keeps_the_scan_limits(refusal):
    answer = refusal("bash /srv/tool", {"/srv/tool": b"#" * 70_000 + b"\n\x00\n"})
    assert answer is not None and "scan budget was exhausted" in answer


def test_script_before_a_nul_is_charged_once(refusal):
    script, after = _PADDING[:500_000] + b"\x00", _PADDING[:100_000]
    assert refusal("bash /srv/a.sh && bash /srv/b.sh", {"/srv/a.sh": script, "/srv/b.sh": after}) is None
    mention = b"cat <<'EOF'\nbash /srv/a.sh\nEOF\n"
    files = {"/srv/m.sh": mention, "/srv/a.sh": _PADDING[:600_000] + b"\x00"}
    assert refusal("bash /srv/m.sh && bash /srv/a.sh", files) is None


@pytest.mark.parametrize("parent", [
    b"bash /srv/child.sh\n", b"bash /srv/child.sh\n\x00\n", b"bash /srv/child.sh  # caf\xe9\nexit 0\n\x00\xff\n"])
def test_oversized_script_run_before_a_nul_is_refused(refusal, parent):
    answer = refusal("bash /srv/parent.sh", {"/srv/parent.sh": parent, "/srv/child.sh": _PADDING * 2 + RESTART})
    assert answer is not None and "exceeds the scan cap" in answer


def test_script_with_a_nul_and_a_cut_end_is_scanned(blocked):
    data = b"\x00\n" + RESTART + _PADDING
    assert blocked("bash /srv/nightly-task.sh", {"/srv/nightly-task.sh": data}, lambda output: output[:MIB // 2])


def test_archive_is_known_by_a_nul_in_the_part_that_was_cut(refusal):
    tool = b"#!/bin/sh\nexit 0\n\x00\n" + _PADDING * 2
    assert refusal("bash /srv/tool", {"/srv/tool": tool}, _desktop_tail) is None


@pytest.mark.parametrize("reads", [1, 2])
def test_failing_later_read_is_refused(refusal, monkeypatch, reads):
    execute = _RemoteEnv.execute

    def _once(self, command, **kwargs):
        if self.calls == reads:
            raise TimeoutError
        return execute(self, command, **kwargs)
    monkeypatch.setattr(_RemoteEnv, "execute", _once)
    answer = refusal("bash /srv/tool", {"/srv/tool": b"echo\n" * 100 + b"\x00\n" + _PADDING * 2}, _desktop_tail)
    assert answer is not None and "exceeds the scan cap" in answer


@pytest.mark.parametrize("size", [MIB - 60, 3 * MIB])
def test_cut_script_is_read_where_the_shell_uses_pipefail(refusal, monkeypatch, size):
    monkeypatch.setattr(_RemoteEnv, "setup", "set -o pipefail; ")
    tool = b"echo ok\n\x00\n" + (_PADDING * 3)[:size - 10]
    assert refusal("bash /srv/tool", {"/srv/tool": tool}, _desktop_tail) is None


def test_script_with_a_notice_inside_a_later_read_is_refused(refusal):
    def _noisy(output):
        return _desktop_tail(output).replace(b"ZWNobwpl", b"tput: no terminal\n", 1)
    answer = refusal("bash /srv/tool", {"/srv/tool": b"echo\n" * 100 + b"\x00\n" + _PADDING * 2}, _noisy)
    assert answer is not None and "exceeds the scan cap" in answer


@pytest.mark.parametrize("tool", ["tail", "base64"])
def test_cut_script_is_refused_where_a_tool_is_missing(refusal, monkeypatch, tool):
    monkeypatch.setattr(_RemoteEnv, "setup", f"{tool}() {{ return 127; }}; ")
    answer = refusal("bash /srv/tool", {"/srv/tool": b"echo\n" * 100 + b"\x00\n" + _PADDING * 2}, _desktop_tail)
    assert answer is not None and "exceeds the scan cap" in answer


def test_remote_script_is_scanned_where_od_is_missing(blocked, monkeypatch):
    monkeypatch.setattr(_RemoteEnv, "setup", "od() { return 127; }; ")
    assert blocked("bash /srv/nightly-task.sh", {"/srv/nightly-task.sh": b"printf ok\n\x00\n" + RESTART})


def test_binary_is_skipped_where_od_is_missing(blocked, monkeypatch):
    monkeypatch.setattr(_RemoteEnv, "setup", "od() { return 127; }; ")
    assert not blocked("/srv/bin/tool --version", {"/srv/bin/tool": b"\x7fELF\x02\x00\n" + RESTART})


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
