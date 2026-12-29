"""Literal-PID kills of the supervised gateway itself are refused before execution (#149944)."""

import os
import subprocess
import sys
import time

import psutil
import pytest

from cron.lifecycle_guard import scan_gateway_lifecycle
from tools import terminal_tool_guards
from tools.terminal_tool_guards import gateway_lifecycle_block

PID = os.getpid()
OTHER = PID + 100000


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.systemd_scope._is_supervised_gateway_process", lambda: True)

    def _run(command, env_type="local"):
        return gateway_lifecycle_block(
            command=command, env=None, env_type=env_type, cwd=str(tmp_path),
            workdir=None, session_key="pid-test",
        )
    return _run


@pytest.mark.parametrize("command", [
    "kill {pid}", "kill -9 {pid}", "kill -TERM 42 {pid}", "kill -s KILL {pid}", "kill -- {pid}",
    "/bin/kill -9 {pid}", "sudo kill -9 {pid}", "nohup kill {pid}", "env -u X kill {pid}",
    "taskkill /F /PID {pid}", "taskkill.exe /PID {pid} /T", "Stop-Process -Id {pid} -Force",
    "bash -c 'kill -9 {pid}'", "su -c 'kill {pid}'", "true && kill {pid}",
    "if true; then kill {pid}; fi", "for x in a; do kill {pid}; done", "time kill {pid}",
    # `+N` is a PID; `-N` after a signal or `--` is the gateway's own process group.
    "kill +{pid}", "kill -9 -{pid}", "kill -- -{pid}", "kill -s TERM -{pid}", "kill -SIGKILL -{pid}",
    # PowerShell: positional Id, colon-bound Id, comma list split across spaces.
    "Stop-Process {pid} -Force", "Stop-Process -Force {pid}", "Stop-Process -Id:{pid}",
    "Stop-Process -Id 1, {pid}", "Stop-Process 1 , {pid}", "taskkill /PID:{pid}", "taskkill /F /pid:{pid}",
    # String runners and command substitution.
    "eval kill {pid}", "eval 'kill -9 {pid}'", "echo `kill {pid}`", "x=\"$(kill {pid})\"",
    "powershell -c 'Stop-Process -Id {pid}'", "pwsh.exe -Command \"Stop-Process {pid}\"",
    "cmd /c taskkill /PID {pid}", "cmd.exe /C \"taskkill /F /PID {pid}\"",
    # A redirection before the command word; a lethal signal after a signal-0 lookalike group target.
    ">/dev/null kill -9 {pid}", "2>/dev/null kill {pid}", "> /dev/null kill {pid}", "kill -9 -0 {pid}",
    "kill -USR1 {pid}", "kill -9 " + "1" * 5000 + " {pid}", "kill 00{pid}",
    # A PID operand ends option parsing, so a later `-N` is a group target; unlisted value options.
    "kill {other} -{pid}", "kill {other} -- {pid}",
    "kill {other} -s 0 {pid}", "kill {other} -n 0 {pid}", "kill {other} -l {pid}",
    # A redirection between arguments is stripped by the shell, not an operand.
    "kill 2>/dev/null {pid}",
    # The here-string / read-write operand is redirect data, not an option: bash runs `kill N`.
    "kill <<< -0 {pid}", "kill <> -0 {pid}", "kill <<< -l {pid}", "kill <<- -0 {pid}", "<<< x kill {pid}",
    "powershell -c 'Stop-Process -ErrorAction Stop -Id {pid}'", "Stop-Process -ea SilentlyContinue {pid}",
    "spps -Id {pid}", "spps {pid} -Force", "pwsh -c 'spps {pid}'",
])
def test_literal_gateway_pid_kill_is_blocked(run, command):
    assert run(command.format(pid=PID, other=OTHER)) is not None


def test_referenced_script_killing_gateway_pid_is_blocked(run, tmp_path):
    script = tmp_path / "restart.sh"
    script.write_text(f"#!/bin/sh\nkill -9 {PID}\n")
    assert run(f"bash {script}") is not None


@pytest.mark.parametrize("command", [
    "kill {other}", "kill -9 {other}", "taskkill /F /PID {other}",
    "echo kill {pid}", "grep 'kill {pid}' input.txt",
    "kill -l {pid}", "kill -0 {pid}", "kill -s 0 {pid}", "kill -s {pid} {other}",
    "taskkill /S remotehost /PID {pid}",
    # A leading `-N` with no signal before it is a signal number, not a target.
    "kill -{pid} {other}", "kill +{other}", "kill -9 -{other}", "kill -- -{other}", "kill {other} -{other}",
    "kill 2>/dev/null -s 0 {pid}", "kill > /dev/null -0 {pid}", "kill <<<x -0 {pid}",
    "Stop-Process {other} -Force", "Stop-Process -Id:{other}", "Stop-Process -Id 999999999, {other}",
    "Stop-Process -Name {pid}", "Stop-Process -Name:{pid} -Force", "taskkill /PID:{other}",
    "eval echo {pid}", "echo `date` {pid}", "powershell -c 'Get-Process -Id {pid}'",
    "cmd /c echo {pid}", "sleep {pid}", ">kill {pid}", "grep -F '$(bash /dev/null)' notes.txt",
])
def test_other_pids_probes_and_data_stay_allowed(run, command):
    assert run(command.format(pid=PID, other=OTHER)) is None


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("command", [
    "kill -USR2 {pid}", "kill -SIGUSR2 {pid}", "kill -s USR2 {pid}", "kill --signal=usr2 {pid}", "kill -{signum} {pid}",
    "kill -sUSR2 {pid}", "kill -n{signum} {pid}",
])
def test_documented_sigusr2_stack_dump_stays_allowed(run, command):
    # `kill -USR2 <gateway pid>` is the documented faulthandler dump; the gateway keeps running.
    import signal
    assert run(command.format(pid=PID, signum=int(signal.SIGUSR2))) is None


@pytest.mark.parametrize("command", [
    "eval 'bash -c \"kill -9 {pid}\"'", "cmd /c \"bash -c 'kill {pid}'\"",
    "bash -c \"eval 'sh -c \\\"kill {pid}\\\"'\"", "eval 'bash {script}'",
])
def test_string_runner_payloads_open_shell_payloads_and_scripts(run, tmp_path, command):
    script = tmp_path / "k.sh"
    script.write_text(f"#!/bin/sh\nkill -9 {PID}\n")
    assert run(command.format(pid=PID, script=script)) is not None


@pytest.mark.parametrize("runner", ["eval 'bash k.sh'", "cmd /c 'bash k.sh'", "x=$(eval 'bash k.sh')"])
def test_string_runner_payloads_see_heredoc_written_scripts(run, runner):
    # k.sh doesn't exist yet: the payload rescan only finds the kill through the heredoc body.
    assert run(f"cat > k.sh <<'EOF'\nkill -9 {PID}\nEOF\n{runner}") is not None


def test_oversized_numeric_operand_keeps_the_script_walk(run, tmp_path):
    script = tmp_path / "restart.sh"
    script.write_text("#!/bin/sh\nhermes gateway restart\n")
    assert run(f"kill {'1' * 5000} 2>/dev/null; bash {script}") is not None


def test_pid_check_is_scoped_to_local_supervised_gateway(run, monkeypatch):
    # Remote/sandbox backends have their own PID table; cron callers pass no gateway_pid.
    assert run(f"kill {PID}", env_type="docker") is None
    assert run(f"kill {PID}", env_type="ssh") is None
    assert scan_gateway_lifecycle(f"kill {PID}") == (False, None)
    monkeypatch.setattr("gateway.systemd_scope._is_supervised_gateway_process", lambda: False)
    assert run(f"kill {PID}") is None


@pytest.mark.parametrize("command", [
    "Stop-Process -Id {pid} -WhatIf",
    "Stop-Process -Id {pid} -wi",
    "Stop-Process -Id {pid} -WhatIf:$true",
    "stop-process -id {pid} -WHATIF",
    "Stop-Process -Id {pid} -Force -WhatIf",
    "Stop-Process -WhatIf -Id {pid}",
    "Stop-Process -Name hermes -WhatIf",
    "spps -Id {pid} -WhatIf",
])
def test_stop_process_whatif_preview_is_safe_but_disabled_switch_is_blocked(run, command):
    # A preview must be allowed without weakening the literal-PID guard for real kills.
    assert run(command.format(pid=PID)) is None
    assert run(f"Stop-Process -Id {PID} -WhatIf:$false") is not None
    assert run(f"powershell -c 'Stop-Process -Id {PID} -WhatIf:$false'") is not None


@pytest.mark.parametrize("command", [
    "Stop-Process -Id {pid}; Get-Process -WhatIf",
    "Stop-Process -Id {pid} | Out-Null -WhatIf",
    "Stop-Process -Id {pid} -WhatIf; Stop-Process -Id {pid}",
    "powershell -c 'Stop-Process -Id {pid}\nGet-Item x -WhatIf'",
    "Stop-Process -Id {pid} <# -WhatIf #>",
    "Stop-Process -Id {pid} -wi:$false",
    # The exemption is Stop-Process's own: POSIX kill and taskkill have no -WhatIf.
    "kill {pid} -WhatIf", "kill -Id {pid} -WhatIf", "taskkill /PID {pid} -WhatIf",
])
def test_stop_process_whatif_only_previews_its_own_statement(run, command):
    assert run(command.format(pid=PID)) is not None


@pytest.mark.parametrize("command", [
    # The -WhatIf goes to the invoked scriptblock ($args), not to the Stop-Process inside it.
    "& {{ Stop-Process -Id {pid} }} -WhatIf",
    "& {{ param() Stop-Process -Id {pid} }} -WhatIf",
    "{{ Stop-Process -Id {pid} }} -WhatIf",
    "if ($true) {{ Stop-Process -Id {pid} }} -WhatIf",
    "powershell -c '& {{ Stop-Process -Id {pid} }} -WhatIf'",
    "pwsh -Command \"& {{ Stop-Process -Id {pid} -Force }} -WhatIf\"",
    # A nested PowerShell payload is never exempt, even a plain preview.
    "powershell -c 'Stop-Process -Id {pid} -WhatIf'",
    "pwsh -Command Stop-Process -Id {pid} -WhatIf",
    # PowerShell ends a statement at a bare CR; other line breaks are refused too.
    "Stop-Process -Id {pid} -WhatIf\rStop-Process -Id {pid}",
    "powershell -c \"Stop-Process -Id {pid} -WhatIf\rStop-Process -Id {pid}\"",
    "Stop-Process -Id {pid} -WhatIf\u2028Stop-Process -Id {pid}",
    "Stop-Process -Id {pid} -WhatIf\u2029Stop-Process -Id {pid}",
    "Stop-Process -Id {pid} -WhatIf\x85Stop-Process -Id {pid}",
    "Stop-Process -Id {pid} -WhatIf\x0bStop-Process -Id {pid}",
    "Stop-Process -Id {pid} -WhatIf\x0cStop-Process -Id {pid}",
    # A quoted '-WhatIf' is a string value bound to the preceding parameter, not the switch.
    "Stop-Process -Id {pid} -ErrorVariable '-WhatIf'",
    "Stop-Process -Id {pid} -ErrorVariable '-WhatIf'\r",
    "Stop-Process -Id {pid} -ErrorVariable '-WhatIf:$true'",
    "Stop-Process -Id {pid} -OutVariable \"-WhatIf\"",
    "Stop-Process -Id {pid} -ev '-wi'",
    "Stop-Process -Id {pid} -ov '-WhatIf'",
    "Stop-Process -Id {pid} -Force -WarningVariable '-wi'",
    "Stop-Process -Id {pid} -InformationVariable '-WhatIf'",
    "Stop-Process -Id {pid} -PipelineVariable '-WhatIf'",
    "powershell -c \"Stop-Process -Id {pid} -ErrorVariable '-WhatIf'\"",
    "Stop-Process -Id {pid} '-WhatIf'",
    # Unquoted, but still the value of a parameter that takes an argument.
    "Stop-Process -Id {pid} -ErrorVariable -WhatIf",
    "Stop-Process -Id {pid} -ErrorAction -WhatIf",
    "Stop-Process -Id {pid} -ea -WhatIf",
    "Stop-Process -Id {pid} -OutVariable -WhatIf",
    "Stop-Process -Name -WhatIf -Id {pid}",
    # Fail-closed: any `$` other than `-WhatIf:$true` turns the exemption off, even where
    # PowerShell would still only preview (duplicate binding, -Confirm:$false).
    "Stop-Process -Id {pid} -WhatIf:$true -WhatIf:$false",
    "Stop-Process -Id {pid} -WhatIf -WhatIf:$false",
    "Stop-Process -Id {pid} -WhatIf -Confirm:$false",
    # `-X: v` binds the next word to X, so here -WhatIf is ErrorVariable's / OutVariable's value.
    "Stop-Process -Id {pid} -ErrorVariable: -WhatIf", "Stop-Process -Id {pid} -ev: -wi",
    "Stop-Process -Id {pid} -OutVariable: -WhatIf",
])
def test_stop_process_whatif_exempts_only_a_single_plain_statement(run, command):
    assert run(command.format(pid=PID)) is not None


@pytest.mark.parametrize("command", [
    "kill {pid}", "kill -9 {pid}", "bash -c 'kill -TERM {pid}'", "taskkill /F /T /PID {pid}", "Stop-Process -Id {pid}",
])
def test_kill_of_a_parent_of_the_gateway_is_blocked_but_not_of_a_child(run, command):
    grandparent = psutil.Process(os.getppid()).ppid()
    for pid in filter(None, (os.getppid(), grandparent)):
        assert "proc_" in (run(command.format(pid=pid)) or ""), pid
    child = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    try:
        assert run(command.format(pid=child.pid)) is None
    finally:
        child.communicate(b"\n")
    # Another PID namespace: the number names some other process there.
    assert run(command.format(pid=os.getppid()), env_type="docker") is None


@pytest.mark.parametrize("command", [
    "ps aux | grep 'hermes gateway run' | awk '{print $2}' | xargs kill",
    "ps aux | grep '[h]ermes gateway' | grep -v grep | awk '{print $2}' | xargs -r sudo kill -9",
    "ps -eo pid,args 2>&1 | grep -F 'hermes_cli.main gateway run' | cut -d' ' -f1 | while read p; do kill $p; done",
    "for p in $(ps ax | grep 'hermes gateway' | awk '{print $1}'); do kill $p; done",
    "kill $(ps aux | grep 'hermes gateway run' | awk '{print $2}')",
    "kill -9 `ps aux | grep hermes | grep gateway | awk '{print $2}'`",
    "pgrep -af 'hermes_cli.main gateway run' | awk '{print $1}' | xargs kill",
    "ps aux | grep 'hermes gateway' | awk '{print $2}' | xargs -n 1 -I {} /bin/kill -TERM {}",
    "Get-Process | Where-Object CommandLine -like '*hermes gateway run*' | Stop-Process",
    "Get-CimInstance Win32_Process | ? CommandLine -like '*hermes gateway*' | % { Stop-Process -Id $_.ProcessId }",
])
def test_process_listing_of_the_gateway_fed_to_a_killer_is_blocked(run, command):
    assert run(command) is not None


@pytest.mark.parametrize("command", [
    "ps aux | grep 'hermes gateway run'",
    "ps aux | grep 'hermes gateway run' | grep -v kill",
    "ps aux | grep 'hermes gateway run'; kill {other}",
    "ps aux | grep my-worker | awk '{{print $2}}' | xargs kill",
    "echo 'look at ps: if the hermes gateway hangs, do not kill it'",
    "grep 'hermes gateway restart' gateway.log | grep kill",
    "grep 'hermes gateway restart' gateway.log | head; kill {other}",
    "grep 'hermes gateway restart' gateway.log; kill $(cat worker.pid)",
    "ps aux | grep 'hermes gateway' || kill $(cat worker.pid)",
    "ps aux | grep 'hermes gateway' | awk '{{print $2}}' | xargs echo kill",
    "ps aux | grep 'hermes gateway' | awk '{{print $2}}' | xargs kill -0",
    "kill -0 $(ps aux | grep 'hermes gateway' | awk '{{print $2}}')",
    "Get-Process | Where-Object CommandLine -like '*hermes gateway run*' | Stop-Process -WhatIf",
])
def test_listing_the_gateway_or_killing_something_else_stays_allowed(run, command):
    assert run(command.format(other=OTHER)) is None


@pytest.mark.parametrize("words", ["ps ", "ps hermes ", "ps hermes gateway ", "xargs ", "| xargs ", "kill $(", "do ", ">& ", "xargs -r ", "do spps "])
def test_long_line_is_scanned_quickly(run, words):
    """The scan holds the GIL, so a line within the 64 KiB budget must not take cubic time."""
    started = time.monotonic()
    run(words * (60_000 // len(words)))
    run("ps hermes gateway " + words * (60_000 // len(words)))
    assert time.monotonic() - started < 15


def test_every_process_above_the_gateway_counts_and_they_are_listed_once(run, monkeypatch):
    walks = []

    class _Process:
        def __init__(self, pid):
            self.pid = pid

        def parents(self):
            walks.append(self.pid)
            return [_Process(888_801), _Process(888_802)]

    monkeypatch.setattr("tools.terminal_tool_guards.psutil.Process", _Process)
    terminal_tool_guards._ancestor_pids.cache_clear()
    try:
        assert [run(f"kill {pid}") is None for pid in (888_801, 888_802, 888_803)] == [False, False, True]
    finally:
        terminal_tool_guards._ancestor_pids.cache_clear()
    assert walks == [os.getppid()]
