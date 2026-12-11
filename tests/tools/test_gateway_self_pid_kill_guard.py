"""Literal-PID kills of the supervised gateway itself are refused before execution (#149944)."""

import os
import subprocess
import sys

import pytest

from cron.lifecycle_guard import scan_gateway_lifecycle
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


@pytest.mark.parametrize("command", [
    "kill {pid}", "kill -9 {pid}", "kill -TERM {pid}", "taskkill /PID {pid}",
    "taskkill /F /T /PID {pid}", "taskkill /F /T -PID {pid}",
    "Stop-Process -Id {pid}", "Stop-Process {pid}",
])
def test_kill_blocks_live_ancestor_but_not_owned_child(run, command):
    with subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE,
    ) as child:
        try:
            for pid in (PID, os.getppid()):
                blocked = run(command.format(pid=pid))
                assert blocked is not None and "proc_" in blocked
            assert run(command.format(pid=child.pid)) is None
            assert run(command.format(pid=OTHER)) is None
        finally:
            child.stdin.close()


@pytest.mark.parametrize(("command", "blocked"), [
    ("pgrep -f 'hermes_cli.main gateway run' | xargs kill", True),
    ("ps -eo pid,args | grep -F 'hermes_cli.main gateway run' | awk '{print $1}' | xargs kill", True),
    ("Get-Process | Where-Object { $_.CommandLine -like '*hermes gateway run*' } | Stop-Process", True),
    ("ps -eo pid,args | grep -F 'hermes_cli.main gateway run'", False),
    ("ps -eo pid,args | grep -F 'hermes_cli.main gateway run' | xargs echo kill", False),
    ("ps -eo pid,args | grep -v 'hermes_cli.main gateway run' | xargs kill", False),
    ("ps -eo pid,args | grep -F 'hermes_cli.main gateway run'; echo ok | xargs kill", False),
    ("ps -eo pid,args | grep -F '/scratch/my-owned-worker' | awk '{print $1}' | xargs kill", False),
])
def test_gateway_cmdline_pipeline_is_blocked_only_when_consumed_by_a_killer(run, command, blocked):
    assert (run(command) is not None) is blocked


@pytest.fixture
def classify_fixture_command(run, monkeypatch):
    # The guard sees the real sink name; the fixture text itself cannot invoke a destructive sink.
    from cron import lifecycle_guard

    original = lifecycle_guard._executable_name
    monkeypatch.setattr(lifecycle_guard, "_executable_name", lambda word: original(word).removeprefix("fixture-"))
    return run


MODULE = "hermes_cli.main gateway run"
CLI = "hermes gateway run"
SELECT = f"pgrep -f '{CLI}'"
PS_SELECT = f"ps -eo pid,args | grep -F '{MODULE}'"
CIM_SELECT = f"Get-CimInstance Win32_Process | Where-Object CommandLine -like '*{CLI}*'"


@pytest.mark.parametrize(("command", "blocked"), [
    pytest.param(f"fixture-kill $(pgrep -f '{MODULE}')", True, id="controller-dollar-substitution"),
    pytest.param(f"fixture-kill -9 `{SELECT}`", True, id="controller-backtick-substitution"),
    pytest.param(f"fixture-kill $({PS_SELECT} | awk '{{print $1}}')", True, id="controller-pipeline-substitution"),
    pytest.param(f"for p in $({SELECT}); do fixture-kill \"$p\"; done", True, id="controller-for-loop"),
    pytest.param(f"ps aux | grep '{CLI}' | grep -v grep | awk '{{print $2}}' | xargs fixture-kill", True,
                 id="controller-grep-exclusion"),
    pytest.param(f"pgrep -af '{MODULE}' | awk '{{print $1}}' | xargs fixture-kill", True,
                 id="controller-pgrep-combined-flags"),
    pytest.param(f"pgrep -fa '{MODULE}' | xargs fixture-kill", True, id="pgrep-full-flag-first"),
    pytest.param(f"fixture-taskkill /F /PID $({SELECT})", True, id="review-1-taskkill-substitution"),
    pytest.param(f"fixture-Stop-Process -Id $({SELECT})", True, id="review-1-stop-process-substitution"),
    pytest.param(f'''powershell -c "fixture-Stop-Process -Id (Get-Process | Where-Object {{ $_.CommandLine -like '*{CLI}*' }}).Id"''',
                 True, id="review-2-powershell-parenthesised-pid"),
    pytest.param(f"ps -eo pid,args | awk '/{MODULE}/ {{print $1}}' | xargs fixture-kill", True,
                 id="review-3-awk-selector"),
    pytest.param(f"{PS_SELECT} | grep -v grep | gawk '{{print $1}}' | mawk '{{print $1}}' | xargs fixture-kill",
                 True, id="review-4-grep-and-awk-variants"),
    pytest.param(f"{PS_SELECT} | tr -s ' ' | sed 's/^ *//' | cut -d ' ' -f 1 | xargs fixture-kill", True,
                 id="review-5-tr-and-sed"),
    pytest.param(f"{PS_SELECT} |\n awk '{{print $1}}' | xargs fixture-kill", True, id="review-6-trailing-pipe"),
    pytest.param(f"{PS_SELECT} | \\\n awk '{{print $1}}' | xargs fixture-kill", True, id="review-6-backslash-newline"),
    pytest.param(f"{PS_SELECT} | \\\r\n awk '{{print $1}}' | xargs fixture-kill", True, id="review-6-backslash-crlf"),
    pytest.param(f"{PS_SELECT} |\r\n awk '{{print $1}}' | xargs fixture-kill", True, id="review-6-crlf"),
    pytest.param(f"{CIM_SELECT} | `\r\n fixture-Stop-Process", True, id="review-6-powershell-backtick"),
    pytest.param(f"{PS_SELECT} |& awk '{{print $1}}' | xargs fixture-kill", True, id="review-7-pipe-stderr"),
    pytest.param("pgrep -f 'hermes-gateway run' | xargs fixture-kill", True, id="review-8-gateway-entrypoint"),
    pytest.param(f"pgrep -f '/opt/example/bin/python3 -m {MODULE}' | xargs fixture-kill", True,
                 id="review-8-path-qualified-interpreter"),
    pytest.param("ps aux | grep '[h]ermes gateway run' | xargs fixture-kill", True, id="review-8-bracketed-grep"),
    pytest.param("ps aux | awk '/[h]ermes gateway run/ {print $2}' | xargs fixture-kill", True,
                 id="review-8-bracketed-awk"),
    pytest.param(f"xargs fixture-kill < <({SELECT})", True, id="xargs-process-substitution"),
    pytest.param(f"xargs fixture-kill $({SELECT})", True, id="xargs-command-substitution"),
    pytest.param(f"{SELECT} | while IFS= read -r p; do fixture-kill $p; done", True, id="pipeline-while-read"),
    pytest.param(f'''{PS_SELECT} | awk '{{print "fixture-kill "$1}}' | fixture-sh''', True, id="shell-consumer"),
    pytest.param(f"{PS_SELECT} | fixture-source /dev/stdin", True, id="source-consumer"),
    pytest.param(f"fixture-eval $({PS_SELECT})", True, id="eval-consumer"),
    pytest.param(f"{CIM_SELECT} | fixture-Invoke-CimMethod -MethodName Terminate", True, id="cim-terminate-ps51"),
    pytest.param(f"{CIM_SELECT} | ForEach-Object {{ fixture-Stop-Process -Id $_.ProcessId }}", True,
                 id="cim-foreach-ps51"),
    pytest.param(f"{CIM_SELECT} | ForEach-Object {{ Write-Output $_.ProcessId }}", False, id="cim-foreach-read-only"),
    pytest.param(f"{CIM_SELECT} | fixture-Invoke-CimMethod -MethodName GetOwner", False, id="cim-method-read-only"),
    pytest.param(f"{SELECT} | xargs fixture-kill -0", False, id="xargs-signal-zero"),
    pytest.param(f"{SELECT} | xargs fixture-kill -s 0", False, id="xargs-signal-zero-separate"),
    pytest.param(f"{SELECT} | xargs fixture-kill -USR2", False, id="xargs-usr2-stack-dump"),
    pytest.param(f"fixture-kill -0 $({SELECT})", False, id="substitution-signal-zero"),
    pytest.param(f"pgrep -vf '{CLI}' | xargs fixture-kill", False, id="pgrep-inverted-combined"),
    pytest.param(f"pgrep -f --invert '{CLI}' | xargs fixture-kill", False, id="pgrep-inverted-long"),
    pytest.param(f"{PS_SELECT}\necho ok | xargs fixture-kill", False, id="selection-does-not-cross-statements"),
    pytest.param(f"{PS_SELECT} || xargs fixture-kill", False, id="conditional-is-not-a-pipe"),
    pytest.param(f"echo $({SELECT}); xargs fixture-kill", False, id="substitution-not-a-killer-operand"),
    pytest.param(f"fixture-kill '$({SELECT})'", False, id="single-quoted-substitution-is-data"),
    pytest.param("fixture-kill $(pgrep -f '/tmp/unrelated-example-worker')", False, id="unrelated-selection"),
    pytest.param(f"for p in $({SELECT}); do echo $p; done; fixture-kill $p", False, id="loop-scope-is-bounded"),
    pytest.param(f"{SELECT} | xargs fixture-taskkill /S another-host /PID", False, id="taskkill-remote-host"),
])
def test_runtime_pid_flow_verdict(classify_fixture_command, command, blocked):
    assert (classify_fixture_command(command) is not None) is blocked


@pytest.mark.parametrize("wrapper", ["sudo", "env", "timeout 5", "nice", "nohup", "command", "exec"])
def test_xargs_peels_transparent_wrapper(classify_fixture_command, wrapper):
    assert classify_fixture_command(f"{SELECT} | xargs {wrapper} fixture-kill") is not None


@pytest.mark.parametrize("command", ["kill -Id:{pid}", "kill 1,{pid}", "powershell -c 'kill -Id {pid}'"])
def test_powershell_kill_alias_blocks_literal_gateway_pid(run, monkeypatch, command):
    # PID 1 can be the real outer ancestor on POSIX; isolate the PowerShell binding verdict.
    monkeypatch.setattr("tools.terminal_tool_guards._gateway_ancestor_pids", lambda pid: ())
    assert run(command.format(pid=PID)) is not None
    assert run(command.format(pid=OTHER)) is None


def test_unexpected_ancestry_failure_preserves_guard_verdicts(run, monkeypatch):
    def cannot_resolve(pid):
        raise RuntimeError("ancestry lookup failed")

    monkeypatch.setattr("tools.terminal_tool_guards._gateway_ancestor_pids", cannot_resolve)
    assert run(f"kill {PID}") is not None
    assert run(f"kill {OTHER}") is None


def test_unexpected_scan_failure_refuses_instead_of_raising(run, monkeypatch):
    def cannot_scan(command):
        raise RuntimeError("scanner failed")

    monkeypatch.setattr("cron.lifecycle_guard.contains_launchctl_submit_command", cannot_scan)
    verdict = run("echo ok")
    assert verdict is not None and "could not verify" in verdict


def test_windows_supervisor_chain_and_unrelated_pid_verdicts(run, monkeypatch):
    from types import SimpleNamespace

    # Gateway Python -> service launcher -> Windows service manager. The real parent walk follows
    # each parent() link; the verdict, not the intermediate PID list, is the assertion.
    manager = SimpleNamespace(pid=OTHER + 2, parent=lambda: None)
    launcher = SimpleNamespace(pid=OTHER + 1, parent=lambda: manager)
    gateway = SimpleNamespace(pid=PID, parent=lambda: launcher)
    monkeypatch.setattr("tools.terminal_tool_guards.psutil.Process", lambda pid: gateway)
    assert run(f"taskkill /PID:{launcher.pid} /T") is not None
    assert run(f"Stop-Process -Id {manager.pid}") is not None
    assert run(f"taskkill /PID {OTHER} /T") is None


@pytest.mark.platforms("posix")
def test_sigusr2_is_safe_for_the_gateway_only(run):
    assert run(f"kill -USR2 {PID}") is None
    assert run(f"kill -USR2 {os.getppid()}") is not None


def test_malformed_or_unresolved_pid_is_not_a_proven_target(run):
    assert run("kill '" + "9" * 5000) is None
    assert run("kill 999999999999") is None


def test_referenced_script_killing_gateway_pid_is_blocked(run, tmp_path):
    script = tmp_path / "restart.sh"
    script.write_text(f"#!/bin/sh\nkill -9 {PID}\n")
    assert run(f'bash "{script.as_posix()}"') is not None


@pytest.mark.parametrize("command", [
    "kill {other}", "kill -9 {other}", "taskkill /F /PID {other}",
    "echo kill {pid}", "grep 'kill {pid}' input.txt",
    "kill -l {pid}", "kill -0 {pid}", "kill -s 0 {pid}", "kill -s {pid} {other}",
    "taskkill /S remotehost /PID {pid}",
    # A leading `-N` with no signal before it is a signal number, not a target.
    "kill -{pid} {other}", "kill +{other}", "kill -9 -{other}", "kill -- -{other}", "kill {other} -{other}",
    "kill 2>/dev/null -s 0 {pid}", "kill > /dev/null -0 {pid}", "kill <<<x -0 {pid}",
    "Stop-Process {other} -Force", "Stop-Process -Id:{other}", "Stop-Process -Id {other}, 999999999",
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
    "bash -c \"eval 'sh -c \\\"kill {pid}\\\"'\"", "eval 'bash \"{script}\"'",
])
def test_string_runner_payloads_open_shell_payloads_and_scripts(run, tmp_path, command):
    script = tmp_path / "k.sh"
    script.write_text(f"#!/bin/sh\nkill -9 {PID}\n")
    assert run(command.format(pid=PID, script=script.as_posix())) is not None


@pytest.mark.parametrize("runner", ["eval 'bash k.sh'", "cmd /c 'bash k.sh'", "x=$(eval 'bash k.sh')"])
def test_string_runner_payloads_see_heredoc_written_scripts(run, runner):
    # k.sh doesn't exist yet: the payload rescan only finds the kill through the heredoc body.
    assert run(f"cat > k.sh <<'EOF'\nkill -9 {PID}\nEOF\n{runner}") is not None


def test_oversized_numeric_operand_keeps_the_script_walk(run, tmp_path):
    script = tmp_path / "restart.sh"
    script.write_text("#!/bin/sh\nhermes gateway restart\n")
    assert run(f'kill {"1" * 5000} 2>/dev/null; bash "{script.as_posix()}"') is not None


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
