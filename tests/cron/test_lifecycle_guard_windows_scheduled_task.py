"""Windows Scheduled Task ops on the gateway task are gateway-lifecycle commands.

``hermes_cli/gateway_windows.py`` installs and supervises the gateway as a
Scheduled Task named ``Hermes_Gateway`` / ``Hermes_Gateway_<profile>``
(``_TASK_NAME_DEFAULT``). Stopping or deleting that task is the same operation
the guard already hard-blocks on the other two platforms:

    macOS    launchctl bootout gui/501/ai.hermes.gateway   (Branch B)
    Linux    systemctl stop hermes-gateway                 (Branch C)
    Windows  schtasks /end /tn Hermes_Gateway_alice         (Branch F, here)

Before Branch F the Windows forms returned False, so the identical intent was
hard-blocked on macOS/Linux and silently allowed on Windows, leaving only the
bypassable approval layer (``approval/gate.py``, skipped on ``force=True``) —
the same asymmetry #80260 closed for ``bootout``/``remove``/``disable``.

These are pure string-predicate tests: no Scheduled Task is created or touched,
so they run identically on every host.
"""

import time

import pytest

from cron.lifecycle_guard import contains_gateway_lifecycle_command


@pytest.mark.parametrize("command", [
    # schtasks, op flag before the task name
    "schtasks /end /tn Hermes_Gateway",
    "schtasks /end /tn Hermes_Gateway_alice",
    "schtasks /delete /tn Hermes_Gateway /f",
    # ...and after it: flag order is not fixed on the command line
    "schtasks /tn Hermes_Gateway_alice /end",
    "schtasks /tn Hermes_Gateway /delete /f",
    # `/change /disable` is what makes a stop durable across boots
    "schtasks /change /disable /tn Hermes_Gateway",
    "schtasks /tn Hermes_Gateway /change /disable",
    # PowerShell cmdlets, label as an argument
    "Stop-ScheduledTask -TaskName Hermes_Gateway_alice",
    "Unregister-ScheduledTask -TaskName Hermes_Gateway -Confirm:$false",
    "Disable-ScheduledTask -TaskName Hermes_Gateway",
    # ...and label from a pipeline, where it precedes the cmdlet
    "Get-ScheduledTask -TaskName Hermes_Gateway* | Stop-ScheduledTask",
    "Get-ScheduledTask -TaskName Hermes_Gateway* | Where-Object { $_.State -eq 'Running' } | Stop-ScheduledTask",
    "Get-ScheduledTask | Where-Object { $_.TaskName -like 'Hermes_Gateway*' } | Disable-ScheduledTask",
    "(Get-ScheduledTask -TaskName Hermes_Gateway) | Unregister-ScheduledTask -Confirm:$false",
    "Get-ScheduledTask -TaskName Hermes_Gateway* | ForEach-Object { Stop-ScheduledTask -InputObject $_ }",
    "Stop-ScheduledTask -InputObject (Get-ScheduledTask -TaskName Hermes_Gateway)",
    # ...of a profile whose own name ends in the label
    "Get-ScheduledTask -TaskName Hermes_Gateway_backup_hermes_gateway | Stop-ScheduledTask",
    # ...over several lines, and as a later statement of a block
    "Get-ScheduledTask -TaskName Hermes_Gateway |\n  Where-Object { $_.State -eq 'Running' } |\n  Stop-ScheduledTask",
    "Get-ScheduledTask -TaskName Hermes_Gateway |\r\n  Where-Object State -eq Running |\r\n  Stop-ScheduledTask",
    "Get-ScheduledTask -TaskName Hermes_Gateway | ForEach-Object { Write-Host $_; Stop-ScheduledTask -InputObject $_ }",
    "Get-ScheduledTask -TaskName Hermes_Gateway | ForEach-Object {\n  Write-Host $_\n  Stop-ScheduledTask -InputObject $_\n}",
    # PowerShell and batch line continuations
    "Stop-ScheduledTask `\n  -TaskName Hermes_Gateway",
    "schtasks ^\n  /end ^\r\n  /tn Hermes_Gateway",
    # A group or a descriptor redirect before the task name does not end the command.
    "schtasks /end /s $(hostname) /tn Hermes_Gateway",
    "schtasks /end 2>&1 /tn Hermes_Gateway",
    "Stop-ScheduledTask -CimSession (New-CimSession) -TaskName Hermes_Gateway",
    "Stop-ScheduledTask -CimSession (New-CimSession -Name (hostname)) -TaskName Hermes_Gateway",
    "Get-ScheduledTask -TaskName Hermes_Gateway 2>&1 | Stop-ScheduledTask",
    # case-insensitive, and the hyphen/dot spellings of the label
    "SCHTASKS /END /TN HERMES_GATEWAY",
    "schtasks /end /tn hermes-gateway",
    "schtasks /end /tn hermes.gateway",
])
def test_windows_scheduled_task_gateway_ops_are_blocked(command):
    assert contains_gateway_lifecycle_command(command), f"should block: {command!r}"


@pytest.mark.parametrize("command", [
    # Unrelated tasks stay usable — the label anchor carries the whole decision.
    "schtasks /end /tn BackupJob",
    "schtasks /delete /tn NightlyIndex /f",
    "Stop-ScheduledTask -TaskName SomeOtherTask",
    # Read-only inspection is not a lifecycle op.
    "schtasks /query /tn Hermes_Gateway",
    "Get-ScheduledTask -TaskName Hermes_Gateway",
    # Starting is benign, matching Branch A's exclusion of `hermes gateway start`.
    "schtasks /run /tn Hermes_Gateway",
    "schtasks /create /tn Hermes_Gateway /tr hermes.exe /sc onlogon",
    # `/change` alone (e.g. re-pointing the run-as user) is not a stop.
    "schtasks /change /tn Hermes_Gateway /ru SYSTEM",
    # A stop of another task later on the line is not about the gateway task.
    "schtasks /query /tn Hermes_Gateway; schtasks /end /tn BackupJob",
    "Get-ScheduledTask -TaskName Hermes_Gateway; Disable-ScheduledTask -TaskName BackupJob",
    "Stop-ScheduledTask -TaskName BackupJob; Get-ScheduledTask -TaskName Hermes_Gateway",
    "Write-Output (schtasks /end /tn BackupJob) (schtasks /query /tn Hermes_Gateway)",
    # Nor is one in another pipeline stage, or a cmdlet name that is only search text.
    "Stop-ScheduledTask -TaskName BackupJob -PassThru | Out-File hermes_gateway.log",
    "Get-Content hermes_gateway.log | Select-String Disable-ScheduledTask",
    "Get-ScheduledTask -TaskName Hermes_Gateway || Stop-ScheduledTask -TaskName BackupJob",
    # Nor is one on the next line, or after a block or group that is already closed.
    "Get-ScheduledTask -TaskName Hermes_Gateway\nStop-ScheduledTask -TaskName BackupJob",
    "Get-ScheduledTask -TaskName Hermes_Gateway\nGet-ScheduledTask -TaskName BackupJob | Stop-ScheduledTask",
    "Get-ScheduledTask -TaskName Hermes_Gateway | ForEach-Object { $_.State }; Stop-ScheduledTask -TaskName BackupJob",
    "Stop-ScheduledTask -CimSession (New-CimSession) -TaskName BackupJob; Get-ScheduledTask -TaskName Hermes_Gateway",
    "schtasks /end /tn BackupJob 2>&1 & schtasks /query /tn Hermes_Gateway",
])
def test_benign_and_unrelated_scheduled_task_commands_are_not_blocked(command):
    assert not contains_gateway_lifecycle_command(command), f"should allow: {command!r}"


def test_windows_branch_matches_the_other_platforms_for_the_same_intent():
    """Stop-the-gateway must be blocked on all three platforms, not two."""
    assert contains_gateway_lifecycle_command("launchctl bootout gui/501/ai.hermes.gateway")
    assert contains_gateway_lifecycle_command("systemctl stop hermes-gateway")
    assert contains_gateway_lifecycle_command("schtasks /end /tn Hermes_Gateway")


@pytest.mark.parametrize("line", [
    "schtasks /change /disable " * 2400,
    "systemctl disable --now " * 2600,
    "hermes_gateway | " * 3800,
    "-m hermes_cli -p x " * 3000,
    "hermes_gateway { " * 3800,
    "hermes_gateway |\n" * 3800,
    "hermes_gateway {" + "\n" * 60000,
    "schtasks (" * 6000,
    "systemctl reload (x) " * 3000,
], ids=[
    # Short ids: pytest puts the id in an environment variable, and Windows refuses one over 32,767 characters.
    "schtasks", "systemctl", "pipes", "module", "blocks", "pipe-lines", "blank-lines", "open-groups", "groups",
])
def test_long_line_without_a_match_is_scanned_quickly(line):
    """The scan holds the GIL, so it must not go cubic on a line within the 64 KiB budget."""
    started = time.monotonic()
    assert not contains_gateway_lifecycle_command(line)
    assert time.monotonic() - started < 10
