"""A PowerShell delete over `'a', $env:X + '\b'` deletes the whole of `$env:X`: a person decides (#147373).

PowerShell's comma binds tighter than `+`, so the list holds the parent folder itself. Smart review read the text
as cache folders, approved it, and a user lost their profile's application data.
"""

import time

import pytest

from approval import context as approval_context
from approval import gate
from approval.detection.powershell_lists import PS_SPLIT_LIST_DELETE_DESCRIPTION, deletes_over_split_list
from approval.gate import check_all_command_guards, detect_dangerous_command

DELETE_EACH = "{ if (Test-Path $p) { Get-ChildItem $p -Recurse -Force | Remove-Item -Recurse -Force } }"
REPORTED = (
    r"""powershell.exe -NoProfile -Command "foreach ($p in @('C:\Windows\Temp', $env:TEMP, """
    r"""$env:LOCALAPPDATA + '\pip\cache')) """ + DELETE_EACH + '"')
PARENTHESIZED = REPORTED.replace(r"$env:LOCALAPPDATA + '\pip\cache'", r"($env:LOCALAPPDATA + '\pip\cache')")
SESSION = "split-list-delete"


@pytest.fixture
def smart_cli(monkeypatch):
    """An attended CLI in smart mode whose reviewer approves everything; returns (result, times a person was asked)."""
    for name in ("HERMES_CRON_SESSION", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(gate, "get_current_session_key", lambda *_, **__: SESSION)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "smart")
    monkeypatch.setattr("approval.smart._smart_approve", lambda *_: "approve")
    gate.clear_session(SESSION)

    def run(command):
        asked = []
        result = check_all_command_guards(command, "local", approval_callback=lambda *a, **_: asked.append(a) or "deny")
        return result["approved"], len(asked)

    yield run
    gate.clear_session(SESSION)


@pytest.mark.parametrize("command", [
    REPORTED,
    REPORTED.replace("Remove-Item", "ri"),
    REPORTED.replace("$env:LOCALAPPDATA", "$base"),
    REPORTED.replace("$env:LOCALAPPDATA", "${env:ProgramFiles(x86)}"),
    REPORTED.replace("$env:LOCALAPPDATA", "$root.FullName"),
    REPORTED.replace("$env:LOCALAPPDATA", "$dirs[$i].FullName"),
    REPORTED.replace("$env:LOCALAPPDATA", "[Environment]::GetFolderPath('LocalApplicationData')"),
    REPORTED.replace("$env:TEMP, ", "(Join-Path $env:TEMP 'x'), ${env:ProgramFiles(x86)}, 'C:\\Program Files (x86)\\a', "),
    REPORTED.replace("in @('C:\\Windows\\Temp', $env:TEMP, ", "in 'C:\\a', ").replace("foreach (", "foreach("),
    REPORTED.replace("$env:TEMP, ", "$env:TEMP, # caches\n"),
    REPORTED.replace("-NoProfile", "-NoProfile -ExecutionPolicy Bypass"),
    REPORTED.replace("foreach", 'Write-Host \\"cleaning\\"; foreach').replace("$", "\\$"),
    REPORTED.replace("powershell.exe", '"C:\\Program Files\\PowerShell\\7\\pwsh.exe"'),
    REPORTED.replace("powershell.exe", "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"),
    REPORTED.replace("powershell.exe", "sudo -u build pwsh"),
    "POWERSHELL_TELEMETRY_OPTOUT=1 " + REPORTED,
    r"""pwsh -c "$p = 'C:\a', $env:APPDATA + '\npm-cache'; Remove-Item $p -Recurse" """,
    r"""powershell -Command "rm -Recurse -Force @('C:\a', $env:APPDATA + '\npm-cache')" """,
    r"""powershell -c "$p = 'C:\a', $env:APPDATA + '\npm-cache'; Get-ChildItem $p -Recurse -File | ri -Force" """,
    "powershell -c \"$p = @('C:\\a', $env:APPDATA + '\\b')\nrm $p -Recurse -Force\"",
    r"""powershell -c "Remove-Item('C:\a', $env:APPDATA + '\b') -Recurse -Force" """,
    r"""powershell -c "$n = $s.Replace('a', 'b'); $p = 'C:\a', $env:APPDATA + '\b'; rm $p -Recurse" """,
    r"""powershell -c "Get-Date" && """ + REPORTED,
    r"""powershell -c 'Remove-Item -Recurse -Path @("C:\a", $env:APPDATA + "\npm-cache")'""",
])
def test_a_person_decides_even_when_the_reviewer_would_approve(smart_cli, command):
    assert smart_cli(command) == (False, 1)


@pytest.mark.parametrize("command", [
    PARENTHESIZED,
    r"""powershell -c "Remove-Item -Recurse 'C:\a', 'C:\b'" """,
    r"""powershell -c "Remove-Item -Recurse ($env:TEMP + '\x')" """,
    r"""powershell -c "$d = $src.Replace('.zip', $tag + '.dir'); Remove-Item $d -Recurse -Force" """,
    "awk '{print $1, $2 + $3}' data.txt > sums.txt; rm -r build",
    """python3 -c "x = ('a', 'b' + 'c')"; rm -r build""",
    # Started by a launcher, the script is that launcher's argument: the general delete rule, as before.
    REPORTED.replace("powershell.exe", "cmd /c powershell"),
    'ssh winhost "' + REPORTED.replace('"', '\\"').replace("$", "\\$") + '"',
])
def test_other_deletes_stay_with_the_reviewer(smart_cli, command):
    assert detect_dangerous_command(command)[0]
    assert smart_cli(command) == (True, 0)


@pytest.mark.parametrize("command", [
    r"""powershell -c "$p = 'C:\a', $env:APPDATA + '\b'; Get-ChildItem $p" """,
    r"""powershell -c "Get-ChildItem 'C:\a', $env:APPDATA + '\b'" > out.txt; cat out.txt; rm out.txt""",
    "pwsh ./build.ps1 && awk '{print $1, $2 + $3}' r.txt > s.txt && rm r.txt",
    """git commit -m "powershell Remove-Item: $p = @('a', $x + 'b') splits" """,
    """grep -n Remove-Item a.ps1; awk '{x = ($1, $2 + $3)}' f""",
])
def test_a_list_without_a_delete_keeps_its_rule(command):
    assert detect_dangerous_command(command)[1] != PS_SPLIT_LIST_DELETE_DESCRIPTION


@pytest.mark.parametrize("command", [
    """cmd /c "powershell -File build.ps1" && awk '{print $1, $2 + $3}' r.txt > s.txt && rm r.txt""",
    """cmd.exe /c "pwsh build.ps1"; awk '{print $1, $2 + $3}' r.txt > s.txt; rm r.txt""",
    """ssh winhost "powershell -File build.ps1" && awk '{print $1, $2 + $3}' r.txt > s.txt && rm r.txt""",
    """ssh winhost 'powershell Get-Process' | awk '{print $1, $2 + $3}' > s.txt; rm r.txt""",
    """grep -n "cmd /c powershell build" notes.txt > r.txt; awk '{print $1, $2 + $3}' r.txt; rm r.txt""",
])
def test_a_quoted_launcher_before_an_awk_list_and_rm_runs_without_a_prompt(smart_cli, command):
    assert not detect_dangerous_command(command)[0]
    assert smart_cli(command) == (True, 0)


def test_long_lists_are_read_quickly():
    script = "Remove-Item $p; " + "$a.x(, (, $b, " * 20_000 + "$x[" * 20_000
    started = time.monotonic()
    assert not deletes_over_split_list(script)
    assert time.monotonic() - started < 5
