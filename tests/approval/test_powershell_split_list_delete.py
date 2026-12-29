"""A PowerShell delete over `'a', $env:X + '\b'` deletes the whole of `$env:X`: a person decides (#147373).

PowerShell's comma binds tighter than `+`, so the list holds the parent folder itself. Smart review read the text
as cache folders, approved it, and a user lost their profile's application data.
"""

import time

import pytest

from approval import context as approval_context
from approval import gate
from approval.detection.patterns import _PS_SPLIT_LIST_DELETE_DESCRIPTION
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
    r"""pwsh -c "$p = 'C:\a', $env:APPDATA + '\npm-cache'; Remove-Item $p -Recurse" """,
    r"""powershell -c 'Remove-Item -Recurse -Path "C:\a", "$env:APPDATA" + "\npm-cache"'""",
    r"""Remove-Item -Recurse -Force @($a + '\x', $b + '\y')""",
])
def test_a_person_decides_even_when_the_reviewer_would_approve(smart_cli, command):
    assert smart_cli(command) == (False, 1)


@pytest.mark.parametrize("command", [
    PARENTHESIZED,
    r"""powershell -c "Remove-Item -Recurse 'C:\a', 'C:\b'" """,
    r"""powershell -c "Remove-Item -Recurse ($env:TEMP + '\x')" """,
])
def test_other_deletes_stay_with_the_reviewer(smart_cli, command):
    assert detect_dangerous_command(command)[0]
    assert smart_cli(command) == (True, 0)


@pytest.mark.parametrize("command", [
    r"""powershell -c "$p = 'C:\a', $env:APPDATA + '\b'; Get-ChildItem $p" """,
    """python3 report.py 'a', "b" + "c" """,
])
def test_a_list_without_a_delete_keeps_its_rule(command):
    assert detect_dangerous_command(command)[1] != _PS_SPLIT_LIST_DELETE_DESCRIPTION


def test_long_lists_are_read_quickly():
    command = "powershell -c \"Remove-Item " + "'a', $b " * 10_000 + '"'
    started = time.monotonic()
    detect_dangerous_command(command)
    assert time.monotonic() - started < 20
