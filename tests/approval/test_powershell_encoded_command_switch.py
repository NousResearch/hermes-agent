"""PowerShell runs a Base64 script for every spelling of ``-EncodedCommand`` it accepts.

``powershell.exe`` and ``pwsh`` take any prefix of the switch name (``-e``, ``-en``, ``-enc``,
``-enco`` ... ``-encodedcommand``) and the ``-ec`` alias. The approval rule listed only ``-e``,
``-enc`` and the full name, so the other spellings ran without a prompt.
"""

import pytest

import approval.gate as approval_module
from approval.gate import check_all_command_guards, detect_dangerous_command
from gateway.session_context import reset_session_vars

ENCODED = "PowerShell encoded command execution"
SPELLINGS = ["ec", *("encodedcommand"[:n] for n in range(1, 15))]


@pytest.mark.parametrize("switch", SPELLINGS)
def test_every_accepted_spelling_prompts(switch):
    for command in (f"pwsh -{switch} dABvAHUAYwBoAA==",
                    f"powershell.exe -NoProfile -ExecutionPolicy Bypass -{switch.upper()} dABvAHUAYwBoAA=="):
        dangerous, _key, description = detect_dangerous_command(command)
        assert dangerous is True, command
        assert description == ENCODED, command


@pytest.mark.parametrize("command", [
    "pwsh -NoProfile -File build.ps1 -Encoding utf8",
    "pwsh -ExecutionPolicy Bypass -File build.ps1",
    "pwsh -ex bypass -File build.ps1",
    "pwsh -ep bypass -File build.ps1",
    "pwsh -EncodedArguments AAAA -File build.ps1",
    "pwsh -ea AAAA -File build.ps1",
])
def test_other_switches_do_not_raise_the_encoded_command_rule(command):
    assert detect_dangerous_command(command)[2] != ENCODED


@pytest.mark.parametrize("command", [
    "pwsh -File report.ps1 -en value",
    "pwsh -fi report.ps1 -ec value",
    'pwsh -Command "Get-Content notes.txt -En utf8"',
    'pwsh -NoProfile -c "Get-Content notes.txt -Encod utf8"',
    'pwsh -com "Get-Date" -ec x',
    'pwsh -cwa "Get-Date" -en x',
    'pwsh -CommandWithArgs "Get-Date" -en x',
    'pwsh "-File" report.ps1 -en utf8',
    "pwsh '-File' report.ps1 -ec value",
    "pwsh -NoProfile -'fi' report.ps1 -en utf8",
    'pwsh "-Command" "Get-Content notes.txt -En utf8"',
    """pwsh '-c' 'Get-Content notes.txt -Encod utf8'""",
    'pwsh -"cwa" "Get-Date" -en x',
])
def test_newly_listed_spellings_are_not_read_from_script_arguments_or_command_text(command):
    """After -File or -Command the rest of the line belongs to the script: `-En` there is -Encoding."""
    assert detect_dangerous_command(command)[2] != ENCODED


@pytest.mark.parametrize("command", [
    'pwsh -c "Get-Date"; pwsh -ec dABvAHUAYwBoAA==',
    "pwsh -File build.ps1 && powershell.exe -NoProfile -encodedc dABvAHUAYwBoAA==",
    "pwsh -ec dABvAHUAYwBoAA== -File build.ps1",
    'pwsh -WorkingDirectory "C:/work dir" -en dABvAHUAYwBoAA==',
    "ssh build-host 'pwsh -ec dABvAHUAYwBoAA=='",
    'pwsh "-NoProfile" -en dABvAHUAYwBoAA==',
    'pwsh "-ec" dABvAHUAYwBoAA== "-File" build.ps1',
    'pwsh "-File" build.ps1; pwsh -en dABvAHUAYwBoAA==',
])
def test_a_spelling_among_the_programs_own_options_prompts(command):
    assert detect_dangerous_command(command)[2] == ENCODED


@pytest.mark.parametrize("switch", ["ec", "en", "encodedc"])
def test_unattended_job_refuses_a_short_spelling(monkeypatch, switch):
    """Through the command gate: a cron job in the default deny mode refuses it, as it refuses -enc."""
    approval_module._permanent_approved.clear()
    reset_session_vars()
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("approval.context._get_cron_approval_mode", lambda: "deny")

    result = check_all_command_guards(f"pwsh -{switch} dABvAHUAYwBoAA==", "local")

    assert not result["approved"]
    assert "BLOCKED" in result["message"]


@pytest.mark.parametrize("command", [
    'pwsh "-File" report.ps1 -en utf8',
    """pwsh '-Command' "Get-Content notes.txt -En utf8\"""",
])
def test_unattended_job_keeps_its_saved_script_approval_for_a_quoted_option(monkeypatch, command):
    """Through the command gate: the quotes are the shell's, so the approval key stays the script rule's."""
    reset_session_vars()
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("approval.context._get_cron_approval_mode", lambda: "deny")
    monkeypatch.setattr(approval_module, "_permanent_approved", {"script execution via -e/-c flag"})

    assert check_all_command_guards(command, "local")["approved"] is True
