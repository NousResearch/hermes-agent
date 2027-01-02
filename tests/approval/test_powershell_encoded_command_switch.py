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
    "pwsh -File&>out.txt report.ps1 -en utf8",
    "which pwsh && pwsh -File ./build.ps1 -Root $(pwd) -en utf8",
    'bash -lc "pwsh \\"-Command\\" Get-Content notes.txt -En utf8"',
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
    "pwsh ./report.ps1 -en value",
    "pwsh -NoProfile build.ps1 -enco utf8",
    'pwsh "-nop" -sta "./my report.ps1" -en utf8',
    'pwsh "-NoProfile" ./report.ps1 -en utf8',
    "pwsh -Login ./report.ps1 -en utf8",
    "pwsh -ExecutionPolicy Bypass ./report.ps1 -ec value",
    "pwsh -Interactive ./report.ps1 -en utf8",
    "pwsh --NoLogo ./report.ps1 -en utf8",
    'pwsh "$HOME/report.ps1" -en utf8',
    "pwsh $(pwd)/report.ps1 -en utf8",
    'cmd /c "pwsh \\"-File\\" report.ps1 -en utf8"',
    'ssh build-host "pwsh \\"-File\\" report.ps1 -en utf8"',
    'powershell "Get-Content notes.txt -En utf8"',
    'pwsh /c "Get-Content notes.txt -En utf8"',
    "pwsh --file report.ps1 -en value",
    'pwsh -com "Get-Content pwsh.log -En utf8"',
    "grep -r pwsh . | grep -ec foo",
    "which pwsh || echo -en missing",
    "P=$(which pwsh | head -1) || echo -en missing",
    "(which pwsh || true) && echo -en done",
    "pwsh -v; echo -en done",
    "pwsh -nop\necho -en done",
    "pwsh -nop>out.txt ./report.ps1 -en utf8",
    "pwsh -v>out.txt; echo -en done",
    'pwsh "$(dirname "my dir")/report.ps1" -en utf8',
    'pwsh -wd "$(dirname "my dir")" ./report.ps1 -en utf8',
    "pwsh /c>out.txt 'Get-Content notes.txt -En utf8'",
    "which pwsh || ./setup.sh $(pwd) -en utf8",
    "which pwsh && pwsh ./build.ps1 -Root $(pwd) -en utf8",
    "which pwsh || true; ./report.sh $(date +%F) -en utf8",
    'which pwsh || echo "missing (see docs)" -en',
    'which pwsh || echo ")" -en missing',
    "which pwsh || grep ')' -ec notes.txt",
    'which pwsh || cat $(echo "a)b") -en x',
    'which pwsh && pwsh ./build.ps1 -Title "step a)" -en utf8',
    'ssh build-host "which pwsh || echo none" && ./setup.sh $(basename "$(pwd)") -en utf8',
    'ssh build-host "which pwsh || echo none" && ./setup.sh "a)" -en utf8',
    "pwsh -nop&>out.txt ./report.ps1 -en utf8",
    "pwsh -NoProfile& echo -en done",
    "V=`pwsh -v`\necho -en done",
    "V=`pwsh --version 2>/dev/null`\r\necho -en done",
])
def test_newly_listed_spellings_end_at_the_script_and_at_the_next_command(command):
    """PowerShell runs the first word that is not one of its options as the script; `|`, `;`, a newline start another command."""
    assert detect_dangerous_command(command) == (False, None, None)


@pytest.mark.parametrize("command", ["pwsh ./report.ps1 -en value", "which pwsh || echo -en missing"])
def test_unattended_job_still_runs_a_script_argument_or_a_later_command(monkeypatch, command):
    approval_module._permanent_approved.clear()
    reset_session_vars()
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    for name in ("HERMES_INTERACTIVE", "HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("approval.context._get_cron_approval_mode", lambda: "deny")

    assert check_all_command_guards(command, "local")["approved"] is True


@pytest.mark.parametrize("command", [
    'pwsh -c "Get-Date"; pwsh -ec dABvAHUAYwBoAA==',
    "pwsh -File build.ps1 && powershell.exe -NoProfile -encodedc dABvAHUAYwBoAA==",
    "pwsh -ec dABvAHUAYwBoAA== -File build.ps1",
    'pwsh -WorkingDirectory "C:/work dir" -en dABvAHUAYwBoAA==',
    "ssh build-host 'pwsh -ec dABvAHUAYwBoAA=='",
    'pwsh "-NoProfile" -en dABvAHUAYwBoAA==',
    'pwsh "-ec" dABvAHUAYwBoAA== "-File" build.ps1',
    'pwsh "-File" build.ps1; pwsh -en dABvAHUAYwBoAA==',
    "pwsh -nop -w hidden -ep bypass -ec dABvAHUAYwBoAA==",
    'pwsh "-wd" "C:/work dir" -ec dABvAHUAYwBoAA==',
    'pwsh -WorkingDirectory:"C:/work dir" -en dABvAHUAYwBoAA==',
    'pwsh -WorkingDirectory "a;b" -en dABvAHUAYwBoAA==',
    'pwsh -WorkingDirectory "/tmp/build -c" -ec dABvAHUAYwBoAA==',
    "pwsh -CustomPipeName 'svc -f' -en dABvAHUAYwBoAA==",
    "pwsh -CustomPipeName -c -ec dABvAHUAYwBoAA==",
    'pwsh -nop "-work" -File -ec dABvAHUAYwBoAA==',
    "pwsh -Version 5.1 -en dABvAHUAYwBoAA==",
    'cmd /c "pwsh -wd \\"C:/work dir\\" -ec dABvAHUAYwBoAA=="',
    'cmd /c "pwsh \\"-CustomPipeName\\" \\"-c\\" -ec dABvAHUAYwBoAA=="',
    """ssh build-host 'pwsh "-ec" dABvAHUAYwBoAA=='""",
    "pwsh -config '' -ec dABvAHUAYwBoAA==",
    "pwsh -wd $(dirname $(pwd)) -ec dABvAHUAYwBoAA==",
    "pwsh " + "-nop " * 100 + "-ec dABvAHUAYwBoAA==",
    "powershell /NoProfile /ep bypass -ec dABvAHUAYwBoAA==",
    "pwsh-preview -NoProfile -ec dABvAHUAYwBoAA==",
    "$(which pwsh) -NoProfile -ec dABvAHUAYwBoAA==",
    "$(command -v pwsh 2>/dev/null) -NoProfile -ec dABvAHUAYwBoAA==",
    "& (Get-Command pwsh).Source -NoProfile -ec dABvAHUAYwBoAA==",
    "$(which pwsh | head -1) -ec dABvAHUAYwBoAA==",
    "$(command -v pwsh 2>&1) -ec dABvAHUAYwBoAA==",
    "$(command -v pwsh || true) -ec dABvAHUAYwBoAA==",
    "$(which pwsh 2>/dev/null | head -1) -ec dABvAHUAYwBoAA==",
    "`which pwsh | head -1` -ec dABvAHUAYwBoAA==",
    "(Get-Command pwsh).Definition -en dABvAHUAYwBoAA==",
    "pwsh $OPTS&>out.txt -ec dABvAHUAYwBoAA==",
    "pwsh.bat -ec dABvAHUAYwBoAA==",
    "pwsh.com -ec dABvAHUAYwBoAA==",
    "dotnet /opt/microsoft/powershell/7/pwsh.dll -nop -ec dABvAHUAYwBoAA==",
    'pwsh -NoProfile "$@" -ec dABvAHUAYwBoAA==',
    "pwsh $env:PSARGS -ec dABvAHUAYwBoAA==",
    "pwsh -NoProfile @common -ec dABvAHUAYwBoAA==",
    "pwsh %PSOPTS% -ec dABvAHUAYwBoAA==",
    "pwsh $OPTS$MORE -ec dABvAHUAYwBoAA==",
    'pwsh -config "" -ep bypass -ec dABvAHUAYwBoAA==',
    "pwsh -NoProfile `\n  -ep bypass `\n  -ec dABvAHUAYwBoAA==",
    "powershell.exe -NoProfile ^\r\n  -ec dABvAHUAYwBoAA==",
    "powershell.exe^\r\n  -ec dABvAHUAYwBoAA==",
    "pwsh -nop 2>&1 -ec dABvAHUAYwBoAA==",
    "pwsh > out.txt -ec dABvAHUAYwBoAA==",
    'pwsh "$OPTS" -ec dABvAHUAYwBoAA==',
    "pwsh -wd $(pwd) -noe -ec dABvAHUAYwBoAA==",
    "pwsh -nop>out.txt -ec dABvAHUAYwBoAA==",
    "pwsh>out.txt -ec dABvAHUAYwBoAA==",
    "pwsh -ep bypass>out.txt 2>&1 -ec dABvAHUAYwBoAA==",
    "pwsh -wd $(realpath $(dirname $(pwd))) -ec dABvAHUAYwBoAA==",
    'pwsh -wd "$(dirname "my dir")/sub" -ec dABvAHUAYwBoAA==',
    'pwsh -wd "`echo "a b"`" -ec dABvAHUAYwBoAA==',
    'pwsh -wd $(echo "a)b") -ec dABvAHUAYwBoAA==',
    "pwsh -wd $(echo 'a)b') -ec dABvAHUAYwBoAA==",
    'pwsh -wd $(dirname "$(pwd)") -ec dABvAHUAYwBoAA== && echo "done"',
    'pwsh "${OPTS:-$(echo -nop)}" -ec dABvAHUAYwBoAA==',
    "pwsh ${OPTS:+-nop -sta} -ec dABvAHUAYwBoAA==",
    'pwsh -nop > "$(dirname "my dir")/out" -ec dABvAHUAYwBoAA==',
    "docker exec build pwsh -nop -ec dABvAHUAYwBoAA==",
    '"C:/Program Files/PowerShell/7/pwsh.exe" -ec dABvAHUAYwBoAA==',
    """'/opt/my tools/pwsh' -wd "C:/work dir" -ec dABvAHUAYwBoAA==""",
    """pwsh -wd 'C:/work dir' "-ec" dABvAHUAYwBoAA==""",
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
