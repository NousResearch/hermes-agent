"""String literals in an inline Python script are data to the shutdown rule (#181085), unless the
script or the shell around it could run them."""

import pytest

from approval.detection.patterns import detect_hardline_command

_POWER = (True, "system shutdown/reboot")


def _script(body: str, opener: str = "python3 - <<'EOF'") -> str:
    return f"{opener}\n{body}\nEOF\n"


@pytest.mark.parametrize("body", [
    # The reported scripts.
    'open("Shutdown Schedule.xlsx")',
    'label = ("Shutdown", "Active")',
    'print("halt production")',
    'from pathlib import Path\nprint(Path("Shutdown Schedule.xlsx").exists())',
    'from openpyxl import load_workbook\nwb = load_workbook("Shutdown Schedule.xlsx")\nprint(wb.sheetnames)',
    # Other places a literal follows a bracket or starts a line.
    'phases = [\n    "Startup",\n    "Shutdown",\n]',
    'hours = { "shutdown": 4 }',
    'print("Plant "\n      "shutdown window")',
    'days = 3\nprint(f"Shutdown lasts {days} days")',
    'name = "é"; print("é", ("shutdown", name))',
    'import os\nprint(os.path.exists("Shutdown Schedule.xlsx"))',
])
def test_power_word_in_a_literal_is_not_a_command(body):
    assert detect_hardline_command(_script(body)) == (False, None)


@pytest.mark.parametrize("opener", [
    "python3 <<'EOF'",
    "python - <<\"EOF\"",
    "cd /srv && timeout 60 .venv/bin/python3.12 -u - <<'EOF' 2>&1",
])
def test_ways_to_start_the_script(opener):
    assert detect_hardline_command(_script('open("Shutdown Schedule.xlsx")', opener)) == (False, None)


@pytest.mark.parametrize("body", [
    'import os\nos.system("reboot")',
    'import os\nos.popen("shutdown -h now")',
    'import os\nos.execlp("reboot", "reboot")',
    'from os import system as go\ngo("reboot")',
    'from os import *\nsystem("reboot")',
    'import os\ngetattr(os, "sys" + "tem")("reboot")',
    '__import__("os").system("reboot")',
    'import subprocess\nsubprocess.run(("reboot",))',
    'from subprocess import getoutput as go\ngo("reboot")',
    'import subprocess as s\ncmd = ("reboot")\ns.call(cmd)',
    'import pty\npty.spawn("reboot")',
    'import ctypes\nctypes.CDLL(None).system("reboot")',
    'client.exec_command("reboot")',
    'import sh\nsh.Command("reboot")()',
    # Written out, where a later command may run it.
    'open("job.sh", "w").write("reboot")',
    'from pathlib import Path\nPath("job.sh").write_text("reboot")',
    'print("reboot", file=open("job.sh", "w"))',
    'w = open("job.sh", "w").write\nw("reboot")',
    'channel.send("reboot")',
    # Not Python, so it cannot be judged.
    '("reboot"',
])
def test_script_that_could_run_the_literal_stays_refused(body):
    assert detect_hardline_command(_script(body)) == _POWER


@pytest.mark.parametrize("command", [
    # The body is not a Python program.
    _script('("reboot")', "bash <<'EOF'"),
    _script('("reboot")', "ssh host <<'EOF'"),
    _script('("reboot")', "python3 run_remote.py <<'EOF'"),
    _script('("reboot")', "python3 <<'EOF' run_remote.py"),
    _script('("reboot")', "python3(){ bash; }\npython3 <<'EOF'"),
    # The shell expands the body before Python reads it.
    _script('print("$(reboot)")', "python3 - <<EOF"),
    # What the script prints is run or saved.
    _script('print("reboot")', "python3 - <<'EOF' | bash"),
    _script('print("reboot")', "python3 - <<'EOF' > job.sh"),
    "{\n" + _script('print("reboot")') + "} | bash",
    "eval \"$(\n" + _script('print("reboot")') + ")\"",
    # A real command next to a harmless script.
    _script('open("Shutdown Schedule.xlsx")') + "reboot",
    "sudo shutdown -h now\n" + _script('open("Shutdown Schedule.xlsx")'),
    _script('open("Shutdown Schedule.xlsx")') + _script("reboot", "bash <<'EOF'"),
])
def test_shell_around_the_script_stays_refused(command):
    assert detect_hardline_command(command) == _POWER


def test_other_hardline_rules_still_read_the_script():
    body = 'open("Shutdown Schedule.xlsx")\n"""\nrm -rf /\n"""'
    assert detect_hardline_command(_script(body)) == (True, "recursive delete of root filesystem")
