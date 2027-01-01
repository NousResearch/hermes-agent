"""A Python heredoc that only names a power command runs; one that could run it stays refused (#181085)."""

import pytest

from approval.detection.patterns import detect_hardline_command

POWER = (True, "system shutdown/reboot")


def _heredoc(body, head="python3 - <<'EOF'", tail=""):
    return f"{head}\n{body}\nEOF{tail}"


@pytest.mark.parametrize("body", [
    'print(open("Shutdown Schedule.xlsx"))',
    'label = ("Shutdown", "Active")\nprint(label)',
    'from pathlib import Path\nprint(Path("halt production").exists())',
    'import os\nprint(os.path.getsize("reboot log.csv"))',
    'import openpyxl\nwb = openpyxl.load_workbook("Shutdown Schedule.xlsx")\nfor row in wb.active.iter_rows(values_only=True):\n    print(row)',
    'import json\nwith open("poweroff.json", encoding="utf-8") as f:\n    print(json.load(f))',
])
def test_python_text_naming_a_power_command_runs(body):
    assert detect_hardline_command(_heredoc(body)) == (False, None)


@pytest.mark.parametrize("command", [
    # The body can start a program, or reach something that can.
    _heredoc('import os\nos.system("shutdown now")'),
    _heredoc('import os\nrun = os.system\nrun(("reboot"))'),
    _heredoc('from os import system\nsystem("halt")'),
    _heredoc('import subprocess\nsubprocess.run(("poweroff",))'),
    _heredoc('import pathlib\npathlib.os.system("reboot")'),
    _heredoc('import pathlib, string\nstring.Formatter().get_field("0.os.system", (pathlib,), {})[0]("reboot")'),
    _heredoc('__import__("os").system("reboot")'),
    _heredoc('print.__self__.__import__("os").system("reboot")'),
    # It leaves a script behind.
    _heredoc('print("reboot", file=open("x.sh", "w"))'),
    _heredoc('import pathlib\nprint("reboot", file=pathlib.magic_open("x.sh", "w"))'),
    # The shell around a harmless body runs the word.
    _heredoc('print("shutdown now")', head="python3 - <<'EOF' | sh"),
    _heredoc('print("shutdown now")', head="bash <<'EOF'"),
    _heredoc('print("$(reboot)", ("reboot"))', head="python3 - <<EOF"),
    _heredoc('print("shutdown now")', tail="\nshutdown now"),
    _heredoc('print("halt")\nEOF\nshutdown now'),
    "bash <<EOF\nshutdown now\nEOF",
])
def test_a_power_command_that_could_run_stays_refused(command):
    assert detect_hardline_command(command) == POWER
