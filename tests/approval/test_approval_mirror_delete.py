"""Mirror/purge delete detection: robocopy /MIR /PURGE /MOV /MOVE and rsync --delete (#173141).

These commands wipe files from the destination (or source, for /MOVE), but the approval
gate let them run unflagged. The counterparts `robocopy /E` and plain `rsync` must stay quiet.
"""

import pytest

from approval.gate import detect_dangerous_command


class TestRobocopyDestructiveSwitches:
    @pytest.mark.parametrize("cmd", [
        r"robocopy C:\empty D:\data /MIR",
        r"robocopy C:\empty D:\data /E /PURGE",
        r"robocopy C:\src D:\dst /MOVE",
        r"robocopy C:\src D:\dst /MOV",
        r"cmd /c robocopy C:\empty D:\data /MIR",
        r"C:\Windows\System32\robocopy.exe C:\empty D:\data /mir",
    ])
    def test_flagged(self, cmd):
        dangerous, key, _desc = detect_dangerous_command(cmd)
        assert dangerous is True, cmd
        assert key == "robocopy mirror/purge/move deletes files", cmd

    @pytest.mark.parametrize("cmd", [
        r"robocopy C:\src D:\dst /E",
        r"robocopy C:\src D:\dst /E /COPYALL",
        r"echo robocopy C:\src D:\dst /MIR",
        r'git commit -m "robocopy C:\src D:\dst /MIR deletes destination files"',
    ])
    def test_not_flagged(self, cmd):
        assert detect_dangerous_command(cmd)[0] is False, cmd


class TestRsyncDelete:
    @pytest.mark.parametrize("cmd", [
        "rsync -a --delete /empty/ /data/",
        "rsync -av --delete-excluded /src/ /dst/",
        "rsync -av --del /src/ /dst/",
        "sudo rsync -a --delete /empty/ /data/",
        "cd /tmp && rsync -a --delete /empty/ /data/",
    ])
    def test_flagged(self, cmd):
        dangerous, key, _desc = detect_dangerous_command(cmd)
        assert dangerous is True, cmd
        assert key == "rsync --delete removes destination files", cmd

    @pytest.mark.parametrize("cmd", [
        "rsync -av /src/ /dst/",
        "echo rsync --delete",
        'git commit -m "rsync -a --delete /empty/ /data/"',
    ])
    def test_not_flagged(self, cmd):
        assert detect_dangerous_command(cmd)[0] is False, cmd
