"""``crontab -r`` deletes every entry of the user's table without a copy, so it asks first (#25271)."""

import pytest

from approval.detection.patterns import detect_dangerous_command

_REMOVAL = "delete the whole crontab (crontab -r)"


@pytest.mark.parametrize("command", [
    "crontab -r", "sudo crontab -r", "/usr/bin/crontab -r", "crontab -u bob -r", "crontab -uroot -r", "crontab -r -u bob",
    "crontab -i -r", "crontab -ri", "crontab -ir", "crontab -iuroot -r", "crontab -l > /tmp/x.cron; crontab -r", "ssh host 'crontab -r'",
])
def test_removing_the_table_asks(command):
    assert detect_dangerous_command(command) == (True, _REMOVAL, _REMOVAL)


@pytest.mark.parametrize("command", [
    "crontab -l", "crontab -e", "crontab -u root -l", "crontab -uroot -l", "crontab -u -r", "crontab -luroot", "crontab -eu root", "crontab jobs.cron", "crontab -T jobs-r.cron",
    '(crontab -l 2>/dev/null; echo "0 * * * * $HOME/backup.sh") | crontab -', "crontab -l | sort -r", "mycrontab_tool -r",
])
def test_reading_and_installing_a_table_stay_quiet(command):
    assert detect_dangerous_command(command) == (False, None, None)
