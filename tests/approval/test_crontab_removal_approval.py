"""``crontab -r`` deletes every entry of the user's table without a copy, so it asks first (#25271)."""

import pytest

from approval.detection.patterns import detect_dangerous_command

_REMOVAL = "delete the whole crontab (crontab -r)"


@pytest.mark.parametrize("command", [
    "crontab -r", "sudo crontab -r", "/usr/bin/crontab -r", "crontab -u bob -r", "crontab -uroot -r", "crontab -r -u bob",
    "crontab -i -r", "crontab -ri", "crontab -ir", "crontab -iuroot -r", "crontab -l > /tmp/x.cron; crontab -r", "ssh host 'crontab -r'",
    # A redirection or a substituted user name may come before the option.
    "crontab 2>/dev/null -r", "crontab -u bob 2>&1 -r", "crontab -u $(whoami 2>/dev/null) -r", 'crontab -u "$(echo bob)" -r', "crontab '-r'",
    # Programs and strings that run crontab for the caller.
    "ssh host sudo crontab -u bob -r", "ssh a \"ssh b 'crontab -r'\"", "docker exec web crontab -r", "su - bob -c 'crontab -r'",
    "echo 'crontab -r' | sh", "$SUDO crontab -r", "for u in a b; do crontab -u $u -r; done", "case $1 in off) crontab -r ;; esac",
    "sudo -iu bob crontab -r", "su --command='crontab -r' bob", "echo 'set -e\ncrontab -r' | sh", "ssh host /usr/bin/crontab -r",
    '"$SUDO" crontab -r', "CMD='crontab -r'\neval \"$CMD\"",
    "aws ssm send-command --parameters 'commands=[\"crontab -r\"]'", "crontab -c /var/spool/cron -r", "crontab -x misc -r", "crontab &>/dev/null -r", "echo `crontab -r`",
    "crontab -u `whoami` -r", "crontab -rf", "echo crontab -r | sh", "nice -n $N crontab -r", "ssh host /opt/homebrew/bin/crontab -r",
    "ssh host 'cd /x;crontab -r'", "ssh host 'crontab>/dev/null -r'", 'aws ssm send-command --parameters "commands=crontab -r"',
    'ssh host "case \\$1 in off)crontab -r;; esac"', "CMD='crontab -r'\ngit fetch\n$CMD",
    # `env -S` splits a string into the command, and `ionice` with a value the wrapper reader cannot judge.
    "env -S crontab -r", "sudo /usr/bin/env -iS crontab -u bob -r", "env --split-string=crontab -r", "env -iScrontab -r", "env '-Scrontab -r'",
    "ionice -c2 -n $N crontab -r",
    # Nested quotes, a string spliced around a variable, and an apostrophe in a heredoc body.
    'vagrant ssh -c "bash -c \\"crontab -r\\""', "gcloud compute ssh vm --command 'crontab -u '\"$USER\"' -r'",
    "cat > note.txt <<EOF\nIt's done\nEOF\ncrontab -r",
])
def test_removing_the_table_asks(command):
    assert detect_dangerous_command(command) == (True, _REMOVAL, _REMOVAL)


@pytest.mark.parametrize("command", [
    "crontab -l", "crontab -e", "crontab -u root -l", "crontab -uroot -l", "crontab -u -r", "crontab -luroot", "crontab -eu root", "crontab jobs.cron", "crontab -T jobs-r.cron",
    '(crontab -l 2>/dev/null; echo "0 * * * * $HOME/backup.sh") | crontab -', "crontab -l | sort -r", "mycrontab_tool -r",
    # `crontab` as a file name or as text, and an r that is not crontab's option.
    "find /etc -name crontab -print", "find / -name crontab -readable", "ls -l /etc/crontab -r", "rsync /etc/crontab -ar host:/tmp/",
    "ls crontab -r", "ssh host ls -l /etc/crontab -r", "ssh host 'crontab -l | sort -r'", "crontab -l 2>/dev/null -u root",
    "git commit -m 'document crontab -r'", "crontab -l # not -r", "crontab -l > -r", "sudo grep -rn 'crontab -r' docs",
    "crontab -- -r", "crontab -x -r", "sudo -l crontab -r", "crontab -l\ngrep -r backup /etc/cron.d",
    # Another program's -r after a quoted newline or `find -exec`.
    "ssh host 'crontab -l\ngrep -r backup /etc/cron.d'", "ssh host 'crontab - <<X\n0 1 * * * cp -r /a /b\nX'",
    "find /etc -name crontab -exec grep -r backup {} +", "echo `crontab -l` -r", "echo `crontab -u bob` -r",
    "env -S crontab -l", "env -S find /etc -name crontab -print", "env -S ls -l /etc/crontab -r", "ionice -n $N ls /etc/crontab -r",
])
def test_reading_and_installing_a_table_stay_quiet(command):
    assert detect_dangerous_command(command) == (False, None, None)
