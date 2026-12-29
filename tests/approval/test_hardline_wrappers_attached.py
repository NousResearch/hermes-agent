"""Regression coverage for the wrapper-prefix and attached-quote hardline bypasses (#131563).

Two bypass classes against the hardline floor:

(a) Wrapper prefixes: `_CMDPOS` only skipped ``exec|nohup|setsid|time``, so
    ``timeout 1 shutdown now`` (and nice/stdbuf/prlimit/flock/unbuffer/xargs/
    command/builtin/eval/screen, plus option values owned by sudo/env)
    reached the dangerous command without the floor firing.

(b) Attached-quote interpreter flags (``bash -c'shutdown now'``) are left out of
    this port: bash, dash and busybox sh read ``-cshutdown now`` as an option
    bundle and refuse it (``-h``/``-d`` invalid), so the payload never runs, and
    in ``bash -c'hu' 'cmd'`` the program is the NEXT word, which main already scans.
"""

import pytest

from approval.detection.patterns import detect_hardline_command


@pytest.mark.parametrize(
    "cmd",
    [
        "timeout 1 shutdown now",
        "nice shutdown now",
        "stdbuf -o0 shutdown now",
        "prlimit --nproc=64 shutdown now",
        "prlimit --output RESOURCE shutdown now",
        "prlimit -o RESOURCE shutdown now",
        "flock /tmp/hermes.lock shutdown now",
        # `--` ends flock's options; the lock file still comes before the program.
        "flock -- /tmp/hermes.lock shutdown now",
        "flock -n -- /tmp/hermes.lock shutdown now",
        "unbuffer shutdown now",
        "xargs shutdown now",
        "command shutdown now",
        "builtin shutdown now",
        "eval shutdown now",
        "screen shutdown now",
        "nohup timeout 1 shutdown now",
        "sudo -u alice shutdown now",
        "env -i shutdown now",
        "ls; timeout 5 mkfs.ext4 /dev/sda1",
        "timeout 30 rm -rf /",
    ],
)
def test_wrapper_prefixes_reach_the_hardline_floor(cmd):
    assert detect_hardline_command(cmd)[0] is True, cmd


@pytest.mark.parametrize(
    "cmd",
    [
        "timeout 60 curl https://example.com/big.tar.gz -o /tmp/x",
        "nice -n 10 make build",
        "stdbuf -oL grep -r pattern logs/",
        "flock /tmp/hermes.lock python backup.py",
        "grep timeout /var/log/syslog",
        # Reattaching to a session named like a command starts no program.
        "screen -r reboot",
        "screen -x reboot",
        # List modes read the next word as a session-name filter.
        "screen -list reboot",
        "screen -ls reboot",
        "screen -wipe reboot",
        "screen -dls reboot",
        # After `--`, flock's first operand is the lock FILE (here named reboot); ls is the program.
        "flock -- reboot ls",
        "flock -n -- reboot ls",
        'echo "bash -c\'shutdown now\'" is just data',
    ],
)
def test_benign_wrapper_and_attached_forms_stay_quiet(cmd):
    assert detect_hardline_command(cmd) == (False, None), cmd
