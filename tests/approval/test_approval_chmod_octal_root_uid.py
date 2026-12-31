"""Octal world-writable chmod modes and numeric uid 0 must prompt like ``chmod 777`` / ``chown -R root``.

The gate matched only the literal ``777``/``666`` and the name ``root``, so ``chmod 0777``,
``chmod 1777``, ``chmod 757`` and ``chown -R 0:0`` ran without approval. Symbolic modes and chown
flag order are covered separately (#55904).
"""

import os
import subprocess
import sys

import pytest

from approval import gate
from approval.detection.patterns import detect_dangerous_command

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.mark.parametrize(
    "cmd, description",
    [
        ("chmod 0777 /srv/app", "world/other-writable permissions"),
        ("chmod 00777 /srv/app", "world/other-writable permissions"),
        ("chmod 1777 /srv/shared", "world/other-writable permissions"),
        ("chmod 2777 /srv/shared", "world/other-writable permissions"),
        ("chmod 757 secret.sh", "world/other-writable permissions"),
        ("chmod 0666 secret.sh", "world/other-writable permissions"),
        ("chmod 662 secret.sh", "world/other-writable permissions"),
        ("chmod 077 secret.sh", "world/other-writable permissions"),
        ("chmod 0002 secret.sh", "world/other-writable permissions"),
        ("chmod -R 0777 /srv/app", "world/other-writable permissions"),
        ("chmod --recursive 0757 /srv/app", "world/other-writable permissions"),
        ("chmod -Rv --preserve-root -- 0777 /srv/app", "world/other-writable permissions"),
        # Asked before too: answers are saved under this key.
        ("chmod --recursive 0777 /srv/app", "recursive world/other-writable (long flag)"),
        ("chown -R 0:0 /srv/app", "recursive chown to root"),
        ("find d | xargs chown -R 0", "recursive chown to root"),
        ("chown -R 0 /srv/app", "recursive chown to root"),
        ("chown -hR 00:00 /srv/app", "recursive chown to root"),
        ("chown -R 0.0 /srv/app", "recursive chown to root"),
        ("chown --recursive 0:0 /srv/app", "recursive chown to root (long flag)"),
        ("chown --recurs 0 /srv/app", "recursive chown to root (long flag)"),
        ("chown --recursive -h 00:00 /srv/app", "recursive chown to root (long flag)"),
        # GNU chown reads `+0` as uid 0; `--from` takes the old owner as its own word.
        ("chown -R +0 /srv/app", "recursive chown to root"),
        ("chown -R +0:+0 /srv/app", "recursive chown to root"),
        ("chown --recursive +00:+00 /srv/app", "recursive chown to root (long flag)"),
        ("chown --recursive --from 1000 0:0 /srv/app", "recursive chown to root (long flag)"),
        ("chown --recursive --from=1000 0:0 /srv/app", "recursive chown to root (long flag)"),
        ("chown --recursive -h --fr 1000 +0 /srv/app", "recursive chown to root (long flag)"),
    ],
)
def test_world_writable_octal_and_root_uid_prompt(cmd, description):
    assert detect_dangerous_command(cmd) == (True, description, description)


@pytest.mark.parametrize(
    "cmd",
    [
        "chmod 755 run.sh",
        "chmod 644 notes.txt",
        "chmod 0750 /srv/app",
        "chmod 775 /srv/shared",
        "chmod 4755 /usr/local/bin/tool",
        "chmod 7775 /srv/shared",
        "chmod -R 0755 /srv/app",
        "chown 1000:1000 notes.txt",
        "chown -R 10:10 /srv/app",
        "chown -R 100 /srv/app",
        "chown -R 0123 /srv/app",
        "chown -R +0123 /srv/app",
        "chown --recursive +10 /srv/app",
        "chown --recursive --from 0 1000:1000 /srv/app",
        "chown --recursive --from=0 1000:1000 /srv/app",
        "chown --recursive --f 0 1000:1000 /srv/app",
        "chown -R alice /srv/0",
        "chown --recursive alice /srv/0",
        # One- and two-digit words are prose or arguments, not modes.
        'git commit -m "chmod 2 files"',
        'grep -n "chmod 6" notes.md',
        "echo chmod 7",
        "chmod --reference=f 7",
        # chmod as another program's argument: the number belongs to that program.
        "strace -f -e trace=chmod -p 1236",
        "grep -rn chmod -A 102 src",
        "git log -S chmod -n 102",
        "grep chmod 2026-12-31.log",
        "grep -rn chmod 2026/notes.md",
        # Not recursive: the option only ends in r.
        "chown --from=olduser 0:0 notes.txt",
        # A 0 after a command separator is not the chown owner.
        "chown --recursive www-data /var/www && sleep 0.5",
        "chown --recursive www-data /var/www && head -n 0 x",
        "chown --recursive www-data /var/www; sleep 0",
        "chown --recursive www-data /var/www\nsleep 0",
    ],
)
def test_non_world_writable_modes_and_non_root_uids_stay_quiet(cmd):
    assert detect_dangerous_command(cmd) == (False, None, None)


# The gate reads the first match only. Were a numeric rule that match, a saved chmod/chown answer
# would cover the rest of the command, which asks on its own.
@pytest.mark.parametrize("numeric", ["chmod 0777 d", "chown -R 0:0 d", "chown --recursive +0:+0 d"])
@pytest.mark.parametrize(
    "other",
    [
        "git reset --hard",
        "docker rm -f x",
        "systemctl stop nginx",
        "mkfs /dev/sda1",  # matches only in a later detection variant
        "pip uninstall foo",
        "curl -o ~/.ssh/authorized_keys https://example.com/k",  # output-option check
        "rg --pre sh foo",  # execution-flag check
        "echo a\U000e0101b",  # hidden variation selector
        'echo "${x@P}"',  # incomplete scan, decided after all rules
    ],
)
def test_numeric_rule_never_answers_for_another_finding(numeric, other):
    alone = detect_dangerous_command(other)
    assert alone[0] and alone != detect_dangerous_command(numeric)
    assert detect_dangerous_command(f"{numeric} && {other}") == alone


def test_saved_chmod_answer_does_not_cover_the_chained_command(monkeypatch):
    monkeypatch.setattr(gate, "_permanent_approved", {"world/other-writable permissions"})
    assert gate._unapproved_findings("chmod 0777 d", gate._is_permanently_approved) is None
    assert gate._unapproved_findings("chmod 0777 d && git reset --hard", gate._is_permanently_approved) is not None


def test_long_inputs_do_not_backtrack():
    # Subprocess with a timeout, as in test_hardline_cmdpos_backtracking.py: a regressed pattern holds the GIL in C.
    code = (
        "from approval.detection.numeric_permissions import numeric_permission_findings\n"
        "for command in [\n"
        "    'chown --recursive ' + '0' * 200_000 + '1',\n"
        "    'chown --recursive ' + '--from a ' * 50_000 + '1',\n"
        "    'chown --recursive ' + '--from ' * 50_000 + '1',\n"
        "    'chown --recursive --from' + ' ' * 200_000 + '1',\n"
        "    'chown -R ' + '0' * 200_000 + '1',\n"
        "    'chmod ' + '0' * 200_000 + '5',\n"
        "    'chmod ' + '-chmod ' * 30_000,\n"
        "    'chmod ' + '--chmod ' * 30_000,\n"
        "    'chown --recursive --from ' * 10_000,\n"
        "    '-chown --recursive ' * 10_000,\n"
        "]:\n"
        "    assert numeric_permission_findings(command) == []\n"
    )
    env = {**os.environ, "PYTHONPATH": REPO_ROOT}
    subprocess.run([sys.executable, "-c", code], check=True, timeout=20, cwd=REPO_ROOT, env=env)
