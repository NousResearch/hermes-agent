"""Octal world-writable chmod modes and numeric uid 0 must prompt like ``chmod 777`` / ``chown -R root``.

The gate matched only the literal ``777``/``666`` and the name ``root``, so ``chmod 0777``,
``chmod 1777``, ``chmod 757`` and ``chown -R 0:0`` ran without approval. Symbolic modes and chown
flag order are covered separately (#55904).
"""

import os
import subprocess
import sys

import pytest

from approval.gate import detect_dangerous_command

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
        ("chown -R 0:0 /srv/app", "recursive chown to root"),
        ("chown -R 0 /srv/app", "recursive chown to root"),
        ("chown -hR 00:00 /srv/app", "recursive chown to root"),
        ("chown -R 0.0 /srv/app", "recursive chown to root"),
        ("chown --recursive 0:0 /srv/app", "recursive chown to root (long flag)"),
        ("chown --recurs 0 /srv/app", "recursive chown to root (long flag)"),
        ("chown --recursive -h 00:00 /srv/app", "recursive chown to root (long flag)"),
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
        "chown -R alice /srv/0",
        "chown --recursive alice /srv/0",
        # One- and two-digit words are prose or arguments, not modes.
        'git commit -m "chmod 2 files"',
        'grep -n "chmod 6" notes.md',
        "echo chmod 7",
        "chmod --reference=f 7",
        # A 0 after a command separator is not the chown owner.
        "chown --recursive www-data /var/www && sleep 0.5",
        "chown --recursive www-data /var/www && head -n 0 x",
        "chown --recursive www-data /var/www; sleep 0",
        "chown --recursive www-data /var/www\nsleep 0",
    ],
)
def test_non_world_writable_modes_and_non_root_uids_stay_quiet(cmd):
    assert detect_dangerous_command(cmd) == (False, None, None)


@pytest.mark.parametrize(
    "description, legacy_key",
    [
        ("world/other-writable permissions", r"chmod\s+(-[^\s]*\s+)*(777|666|o\+[rwx]*w|a\+[rwx]*w)"),
        ("recursive chown to root", r"chown\s+(-[^\s]*)?R\s+root"),
    ],
)
def test_pre_change_approval_keys_still_resolve(description, legacy_key):
    from approval.detection.patterns import _approval_key_aliases

    assert legacy_key in _approval_key_aliases(description)
    assert description in _approval_key_aliases(legacy_key)



def test_long_flag_chown_uid_branch_adds_no_backtracking():
    # The long-flag rule's `.*root` is already quadratic over repeated `chown --recursive` starts
    # (pre-existing on main). The uid-0 branch must not make it worse: time the rule against that
    # `.*root`-only baseline in one process, so the bound holds on slow machines too. Subprocess with
    # a timeout, as in test_hardline_cmdpos_backtracking.py: a regressed pattern holds the GIL in C.
    code = (
        "import re, time\n"
        "from approval.detection.patterns import DANGEROUS_PATTERNS\n"
        "rule = next(p for p, d in DANGEROUS_PATTERNS if d == 'recursive chown to root (long flag)')\n"
        "base = r'\\bchown\\s+--recur[a-z]*\\b.*root'\n"
        "command = 'chown --recursive 0x ' * 2500\n"
        "def best(pattern):\n"
        "    compiled = re.compile(pattern, re.IGNORECASE | re.DOTALL)\n"
        "    runs = []\n"
        "    for _ in range(3):\n"
        "        started = time.perf_counter()\n"
        "        assert compiled.search(command) is None\n"
        "        runs.append(time.perf_counter() - started)\n"
        "    return min(runs)\n"
        "assert best(rule) < 2.5 * best(base) + 0.05, (best(rule), best(base))\n"
        "for desc, command in [\n"
        "    ('recursive chown to root (long flag)', 'chown --recursive ' + '0' * 200_000 + '1'),\n"
        "    ('recursive chown to root', 'chown -R ' + '0' * 200_000 + '1'),\n"
        "    ('world/other-writable permissions', 'chmod ' + '0' * 200_000 + '5'),\n"
        "]:\n"
        "    compiled = re.compile(next(p for p, d in DANGEROUS_PATTERNS if d == desc), re.IGNORECASE | re.DOTALL)\n"
        "    started = time.perf_counter()\n"
        "    assert compiled.search(command) is None\n"
        "    assert time.perf_counter() - started < 1.0, desc\n"
    )
    env = {**os.environ, "PYTHONPATH": REPO_ROOT}
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120, cwd=REPO_ROOT, env=env)
