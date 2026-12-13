"""Behavioral coverage for the stage2 group remap (#158814)."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("group_gid", "passwd_gid", "expected"),
    [
        (10000, 1000, "group:1000\n"),
        (1000, 10000, "passwd:1000\n"),
        (1000, 1000, ""),
    ],
)
def test_stage2_repairs_divergent_group_and_passwd(group_gid, passwd_gid, expected):
    """Execute the checked-in block without mutating the test host's user DB."""
    if not shutil.which("sh"):
        pytest.skip("sh not available")
    root = Path(__file__).resolve().parents[2]
    hook = (root / "docker" / "stage2-hook.sh").read_text(encoding="utf-8")
    block = hook.split("\nreown_build_uid_files\n", 1)[1]
    block = block.split("# --- Docker socket group membership", 1)[0]
    # Route lookups/mutations to separate in-memory passwd and group fixtures.
    script = f"""
set -eu
HERMES_GID=1000
group_gid={group_gid}
passwd_gid={passwd_gid}
validate_uid_gid() {{ test "$1" = 1000; }}
getent() {{ printf 'hermes:x:%s:\\n' "$group_gid"; }}
id() {{ printf '%s\\n' "$passwd_gid"; }}
groupmod() {{
    if [ "$passwd_gid" = "$group_gid" ]; then passwd_gid=$3; fi
    group_gid=$3
    printf 'group:%s\\n' "$group_gid"
}}
usermod() {{ passwd_gid=$group_gid; printf 'passwd:%s\\n' "$passwd_gid"; }}
"""
    proc = subprocess.run(
        ["sh", "-c", script + block.replace("/usr/bin/id", "id")],
        capture_output=True, text=True, timeout=10, check=True,
    )
    mutations = "".join(
        line for line in proc.stdout.splitlines(keepends=True)
        if line.startswith(("group:", "passwd:"))
    )
    assert mutations == expected
