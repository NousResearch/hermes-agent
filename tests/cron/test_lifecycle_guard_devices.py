"""The referenced-script walk treats the null device as empty, other devices stay fail-closed (#125378)."""

import os

import pytest

from cron.lifecycle_guard import scan_gateway_lifecycle

pytestmark = pytest.mark.platforms("posix")


def test_null_device_is_nothing_to_scan(tmp_path):
    tool = tmp_path / "demo-tool"
    tool.write_text('#!/usr/bin/env python3\nimport sys\nprint("/dev/null" in sys.argv[1:])\n', encoding="utf-8")
    tool.chmod(0o755)
    data = tmp_path / "theme.css"
    data.write_text("a\n", encoding="utf-8")

    assert scan_gateway_lifecycle(f"diff <(sed -n 1,2p {data}) /dev/null | head") == (False, None)
    assert scan_gateway_lifecycle(f"{tool} go") == (False, None)


@pytest.mark.skipif(not os.path.exists("/dev/zero"), reason="needs /dev/zero")
def test_other_character_device_still_fails_closed():
    assert scan_gateway_lifecycle("bash /dev/zero") == (True, "`/dev/zero` is not a regular file (a device, FIFO or socket)")


@pytest.mark.parametrize("before", ["", "bash /dev/null; "], ids=["alone", "after-null"])
@pytest.mark.parametrize("operand", ["/dev/stdin", "/dev/fd/0", "link"])
def test_a_script_read_from_stdin_is_not_mistaken_for_the_null_device(tmp_path, operand, before):
    """The guard reads the operand in a child process: that child's own stdin is not the script."""
    if operand == "link":
        operand = str(tmp_path / "from-stdin")
        os.symlink("/dev/stdin", operand)
    blocked, reason = scan_gateway_lifecycle(f"{before}bash {operand} < {tmp_path / 'job.sh'}")
    assert blocked and "is not a regular file" in (reason or "")
