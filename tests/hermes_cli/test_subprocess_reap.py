"""Fire-and-forget children are reaped: a long-lived parent must not collect zombies.

A detached helper nobody waits for stays ``<defunct>`` under its parent. CPython only polls abandoned
``Popen`` objects when the same process starts another child, so a plugin host or an idle dashboard
that spawns one helper (the hourly scratch prune) kept it as a zombie until it was restarted. A handle
the dashboard keeps for its status route is never abandoned, so CPython never polls it at all.
"""

import subprocess
import sys

import psutil
import pytest

from hermes_cli._subprocess_compat import reap_in_background
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("posix")  # zombies are a POSIX process state


def test_reap_in_background_collects_a_child_nobody_waits_for():
    proc = subprocess.Popen([sys.executable, "-c", "pass"], stdin=subprocess.DEVNULL)
    pid = proc.pid
    reap_in_background(proc)
    del proc

    # psutil.pid_exists is True for a zombie, so this only passes once the child has been waited for.
    wait_until(lambda: not psutil.pid_exists(pid), timeout=30, what="the finished child to be reaped")
