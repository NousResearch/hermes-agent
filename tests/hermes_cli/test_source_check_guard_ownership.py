"""A passive downgrade check cannot leave live Git helpers after its caller dies."""

import shlex
import subprocess
import sys
import textwrap
from contextlib import suppress

import psutil
import pytest

from tests.hermes_cli.test_update_downgrade_guard import _ledgered_store
from tests.waiting import wait_until


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass  # cleanup reaches only fixture processes, even if orphaned
def test_inflight_downgrade_probes_die_with_their_caller(tmp_path):
    home = tmp_path / "home"
    _ledgered_store(home)
    blocker = tmp_path / "block.py"
    blocker.write_text(textwrap.dedent("""\
        import os, subprocess, sys
        from pathlib import Path
        from threading import Event

        ready = Path.cwd() / "ready"
        child = subprocess.Popen([sys.executable, "-c", "from threading import Event; Event().wait(30)"])
        pending = ready.with_suffix(".pending")
        pending.write_text(f"{os.getpid()} {child.pid}", encoding="utf-8")
        pending.replace(ready)
        Event().wait(30)
    """), encoding="utf-8")
    caller = textwrap.dedent("""\
        import subprocess, sys
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from hermes_cli.source_check import _Checkout, _update_refuses

        home, *roots = sys.argv[1:]
        roots = list(map(Path, roots))
        git_paths = {str(root / "git") for root in roots}
        real_communicate = subprocess.Popen.communicate

        def mark_waiting(proc, *args, **kwargs):
            if proc.args[0] in git_paths:
                Path(proc.args[0]).with_name("waiting").touch()
            return real_communicate(proc, *args, **kwargs)

        subprocess.Popen.communicate = mark_waiting
        with ThreadPoolExecutor(max_workers=2) as pool:
            checks = [pool.submit(_update_refuses,
                _Checkout(root, str(root / "git"), None, "a" * 40, "main", "", None, False),
                "b" * 40, Path(home)) for root in roots]
            for check in checks:
                check.result()
    """)
    roots = [tmp_path / "first", tmp_path / "second"]
    for root in roots:
        root.mkdir()
        fake_git = root / "git"
        fake_git.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(blocker))}\n",
                            encoding="utf-8")
        fake_git.chmod(0o755)
    owner = subprocess.Popen([sys.executable, "-c", caller, str(home), *map(str, roots)])
    processes = []

    def alive(proc):
        with suppress(psutil.NoSuchProcess):
            return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
        return False

    try:
        for root in roots:
            ready = root / "ready"
            wait_until(ready.is_file, timeout=8, what=f"probe and helper to start: {root.name}")
            processes.extend(psutil.Process(int(pid)) for pid in ready.read_text(encoding="utf-8-sig").split())
        # Wait for communicate() entry, which follows group registration on the fixed path.
        for root in roots:
            wait_until((root / "waiting").is_file, timeout=4, what=f"caller to wait on probe: {root.name}")
        assert all(alive(proc) for proc in processes)
        owner.kill()
        owner.wait(timeout=5)
        wait_until(lambda: not any(map(alive, processes)), timeout=4,
                   what="all downgrade probe and helper processes to stop after caller death")
    finally:
        for proc in processes:
            if alive(proc):
                with suppress(psutil.NoSuchProcess):
                    proc.kill()
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=5)
