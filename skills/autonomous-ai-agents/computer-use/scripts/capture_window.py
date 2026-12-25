"""Optional Mac-side monitor. Never wake, unlock, or capture the display."""

import os
from pathlib import Path
import runpy
import subprocess
import time

safe_locked_session = runpy.run_path(str(Path(__file__).with_name("locked_window.py")))[
    "safe_locked_session"
]


def eligible():
    try:
        session = safe_locked_session()
        power = subprocess.check_output(["/usr/bin/pmset", "-g", "batt"], timeout=2)
        if power.startswith(b"Now drawing from 'AC Power'"):
            return session
    except (ValueError, KeyError, OSError, subprocess.SubprocessError):
        pass
    return None


def release(proc):
    if proc.poll() is None:
        proc.terminate()
    proc.wait(timeout=3)


def run(check=eligible, sleep=time.sleep, clock=time.monotonic, start=subprocess.Popen):
    session = check()
    if not session:
        return
    # -d prevents idle sleep without declaring user activity. Bound each child
    # by both a timeout and the monitor PID, including on abrupt termination.
    command = ["/usr/bin/caffeinate", "-d", "-t", "90", "-w", str(os.getpid())]
    current = start(command)
    renew_at = clock() + 60
    try:
        while True:
            sleep(3)
            if current.poll() is not None or check() != session:
                return
            if clock() >= renew_at:
                # Keep the prior assertion until the replacement has started.
                previous, current = current, start(command)
                try:
                    sleep(1)
                finally:
                    release(previous)
                if current.poll() is not None or check() != session:
                    return
                renew_at = clock() + 60
    finally:
        release(current)


if __name__ == "__main__":
    run()
