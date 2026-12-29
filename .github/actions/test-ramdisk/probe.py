"""Report where the test runner's temp files went. Runs beside the tests in both trial variants.

usage: probe.py <stop file>   (samples once a second until the stop file appears, then prints)
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.run_tests_parallel import _runner_scratch_root


def counters() -> dict[str, tuple[int, int]]:
    return {k: (v.write_bytes, v.write_count) for k, v in (psutil.disk_io_counters(perdisk=True) or {}).items()}


def filesystem(root: str) -> str:
    real = os.path.realpath(root)
    parts = [p for p in psutil.disk_partitions(all=True) if real.lower().startswith(p.mountpoint.lower())]
    best = max(parts, key=lambda p: len(p.mountpoint))
    return f"device={best.device} mountpoint={best.mountpoint} fstype={best.fstype}"


stop = Path(sys.argv[1])
root = _runner_scratch_root()
root_dev = os.stat(root).st_dev
start, t0 = counters(), time.monotonic()
base = peak = psutil.disk_usage(root).used
seen: set[str] = set()
elsewhere: set[str] = set()
while not stop.exists():
    peak = max(peak, psutil.disk_usage(root).used)
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.name.startswith(("r-", "p-")) and entry.name not in seen:
                try:
                    same = os.stat(entry.path).st_dev == root_dev
                except OSError:
                    continue
                seen.add(entry.name)
                if not same:
                    elsewhere.add(entry.name)
    time.sleep(1)
end = counters()
print("=== TEMP PROBE")
print(f"PROBE root={root} {filesystem(root)}")
print(f"PROBE temp dirs seen={len(seen)} on another device={len(elsewhere)}")
print(f"PROBE peak use above start={(peak - base) / 2**20:.0f} MiB, sampled for {time.monotonic() - t0:.0f}s")
for name, (written, count) in sorted(end.items()):
    before = start.get(name, (0, 0))
    if count > before[1]:
        print(f"PROBE disk {name}: wrote {(written - before[0]) / 2**20:.0f} MiB in {count - before[1]} writes")
if sys.platform == "darwin":
    print(subprocess.run(["mount"], capture_output=True, text=True, check=False).stdout)
