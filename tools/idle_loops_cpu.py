"""CPU of the two idle costs, measured on the real store with the real functions.

Calls the exact units the py-spy profile named (#168783):
  * ``profile_scope(home)`` - the change watcher builds one per signature
  * ``list_active_loops()`` - the idle wakeup poller, once per tick

Run it once on the old files and once on the patched files; it prints CPU seconds per 1,000 calls.
The store is only read (``list_active_loops`` issues a SELECT through the read pool).

    python tools/idle_loops_cpu.py [--calls 200] [--scopes 1000]
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

HOME = Path.home() / "AppData/Local/hermes"
os.environ.setdefault("HERMES_HOME", str(HOME))


def _cpu(fn, n: int) -> float:
    t0 = time.process_time()
    for _ in range(n):
        fn()
    return time.process_time() - t0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("--scopes", type=int, default=1000)
    args = ap.parse_args(argv[1:])

    from persistence_assembly import profile_scope
    from hermes_cli.loops import list_active_loops

    # warm the store handle so its bootstrap is not billed to the first tick
    first = _cpu(lambda: list_active_loops(), 1)
    print(f"home: {os.environ['HERMES_HOME']}")
    print(f"first list_active_loops (bootstrap included): {first * 1000:.1f} ms")

    loop_cpu = _cpu(list_active_loops, args.calls)
    scope_cpu = _cpu(lambda: profile_scope(HOME), args.scopes)

    print(f"list_active_loops x{args.calls}: {loop_cpu * 1000:.1f} ms CPU "
          f"({loop_cpu / args.calls * 1000:.3f} ms each, {loop_cpu / args.calls * 1000 * 200:.1f} ms per 200 ticks)")
    print(f"profile_scope x{args.scopes}: {scope_cpu * 1000:.1f} ms CPU "
          f"({scope_cpu / args.scopes * 1000:.4f} ms each)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
