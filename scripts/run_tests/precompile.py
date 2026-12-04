"""Pre-build the bytecode cache before run_tests.sh starts the per-file runner.

Every test file runs in a process of its own, so a module nobody compiled ahead
is compiled again by each file that imports it. run_tests.sh pipes the tracked
sources in (``git ls-files -z '*.py'``) and this compiles the ones a child
reads as plain bytecode:

* Test modules (pytest's default ``test_*.py`` / ``*_test.py``) and
  ``conftest.py`` are skipped: pytest's assertion rewriter compiles them into a
  ``.pyc`` of its own, so a plain one for them is never read.
* The rest compile in a process pool. ``compileall -j`` only parallelises
  directory arguments; given a file list it compiles on one core.
* Paths arrive NUL-separated on stdin, never argv: the full list is ~590k
  characters, far past the 32k Windows command line, where an argv list made
  the step silently do nothing.

Prints one line with the count and the time. A file that does not compile
(stdout also names up to five) makes the exit status 1, which run_tests.sh
reports as a warning: the children still compile on import, so it never
blocks the run.

Stdlib only, like the runner: it runs before any test environment exists.
"""

from __future__ import annotations

import compileall
import fnmatch
import functools
import os
import sys
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor

#: Basenames pytest imports through its assertion rewriter (python_files default + conftest).
_REWRITTEN = ("test_*.py", "*_test.py", "conftest.py")


def plain_sources(paths: Iterable[str]) -> list[str]:
    """The ``.py`` paths a test child imports as plain bytecode (everything pytest does not rewrite)."""
    return [
        p for p in paths
        if p.endswith(".py") and not any(fnmatch.fnmatchcase(os.path.basename(p), pat) for pat in _REWRITTEN)
    ]


def read_paths(data: bytes) -> list[str]:
    """Split ``git ls-files -z`` output; paths are bytes on the wire, decoded like the filesystem does."""
    return [os.fsdecode(raw) for raw in data.split(b"\0") if raw]


def main() -> int:
    started = time.monotonic()
    # git ls-files still names tracked files deleted from the working tree.
    files = [p for p in plain_sources(read_paths(sys.stdin.buffer.read())) if os.path.isfile(p)]
    compile_quietly = functools.partial(compileall.compile_file, quiet=2)
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(compile_quietly, files, chunksize=64))
    failed = [f for f, ok in zip(files, results) if not ok]
    elapsed = time.monotonic() - started
    print(f"  precompiled {len(files) - len(failed)}/{len(files)} files in {elapsed:.1f}s", flush=True)
    if failed:
        print(f"  {len(failed)} failed to compile: {', '.join(failed[:5])}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
