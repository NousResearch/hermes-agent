"""scripts/run_tests_parallel.py draws every pytest process from the machine-wide slot pool.

Each run here is its own runner process (the real module, as run_tests.sh starts it) pointed
at a private pool directory, so the machine's real pool is never touched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("posix")

REPO_ROOT = Path(__file__).resolve().parents[2]

# A runner process: the real module with its pool pointed at argv[1] (size argv[2]).
_RUNNER = textwrap.dedent(
    """
    import importlib.util, sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("run_tests_parallel", sys.argv[3])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._WORKER_SLOTS = (Path(sys.argv[1]), int(sys.argv[2]))
    """
)


def _runner(pool: Path, size: int, body: str) -> subprocess.Popen[str]:
    code = _RUNNER + textwrap.dedent(body)
    script = REPO_ROOT / "scripts" / "run_tests_parallel.py"
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    return subprocess.Popen(
        [sys.executable, "-c", code, str(pool), str(size), str(script)],
        cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8",
    )


def test_concurrent_runners_never_exceed_the_pool_together(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir(mode=0o700)
    log = tmp_path / "intervals.jsonl"
    probe = tmp_path / "test_probe.py"
    probe.write_text(textwrap.dedent(f"""
        import json, os, time
        def test_hold():
            start = time.monotonic()
            time.sleep(0.6)
            with open({str(log)!r}, "a", encoding="utf-8") as f:
                f.write(json.dumps([start, time.monotonic()]) + "\\n")
    """), encoding="utf-8")
    # Each runner starts three files at once, as -j 3 does; the pool has two slots.
    body = f"""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(3) as ex:
            rcs = list(ex.map(lambda _: mod._run_one_file(Path({str(probe)!r}), ["-p", "no:cacheprovider"],
                                                         Path({str(tmp_path)!r}), 120)[1], range(3)))
        print(rcs)
    """
    runs = [_runner(pool, 2, body) for _ in range(2)]
    outputs = [run.communicate(timeout=180)[0] for run in runs]
    assert all(run.returncode == 0 for run in runs), outputs
    intervals = [json.loads(line) for line in log.read_text(encoding="utf-8-sig").splitlines()]
    assert len(intervals) == 6, outputs
    events = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals])
    running = peak = 0
    for _, delta in events:
        running += delta
        peak = max(peak, running)
    assert peak <= 2


def test_killed_runner_frees_its_slot(tmp_path):
    pool = tmp_path / "pool"
    pool.mkdir(mode=0o700)
    holder = _runner(pool, 1, """
        with mod._worker_slot("holder"):
            print("held", flush=True)
            import time
            time.sleep(600)
    """)
    try:
        assert holder.stdout.readline().strip() == "held"
        waiter = _runner(pool, 1, """
            with mod._worker_slot("waiter"):
                print("got it", flush=True)
        """)
        got = threading.Event()
        threading.Thread(target=lambda: waiter.stdout.readline() and got.set(), daemon=True).start()
        assert not got.wait(2.0), "the waiter took a slot the holder still had"
        holder.kill()  # SIGKILL: no chance to release anything itself
        assert got.wait(15.0), "a SIGKILLed runner's slot never came back"
        waiter.wait(timeout=15)
    finally:
        holder.kill()
        holder.wait()
