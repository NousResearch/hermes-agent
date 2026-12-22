"""Native file-read CPU and output parity. Run from each checkout with the same corpus.

    PYTHONPATH=. python evals/file_paging/bench.py /path/to/base-checkout

On heterogeneous machines pin each process to the same core with taskset.
Alternate process order and compare median CPU per batch, not model latency.
"""
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations


def measure(ops, paths, scenario):
    jobs = []
    digest = hashlib.sha256()
    for path in paths:
        data = path.read_bytes()
        n = data.count(b'\n')
        offset, limit = {'first': (1, 40), 'middle': (max(1, n // 2), 80), 'whole': (1, 2000)}[scenario]
        jobs.append((str(path), offset, limit))
        result = ops.read_file(*jobs[-1])
        assert result._snapshot[-1] == hashlib.sha256(data).digest()
        digest.update(repr((result.content, result.total_lines, result.truncated, result.hint,
                            result.truncated_lines, result.file_size)).encode())
    times = []
    for _ in range(5):
        start = time.process_time_ns()
        for job in jobs:
            ops.read_file(*job)
        times.append((time.process_time_ns() - start) / 1e6)
    return dict(scenario=scenario, n=len(paths), digest=digest.hexdigest(), ms=times,
                median_ms=statistics.median(times))


def main(base):
    ops = ShellFileOperations(LocalEnvironment(cwd=str(base)), cwd=str(base))
    assert ops._native_read_enabled(), 'requires the native local read path'
    paths = [p for p in (base / 'agent').rglob('*.py') if p.stat().st_size > 10000]
    paths.sort(key=lambda p: hashlib.sha256(p.relative_to(base).as_posix().encode()).digest())
    assert len(paths) >= 80, 'expected a Hermes source checkout'
    for scenario in ('first', 'middle', 'whole'):
        print(json.dumps(measure(ops, paths[:80], scenario)))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
