"""Regenerate the committed test weights from the job logs of green CI runs.

    refresh_slice_weights.py RUN_ID [RUN_ID ...] [--repo OWNER/NAME] [--logs DIR]

Downloads the log of every successful test job of each run (``gh api``), then

* rewrites ``scripts/run_tests_slice_weights.json`` (what ``run_tests_parallel.py --slice``
  and ``--split-over`` read) from the POSIX jobs' per-file progress lines, through
  ``run_tests_parallel.py --write-slice-weights``;
* prints the measured wall of each Windows install + update journey job (the Full CI long
  pole, one job per journey: scripts/ci/windows_journeys.py), so a journey that outgrew
  its runner shows up beside the weights diff.

Pass the runs of a few green Stable Release or main runs (``gh run list``). Stale weights
only unbalance slices; nothing is skipped, so this is a periodic chore, not a gate. Review
and commit the diff. ``--logs DIR`` keeps the downloaded logs (default: a temp dir).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_tests_parallel import _PROGRESS_LINE

# Jobs that run the Python runner: Python tests slices, e2e lanes, OS lanes, Windows journeys.
_TEST_JOB = re.compile(r"tests|e2e|E2E")


def _gh(*args: str) -> str:
    # One API call (a job log is a few MB): bounded, so a stalled connection fails, not hangs.
    cmd = ["gh", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=300).stdout


def _jobs(repo: str, run: str) -> list[tuple[int, str]]:
    """(id, name) of every successful test job of the run's latest attempt."""
    # 50 a page: 100 a page of a release run's ~300 jobs 502s.
    out = _gh("api", "--paginate", f"repos/{repo}/actions/runs/{run}/jobs?filter=latest&per_page=50",
              "-q", '.jobs[] | select(.conclusion == "success") | [.id, .name] | @json')
    jobs = [json.loads(line) for line in out.splitlines() if line.strip()]
    return [(int(i), name) for i, name in jobs if _TEST_JOB.search(name)]


def _job_log(repo: str, job: int) -> str | None:
    """A job's log, three tries with backoff (the logs API 502s under load); None if it never came."""
    for attempt in range(3):
        try:
            # Job logs carry ANSI colour codes, which gh refuses to print without the flag.
            return _gh("api", "--allow-escape-sequences", f"repos/{repo}/actions/jobs/{job}/logs")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            error = exc
            time.sleep(2 ** attempt)
    print(f"skipped job {job}: its log did not download ({error})", file=sys.stderr)
    return None


def _download(repo: str, runs: list[str], into: Path) -> dict[Path, str]:
    """Each job's log as a file under *into*: path -> job name. A log that never downloads
    is skipped and named: the weights then come from the other runs' logs of that job."""
    logs = {}
    for run in runs:
        for job, name in _jobs(repo, run):
            text = _job_log(repo, job)
            if text is None:
                continue
            path = into / f"{run}-{job}.log"
            path.write_text(text, encoding="utf-8")
            logs[path] = name
    return logs


def _windows_walls(logs: dict[Path, str]) -> list[tuple[float, str]]:
    """(seconds, job name) of each Windows journey job: its files' summed progress walls."""
    walls = []
    for path, name in logs.items():
        if "install.ps1" not in name:
            continue
        found = [_PROGRESS_LINE.search(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
        seconds = sum(float(m[2]) for m in found if m)
        if seconds:
            walls.append((seconds, name.rsplit("(", 1)[-1].rstrip(")")))
    return sorted(walls, reverse=True)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("runs", nargs="+", metavar="RUN_ID")
    parser.add_argument("--repo", default="NousResearch/hermes-agent")
    parser.add_argument("--logs", type=Path, help="keep the downloaded logs here")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="slice-weights-") as tmp:
        into = args.logs or Path(tmp)
        into.mkdir(parents=True, exist_ok=True)
        logs = _download(args.repo, args.runs, into)
        if not logs:
            print("no successful test jobs in those runs", file=sys.stderr)
            return 1
        rc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/run_tests_parallel.py"),
                             "--write-slice-weights", *map(str, logs)], check=False, timeout=600).returncode
        print("\nWindows install + update journeys (test wall, minutes):")
        for seconds, name in _windows_walls(logs):
            print(f"  {seconds / 60:5.1f}  {name}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
