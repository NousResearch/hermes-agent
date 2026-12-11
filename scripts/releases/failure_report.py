"""What failed in a release run, for the human who decides whether to publish it.

``collect`` turns the run's red jobs into ``Failure`` rows: job name, URL, the first failed
step, an excerpt around the first failing assertion of its log, the verdict (auto-waived test
leg, manually waived, or blocking) and whether it reads as an infrastructure failure. The
acceptance gate writes ``markdown`` to its job summary and ``failure-report.md`` /
``failure-report.json`` to ``FAILURE_REPORT_DIR`` (uploaded as the run artifact
``release-failure-report``); ``release.py publish`` prints the same report before it asks for
``--accept-waived``.

``infra`` decides the one automatic rerun the sequencer still makes: a red build that never
reached its own work (runner lost, a setup step, a network timeout in the log) reruns once;
any other red does not, because a whole-job rerun costs 15-100 minutes and repeats a real
failure. Log reads are advisory: a log that cannot be read leaves an empty excerpt and is
never infra, and never fails a gate.

Report JSON (schema 1), the shape other lanes may read::

    {"schema": 1, "runId": int, "runAttempt": int, "claimTag": "rc.N-vX.Y.Z",
     "autoWaived": ["<job>", ...], "blocking": {"<caller>": "<why>"},
     "failures": [{"name", "conclusion", "url", "step", "excerpt", "infra", "verdict"}]}
"""
from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path

from scripts.releases import waiver

# Setup steps: a red here never reached the job's own work.
INFRA_STEP = re.compile(r"^(Set up job|Set up runner|Set up .+|Initialize containers|"
                        r"Run (useblacksmith|actions)/checkout.*|Run \./\.github/actions/setup-.*)$")
INFRA_LOG = re.compile(
    r"Failed to connect to|Operation timed out|Connection reset by peer|Could not resolve host|"
    r"lost communication with the server|runner has received a shutdown signal|TLS handshake timeout|"
    r"content-length mismatch|ECONNRESET|ETIMEDOUT|502 Bad Gateway|503 Service Unavailable|"
    r"Connection timed out|Temporary failure in name resolution", re.IGNORECASE)
_STAMP = re.compile(r"^\d{4}-\d\d-\d\dT[\d:.]+Z ?")
_ASSERTION = re.compile(r"AssertionError|^E {3}|^FAILED |✘|Traceback \(most recent call last\)|\bError: |"
                        r"\berror: |\bTimeoutError\b|expect\(")
_NOISE = re.compile(r"##\[error\]Process completed with exit code")
EXCERPT_LINES = 20
EXCERPT_CHARS = 1500
MAX_LOGS = 60
LOG_TRIES = 3
LOG_TIMEOUT = 60
# All log reads of one report end by this, well inside the acceptance job's 20 min timeout: a
# slow log service leaves empty excerpts, never a failed gate. A read still running then
# finishes within one LOG_TRIES x LOG_TIMEOUT round.
REPORT_DEADLINE = 300
BAD = frozenset({"failure", "cancelled", "timed_out"})


@dataclass(frozen=True)
class Failure:
    name: str
    conclusion: str
    url: str
    step: str
    excerpt: str
    infra: bool
    verdict: str


def failed_step(row: dict) -> str:
    """The first step that failed or was cancelled, or "" when none did (the runner was lost)."""
    return next((step["name"] for step in row.get("steps") or [] if step.get("conclusion") in BAD), "")


def excerpt(log: str) -> str:
    """The lines around the first failing assertion of ``log``, else around its last error line."""
    lines = [_STAMP.sub("", line) for line in log.splitlines()]
    anchor = next((index for index, line in enumerate(lines) if _ASSERTION.search(line) and not _NOISE.search(line)), None)
    if anchor is None:
        anchor = next((index for index in range(len(lines) - 1, -1, -1)
                       if "##[error]" in lines[index] and not _NOISE.search(lines[index])), None)
    if anchor is None:
        return ""
    return "\n".join(lines[max(anchor - 2, 0):anchor + EXCERPT_LINES - 2])[:EXCERPT_CHARS]


def infra(row: dict, log: str) -> bool:
    """A red that never reached the job's own work, or one its log blames on the network."""
    step = failed_step(row)
    return not step or bool(INFRA_STEP.fullmatch(step)) or bool(INFRA_LOG.search(log))


def fetch_log(repository: str, job_id: int, *, sleep=time.sleep) -> str:
    """The job's log, with bounded retries and a short per-try timeout; "" when it cannot be read."""
    for attempt in range(LOG_TRIES):
        try:
            done = subprocess.run(["gh", "api", f"repos/{repository}/actions/jobs/{job_id}/logs"],
                                  capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  timeout=LOG_TIMEOUT, check=False)
            if done.returncode == 0:
                return done.stdout
        except subprocess.TimeoutExpired:
            pass
        if attempt + 1 < LOG_TRIES:
            sleep(2 ** (attempt + 1))
    return ""


def verdicts(jobs: dict[str, str | None], waivers: list[dict], run_id: int) -> dict[str, str]:
    """``{red job: verdict}`` for every red job of the run but the summary gates."""
    automatic, blocking = waiver.auto_waive(jobs)
    manual = set().union(*waiver.named(waivers, run_id).values())
    auto = {leg for found in automatic.values() for leg in found.legs}
    out = {}
    listing = frozenset(jobs)
    for name, result in jobs.items():
        if result not in BAD or name in waiver.GATES:
            continue
        caller = waiver.caller_of(name)
        if caller is not None and waiver.advisory(name, listing):
            out[name] = "best effort (continue-on-error): fails nothing"
        elif name in manual:
            out[name] = "waived (manual)"
        elif name in auto:
            out[name] = "auto-waived test leg"
        elif caller in automatic:
            out[name] = "aggregator of auto-waived legs"
        else:
            out[name] = "BLOCKING" + (f": {blocking[caller]}" if caller in blocking else "")
    return out


def collect(rows: list[dict], verdict: dict[str, str], *, read_log) -> list[Failure]:
    """A ``Failure`` per job in ``verdict``; ``read_log(job id)`` reads logs, MAX_LOGS at most."""
    chosen = [row for row in rows if row["name"] in verdict]
    # Logs of blocking jobs first: they decide the rerun and are what a person must read.
    chosen.sort(key=lambda row: (not verdict[row["name"]].startswith("BLOCKING"), row["name"]))
    readable = [row for row in chosen[:MAX_LOGS] if row.get("id")]
    pool = ThreadPoolExecutor(max_workers=8)
    futures = {row["name"]: pool.submit(read_log, row["id"]) for row in readable}
    wait(futures.values(), timeout=REPORT_DEADLINE)
    pool.shutdown(wait=False, cancel_futures=True)
    logs = {name: future.result() for name, future in futures.items() if future.done() and not future.cancelled()}
    return [Failure(row["name"], str(row.get("conclusion")), str(row.get("html_url") or ""), failed_step(row),
                    excerpt(logs.get(row["name"], "")), infra(row, logs.get(row["name"], "")), verdict[row["name"]])
            for row in chosen]


def pending_verdicts(jobs: dict[str, str | None]) -> dict[str, str]:
    """``{red job: verdict}`` for a run still in progress, gates excluded: a caller still
    running cannot be judged by ``auto_waive`` (it needs every conclusion)."""
    listing = frozenset(jobs)
    return {name: ("best effort (continue-on-error): fails nothing" if waiver.advisory(name, listing)
                   else "failed test job (its caller is still running)") if waiver.caller_of(name) else
            "failed (outside the publishable set)"
            for name, result in jobs.items() if result in BAD and name not in waiver.GATES}


def lost_coverage(jobs: dict[str, str | None]) -> dict[str, list[str]]:
    """``{test caller: [coverage groups no leg of which passed]}`` (waiver.auto_waive)."""
    automatic, _blocking = waiver.auto_waive(jobs)
    return {caller: list(found.lost) for caller, found in automatic.items() if found.lost}


def markdown(failures: list[Failure], *, title: str, auto: list[str], publish_hint: str = "",
             pending: tuple[str, ...] | list[str] = (), lost: dict[str, list[str]] | None = None,
             reused: tuple[str, ...] | list[str] = ()) -> str:
    """``pending`` are the test jobs still running when the run is already publishable; ``lost``
    the coverage groups (per caller) with no passing leg, which a person must see before accepting;
    ``reused`` the jobs a retry took from earlier runs of the claim (resume.py): they skipped
    in this run and passed in the run they come from."""
    lines = [f"## {title}", ""]
    if reused:
        lines += [f"Reused from earlier runs of the claim (passed there): {', '.join(sorted(reused))}.", ""]
    blocking = [item.name for item in failures if item.verdict.startswith("BLOCKING")]
    if blocking:
        # Auto-waived legs never make a run green while a hard gate is red: no flag publishes it.
        lines += [f"**Blocked by {len(blocking)} job{'s' if len(blocking) != 1 else ''}** "
                  "(verdict BLOCKING below): fix or rerun them; no `--accept-*` flag publishes this run.", ""]
    elif pending:
        lines += [f"**Publishable with {len(pending)} test job{'s' if len(pending) != 1 else ''} still running"
                  + (f" and {len(auto)} failed" if auto else "") + ".** "
                  + (publish_hint or "Publishing needs an explicit `--accept-pending`."), "",
                  "Still running:", *(f"- {name}" for name in pending), ""]
    elif auto:
        lines += [f"**Green with {len(auto)} auto-waived test failure{'s' if len(auto) != 1 else ''}.** "
                  + (publish_hint or "Publishing needs an explicit `--accept-waived`."), ""]
    for caller, groups in sorted((lost or {}).items()):
        lines += [f"**COVERAGE LOST** in {caller}: no leg passed for {', '.join(groups)}.", ""]
    if not failures:
        return "\n".join([*lines, "No failed jobs."])
    lines += ["| Job | Result | Verdict | Failed step |", "|---|---|---|---|"]
    lines += [f"| [{_cell(item.name)}]({item.url}) | {item.conclusion}{' (infra)' if item.infra else ''} | "
              f"{_cell(item.verdict)} | {_cell(item.step)} |" for item in failures]
    for item in failures:
        if item.excerpt:
            lines += ["", f"### {item.name}", item.url, "```text", item.excerpt.replace("```", "'''"), "```"]
    return "\n".join(lines)


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def document(failures: list[Failure], *, run_id: int, run_attempt: int, claim_tag: str,
             auto: list[str], blocking: dict[str, str], lost: dict[str, list[str]] | None = None) -> dict:
    return {"schema": 1, "runId": run_id, "runAttempt": run_attempt, "claimTag": claim_tag,
            "autoWaived": list(auto), "blocking": dict(blocking), "coverageLost": dict(lost or {}),
            "failures": [asdict(item) for item in failures]}


def write(directory: str | Path, text: str, data: dict) -> None:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    (root / "failure-report.md").write_text(text + "\n", encoding="utf-8")
    (root / "failure-report.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
