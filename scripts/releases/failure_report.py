"""What failed in a release run, for the human who decides whether to publish it.

``collect`` turns the run's red jobs into ``Failure`` rows: job name, URL, the first failed
step, an excerpt around the first failing assertion of its log, the verdict (auto-waived test
leg, manually waived, or blocking: a ``waiver.Ruling``, decided by the waiver policy and only
labelled here, in ``LABELS``) and whether it reads as an infrastructure failure. The
acceptance gate writes ``markdown`` to its job summary and ``failure-report.md`` /
``failure-report.json`` to ``FAILURE_REPORT_DIR`` (uploaded as the run artifact
``release-failure-report``); ``release.py publish`` prints the same report before it asks for
``--accept-waived``.

``infra`` decides the one automatic rerun the sequencer still makes: a red build that never
reached its own work (runner lost, a setup step) or hit a network error in the failed step reruns once;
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
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path

from scripts.releases import waiver

# Setup steps: a red here never reached the job's own work.
INFRA_STEP = re.compile(r"^(Set up job|Set up runner|Set up .+|Initialize containers|Checkout( .+)?|"
                        r"Run (useblacksmith|actions)/checkout.*|Run \./\.github/actions/setup-.*)$")
INFRA_LOG = re.compile(
    r"Failed to connect to|Operation timed out|Connection reset by peer|Could not resolve host|"
    r"lost communication with the server|runner has received a shutdown signal|TLS handshake timeout|"
    r"content-length mismatch|ECONNRESET|ETIMEDOUT|502 Bad Gateway|503 Service Unavailable|"
    r"Connection timed out|Temporary failure in name resolution", re.IGNORECASE)
_STAMP = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.\d+)?Z(?: |$)")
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
    verdict: waiver.Ruling


def _failed_index(steps: list[dict]) -> int | None:
    return next((i for i, step in enumerate(steps) if step.get("conclusion") in BAD), None)


def failed_step(row: dict) -> str:
    """The first step that failed or was cancelled, or "" when none did (the runner was lost)."""
    steps = row.get("steps") or []
    index = _failed_index(steps)
    return steps[index]["name"] if index is not None else ""


def conclusions(rows: list[dict]) -> dict[str, str | None]:
    """The run listing ``rows`` as waiver's ``{name: conclusion}``: a red job whose first failed
    step is a setup step reads ``waiver.SETUP_FAILED``, so its tests are never read as executed."""
    return {row["name"]: waiver.SETUP_FAILED if row.get("conclusion") in BAD and INFRA_STEP.fullmatch(failed_step(row))
            else row.get("conclusion") for row in rows}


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


def _work_lines(log: str) -> Iterator[tuple[str, str]]:
    """Exclude passing check output before slicing: a group can open in a shared second."""
    passing = 0
    for line in log.splitlines():
        stamp = _STAMP.match(line)
        if not stamp:
            continue
        body = line[stamp.end():].lstrip()
        if passing:
            if body.startswith("##[endgroup]"):
                passing -= 1
            elif body.startswith("##[group]"):
                passing += 1
        elif body.startswith("##[group]PASS "):
            passing = 1
        else:
            yield stamp[1] + "Z", body


def _network_error(log: str, start: str, end: str, *, previous: str, shared_end: bool) -> bool:
    """Compare whole UTC seconds, the precision of the Actions jobs API."""
    pending = earlier_error = in_header = False
    opening = start == end
    for second, body in _work_lines(log):
        if not start <= second <= end:
            continue
        error = body.startswith("##[error]")
        # A recovered warning in the previous step's last second can fit both steps,
        # while an error there can still be the failed step's own.
        if second <= previous:
            earlier_error |= error
            continue
        if shared_end and second == end:
            first_line, opening = opening, False
            # A sub-second step starts with its own Run header in this same second;
            # skip echoed script source inside it until ##[endgroup].
            if first_line and body.startswith("##[group]Run "):
                in_header = True
                continue
            # The timeout can precede the runner exit by milliseconds, then cleanup
            # starts in that same second. Without an error to bound it, trust none of it.
            if earlier_error or body.startswith(("Post job cleanup.", "##[group]Run ")):
                return False
            if in_header:
                in_header = not body.startswith("##[endgroup]")
                continue
            pending = pending or bool(INFRA_LOG.search(body))
            if error:
                return pending
        else:
            earlier_error |= error
            if INFRA_LOG.search(body):
                return True
    return False


def infra(row: dict, log: str) -> bool:
    """A lost runner, failed setup, or network error attributable to the first failed step."""
    steps = [step for step in row.get("steps") or [] if step.get("conclusion") != "skipped"]
    index = _failed_index(steps)
    if index is None or INFRA_STEP.fullmatch(steps[index]["name"]):
        return True
    start, end = steps[index].get("started_at"), steps[index].get("completed_at")
    previous = steps[index - 1].get("completed_at") if index else ""
    following = steps[index + 1].get("started_at") if index + 1 < len(steps) else ""
    if not start or not end or previous is None or following is None:
        return False
    if following and following < end:
        return False
    return _network_error(log, start, end, previous=previous, shared_end=following == end)


def fetch_log(repository: str, job_id: int, *, sleep=time.sleep) -> str:
    """The job's log, with bounded retries and a short per-try timeout; "" when it cannot be read."""
    # utils loads YAML. Only the report and sequencer need it, not bare release interpreters.
    from utils.text import sanitize_display_text

    # gh refuses even captured logs with colour codes. Never replay them in the report.
    flags = ["--allow-escape-sequences"]
    for attempt in range(LOG_TRIES):
        try:
            done = subprocess.run(["gh", "api", *flags, f"repos/{repository}/actions/jobs/{job_id}/logs"],
                                  capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  timeout=LOG_TIMEOUT, check=False)
            if done.returncode == 0:
                return sanitize_display_text(done.stdout)
            if "unknown flag: --allow-escape-sequences" in done.stderr:
                flags = []  # Older gh did not reject colour codes.
                continue
        except subprocess.TimeoutExpired:
            pass
        if attempt + 1 < LOG_TRIES:
            sleep(2 ** (attempt + 1))
    return ""


# Display text of each verdict; the report JSON carries the same strings (schema 1).
LABELS = {
    waiver.Verdict.ADVISORY: "best effort (continue-on-error): fails nothing",
    waiver.Verdict.MANUAL: "waived (manual)",
    waiver.Verdict.AUTO_LEG: "auto-waived test leg",
    waiver.Verdict.AGGREGATOR: "aggregator of auto-waived legs",
    waiver.Verdict.BLOCKING: "BLOCKING",
    waiver.Verdict.PENDING_TEST: "failed test job (its caller is still running)",
    waiver.Verdict.PENDING_OTHER: "failed (outside the publishable set)",
}


def label(ruling: waiver.Ruling) -> str:
    return LABELS[ruling.verdict] + (f": {ruling.why}" if ruling.why else "")


def collect(rows: list[dict], verdict: dict[str, waiver.Ruling], *, read_log) -> list[Failure]:
    """A ``Failure`` per job in ``verdict`` (waiver.verdicts / pending_verdicts); ``read_log(job id)`` reads logs, MAX_LOGS at most."""
    chosen = [row for row in rows if row["name"] in verdict]
    # Logs of blocking jobs first: they decide the rerun and are what a person must read.
    chosen.sort(key=lambda row: (verdict[row["name"]].verdict is not waiver.Verdict.BLOCKING, row["name"]))
    readable = [row for row in chosen[:MAX_LOGS] if row.get("id")]
    pool = ThreadPoolExecutor(max_workers=8)
    futures = {row["name"]: pool.submit(read_log, row["id"]) for row in readable}
    wait(futures.values(), timeout=REPORT_DEADLINE)
    pool.shutdown(wait=False, cancel_futures=True)
    logs = {name: future.result() for name, future in futures.items() if future.done() and not future.cancelled()}
    return [Failure(row["name"], str(row.get("conclusion")), str(row.get("html_url") or ""), failed_step(row),
                    excerpt(logs.get(row["name"], "")), infra(row, logs.get(row["name"], "")), verdict[row["name"]])
            for row in chosen]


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
    blocking = [item.name for item in failures if item.verdict.verdict is waiver.Verdict.BLOCKING]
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
              f"{_cell(label(item.verdict))} | {_cell(item.step)} |" for item in failures]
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
            "failures": [{**asdict(item), "verdict": label(item.verdict)} for item in failures]}


def write(directory: str | Path, text: str, data: dict) -> None:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    (root / "failure-report.md").write_text(text + "\n", encoding="utf-8")
    (root / "failure-report.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
