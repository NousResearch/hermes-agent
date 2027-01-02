"""Monitor-mode cron support — hash-suppressed change detection.

A monitor job attaches a cheap source (``monitor_script`` / ``monitor_url``) to an LLM cron job.
Each tick runs the source FIRST and hashes its EXACT output bytes (no timestamp/whitespace
normalization — scripts must emit stable output) against the hash from the last agent-triggering
tick: unchanged → agent run suppressed (silent ``no_change`` run); changed/first run → a "MONITOR
CHANGE DETECTED" block (unified diff + new output) is injected into the prompt; source
failure → an ERROR, never a change, and the stored hash is left untouched. State:
``job["monitor_state"]`` in jobs.json (hash + last_changed_at) and
``OUTPUT_DIR/<job_id>/monitor_last_output.txt`` (for the diff). A change whose run failed before it did
anything is held (``monitor_state["held"]`` = failed tries, text in ``monitor_held_change.txt``) and
handed to the next run, whatever the source says by then.
"""

from __future__ import annotations

import difflib
import hashlib
import logging
from dataclasses import dataclass
from typing import Optional

from agent.hook_output_spill import save_full_text
from cron import prompt_scan
from tools.results import DEFAULT_RESULT_SIZE_CHARS

logger = logging.getLogger(__name__)

# Caps on the diff and on the new-output block, used only when the two together are over the
# tool-result limit. Then bounded-GET limits for monitor_url sources.
MAX_DIFF_CHARS = 4000
MAX_OUTPUT_CHARS = 8000
URL_TIMEOUT_SECONDS = 30
MAX_URL_BYTES = 262_144  # 256 KiB
MAX_URL_REDIRECTS = 5

_SNAPSHOT_FILENAME = "monitor_last_output.txt"
_HELD_FILENAME = "monitor_held_change.txt"


@dataclass
class MonitorOutcome:
    """Result of one monitor-source evaluation."""

    ok: bool
    changed: bool = False
    first_run: bool = False
    context_block: Optional[str] = None
    error: Optional[str] = None
    staged: Optional[dict] = None  # commit=False: the change to commit once the run is admitted


def hash_monitor_output(output: str) -> str:
    """Hash the monitor output as exact UTF-8 bytes (no normalization)."""
    return hashlib.sha256(output.encode("utf-8", errors="replace")).hexdigest()


def build_monitor_diff(old: str, new: str) -> str:
    """Unified diff of old vs new monitor output."""
    return "\n".join(
        difflib.unified_diff(
            old.splitlines(), new.splitlines(), fromfile="previous", tofile="current", lineterm="",
        )
    )


def _change_block(diff: Optional[str], output: str) -> str:
    """The prompt block for one change: *diff* against the last output (None on the first run) and the new
    *output*. Whole while the block fits in one tool result, else both cut, plus the file with all of it."""
    def block(diff: Optional[str], output: str) -> str:
        current = f"### Current output\n\n```\n{output}\n```"
        if diff is None:
            return (
                "## Monitor Baseline (first run)\n\n"
                "This is the first observation of the monitored source — there is "
                "no previous output to diff against.\n\n" + current
            )
        return (
            "## MONITOR CHANGE DETECTED\n\n"
            "The monitored source's output changed since the last run.\n\n"
            f"### Diff (previous → current)\n\n```diff\n{diff}\n```\n\n" + current
        )

    whole = block(diff, output)
    if len(whole) <= DEFAULT_RESULT_SIZE_CHARS:
        return whole
    if diff is not None and len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n... [diff truncated]"
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n... [output truncated]"
    # The scan of the finished prompt only sees the cut block, so the file is scanned here.
    cleaned, flagged = prompt_scan._scan_cron_skill_assembled(whole)
    rest = "the rest was withheld by the prompt-injection scan" if flagged else save_full_text(cleaned)
    return f"{block(diff, output)}\n\n[cut from {len(whole):,} chars; {rest}]"


def _snapshot_path(job_id: str, filename: str = _SNAPSHOT_FILENAME):
    from cron.jobs import _job_output_dir

    return _job_output_dir(job_id) / filename


def _read_last_output(job_id: str) -> str:
    try:
        path = _snapshot_path(job_id)
        if path.exists():
            return path.read_text(encoding="utf-8-sig")
    except Exception as exc:
        logger.warning("Monitor: failed to read last output for %r: %s", job_id, exc)
    return ""


def _write_last_output(job_id: str, output: str) -> None:
    try:
        from cron.jobs import _ensure_cron_dir

        path = _snapshot_path(job_id)
        _ensure_cron_dir(path.parent)
        path.write_text(output, encoding="utf-8")
    except Exception as exc:
        logger.warning("Monitor: failed to persist last output for %r: %s", job_id, exc)


def _fetch_monitor_url(url: str) -> tuple[bool, str]:
    """Bounded GET of a monitor URL. Returns (ok, body-or-error).

    The URL can come from the agent's own cronjob tool call and the body is fed back into the
    agent's prompt, so every hop (initial URL and each redirect target) passes the shared SSRF
    policy, and the connection itself goes through the connect-time-guarded client.
    """
    from urllib.parse import urljoin

    from utils.url_safety import create_ssrf_safe_client, is_safe_url

    current_url = str(url)
    if not current_url.lower().startswith(("http://", "https://")):
        return False, f"monitor_url must be http(s): {url!r}"
    try:
        with create_ssrf_safe_client(timeout=URL_TIMEOUT_SECONDS, follow_redirects=False,
                                     headers={"User-Agent": "hermes-cron-monitor",
                                              "Accept-Encoding": "identity"}) as client:
            for _ in range(MAX_URL_REDIRECTS + 1):
                if not is_safe_url(current_url):
                    return False, ("monitor_url blocked: private/internal or unsafe destination "
                                   "(intranet monitors need security.allow_private_urls: true)")
                with client.stream("GET", current_url) as resp:
                    if resp.is_redirect:
                        location = resp.headers.get("location")
                        if not location:
                            return False, "monitor_url redirect without a Location header"
                        current_url = urljoin(current_url, location)
                        continue
                    resp.raise_for_status()
                    body = bytearray()
                    # Raw bytes, as urllib read them: decoding happens before this cap sees a
                    # chunk, and one read of a hostile br/gzip body inflates to GBs.
                    for chunk in resp.iter_raw():
                        body += chunk
                        if len(body) > MAX_URL_BYTES:
                            break
                return True, bytes(body[:MAX_URL_BYTES]).decode("utf-8", errors="replace")
        return False, f"monitor_url exceeded {MAX_URL_REDIRECTS} redirects"
    except Exception as exc:
        return False, f"monitor_url fetch failed: {exc}"


def _field(job: dict, key: str) -> str:
    return (job.get(key) or "").strip()


def _run_monitor_source(job: dict) -> tuple[bool, str]:
    """Run the job's monitor source (script or URL). Returns (ok, output)."""
    monitor_script = _field(job, "monitor_script")
    if monitor_script:
        # Same containment + interpreter rules as the existing `script` field.
        from cron.scheduler_script import _run_job_script

        return _run_job_script(monitor_script, workdir=_field(job, "workdir") or None,
                               interpreter=job.get("interpreter"))
    monitor_url = _field(job, "monitor_url")
    if monitor_url:
        return _fetch_monitor_url(monitor_url)
    return False, "monitor job has neither monitor_script nor monitor_url"


def job_has_monitor(job: dict) -> bool:
    return bool(_field(job, "monitor_script") or _field(job, "monitor_url"))


def check_monitor(job: dict, *, commit: bool = True) -> MonitorOutcome:
    """Run the monitor source and decide whether the agent should run.

    On change (or first run) the new hash + snapshot are persisted BEFORE the agent runs — detection
    time is the state boundary, so a failed agent run doesn't re-alert on the same content forever.
    On failure nothing is persisted. A held change (``hold_change``) comes first in the block.
    """
    job_id = str(job.get("id") or "")
    ok, output = _run_monitor_source(job)
    if not ok:
        return MonitorOutcome(ok=False, error=output)

    new_hash = hash_monitor_output(output)
    raw_state = job.get("monitor_state")
    last_hash = raw_state.get("last_output_hash") if isinstance(raw_state, dict) else None
    held = _held_tries(raw_state)
    blocks = [block] if held and (block := _read_held_change(job_id)) else []

    first_run = last_hash is None
    if new_hash != last_hash:
        diff = None if first_run else build_monitor_diff(_read_last_output(job_id), output)
        blocks.append(_change_block(diff, output))
    if not blocks:
        return MonitorOutcome(ok=True, changed=False)

    context_block = "\n\n".join(blocks)
    staged = {"hash": new_hash, "output": output, "baseline": last_hash, "held": held}
    if not commit:  # a pure observation: the owner commits it when it accepts the run
        return MonitorOutcome(ok=True, changed=True, first_run=first_run, context_block=context_block, staged=staged)
    _persist_monitor_state(job_id, new_hash, output)
    note_run_change(job, staged, context_block)
    return MonitorOutcome(ok=True, changed=True, first_run=first_run, context_block=context_block)


def _held_tries(state: object) -> int:
    return int(state.get("held") or 0) if isinstance(state, dict) else 0


def _read_held_change(job_id: str) -> str:
    try:
        return _snapshot_path(job_id, _HELD_FILENAME).read_text(encoding="utf-8-sig")
    except OSError as exc:
        logger.warning("Monitor: failed to read the held change for %r: %s", job_id, exc)
        return ""


def note_run_change(job: dict, staged: dict, context_block: str) -> None:
    """Keep the change this run took on the running owner's job dict, for ``hold_change``."""
    job["_monitor_change"] = {"hash": staged["hash"], "held": int(staged.get("held") or 0), "block": context_block}


def hold_change(job: dict, max_tries: int) -> bool:
    """This run failed before it did anything: hand the change it took to the next run, which shows it
    instead of trusting the source to still differ. False once *max_tries* runs in a row lost it, or when
    a newer run already published another state; the change then ends with this run's failure notice."""
    from cron.jobs import _ensure_cron_dir, _jobs_lock, get_job, update_job

    change, job_id = job.pop("_monitor_change", None), str(job.get("id") or "")
    if not change or change["held"] >= max_tries:
        return False
    with _jobs_lock():
        state = (get_job(job_id) or {}).get("monitor_state")
        if not isinstance(state, dict) or state.get("last_output_hash") != change["hash"] or _held_tries(state):
            return False
        path = _snapshot_path(job_id, _HELD_FILENAME)
        _ensure_cron_dir(path.parent)
        path.write_text(change["block"], encoding="utf-8")
        update_job(job_id, {"monitor_state": {**state, "held": change["held"] + 1}})
    return True


def commit_staged_monitor_state(job_id: str, staged: dict, claim_by: Optional[str] = None) -> bool:
    """Publish an observed change (snapshot and hash) only for the fire that still owns the job's
    claim (``claim_by``, the firer's original ``fire_claim.by``; None: unclaimed) and only over the
    baseline it was diffed against. False: this run is stale and must not alert.

    The snapshot is written to a temp file beside its destination first; the jobs-store lock is
    held only to validate, rename it into place and record the hash."""
    import contextlib
    import os
    import uuid

    from cron.jobs import _ensure_cron_dir, _hermes_now, _jobs_lock, get_job, update_job

    path = _snapshot_path(job_id)
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:  # best-effort, as _write_last_output: a failed snapshot never blocks the alert
        _ensure_cron_dir(path.parent)
        temp.write_text(staged["output"], encoding="utf-8")
    except OSError as exc:
        logger.warning("Monitor: failed to persist last output for %r: %s", job_id, exc)
        with contextlib.suppress(OSError):
            temp.unlink(missing_ok=True)
        temp = None
    published = False
    try:
        with _jobs_lock():
            job = get_job(job_id) or {}
            claim = job.get("fire_claim")
            owner = claim.get("by") if isinstance(claim, dict) else None
            raw_state = job.get("monitor_state")
            current = raw_state.get("last_output_hash") if isinstance(raw_state, dict) else None
            if ((claim_by is None or owner == claim_by) and current == staged["baseline"]
                    and _held_tries(raw_state) == int(staged.get("held") or 0)):
                published = True
                if temp is not None:
                    try:
                        os.replace(temp, path)
                    except OSError as exc:
                        logger.warning("Monitor: failed to persist last output for %r: %s", job_id, exc)
                try:  # best-effort, as _persist_monitor_state: a jobs.json write failure still alerts
                    update_job(job_id, {"monitor_state": {"last_output_hash": staged["hash"],
                                                          "last_changed_at": _hermes_now().isoformat()}})
                except Exception as exc:  # same boundary as _persist_monitor_state, traceback logged
                    logger.warning("Monitor: failed to persist state for %r: %s", job_id, exc, exc_info=True)
    finally:  # outside the lock: a rejected (or unrenamed) temp is discarded
        if temp is not None:
            with contextlib.suppress(OSError):
                temp.unlink(missing_ok=True)
    return published


def _persist_monitor_state(job_id: str, new_hash: str, output: str) -> None:
    from cron.jobs import _hermes_now, update_job

    _write_last_output(job_id, output)
    try:
        update_job(
            job_id,
            {
                "monitor_state": {
                    "last_output_hash": new_hash,
                    "last_changed_at": _hermes_now().isoformat(),
                }
            },
        )
    except Exception as exc:
        logger.warning("Monitor: failed to persist state for %r: %s", job_id, exc)
