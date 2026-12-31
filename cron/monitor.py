"""Monitor-mode cron support — hash-suppressed change detection.

A monitor job attaches a cheap source (``monitor_script`` / ``monitor_url``) to an LLM cron job.
Each tick runs the source FIRST and hashes its EXACT output bytes (no timestamp/whitespace
normalization — scripts must emit stable output) against the hash from the last SUCCESSFUL
agent-triggering tick: unchanged → agent run suppressed (silent ``no_change`` run); changed/first
run → a "MONITOR CHANGE DETECTED" block (unified diff + new output) is injected into the prompt;
source failure → an ERROR, never a change, and the stored hash is left untouched.

A change is staged as ``monitor_state.pending`` while the agent runs and only published to
``last_output_hash`` + ``monitor_last_output.txt`` after the agent succeeds. A failed run therefore
leaves the old baseline in place and the next tick re-injects the same diff; that state survives a
scheduler restart. Consecutive failures back off (``RETRY_DELAYS_SECONDS``) instead of retrying on
every tick, and one failure notice is emitted when the retry ladder is exhausted.
"""

from __future__ import annotations

import difflib
import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Optional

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
_PENDING_FILENAME = "monitor_pending_output.txt"

# Bounded retry ladder for an agent run that failed while handling a monitor change. The next
# attempts are parked on these delays (instead of retrying on every tick); after the last rung the
# job falls back to its own schedule and sends one failure notice.
RETRY_DELAYS_SECONDS: tuple[int, ...] = (300, 900, 1800)


@dataclass
class MonitorOutcome:
    """Result of one monitor-source evaluation."""

    ok: bool
    changed: bool = False
    first_run: bool = False
    context_block: Optional[str] = None
    error: Optional[str] = None
    staged: Optional[dict] = None  # commit=False: the change to commit once the run is admitted
    token: Optional[str] = None  # commit=True: identifies the staged pending change for this run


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


def _snapshot_path(job_id: str):
    from cron.jobs import _job_output_dir

    return _job_output_dir(job_id) / _SNAPSHOT_FILENAME


def _pending_path(job_id: str):
    from cron.jobs import _job_output_dir

    return _job_output_dir(job_id) / _PENDING_FILENAME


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

    On change (or first run) the new hash + output are STAGED as pending while the agent runs; only
    a successful run publishes them as the new baseline (``finalize_monitor_change``). A failed run
    keeps the previous baseline so the next tick sees the same change again. A source failure never
    persists anything.
    """
    job_id = str(job.get("id") or "")
    ok, output = _run_monitor_source(job)
    if not ok:
        return MonitorOutcome(ok=False, error=output)

    new_hash = hash_monitor_output(output)
    raw_state = job.get("monitor_state")
    last_hash = raw_state.get("last_output_hash") if isinstance(raw_state, dict) else None

    if last_hash is not None and new_hash == last_hash:
        if commit and isinstance(raw_state, dict) and raw_state.get("pending"):
            _clear_pending_change(job_id, raw_state)
        return MonitorOutcome(ok=True, changed=False)

    first_run = last_hash is None
    diff = None if first_run else build_monitor_diff(_read_last_output(job_id), output)
    context_block = _change_block(diff, output)

    if not commit:  # a pure observation: the owner commits it when it accepts the run
        return MonitorOutcome(ok=True, changed=True, first_run=first_run, context_block=context_block,
                              staged={"hash": new_hash, "output": output, "baseline": last_hash})
    token = str(job.get("execution_id") or "") or None
    staged_ok, token = _stage_monitor_change(
        job_id, new_hash, output, last_hash, token=token)
    if not staged_ok:
        # Another fire already published this baseline; this run is stale and must not alert.
        logger.info("Job '%s': monitor change already published by another run, skipping agent", job_id)
        return MonitorOutcome(ok=True, changed=False)
    return MonitorOutcome(ok=True, changed=True, first_run=first_run, context_block=context_block,
                          token=token)


def _clean_monitor_state(raw: Any) -> dict:
    state = dict(raw) if isinstance(raw, dict) else {}
    state.pop("pending", None)
    state.pop("retry", None)
    return state


def _retry_for(state: dict, pending_hash: str) -> dict:
    retry = state.get("retry")
    if not isinstance(retry, dict) or retry.get("pending_hash") != pending_hash:
        retry = {"attempts": 0, "pending_hash": pending_hash, "notified": False}
    return retry


def _stage_monitor_change(
    job_id: str, new_hash: str, output: str, baseline: Optional[str], *,
    claim_by: Optional[str] = None, token: Optional[str] = None,
) -> tuple[bool, Optional[str]]:
    """Stage *output* as the pending change without moving the published baseline.

    The pending snapshot is written outside the jobs lock (a due scan must not wait on monitor
    I/O); the lock only validates the claim/baseline and renames it into place."""
    import contextlib
    import os
    import uuid

    from cron.jobs import _ensure_cron_dir, _hermes_now, _jobs_lock, get_job, update_job

    pending_path = _pending_path(job_id)
    temp = pending_path.with_name(f"{_SNAPSHOT_FILENAME}.{uuid.uuid4().hex}.tmp")
    try:  # best-effort, as _write_last_output: a failed snapshot never blocks the alert
        _ensure_cron_dir(pending_path.parent)
        temp.write_text(output, encoding="utf-8")
    except OSError as exc:
        logger.warning("Monitor: failed to stage last output for %r: %s", job_id, exc)
        with contextlib.suppress(OSError):
            temp.unlink(missing_ok=True)
        temp = None
    published = False
    staged_token = None
    try:
        with _jobs_lock():
            job = get_job(job_id) or {}
            claim = job.get("fire_claim")
            owner = claim.get("by") if isinstance(claim, dict) else None
            raw_state = job.get("monitor_state")
            state = dict(raw_state) if isinstance(raw_state, dict) else {}
            current = state.get("last_output_hash")
            if (claim_by is None or owner == claim_by) and current == baseline:
                published = True
                staged_token = token or f"{claim_by or ''}:{uuid.uuid4().hex}"
                if temp is not None:
                    try:
                        os.replace(temp, pending_path)
                    except OSError as exc:
                        logger.warning("Monitor: failed to stage pending output for %r: %s", job_id, exc)
                raw_pending = state.get("pending")
                existing_pending = raw_pending if isinstance(raw_pending, dict) else {}
                retry = _retry_for(state, new_hash) if existing_pending.get("hash") == new_hash else None
                state = _clean_monitor_state(state)
                state["pending"] = {
                    "hash": new_hash,
                    "baseline": baseline,
                    "token": staged_token,
                    "started_at": _hermes_now().isoformat(),
                }
                if retry is not None:
                    state["retry"] = retry
                try:  # best-effort, as _persist_monitor_state: a jobs.json write failure still alerts
                    update_job(job_id, {"monitor_state": state})
                except Exception as exc:  # same boundary as _persist_monitor_state, traceback logged
                    logger.warning("Monitor: failed to stage state for %r: %s", job_id, exc, exc_info=True)
    finally:  # outside the lock: a rejected (or unrenamed) temp is discarded
        if temp is not None:
            with contextlib.suppress(OSError):
                temp.unlink(missing_ok=True)
    return published, staged_token


def commit_staged_monitor_state(job_id: str, staged: dict, claim_by: Optional[str] = None) -> bool:
    """Stage an observed change for the fire that still owns the job's claim (``claim_by``, the
    firer's original ``fire_claim.by``; None: unclaimed) and only over the baseline it was diffed
    against. False: this run is stale and must not alert.

    Staging keeps the published baseline untouched until the agent succeeds; ``staged`` receives
    the per-run ``token`` the owner passes to ``finalize_monitor_change`` / ``record_monitor_failure``."""
    token = staged.get("token")
    published, token = _stage_monitor_change(
        job_id, staged["hash"], staged["output"], staged["baseline"],
        claim_by=claim_by, token=token)
    if published:
        staged["token"] = token
    return published


def publish_staged_monitor_state(job_id: str, staged: dict, claim_by: Optional[str] = None) -> bool:
    """Publish an observed change immediately when no agent run will consume it (a definitive
    ``wakeAgent=false`` / empty script suppression). Same claim + baseline fence as staging."""
    import contextlib
    import os
    import uuid

    from cron.jobs import _ensure_cron_dir, _hermes_now, _jobs_lock, get_job, update_job

    path = _snapshot_path(job_id)
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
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
            if (claim_by is None or owner == claim_by) and current == staged["baseline"]:
                published = True
                if temp is not None:
                    try:
                        os.replace(temp, path)
                    except OSError as exc:
                        logger.warning("Monitor: failed to persist last output for %r: %s", job_id, exc)
                state = _clean_monitor_state(raw_state)
                state["last_output_hash"] = staged["hash"]
                state["last_changed_at"] = _hermes_now().isoformat()
                try:  # best-effort, as _persist_monitor_state: a jobs.json write failure still alerts
                    update_job(job_id, {"monitor_state": state})
                except Exception as exc:  # same boundary as _persist_monitor_state, traceback logged
                    logger.warning("Monitor: failed to persist state for %r: %s", job_id, exc, exc_info=True)
                with contextlib.suppress(OSError):
                    _pending_path(job_id).unlink(missing_ok=True)
    finally:
        if temp is not None:
            with contextlib.suppress(OSError):
                temp.unlink(missing_ok=True)
    return published


def finalize_monitor_change(job_id: str, token: Optional[str] = None) -> bool:
    """Publish the staged change after a successful agent run (or loading agent result). False when
    the pending change belongs to a newer/stale attempt."""
    import contextlib
    import os

    from cron.jobs import _jobs_lock, _hermes_now, get_job, update_job

    with _jobs_lock():
        job = get_job(job_id) or {}
        raw_state = job.get("monitor_state")
        state = dict(raw_state) if isinstance(raw_state, dict) else {}
        pending = state.get("pending")
        if not isinstance(pending, dict):
            return True
        if token is not None and pending.get("token") != token:
            return False
        pending_path = _pending_path(job_id)
        try:
            if pending_path.exists():
                os.replace(pending_path, _snapshot_path(job_id))
        except OSError as exc:
            logger.warning("Monitor: failed to publish pending output for %r: %s", job_id, exc)
        new_state = {"last_output_hash": pending.get("hash"),
                     "last_changed_at": _hermes_now().isoformat()}
        try:
            update_job(job_id, {"monitor_state": new_state})
        except Exception as exc:
            logger.warning("Monitor: failed to persist state for %r: %s", job_id, exc, exc_info=True)
        with contextlib.suppress(OSError):
            pending_path.unlink(missing_ok=True)
        return True


def finalize_in_state(job: dict, token: Optional[str] = None) -> bool:
    """Publish a staged change directly on the loaded job record (called under the jobs lock)."""
    import contextlib
    import os

    state = job.get("monitor_state")
    if not isinstance(state, dict):
        return True
    pending = state.get("pending")
    if not isinstance(pending, dict):
        return True
    if token is not None and pending.get("token") != token:
        return False
    job_id = str(job.get("id") or "")
    pending_path = _pending_path(job_id)
    try:
        if pending_path.exists():
            os.replace(pending_path, _snapshot_path(job_id))
    except OSError as exc:
        logger.warning("Monitor: failed to publish pending output for %r: %s", job_id, exc)
    job["monitor_state"] = {"last_output_hash": pending.get("hash"),
                            "last_changed_at": _meta_now()}
    with contextlib.suppress(OSError):
        pending_path.unlink(missing_ok=True)
    return True


def _meta_now() -> str:
    from cron.jobs import _hermes_now

    return _hermes_now().isoformat()


def _clear_pending_change(job_id: str, observed: dict) -> None:
    """Drop a stale pending change after the source reverted to the published baseline."""
    import contextlib

    from cron.jobs import _jobs_lock, get_job, update_job

    with contextlib.suppress(Exception):
        with _jobs_lock():
            job = get_job(job_id) or {}
            raw_state = job.get("monitor_state")
            if raw_state != observed or not raw_state.get("pending"):
                return
            state = _clean_monitor_state(raw_state)
            update_job(job_id, {"monitor_state": state})
            with contextlib.suppress(OSError):
                _pending_path(job_id).unlink(missing_ok=True)


def record_failure_in_state(job: dict, token: Optional[str] = None) -> Optional[dict]:
    """Record one failed agent attempt for the job's pending monitor change (under jobs lock)."""
    state = job.get("monitor_state")
    if not isinstance(state, dict):
        return None
    pending = state.get("pending")
    if not isinstance(pending, dict):
        return None
    if token is not None and pending.get("token") != token:
        return None
    retry = _retry_for(state, str(pending.get("hash") or ""))
    if token is not None and retry.get("last_token") == token:
        info = _retry_info(retry)
        state["retry"] = retry
        job["monitor_state"] = state
        return info
    if token is None:
        last_failed = retry.get("last_failed_at")
        started_at = str(pending.get("started_at") or "")
        if (retry.get("last_token") is not None
                and last_failed and started_at and last_failed >= started_at):
            info = _retry_info(retry)
            state["retry"] = retry
            job["monitor_state"] = state
            return info
    retry["attempts"] = int(retry.get("attempts") or 0) + 1
    retry["last_token"] = token
    retry["last_failed_at"] = _meta_now()
    retry["pending_hash"] = str(pending.get("hash") or "")
    state["retry"] = retry
    job["monitor_state"] = state
    return _retry_info(retry)


def _retry_info(retry: dict) -> dict:
    return {
        "attempts": int(retry.get("attempts") or 0),
        "pending_hash": retry.get("pending_hash"),
        "notified": bool(retry.get("notified")),
    }


def record_monitor_failure(job_id: str, token: Optional[str] = None) -> Optional[dict]:
    """Persist one failed agent attempt for *job_id*'s pending monitor change."""
    import contextlib

    from cron.jobs import _jobs_lock, get_job, update_job

    with contextlib.suppress(Exception):
        with _jobs_lock():
            job = get_job(job_id)
            if not isinstance(job, dict):
                return None
            info = record_failure_in_state(job, token=token)
            if info is None:
                return None
            update_job(job_id, {"monitor_state": job["monitor_state"]})
            return info
    return None


def _monitor_retry_eligible(job: dict) -> bool:
    from cron.constants import is_recurring
    from cron.extra_fire import is_extra

    return (is_recurring(job) and job.get("state") not in {"paused", "completed"}
            and job.get("enabled") is not False and not is_extra(job))


def plan_retry_in_state(job: dict) -> bool:
    """Park the job on the next bounded retry instant after a failed monitor change (under jobs
    lock, after ``_advance_after_run``). Returns True when a retry was scheduled."""
    state = job.get("monitor_state")
    if not isinstance(state, dict):
        return False
    pending = state.get("pending")
    retry = state.get("retry")
    if not isinstance(pending, dict) or not isinstance(retry, dict):
        return False
    if retry.get("pending_hash") != pending.get("hash"):
        return False
    attempts = int(retry.get("attempts") or 0)
    if not _monitor_retry_eligible(job) or attempts <= 0 or attempts > len(RETRY_DELAYS_SECONDS):
        retry.pop("at", None)
        retry.pop("expr", None)
        state["retry"] = retry
        job["monitor_state"] = state
        return False
    from cron import extra_fire
    from cron.jobs import _hermes_now, _seconds_after

    delay = RETRY_DELAYS_SECONDS[attempts - 1]
    retry_dt = _seconds_after(_hermes_now(), delay)
    retry_at = retry_dt.isoformat()
    retry["at"] = retry_at
    retry["expr"] = (job.get("schedule") or {}).get("expr")
    state["retry"] = retry
    job["monitor_state"] = state
    extra_fire.reschedule(job, retry_at)
    if job.get("state") != "paused":
        job["state"] = "scheduled"
    logger.info(
        "Job '%s': monitor change failed %d time(s) — retry %d/%d in %ds (at %s)",
        job.get("name") or job.get("id"), attempts, attempts, len(RETRY_DELAYS_SECONDS), delay, retry_at)
    return True


def is_retry_fire(job: dict, next_run: str) -> bool:
    """True for the exact off-lattice cron instant parked by a monitor retry."""
    state = job.get("monitor_state") or {}
    retry = state.get("retry") if isinstance(state, dict) else None
    if not isinstance(retry, dict):
        return False
    schedule = job.get("schedule") or {}
    return retry.get("at") == next_run and retry.get("expr") == schedule.get("expr")


def is_retry_run(job: dict) -> bool:
    """True when this dispatch snapshot fired a parked monitor-retry instant."""
    from cron.occurrences import scheduled_instant

    state = job.get("monitor_state") or {}
    retry = state.get("retry") if isinstance(state, dict) else None
    instant = job.get("_scheduled_instant")
    if not isinstance(retry, dict) or instant is None or not retry.get("at"):
        return False
    return scheduled_instant(retry.get("at")) == instant


def retry_active(job: dict, now=None) -> bool:
    """True while a monitor retry is parked in the future (stale-error rearm must not pull it back)."""
    from cron.jobs import _hermes_now, _instant_after, _parse_aware

    state = job.get("monitor_state") or {}
    retry = state.get("retry") if isinstance(state, dict) else None
    at = _parse_aware(retry.get("at")) if isinstance(retry, dict) and retry.get("at") else None
    return at is not None and _instant_after(at, now or _hermes_now())


def claim_failure_notice(job_id: str, *, final_repeat: bool = False) -> bool:
    """Whether this failed run may deliver a monitor failure notice.

    While a bounded retry is pending the interim notice is held; at the retry limit exactly one
    notice is emitted per pending change (later failures stay silent until a success or a new
    change resets the state)."""
    import contextlib

    from cron.jobs import _jobs_lock, get_job, update_job

    allowed = True
    with contextlib.suppress(Exception):
        with _jobs_lock():
            job = get_job(job_id)
            if not isinstance(job, dict):
                return True
            state = job.get("monitor_state")
            if not isinstance(state, dict):
                return True
            pending = state.get("pending")
            if not isinstance(pending, dict):
                return True
            retry = _retry_for(state, str(pending.get("hash") or ""))
            attempts = int(retry.get("attempts") or 0)
            if ((not final_repeat and _monitor_retry_eligible(job) and attempts <= len(RETRY_DELAYS_SECONDS))
                    or retry.get("notified")):
                allowed = False
            else:
                retry["notified"] = True
                state["retry"] = retry
                try:
                    update_job(job_id, {"monitor_state": state})
                except Exception as exc:
                    logger.warning("Monitor: failed to mark notice for %r: %s", job_id, exc, exc_info=True)
                allowed = True
    return allowed


def _persist_monitor_state(job_id: str, new_hash: str, output: str) -> None:
    """Publish a final baseline immediately (used by tests/definitive non-agent paths)."""
    import contextlib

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
    with contextlib.suppress(OSError):
        _pending_path(job_id).unlink(missing_ok=True)
