"""Automatic bounded re-runs for scheduled fires that provably ran no tools.

Inspired by Claude Cowork (desktop changelog v1.46388.1, 2026-09-04): "automatic re-runs
(after 5, 15, and 30 minutes) for a scheduled task that could not reach the model at all,
for example right after the computer wakes behind a VPN."

The classes are deliberately narrow:

* model-unreachable: a transient network/DNS failure with zero completed API calls;
* session-storage-busy: the turn failed closed on a locked session store before any
  tool call or tool result in the current turn (#138160);
* host-sleep: the host slept during an in-flight model wait and the turn failed on wake
  with a lease-loss interrupt or a timeout, DNS error, or connection reset, so the job
  produced no result. When saved results keep only the generic model-wait interruption
  text, a measured sleep can still classify it unless an explicit user-stop or other
  non-wake marker is present. Agent jobs get a short 1/5/15-minute re-run ladder after
  wake, only when the turn is proven to have executed no tool call; a run where a tool
  may have run alerts and waits for its own next occurrence. Local script jobs should
  run in no-agent mode instead.

Either way, re-running is bounded and recurring-only: finite one-shots are pre-claimed by
``claim_dispatch`` (at-most-times, #38758) and must not regain a consumed dispatch here.

Cowork v5.1231.0 (2026-11-10) widened the same idea to provider-side outages: "retry a run
that fails on a server error from your provider or gateway, such as 500 or 529, before Claude
responds." Hermes matches that: a turn the agent itself ends with a transient provider verdict
(``agent.error_classifier.TRANSIENT_REASONS``: server_error / overloaded / timeout) after its own
retries, still with zero completed model calls, rides the same ladder. Rate limits and quota
walls stay with ``cron/quota_hold.py``; auth, billing and policy refusals never retry.

While a retry is pending the failure notice is suppressed (Cowork re-runs silently); a
run that gets past the transient gate — success or not — resets the ladder. Disable with
``cron.retry_unreachable: false`` in config.yaml.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Dict, Optional

from cron import extra_fire
from cron.constants import is_recurring
from hermes_time import now as _hermes_now

logger = logging.getLogger("cron.scheduler")

# Cowork's ladder: re-run after 5, 15, then 30 minutes; then give up until the
# schedule's own next occurrence.
RETRY_DELAYS_SECONDS: tuple[int, ...] = (300, 900, 1800)

MODEL_UNREACHABLE_CAUSE = "model_unreachable"
STORAGE_BUSY_CAUSE = "storage_busy"
HOST_SLEEP_CAUSE = "host_sleep"

# After a wake interruption the machine is already back, so re-run soon: 1, 5, then
# 15 minutes. The ladder is bounded like the other causes.
HOST_SLEEP_RETRY_DELAYS_SECONDS: tuple[int, ...] = (60, 300, 900)

# Sleep shorter than this is clock noise / a brief display blink, not a host suspend.
HOST_SLEEP_MIN_SECONDS = 30.0

_WAKE_INTERRUPT_MARKERS = (
    "session_turn_lease_lost",
    "session turn lease lost",
)
# Saved results can omit turn_exit_reason and keep only this generic wait message.
_GENERIC_MODEL_WAIT_MARKER = "operation interrupted: waiting for model response ("

# A model request in flight when the host suspends often fails on wake with a transport
# error instead of a lease interrupt: read/connect timeout, DNS resolver failure, or a
# reset/closed connection from the network still coming back. Match the message shapes
# from our classifiers and real logs, plus the exception names when the error was
# stringified by a wrapper (for example ``ReadTimeout: ...``).
_WAKE_NETWORK_ERROR_TYPES = frozenset({
    # Timeouts
    "TimeoutError", "ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout",
    "TimeoutException", "ReadTimeoutError", "ConnectTimeoutError", "ServerTimeoutError",
    "APITimeoutError", "DeadlineExceeded",
    # DNS
    "gaierror", "herror", "ClientConnectorDNSError", "DNSException",
    # Connection reset/closed
    "ConnectionResetError", "ConnectionAbortedError", "BrokenPipeError", "ReadError",
    "ConnectError", "ClientConnectorError", "ClientOSError", "RemoteDisconnected",
    "RemoteProtocolError", "ServerDisconnectedError",
})
_WAKE_NETWORK_TEXT_MARKERS = (
    # Timeouts
    "timed out", "timeout", "deadline exceeded",
    # DNS / host resolution
    "temporary failure in name resolution", "name or service not known", "nodename nor servname",
    "name resolution", "getaddrinfo", "no such host is known", "failed to resolve",
    "eai_again", "eai_noname", "eai_fail", "no address associated with hostname",
    "network is unreachable", "network unreachable",
    "can't reach the model provider", "can't reach model provider", "you may be offline",
    # Connection resets / closed streams (POSIX, Windows, HTTP/2)
    "connection reset", "reset by peer", "connection aborted", "connection was aborted",
    "forcibly closed", "winerror 10054", "winerror 10053", "broken pipe",
    "remote end closed", "remote disconnected", "server disconnected",
    "peer closed connection", "connection closed", "network connection lost",
    "network connection was lost", "unexpected eof", "incomplete chunked read",
    "response ended prematurely", "remoteprotocolerror", "socket hang up",
)
def _wake_network_exception(exc: BaseException) -> bool:
    """True when *exc* or its cause chain is a transient transport wake failure."""
    stack = [exc]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if type(cur).__name__ in _WAKE_NETWORK_ERROR_TYPES:
            return True
        text = str(cur).lower()
        if any(marker in text for marker in _WAKE_NETWORK_TEXT_MARKERS):
            return True
        stack.append(cur.__cause__)
        stack.append(cur.__context__)
    return False

# A locked session store has already outwaited the store's own write patience by
# the time the turn fails closed, so its ladder is shorter: two re-runs, then the
# schedule's own next occurrence.
STORAGE_BUSY_RETRY_DELAYS_SECONDS: tuple[int, ...] = (60, 300)

_RETRY_DELAYS_BY_CAUSE: dict[str, tuple[int, ...]] = {
    MODEL_UNREACHABLE_CAUSE: RETRY_DELAYS_SECONDS,
    STORAGE_BUSY_CAUSE: STORAGE_BUSY_RETRY_DELAYS_SECONDS,
    HOST_SLEEP_CAUSE: HOST_SLEEP_RETRY_DELAYS_SECONDS,
}

# Persisted on the job while a retry cycle is active: {"attempt": <1-based count of
# retries already scheduled>, "at": <ISO instant of the pending retry>, "expr": <the cron
# expression it was planned under>, "cause": <which transient class parked it>}. Cleared
# by any run that gets past the transient gate.
STATE_KEY = "unreachable_retry"

# Pre-run script output preserved for a host-sleep re-run, stored beside the job's run
# archives (not in jobs.json) until the retry cycle ends.
_RETRY_SCRIPT_FILENAME = "prerun_script_retry.json"
_SCRIPT_MATCH_FIELDS = ("script", "interpreter", "workdir")


def _retry_script_path(job_id: str):
    from cron.jobs import _job_output_dir

    return _job_output_dir(job_id) / _RETRY_SCRIPT_FILENAME


def save_retry_prerun_script(job_id: str, script_result: tuple, *, job: dict,
                             at: str) -> bool:
    """Persist a pre-run script result so the host-sleep retry reuses it instead of running
    the script again. Returns False when it cannot be written (the caller then skips the retry
    and reports the failure normally rather than lose the output)."""
    try:
        ok, output = script_result
        if not (isinstance(ok, bool) and isinstance(output, str)):
            return False
        from cron.jobs import _ensure_cron_dir, _job_output_dir, _secure_dir, _secure_file
        from utils import atomic_write_text

        output_dir = _job_output_dir(job_id)
        _ensure_cron_dir(output_dir)
        _secure_dir(output_dir)
        path = output_dir / _RETRY_SCRIPT_FILENAME
        payload = {
            "ok": ok,
            "output": output,
            "at": at,
            "script": {field: job.get(field) for field in _SCRIPT_MATCH_FIELDS},
        }
        atomic_write_text(path, json.dumps(payload, ensure_ascii=False),
                          tmp_prefix=".retry_script_", mode=0o600)
        _secure_file(path)
        return True
    except Exception:
        logger.exception("Job '%s': could not save pre-run script output for re-run", job_id)
        return False


def load_retry_prerun_script(job: dict[str, Any]) -> Optional[tuple[bool, str]]:
    """The saved pre-run script result for this job's host-sleep re-run, or None when this
    is not the parked retry run or the script configuration changed since the failure."""
    state = job.get(STATE_KEY) or {}
    job_id = job.get("id")
    if (not job_id or state.get("cause") != HOST_SLEEP_CAUSE
            or not is_retry_run(job)):
        return None
    try:
        data = json.loads(_retry_script_path(job_id).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("at") != state.get("at"):
        return None
    script = data.get("script")
    if (not isinstance(script, dict)
            or any(script.get(field) != job.get(field) for field in _SCRIPT_MATCH_FIELDS)):
        return None
    ok, output = data.get("ok"), data.get("output")
    if not (isinstance(ok, bool) and isinstance(output, str)):
        return None
    return ok, output


def clear_retry_prerun_script(job_id: Optional[str]) -> None:
    if not job_id:
        return
    try:
        _retry_script_path(job_id).unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def retry_enabled(cfg: Optional[dict] = None) -> bool:
    """``cron.retry_unreachable`` — default ON (spend-neutral: only fires when zero
    model calls were made)."""
    if cfg is None:
        try:
            from hermes_cli.config import load_config

            cfg = load_config() or {}
        except Exception:  # config unreadable — keep the reliability default
            return True
    cron_cfg = (cfg or {}).get("cron")
    if not isinstance(cron_cfg, dict):
        return True
    return cron_cfg.get("retry_unreachable") is not False


def failed_turn_error(result: dict[str, Any], final_response_text: str = "") -> RuntimeError:
    """The exception the scheduler raises for a failed turn: the same text as before, plus the
    turn's classified ``failure_reason`` for ``is_model_unreachable_failure``."""
    error = RuntimeError(result.get("error") or final_response_text or "agent reported failure")
    error.__dict__["failure_reason"] = result.get("failure_reason")
    return error


def is_model_unreachable_failure(exc: BaseException, agent: Any = None) -> bool:
    """True when *agent* (may be ``None``) never completed a model call — the run consumed
    nothing and executed nothing — and *exc* is a transient network/DNS failure or a failed
    turn whose verdict is a transient provider outage (5xx / overloaded / timeout)."""
    if int(getattr(agent, "session_api_calls", 0) or 0) > 0:
        return False
    from agent.error_classifier import TRANSIENT_REASONS
    from cron.scheduler_preflight import _is_transient_provider_resolve_error

    if getattr(exc, "failure_reason", None) in {r.value for r in TRANSIENT_REASONS}:
        return True
    return _is_transient_provider_resolve_error(exc)


def is_session_storage_busy_failure(result: Any) -> bool:
    """True for a locked-store turn failure no tool of the turn ran before.

    The finalizer stamps ``session_persistence_failed:locked`` when a write hit
    the SQLite lock; on the tool round that is either the tool-call row (saved
    BEFORE its tools run, ``agent/turn_tool_round.py``) or a tool result saved
    after one ran. ``tool_calls_attempted`` (``agent/turn_tool_tally.py``, set
    at the single tool-dispatch seam and exported only when non-zero) is the
    turn-wide proof that nothing was dispatched, whatever a context engine did
    to the transcript."""
    return (isinstance(result, dict) and result.get("failed") is True
            and result.get("failure_reason") == "session_persistence_failed:locked"
            and not result.get("tool_calls_attempted"))


def is_host_sleep_interruption(
    exc: BaseException, result: Any, slept_s: float,
) -> bool:
    """True when the host slept during the run and the model wait failed on wake.

    A wake failure is a lease-loss interrupt, a timeout, a DNS/network resolution error,
    or a connection reset. The generic model-wait interruption text also qualifies when
    the result has no explicit non-wake marker. Other failures during the same sleep do
    not qualify.
    """
    if (slept_s or 0.0) < HOST_SLEEP_MIN_SECONDS:
        return False
    parts = [str(exc)]
    if isinstance(result, dict):
        for key in ("error", "final_response", "turn_exit_reason", "failure_reason", "interrupt_message"):
            parts.append(str(result.get(key) or ""))
    text = " ".join(parts).lower()
    if any(marker in text for marker in _WAKE_INTERRUPT_MARKERS):
        return True
    if _GENERIC_MODEL_WAIT_MARKER in text:
        # The result fields that name a stop (user stop, operator cancel, watchdog) block
        # this generic fallback. A wake marker in them already returned True above.
        has_explicit_stop = isinstance(result, dict) and any(
            isinstance(result.get(key), str) and result[key].strip()
            for key in ("turn_exit_reason", "interrupt_message")
        )
        if not has_explicit_stop:
            return True
    if any(marker in text for marker in _WAKE_NETWORK_TEXT_MARKERS):
        return True
    return _wake_network_exception(exc)


def _tools_may_have_run(result: Any, agent: Any = None) -> bool:
    """True unless this run is proven to have executed no tool.

    The live turn tally is authoritative when present: it survives a turn that raised
    before exporting its result. Otherwise the exported result fields decide: an explicit
    ``tools_may_have_run: False``, or an absent ``tool_calls_attempted`` (exported only
    when non-zero), proves no call was dispatched. Missing or malformed evidence fails
    closed (True) so a host-sleep re-run never repeats possible side effects."""
    from agent import turn_tool_tally

    live = turn_tool_tally.may_have_run(agent)
    if live is not None:
        return live
    if not isinstance(result, dict):
        return True
    if "tools_may_have_run" in result:
        return result.get("tools_may_have_run") is not False
    attempted = result.get("tool_calls_attempted")
    if attempted is None:
        return False
    if isinstance(attempted, bool) or not isinstance(attempted, int):
        return True
    return attempted > 0


def flag_transient_retry_failure(
    job: dict[str, Any], exc: BaseException, agent: Any = None, result: Any = None,
    host_slept_s: float = 0.0,
) -> Optional[str]:
    """Flag a failed run for the bounded ladder; returns its cause or ``None``.

    A run the re-run cannot repeat is never flagged; its failure alerts and the job waits
    for its own next occurrence:

    * a pre-run ``script`` already ran and may have consumed its trigger (a deleted
      readiness file): the re-run sees ``wakeAgent: false`` and records an empty success.
      A host-sleep interruption is the exception when this run captured the script result:
      the retry reuses that saved result instead of running the script again;
    * a host-sleep run whose earlier tool calls may have caused side effects (no turn
      tally proof that every call was refused or stopped before its handler);
    * a ``monitor_script``/``monitor_url`` source stored the changed output's hash before
      the agent ran (``cron/monitor.py``): the re-run sees no change and stays silent;
    * a manual run-now (``extra_fire``) or a run scoped by a one-fire ``manual_run_prompt``:
      completion consumes that prompt and keeps the pending slot, so a re-run would move
      the slot and run the base prompt instead."""
    if (job.get("monitor_script") or job.get("monitor_url")
            or job.get("manual_run_prompt") or extra_fire.is_extra(job)):
        return None
    if is_host_sleep_interruption(exc, result, host_slept_s):
        if _tools_may_have_run(result, agent):
            logger.warning(
                "Job '%s': host sleep interrupted the run after tool calls that may have run — "
                "skipping automatic re-run", job.get("name", job.get("id", "?")))
            return None
        if job.get("script"):
            captured = job.get("_prerun_script_result")
            if not (isinstance(captured, (tuple, list)) and len(captured) == 2
                    and isinstance(captured[0], bool) and isinstance(captured[1], str)):
                return None  # no saved output: rerunning the script could lose its result
            job["_host_sleep_prerun_script"] = (captured[0], captured[1])
        job["_host_sleep"] = True
        return HOST_SLEEP_CAUSE
    if job.get("script"):
        return None
    if is_model_unreachable_failure(exc, agent):
        job["_model_unreachable"] = True
        return MODEL_UNREACHABLE_CAUSE
    if is_session_storage_busy_failure(result):
        job["_session_storage_busy"] = True
        return STORAGE_BUSY_CAUSE
    return None


def _normalize_cause(cause: Any) -> str:
    return cause if cause in _RETRY_DELAYS_BY_CAUSE else MODEL_UNREACHABLE_CAUSE


def _retry_cause(job: dict[str, Any]) -> str:
    if job.get("_host_sleep"):
        return HOST_SLEEP_CAUSE
    if job.get("_session_storage_busy"):
        return STORAGE_BUSY_CAUSE
    if job.get("_model_unreachable"):
        return MODEL_UNREACHABLE_CAUSE
    return _normalize_cause((job.get(STATE_KEY) or {}).get("cause"))


def _retry_delays(cause: Any) -> tuple[int, ...]:
    return _RETRY_DELAYS_BY_CAUSE[_normalize_cause(cause)]


def _ladder_applies(job: dict[str, Any]) -> bool:
    """The ladder's applicability gate: recurring, not paused, and enabled in config."""
    return is_recurring(job) and job.get("state") != "paused" and retry_enabled()


def _ladder_instant(job: dict[str, Any], natural_next: Optional[datetime],
                    now: datetime, cause: Any = None) -> Optional[datetime]:
    """The ladder instant ``plan_retry`` parks for this flagged failure, or None when it
    parks nothing: not recurring, paused, disabled, ladder exhausted, or the schedule's
    own *natural_next* fires at or before the rung. The single source of that decision
    for ``plan_retry`` and ``will_retry``."""
    delays = _retry_delays(_retry_cause(job) if cause is None else cause)
    attempt = int((job.get(STATE_KEY) or {}).get("attempt") or 0)
    if attempt >= len(delays) or not _ladder_applies(job):
        return None
    # late: jobs imports this module's helpers
    from cron.jobs import _instant_at_or_before, _seconds_after

    retry_dt = _seconds_after(now, delays[attempt])
    if natural_next is not None and _instant_at_or_before(natural_next, retry_dt):
        return None  # the natural occurrence IS the retry
    return retry_dt


def will_retry(job: dict[str, Any]) -> bool:
    """True iff ``plan_retry`` will park a re-run for this flagged failure, so the scheduler
    may hold the interim notice. Called before ``mark_job_run``."""
    repeat = job.get("repeat") or {}
    times = repeat.get("times")
    counted = 0 if is_retry_run(job) else 1  # a ladder re-run does not count (``ladder_rung``)
    if times is not None and times > 0 and int(repeat.get("completed") or 0) + counted >= times:
        return False  # _advance_after_run completes the job; plan_retry never runs
    from cron.jobs import _parse_aware, compute_next_run

    now = _hermes_now()
    natural_next = _parse_aware(compute_next_run(
        job.get("schedule") or {}, now.isoformat(), timezone=job.get("timezone")))
    if natural_next is None:
        # The natural occurrence is uncomputable (e.g. croniter missing): _advance_after_run
        # leaves the record state=error — terminal — so plan_retry never runs either.
        return False
    return _ladder_instant(job, natural_next, now) is not None


def clear_state(job: dict[str, Any]) -> None:
    """A run got past the transient gate (any outcome): the ladder resets."""
    job.pop(STATE_KEY, None)
    clear_retry_prerun_script(job.get("id"))


def is_retry_fire(job: dict[str, Any], next_run: str) -> bool:
    """True for the exact ladder instant parked by ``plan_retry`` (off the cron lattice).

    The expression fingerprint keeps a direct ``jobs.json`` schedule edit from inheriting the
    exception, as in ``cron.quota_hold.is_recovery_fire``.
    """
    state = job.get(STATE_KEY) or {}
    return state.get("at") == next_run and state.get("expr") == (job.get("schedule") or {}).get("expr")


def is_retry_run(job: dict[str, Any]) -> bool:
    """True when this dispatch snapshot fired the ladder instant parked by ``plan_retry``: a
    re-run of an occurrence that already counted toward ``repeat``, so it must not count again.
    Manual runs carry no ``_scheduled_instant`` and always count."""
    from cron.occurrences import scheduled_instant

    instant = job.get("_scheduled_instant")
    return instant is not None and scheduled_instant((job.get(STATE_KEY) or {}).get("at")) == instant


def plan_retry(job: dict[str, Any], *, cause: Any = MODEL_UNREACHABLE_CAUSE) -> bool:
    """Called under the jobs lock AFTER ``_advance_after_run`` computed the schedule's
    natural ``next_run_at`` for a failed, flagged run. Pulls ``next_run_at`` earlier to
    the ladder instant when that is sooner than the natural occurrence; exhausted or
    inapplicable cycles clear state and leave the schedule untouched. Returns True when
    a retry was scheduled."""
    from cron.jobs import _parse_aware  # late: jobs imports this module's helpers

    cause = _normalize_cause(cause)
    delays = _retry_delays(cause)
    saved_script = job.pop("_host_sleep_prerun_script", None)
    retry_dt = _ladder_instant(job, _parse_aware(job.get("next_run_at")), _hermes_now(), cause)
    attempt = int((job.get(STATE_KEY) or {}).get("attempt") or 0)
    if retry_dt is None:
        if attempt >= len(delays) and _ladder_applies(job):
            # Ladder exhausted: fall back to the natural schedule and reset so the NEXT
            # occurrence gets a fresh ladder if the transient condition persists.
            logger.warning(
                "Job '%s': %s after %d automatic re-runs — waiting for the "
                "scheduled occurrence at %s",
                job.get("name", job.get("id", "?")),
                "host sleep interrupted the run" if cause == HOST_SLEEP_CAUSE
                else "session storage still busy" if cause == STORAGE_BUSY_CAUSE else "model unreachable",
                attempt, job.get("next_run_at"))
        clear_state(job)
        return False
    delay = delays[attempt]
    retry_at = retry_dt.isoformat()
    if cause == HOST_SLEEP_CAUSE and saved_script is not None:
        if not save_retry_prerun_script(job["id"], saved_script, job=job, at=retry_at):
            logger.warning(
                "Job '%s': could not preserve pre-run script output — waiting for the "
                "scheduled occurrence at %s", job.get("name", job.get("id", "?")),
                job.get("next_run_at"))
            clear_state(job)
            return False
    else:
        clear_retry_prerun_script(job.get("id"))
    job[STATE_KEY] = {
        "attempt": attempt + 1, "at": retry_at,
        "expr": job["schedule"].get("expr"), "cause": cause,
    }
    job["next_run_at"] = retry_at
    if job.get("state") != "paused":
        job["state"] = "scheduled"
    if cause == HOST_SLEEP_CAUSE:
        logger.info(
            "Job '%s': interrupted by host sleep — automatic re-run %d/%d in %ds (at %s)",
            job.get("name", job.get("id", "?")), attempt + 1, len(delays), delay, retry_at)
    elif cause == STORAGE_BUSY_CAUSE:
        logger.info(
            "Job '%s': session storage busy before any tool ran — automatic re-run %d/%d "
            "in %ds (at %s)",
            job.get("name", job.get("id", "?")), attempt + 1, len(delays), delay, retry_at)
    else:
        logger.info(
            "Job '%s': model unreachable with zero API calls — automatic re-run %d/%d in %ds "
            "(at %s)",
            job.get("name", job.get("id", "?")), attempt + 1, len(delays), delay, retry_at)
    return True
