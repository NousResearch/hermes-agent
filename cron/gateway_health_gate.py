"""Pre-flight gateway health gate for scheduled jobs.

One lightweight probe per tick, before any job dispatches (see
``docs/design/pre-flight-gateway-health-gate.md``): a discovery slice (<=100 ms) plus an HTTP
``GET <api_origin>/health`` inside ONE shared wall-clock budget (``cron.gateway_health_timeout_ms``,
default 200 ms). Healthy proceeds. Degraded/unreachable holds back every agent job due this tick —
stamped with ``reason == "gateway_unavailable"``, no execution row, no advance of the due instant,
nobody touching the dispatch slots. A durable per-home state record counts skipped ticks; at
``cron.gateway_health_skip_threshold`` (default 3) the gate opens ONE consolidated alert (log + state)
per outage episode and suppresses per-job skip notices until a healthy ping arrives, which resets
the counter and emits one recovered notice.

Headless surfaces only: ``_tick_admitted`` calls this for headless ticks (system crontab,
``hermes cron tick``, an external worker). The in-process gateway ticker runs inside the gateway by
definition and never reaches this gate. The gate must never raise out of the tick: every failure
mode maps to an ``unreachable`` verdict (or a logged swallow) and the tick proceeds.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_GATEWAY_HEALTH_TIMEOUT_MS = 200
DEFAULT_GATEWAY_HEALTH_SKIP_THRESHOLD = 3
_MIN_TIMEOUT_MS = 50
_MAX_TIMEOUT_MS = 5000
_DISCOVERY_SLICE_SECONDS = 0.1
_MAX_DETAIL_CHARS = 500
_MAX_PERSISTED_JOB_IDS = 20

# The same message shape the legacy refuse-gate used: kept stable because cron list, the headless
# contract ("skip, don't fail") and the tick log line all key off it.
GATEWAY_NOT_RUNNING_HINT = (
    "the gateway is not running, so agent jobs cannot fire; they run at the next tick once it is "
    "up. Start it with `hermes gateway start` (or `hermes gateway install` for a service)."
)


class GateVerdict:
    """Bounded, machine-readable answer for one tick's probe."""

    __slots__ = ("detail", "reason_code", "state", "status")

    def __init__(self, status: str, reason_code: str, detail: str, state: str | None = None):
        self.status = status  # "healthy" | "degraded" | "unreachable"
        self.reason_code = reason_code
        self.detail = (detail or "")[:_MAX_DETAIL_CHARS]
        self.state = state  # raw discovery state, when one was observed

    def __repr__(self):
        return f"GateVerdict({self.status!r}, {self.reason_code!r})"


def _bounded(text, limit: int = _MAX_DETAIL_CHARS) -> str:
    return str(text or "").replace("\n", " ").replace("\r", " ")[:limit]


def _now_iso() -> str:
    from hermes_time import now as _hermes_now

    return _hermes_now().isoformat()


def load_gate_config(cfg: dict | None) -> dict:
    """Parse ``cron.gateway_health_gate`` / ``cron.gateway_health_timeout_ms`` /
    ``cron.gateway_health_skip_threshold`` with the same fail-open posture as ``cron.preflight``."""
    cron_cfg = (cfg or {}).get("cron")
    cron_cfg = cron_cfg if isinstance(cron_cfg, dict) else {}

    enabled = cron_cfg.get("gateway_health_gate", True) is not False

    timeout_ms = cron_cfg.get("gateway_health_timeout_ms", DEFAULT_GATEWAY_HEALTH_TIMEOUT_MS)
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int):
        try:
            timeout_ms = int(str(timeout_ms).strip())
        except (TypeError, ValueError):
            timeout_ms = DEFAULT_GATEWAY_HEALTH_TIMEOUT_MS
            logger.warning(
                "cron.gateway_health_timeout_ms %r is not an integer; using the default %d ms",
                cron_cfg.get("gateway_health_timeout_ms"), DEFAULT_GATEWAY_HEALTH_TIMEOUT_MS)
    if not (_MIN_TIMEOUT_MS <= timeout_ms <= _MAX_TIMEOUT_MS):
        logger.warning(
            "cron.gateway_health_timeout_ms %d out of range [%d, %d]; using the default %d ms",
            timeout_ms, _MIN_TIMEOUT_MS, _MAX_TIMEOUT_MS, DEFAULT_GATEWAY_HEALTH_TIMEOUT_MS)
        timeout_ms = DEFAULT_GATEWAY_HEALTH_TIMEOUT_MS

    threshold = cron_cfg.get("gateway_health_skip_threshold", DEFAULT_GATEWAY_HEALTH_SKIP_THRESHOLD)
    if isinstance(threshold, bool) or not isinstance(threshold, int):
        try:
            threshold = int(str(threshold).strip())
        except (TypeError, ValueError):
            threshold = DEFAULT_GATEWAY_HEALTH_SKIP_THRESHOLD
            logger.warning(
                "cron.gateway_health_skip_threshold %r is not an integer; using the default %d",
                cron_cfg.get("gateway_health_skip_threshold"), DEFAULT_GATEWAY_HEALTH_SKIP_THRESHOLD)
    if threshold < 1:
        logger.warning(
            "cron.gateway_health_skip_threshold %d must be >= 1; using the default %d",
            threshold, DEFAULT_GATEWAY_HEALTH_SKIP_THRESHOLD)
        threshold = DEFAULT_GATEWAY_HEALTH_SKIP_THRESHOLD

    return {"enabled": enabled, "timeout_ms": timeout_ms, "skip_threshold": threshold}


def _degraded_detail(state: str, observed) -> str:
    reason = observed.reason_code if observed is not None and observed.reason_code else ""
    reason = f" ({reason})" if reason else ""
    return (
        f"the gateway is {state}{reason}, so agent jobs cannot fire; they run at the next tick "
        "once it is ready. Check it with `hermes gateway status`."
    )


def probe_gateway(home: Path, timeout_ms: int = DEFAULT_GATEWAY_HEALTH_TIMEOUT_MS) -> GateVerdict:
    """Answer one question per tick: what is the gateway's verdict for *home* right now?

    Total wall-clock budget is *timeout_ms*: discovery gets the first slice (<=100 ms), the HTTP
    ping gets what remains. Never raises.
    """
    deadline = time.monotonic() + timeout_ms / 1000.0
    slice_seconds = min(_DISCOVERY_SLICE_SECONDS, timeout_ms / 1000.0)
    discovery_timeout = max(0.0, min(slice_seconds, deadline - time.monotonic()))

    try:
        from hermes_cli.gateway_runtime import discover_gateway_endpoint

        if discovery_timeout <= 0:
            return GateVerdict("unreachable", "gateway_probe_timeout", "probe timed out before discovery")
        observed = discover_gateway_endpoint(home, timeout=discovery_timeout)
    except Exception as exc:
        logger.debug("Gateway health discovery failed for %s", home, exc_info=True)
        return GateVerdict("unreachable", "gateway_unreachable", f"discovery failed: {_bounded(exc, 200)}")

    if observed is None:
        return GateVerdict("unreachable", "gateway_unreachable_absent", "no gateway endpoint observed")

    if observed.state == "absent":
        return GateVerdict("unreachable", "gateway_unreachable_absent", GATEWAY_NOT_RUNNING_HINT)
    if observed.state != "ready":
        reason = f"gateway_{observed.state}"
        return GateVerdict("degraded", reason, _degraded_detail(observed.state, observed), state=observed.state)

    endpoint = getattr(observed, "endpoint", None)
    api_origin = getattr(endpoint, "api_origin", None)
    if not isinstance(api_origin, str) or not api_origin.strip():
        return GateVerdict("unreachable", "gateway_origin_missing", "ready discovery carries no api_origin")
    parsed = _parse_health_url(api_origin)
    if parsed is None:
        return GateVerdict("unreachable", "gateway_origin_missing", "unparseable api_origin")

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return GateVerdict("unreachable", "gateway_probe_timeout", "probe timed out before the ping")

    return _ping_http(parsed, remaining)


def _parse_health_url(api_origin: str):
    """Return the full ``/health`` URL, or None when the origin is not an unparseable http(s) URL."""
    from urllib.parse import urlsplit

    try:
        split = urlsplit(api_origin.strip())
    except (ValueError, AttributeError):
        return None
    if split.scheme not in ("http", "https") or not split.netloc:
        return None
    return split.geturl().rstrip("/") + "/health"


def _ping_http(url: str, remaining_seconds: float) -> GateVerdict:
    import urllib.request
    import urllib.error

    try:
        with urllib.request.urlopen(url, timeout=remaining_seconds) as resp:
            if resp.status != 200:
                return GateVerdict("unreachable", "gateway_non_2xx", f"health returned HTTP {resp.status}")
            body = resp.read(200_000)
    except Exception as exc:
        logger.debug("Gateway health ping failed for %s", url, exc_info=True)
        reason = "gateway_unreachable"
        name = type(exc).__name__
        if name in ("HTTPError", "URLError") or "timeout" in str(exc).lower():
            reason = "gateway_probe_timeout" if "timeout" in str(exc).lower() else "gateway_unreachable"
        detail = f"health ping failed: {_bounded(exc, 200)}"
        if isinstance(exc, urllib.error.HTTPError):
            reason = "gateway_non_2xx"
            detail = f"health returned HTTP {exc.code}"
        return GateVerdict("unreachable", reason, detail)

    try:
        data = json.loads(body.decode("utf-8", errors="replace"))
    except (UnicodeDecodeError, ValueError):
        return GateVerdict("unreachable", "gateway_non_json", "health body is not JSON")
    if not isinstance(data, dict):
        return GateVerdict("unreachable", "gateway_non_json", "health body is not a JSON object")

    status = data.get("status")
    if not isinstance(status, str):
        return GateVerdict("degraded", "gateway_status_missing", "health body has no string status field")
    if status.strip().casefold() == "ok":
        return GateVerdict("healthy", "ok", "gateway reported ok")
    return GateVerdict("degraded", "gateway_status_not_ok", f"gateway reported status {status!r}")


def _state_path(cron_dir: Path) -> Path:
    return cron_dir / "gateway_gate_state.json"


def _fresh_state(home) -> dict:
    return {
        "home": str(home) if home is not None else "",
        "consecutive_skip_ticks": 0,
        "alert_open": False,
        "opened_at": None,
        "last_skip_at": None,
        "last_verdict": "unknown",
        "last_reason": "",
        "skipped_job_ids": [],
        "last_episode": None,
    }


def _read_state(cron_dir: Path, home) -> dict:
    state = _fresh_state(home)
    try:
        raw = _state_path(cron_dir).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return state  # a missing file is a fresh home; not a warning
    except OSError:
        logger.warning("Gateway health gate state unreadable (%s); starting fresh", _state_path(cron_dir), exc_info=True)
        return state
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            for key in state:
                if key in data:
                    state[key] = data[key]
    except (TypeError, ValueError):
        logger.warning("Gateway health gate state unreadable (%s); starting fresh", _state_path(cron_dir))
    if not isinstance(state.get("consecutive_skip_ticks"), int) or state["consecutive_skip_ticks"] < 0:
        state["consecutive_skip_ticks"] = 0
    state["alert_open"] = bool(state.get("alert_open"))
    if not isinstance(state.get("skipped_job_ids"), list):
        state["skipped_job_ids"] = []
    state["skipped_job_ids"] = [str(j) for j in state["skipped_job_ids"]][:_MAX_PERSISTED_JOB_IDS]
    episode = state.get("last_episode")
    if not isinstance(episode, dict) or not isinstance(episode.get("skip_ticks"), int):
        state["last_episode"] = None
    else:
        episode_ids = episode.get("job_ids")
        if not isinstance(episode_ids, list):
            episode_ids = []
        state["last_episode"] = {
            "skip_ticks": episode["skip_ticks"],
            "job_ids": [str(j) for j in episode_ids][:_MAX_PERSISTED_JOB_IDS],
            "recovered_at": str(episode.get("recovered_at") or ""),
        }
    return state


def _write_state(cron_dir: Path, home, state: dict) -> bool:
    try:
        cron_dir.mkdir(parents=True, exist_ok=True)
        tmp = _state_path(cron_dir).with_name(f".{_state_path(cron_dir).name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, _state_path(cron_dir))
        return True
    except OSError as exc:
        logger.warning("Gateway health gate state write failed (%s); continuing without it: %s",
                       _state_path(cron_dir), _bounded(exc, 200))
        return False


def read_gate_alert_state(cron_dir: Path) -> dict:
    """Read the durable per-home gate state without taking the jobs lock — a read-only, best-effort
    snapshot for the gateway-side consolidated-alert watcher. Never raises; missing/corrupt file ->
    fresh defaults (a fresh home is never an error)."""
    try:
        state = _read_state(Path(cron_dir), None)
    except Exception:
        logger.debug("Gateway health gate alert state unreadable (%s); treating as fresh", cron_dir, exc_info=True)
        state = _fresh_state(None)
    return state


def per_job_notifications_suppressed(cron_dir: Path) -> bool:
    """Whether per-job skip notifications are suppressed for this store right now.

    The single durable suppression flag: while it is true, no per-job skip notification may be
    emitted (the consolidated alert owns the outage). Any future opt-in per-job skip notification
    must check this before sending."""
    return bool(read_gate_alert_state(cron_dir).get("alert_open"))


def _stamp_skipped_jobs(ids, detail) -> list:
    """Stamp each held-back agent job's ``last_fire_error`` and drop the dispatch marks the due
    scan just wrote. Never raises — a stamping failure must not hold the tick hostage."""
    from cron.jobs import _hermes_now, _jobs_lock, load_jobs, save_jobs

    ids = set(ids)
    with _jobs_lock():
        jobs = load_jobs()
        stamped = []
        for job in jobs:
            if job["id"] not in ids:
                continue
            job["last_fire_error"] = {
                "at": _hermes_now().isoformat(),
                "reason": "gateway_unavailable",
                "detail": _bounded(detail),
            }
            job.pop("pending_slot", None)
            if job.get("run_claim") is not None:
                job["run_claim"] = None
            stamped.append(job["id"])
        save_jobs(jobs)
        return stamped


def _clear_stale_stamps() -> int:
    """Clear this gate's ``gateway_unavailable`` stamps on the next healthy tick (a fresh healthy
    tick is a fresh run; the stamp described a skipped fire, not a failure). Other reasons are
    left untouched."""
    from cron.jobs import _jobs_lock, load_jobs, save_jobs

    cleared = 0
    with _jobs_lock():
        jobs = load_jobs()
        for job in jobs:
            stamp = job.get("last_fire_error")
            if isinstance(stamp, dict) and stamp.get("reason") == "gateway_unavailable":
                job.pop("last_fire_error", None)
                cleared += 1
        if cleared:
            save_jobs(jobs)
    return cleared


def filter_due_jobs(due_jobs: list) -> list:
    """Hold back the agent jobs a headless tick must not dispatch right now.

    Returns the jobs the tick may dispatch: every ``no_agent`` job plus, when the verdict is
    healthy, every agent job. Never raises — any failure maps to ``unreachable`` (skip).
    """
    from hermes_constants import get_hermes_home

    try:
        home = get_hermes_home().resolve()
    except Exception:
        logger.warning("Gateway health gate: could not resolve the home; skipping agent jobs", exc_info=True)
        agent_jobs = [job for job in due_jobs if not job.get("no_agent")]
        return [job for job in due_jobs if job.get("no_agent")]

    try:
        agent_jobs = [job for job in due_jobs if not job.get("no_agent")]
        if not agent_jobs:
            return list(due_jobs)

        from hermes_cli.config import load_config

        cfg = {}
        try:
            cfg = load_config() or {}
        except Exception:
            logger.warning("Gateway health gate: config load failed; using defaults", exc_info=True)
        gate = load_gate_config(cfg)
        if not gate["enabled"]:
            return list(due_jobs)

        if os.environ.get("HERMES_TUI_GATEWAY_URL", "").strip():
            # Explicit remote gateway: connect_gateway never spawns for it — no refusal.
            return list(due_jobs)

        verdict = probe_gateway(home, gate["timeout_ms"])

        from cron.jobs import _current_cron_store, _jobs_lock

        cron_dir = _current_cron_store().cron_dir
        with _jobs_lock():
            state = _read_state(cron_dir, home)
            now_iso = _now_iso()
            state["last_verdict"] = verdict.status
            state["last_reason"] = _bounded(verdict.reason_code, 200)
            state["last_skip_at"] = now_iso
            opened_new = False

            if verdict.status == "healthy":
                was_open = bool(state.get("alert_open"))
                consecutive_skips = int(state.get("consecutive_skip_ticks") or 0)
                episode_ids = list(state.get("skipped_job_ids") or [])[:_MAX_PERSISTED_JOB_IDS]
                resumed = [str(job["id"]) for job in agent_jobs]
                state["consecutive_skip_ticks"] = 0
                state["alert_open"] = False
                state["opened_at"] = None
                state["skipped_job_ids"] = []
                if was_open:
                    # Persist the episode so a gateway-side watcher (or any later reader of the
                    # state file) can close the alert with accurate numbers. The job ids are the
                    # accumulated episode set, not the current tick's resumed jobs.
                    state["last_episode"] = {
                        "skip_ticks": consecutive_skips,
                        "job_ids": episode_ids,
                        "recovered_at": now_iso,
                    }
                _write_state(cron_dir, home, state)
                cleared = _clear_stale_stamps()
                if was_open:
                    logger.info(
                        "Gateway health gate: recovered — gateway healthy again after %d consecutive "
                        "skipped tick(s); %d job(s) resumed", consecutive_skips, len(resumed))
                elif cleared:
                    logger.debug("Gateway health gate: cleared %d stale gateway_unavailable stamp(s)", cleared)
                return list(due_jobs)

            # degraded / unreachable: one skip per tick, not per job.
            state["consecutive_skip_ticks"] = int(state.get("consecutive_skip_ticks") or 0) + 1
            skipped_ids = [str(job["id"]) for job in agent_jobs]

            if state["consecutive_skip_ticks"] >= gate["skip_threshold"] and not state.get("alert_open"):
                state["alert_open"] = True
                state["opened_at"] = now_iso
                opened_new = True
            # Accumulate the episode's skipped job ids (bounded): the consolidated alert and the
            # eventual recovered notice must reflect the whole outage, not just the opening tick.
            merged_ids = list(dict.fromkeys([*(state.get("skipped_job_ids") or []), *skipped_ids]))
            state["skipped_job_ids"] = merged_ids[:_MAX_PERSISTED_JOB_IDS]
            _write_state(cron_dir, home, state)  # persisted before the alert is emitted

            # Per-job skip markers: only while notifications are not suppressed. Once the
            # consolidated alert owns the outage, this suppresses the per-job lines — the single
            # consolidated alert (below) is the only per-outage output.
            notifications_suppressed = bool(state.get("alert_open"))

            detail = f"Skipped: {verdict.detail}"
            stamped = _stamp_skipped_jobs(skipped_ids, detail)
            logger.warning(
                "Cron tick for %s skipped %d agent job(s) (%s): %s",
                home, len(stamped), ", ".join(stamped), verdict.detail)
            if not notifications_suppressed:
                for job_id in stamped:
                    logger.info(
                        "Gateway health gate: held back agent job %s (%s)", job_id, _bounded(verdict.reason_code, 200))

            if opened_new:
                logger.warning(
                    "Gateway health gate: consolidated alert after %d consecutive skipped tick(s) — "
                    "gateway %s (%s); skipped job(s): %s. Check with `hermes gateway status`; restart with "
                    "`hermes gateway start`.",
                    state["consecutive_skip_ticks"], verdict.status, _bounded(verdict.reason_code, 200),
                    ", ".join(str(j) for j in state["skipped_job_ids"])[:500])

            return [job for job in due_jobs if job.get("no_agent")]
    except Exception:
        logger.warning("Gateway health gate raised; failing open to the existing refuse posture", exc_info=True)
        # A bug inside the gate must not dispatch agent jobs; fall back to skipping agent jobs with
        # the same conservative stamping the legacy gate did.
        try:
            agent_jobs = [job for job in due_jobs if not job.get("no_agent")]
            ids = [str(job["id"]) for job in agent_jobs]
            if ids:
                _stamp_skipped_jobs(ids, "Skipped: gateway health gate failed; not dispatching")
                logger.warning("Cron tick skipped %d agent job(s) (%s): gateway health gate failed",
                               len(ids), ", ".join(ids))
        except Exception:
            logger.warning("Gateway health gate: emergency stamping failed", exc_info=True)
        return [job for job in due_jobs if job.get("no_agent")]
