"""Fallback Server Sticky Session (FSSS) — machine-global stickiness for the fallback chain.

Policy (opt-in via ``fallback.sticky_session.*`` in config.yaml, default OFF): when the primary
provider is unreachable across ``trigger_failures`` consecutive prompt attempts — availability-
class failures only (timeout / overloaded / server error, the transient-transport family) — the
fallback entry that served the failure becomes the primary route for ``duration_hours``. While
the window is open, ``restore_primary_runtime`` is gated and turn-start pre-binds the sticky
route, so no prompt wastes an attempt on the dead primary. When the window expires, routing
reverts to primary-first and the failure counter resets for a fresh cycle.

State lives in ``<hermes_home>/fsss_state.json``:

- Wall-clock ``time.time()`` stamps only — the process-local ``deadline_clock()`` must never be
  persisted (its epoch is unspecified and dies with the process).
- Atomic writes (tmp + ``os.replace``); readers never see a torn file.
- Concurrency is best-effort by design: two sessions failing simultaneously can lose one
  increment (arming is delayed by at most one failure). A stricter lock would add a failure
  path to the turn for no measurable gain.

Every public entry point fails open: an FSSS problem is logged at debug and never breaks a
turn. The state file is advisory — deleting it resets the feature to a clean slate.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

STATE_VERSION = 1
STATE_FILENAME = "fsss_state.json"

# Availability-class failures: the provider is expected back (same family as
# ``agent.error_classifier.TRANSIENT_REASONS``: connection refused / DNS / timeout classify as
# ``timeout``, 503/529 as ``overloaded``, 500/502 as ``server_error``). Auth, billing, policy
# and format refusals are per-request verdicts, not server-outage signal: they never count
# toward arming.
_AVAILABILITY_REASONS: frozenset | None = None


def _availability_reasons() -> frozenset:
    global _AVAILABILITY_REASONS
    if _AVAILABILITY_REASONS is None:
        from agent.error_classifier import FailoverReason

        _AVAILABILITY_REASONS = frozenset(
            {FailoverReason.timeout, FailoverReason.overloaded, FailoverReason.server_error}
        )
    return _AVAILABILITY_REASONS


def is_availability_reason(reason: Any) -> bool:
    """True when *reason* is an availability-class FailoverReason (server unreachable/overloaded)."""
    return reason is not None and reason in _availability_reasons()


@dataclass(frozen=True)
class FsssConfig:
    """One read of ``fallback.sticky_session`` from the merged config."""

    enabled: bool = False
    trigger_failures: int = 3
    duration_hours: float = 12.0


def load_fsss_config() -> FsssConfig:
    """Read the FSSS section; fail open to disabled on any config problem."""
    try:
        from hermes_cli.config import load_config
        from hermes_cli.config_schema import StickySessionSection

        section = StickySessionSection.from_config(load_config())
        return FsssConfig(
            enabled=bool(section.enabled),
            trigger_failures=max(1, int(section.trigger_failures)),
            duration_hours=float(section.duration_hours),
        )
    except Exception:
        logger.debug("fsss config read failed; treating as disabled", exc_info=True)
        return FsssConfig()


def _state_path() -> Path:
    from hermes_constants import get_hermes_home

    return Path(get_hermes_home()) / STATE_FILENAME


def _read_state() -> dict[str, Any]:
    """The persisted state dict; empty (and never raising) when missing or corrupt."""
    try:
        raw = _state_path().read_text(encoding="utf-8-sig")
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
        logger.debug("fsss state file is not a mapping; treating as empty")
    except FileNotFoundError:
        pass
    except Exception:
        logger.debug("fsss state unreadable; treating as empty", exc_info=True)
    return {}


def _write_state(state: dict[str, Any]) -> None:
    """Atomic best-effort write: pid-suffixed tmp + ``os.replace``."""
    path = _state_path()
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:  # health: allow BLE001 -- fail-open state write; failure logged
        logger.debug("fsss state write failed", exc_info=True)
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def _route_of(entry: Optional[dict[str, Any]]) -> Optional[dict[str, str]]:
    """The identity triple of a fallback-chain entry, for persistence and chain re-matching."""
    if not isinstance(entry, dict):
        return None
    provider = str(entry.get("provider") or "").strip().lower()
    model = str(entry.get("model") or "").strip()
    if not provider and not model:
        return None
    route = {"provider": provider, "model": model}
    base_url = str(entry.get("base_url") or "").strip().rstrip("/")
    if base_url:
        route["base_url"] = base_url
    return route


def sticky_route() -> Optional[dict[str, str]]:
    """The persisted sticky route (or None). Raw read — no expiry side effects."""
    route = _read_state().get("sticky_route")
    return route if isinstance(route, dict) and route else None


def find_chain_entry(chain: Any, route: Optional[dict[str, str]]) -> Optional[dict[str, Any]]:
    """The agent's ``_fallback_chain`` entry matching a persisted sticky *route* (or None).

    Field-exact on provider (case-insensitive), model and base_url (trailing-slash-normalized):
    the chain holds the same raw dicts the route was captured from. A None result means the
    config changed under an open window — the caller treats stickiness as void.
    """
    if not route:
        return None
    provider = str(route.get("provider") or "").strip().lower()
    model = str(route.get("model") or "").strip()
    base_url = str(route.get("base_url") or "").strip().rstrip("/")
    for entry in chain or []:
        if not isinstance(entry, dict):
            continue
        if (
            str(entry.get("provider") or "").strip().lower() == provider
            and str(entry.get("model") or "").strip() == model
            and str(entry.get("base_url") or "").strip().rstrip("/") == base_url
        ):
            return entry
    return None


def is_active(now: Optional[float] = None) -> bool:
    """True while an enabled sticky window is open. Lazily expires a due window.

    A disabled feature never holds routing: turning FSSS off clears a stored window so a later
    re-enable starts clean instead of resurrecting a stale deadline.
    """
    now = time.time() if now is None else now
    state = _read_state()
    until = _as_float(state.get("sticky_until"))
    if until <= 0:
        return False
    if not load_fsss_config().enabled:
        if now >= until:
            return False
        _clear_window(state, now, reason="disabled")
        return False
    if now < until:
        return True
    _clear_window(state, now, reason="expired")
    return False


def remaining_seconds(now: Optional[float] = None) -> float:
    """Seconds left in an open window (0 when none)."""
    now = time.time() if now is None else now
    state = _read_state()
    until = _as_float(state.get("sticky_until"))
    if until <= now or not load_fsss_config().enabled:
        return 0.0
    return until - now


def record_availability_failure(
    entry: Optional[dict[str, Any]], *, now: Optional[float] = None
) -> dict[str, Any]:
    """Count one consecutive primary availability failure; arm the window at the threshold.

    *entry* is the fallback-chain dict that is taking over the turn. Returns an event dict for
    the caller's notice: ``{"counted", "armed", "count", "trigger", "duration_hours",
    "sticky_route", "sticky_until"}``. Inert (``counted=False``) while the feature is off.
    """
    now = time.time() if now is None else now
    cfg = load_fsss_config()
    event: dict[str, Any] = {
        "counted": False, "armed": False, "count": 0,
        "trigger": cfg.trigger_failures, "duration_hours": cfg.duration_hours,
        "sticky_route": None, "sticky_until": 0.0, "window_open": False,
    }
    if not cfg.enabled:
        return event
    state = _read_state()
    count = int(_as_float(state.get("consecutive_failures"))) + 1
    event["counted"] = True
    event["count"] = count
    state["consecutive_failures"] = count
    state["last_failure_at"] = now
    if _as_float(state.get("sticky_until")) > now:
        # A window from an earlier streak is already open: count for display, never extend it.
        event["window_open"] = True
        _write_state(state)
        return event
    if count >= cfg.trigger_failures:
        route = _route_of(entry)
        state["sticky_until"] = now + cfg.duration_hours * 3600.0
        state["armed_at"] = now
        state["trigger_at_arm"] = cfg.trigger_failures
        state["duration_hours_at_arm"] = cfg.duration_hours
        if route is not None:
            state["sticky_route"] = route
        event["armed"] = True
        event["sticky_route"] = state.get("sticky_route")
        event["sticky_until"] = state["sticky_until"]
    _write_state(state)
    return event


def record_primary_success(*, now: Optional[float] = None) -> bool:
    """A turn ran on the primary route without activating fallback: the streak is broken.

    No-op while a window is open (the counter freezes until expiry) and when the counter is
    already zero — the per-turn call site stays a cheap stat on the unused path.
    """
    now = time.time() if now is None else now
    state = _read_state()
    count = int(_as_float(state.get("consecutive_failures")))
    if count <= 0:
        return False
    if _as_float(state.get("sticky_until")) > now:
        return False  # frozen during an open window
    state["consecutive_failures"] = 0
    state["last_success_at"] = now
    _write_state(state)
    return True


def deactivate(*, reason: str = "manual", now: Optional[float] = None) -> None:
    """Clear window + counter (``hermes fallback sticky deactivate``, webapp button, manual
    ``/model`` switch — explicit user intent always wins over an armed window)."""
    now = time.time() if now is None else now
    state = _read_state()
    state["consecutive_failures"] = 0
    state["deactivated_at"] = now
    state["deactivated_reason"] = reason
    _clear_window(state, now, reason="manual", keep_meta=True)
    _write_state(state)


def _clear_window(state: dict[str, Any], now: float, *, reason: str, keep_meta: bool = False) -> None:
    """Reset the window stamps (and the counter — expiry starts a fresh streak)."""
    state["sticky_until"] = 0.0
    state.pop("sticky_route", None)
    state.pop("armed_at", None)
    if not keep_meta:
        state["consecutive_failures"] = 0
    state[f"{reason}_at"] = now
    if reason != "manual":
        state["last_cycle_end_reason"] = reason
    _write_state(state)


def _as_float(value: Any) -> float:
    try:
        result = float(value or 0)
    except (TypeError, ValueError):
        return 0.0
    return result if result == result and result not in (float("inf"), float("-inf")) else 0.0


def status(now: Optional[float] = None) -> dict[str, Any]:
    """Everything the CLI / webapp / status surfaces need, in one JSON-safe dict."""
    now = time.time() if now is None else now
    cfg = load_fsss_config()
    state = _read_state()
    until = _as_float(state.get("sticky_until"))
    active = bool(cfg.enabled and until > now)
    return {
        "enabled": cfg.enabled,
        "trigger_failures": cfg.trigger_failures,
        "duration_hours": cfg.duration_hours,
        "active": active,
        "consecutive_failures": int(_as_float(state.get("consecutive_failures"))),
        "sticky_until": until,
        "remaining_seconds": max(0.0, until - now) if active else 0.0,
        "armed_at": state.get("armed_at"),
        "sticky_route": state.get("sticky_route"),
        "last_failure_at": state.get("last_failure_at"),
        "last_success_at": state.get("last_success_at"),
        "state_file": str(_state_path()),
    }


def format_remaining(seconds: float) -> str:
    """Human countdown for notices and the webapp badge ("5h 23m", "48m", "50s")."""
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"