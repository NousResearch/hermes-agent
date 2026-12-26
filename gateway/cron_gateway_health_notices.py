"""Home-channel notices for the pre-flight gateway health gate.

The gate (``cron/gateway_health_gate.py``) runs in headless ticks — ``hermes cron tick``, system
crontab, an external worker — outside this process, and its durable per-home record lives in
``<cron>/gateway_gate_state.json``. There is no in-process event to hook the store-health way, so
this module is the gateway-side half of the notice path: it polls that file for every served
home and posts, through the same home-channel path (``present_notification`` +
``_send_home_channel_message``) and the same warning opt-out as the store-health notices:

- ONE consolidated alert per outage episode when ``alert_open`` flips to true, and
- ONE recovered notice per recovered episode when ``alert_open`` flips back to false, deferred by
  a short stability window so a flap does not post a notice pair.

It is installed once at boot (next to ``install_cron_store_notices``) and never raises out of the
loop; every send is best-effort (logged and swallowed, like the store-health notices).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_POLL_SECONDS = 30.0
# Stability window before the recovered notice posts: the episode must stay closed this long, so
# a flap (open -> closed -> open) posts one alert and no notice pair.
_RECOVERY_WINDOW_SECONDS = 30.0


def _alert_message(state: dict) -> str:
    from agent.i18n import t

    ids = state.get("skipped_job_ids")
    ids = ids if isinstance(ids, list) else []
    reason = str(state.get("last_reason") or "unknown").strip()
    verdict = str(state.get("last_verdict") or "unavailable")
    return t(
        "gateway.gateway_health.alert",
        verdict=verdict,
        reason=reason,
        ticks=int(state.get("consecutive_skip_ticks") or 0),
        jobs=", ".join(str(j) for j in ids)[:500],
    )


def _recovered_message(state: dict) -> str:
    from agent.i18n import t

    episode = state.get("last_episode")
    if isinstance(episode, dict) and isinstance(episode.get("skip_ticks"), int):
        raw_ids = episode.get("job_ids")
        ids = raw_ids if isinstance(raw_ids, list) else []
        return t(
            "gateway.gateway_health.recovered",
            ticks=episode["skip_ticks"],
            jobs=len(ids),
        )
    return t("gateway.gateway_health.recovered_plain")


def install_gateway_health_notices(runner, loop: asyncio.AbstractEventLoop):
    """Poll served homes' gate state files on the gateway loop and post one consolidated alert per
    outage episode plus one recovered notice per recovered episode."""
    from hermes_constants import get_routing_process_hermes_home
    from cron.gateway_health_gate import read_gate_alert_state

    announced: set = set()  # home keys with an open episode announced this boot
    pending: dict = {}  # home key -> its deferred recovered notice
    sending: dict = {}  # home key -> asyncio.Lock (serializes its notices)

    def served_home_dirs():
        """``(profile, home_dir)`` for the launch home and every served secondary profile."""
        served = getattr(runner, "_served_profile_homes", None) or {}
        out = []
        try:
            launch = Path(get_routing_process_hermes_home()).resolve()
        except (OSError, RuntimeError, ValueError):
            launch = None
        if launch is not None:
            out.append((None, launch))
        for profile, home in served.items():
            try:
                out.append((profile, Path(home).resolve()))
            except (OSError, RuntimeError, ValueError):
                continue
        return out

    def home_key(home_dir: Path) -> str:
        return os.path.realpath(str(home_dir))

    async def send_to_home(home_dir: Path, state: dict, kind: str, failure_fmt: str) -> None:
        from gateway.run import _async_profile_runtime_scope
        from gateway.warning_notifications import present_notification

        key = home_key(home_dir)
        served_homes = getattr(runner, "_served_profile_homes", None) or {}
        for profile, platform, _cfg, home, transport in list(runner._served_home_channel_transports()):
            served_home = served_homes.get(profile) if profile is not None else None
            raw_own = served_home if served_home else get_routing_process_hermes_home()
            if await asyncio.to_thread(os.path.realpath, str(raw_own)) != key:
                continue
            scope = _async_profile_runtime_scope(Path(served_home)) if served_home else contextlib.nullcontext()
            async with scope:
                # Build the message inside the owning profile's scope: its display.language.
                message = (
                    _alert_message(state) if kind == "alert" else _recovered_message(state)
                )
                await present_notification(
                    lambda: runner._send_home_channel_message(
                        platform, home, transport, message, failure_fmt),
                    platform=platform)

    async def dispatch_alert(home_dir: Path, state: dict) -> None:
        async with sending.setdefault(home_key(home_dir), asyncio.Lock()):
            await send_to_home(
                home_dir, state, "alert",
                "Gateway health gate: consolidated alert failed for %s:%s: %s")

    async def dispatch_recovered(home_dir: Path, state: dict) -> None:
        async with sending.setdefault(home_key(home_dir), asyncio.Lock()):
            await send_to_home(
                home_dir, state, "recovered",
                "Gateway health gate: recovered notice failed for %s:%s: %s")

    def on_transition(home_dir: Path) -> None:
        key = home_key(home_dir)
        try:
            state = read_gate_alert_state(home_dir / "cron")
        except Exception:
            logger.debug("Gateway health gate notice state read failed for %s", home_dir, exc_info=True)
            state = {}
        if state.get("alert_open") and key not in announced:
            announced.add(key)
            if (handle := pending.pop(key, None)) is not None:
                handle.cancel()
            task = loop.create_task(dispatch_alert(home_dir, state))
            task.add_done_callback(lambda done: _log_failure(done, "alert", key))
        elif state.get("alert_open") and key in announced:
            # Episode re-opened while a recovery was pending: cancel it so it cannot
            # post over an open outage.
            if (handle := pending.pop(key, None)) is not None:
                handle.cancel()
        elif not state.get("alert_open") and key in announced:
            if key not in pending:
                pending[key] = loop.call_later(
                    _RECOVERY_WINDOW_SECONDS, _send_recovered, home_dir, key)

    def _send_recovered(home_dir: Path, key: str) -> None:
        pending.pop(key, None)
        try:
            state = read_gate_alert_state(home_dir / "cron")
        except Exception:
            logger.debug("Gateway health gate recovery state read failed for %s", home_dir, exc_info=True)
            return
        if state.get("alert_open"):
            return  # the episode is back open: no recovered notice
        if key not in announced:
            return
        announced.discard(key)
        task = loop.create_task(dispatch_recovered(home_dir, state))
        task.add_done_callback(lambda done: _log_failure(done, "recovered", key))

    def _log_failure(done, event: str, key: str) -> None:
        try:
            done.result()
        except asyncio.CancelledError:
            return
        except Exception:
            logger.warning("Gateway health gate %s notice for %s failed", event, key, exc_info=True)

    async def poll() -> None:
        while True:
            await asyncio.sleep(_POLL_SECONDS)
            try:
                for _profile, home_dir in served_home_dirs():
                    on_transition(home_dir)
            except Exception:
                logger.debug("Gateway health gate notice poll failed", exc_info=True)

    # Boot replay, then the periodic poll: an episode open before this process booted is announced
    # once, right here. The task handle rides the runner so tests (and a shutdown) can stop it.
    for _profile, home_dir in served_home_dirs():
        on_transition(home_dir)
    try:
        runner._gateway_health_watch_task = loop.create_task(poll())
    except Exception:
        logger.debug("Gateway health gate notice poll could not start", exc_info=True)
