"""Scale-to-zero idle detection + dormant-quiesce for the gateway.

Owns the *decision* to go idle, drives the relay transport's ``go_dormant()``, then SUSPENDS the
machine via the local Fly Machines API socket; wake stays platform-side (autostart on wakeUrl).
Self-suspend because Fly Proxy only sees INBOUND proxied connections: it would suspend mid-turn or
before ``go_dormant()`` flipped the relay destination (buffered-event black hole). Enable is gated
SOLELY by the NAS "Labs" toggle env stamp (not config); the idle timeout IS config.yaml. Quiesce
uses ``go_dormant()`` (never disconnect/drain); ``mark_resume_pending`` is NOT called: suspend
preserves RAM."""

from __future__ import annotations

import json
import logging
import math
import os
import random
import socket
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

SCALE_TO_ZERO_ENV = "HERMES_SCALE_TO_ZERO"  # stamped by NAS when the Labs toggle is on
FLY_APP_NAME_ENV = "FLY_APP_NAME"  # Fly-injected identity; both needed for self_suspend_available()
FLY_MACHINE_ID_ENV = "FLY_MACHINE_ID"
# Local flaps (Fly Machines API) socket; POST .../suspend freezes THIS machine.
FLY_API_SOCKET = "/.fly/api"

# NAS-brokered suspend, stamped where the guest cannot suspend itself. Carries
# its own signed credential in the query string, like GATEWAY_RELAY_WAKE_URL.
SLEEP_URL_ENV = "GATEWAY_RELAY_SLEEP_URL"

_malformed_sleep_url_logged = False
# Profile homes whose config kept their store from opening, warned about once until it opens again.
_unopenable_store_warned: set[str] = set()

# Short is safe: real work always blocks the suspend, resume is sub-second; longer bills idle RAM.
DEFAULT_IDLE_TIMEOUT_MINUTES = 2
_TRUTHY = {"1", "true", "yes", "on"}
# Dashboard-client liveness marker, touched by every /api/ws client socket on each
# connect and inbound frame. Folded into the inbound clock so an open client holds the box awake —
# otherwise it suspends under the client, whose reconnect re-pokes the wake URL and the instance
# flaps every ~60s. Deliberately NO staleness cutoff: is_idle decides whether the mtime is recent.
DASHBOARD_CLIENT_HEARTBEAT_REL = os.path.join("state", "dashboard_clients.heartbeat")


def _env_str(env: Optional[dict], key: str) -> str:
    return str((os.environ if env is None else env).get(key, "")).strip()


def scale_to_zero_enabled(environ: Optional[dict] = None) -> bool:
    """Whether the Labs toggle stamp is set. Absent/blank/falsey -> disabled."""
    return _env_str(environ, SCALE_TO_ZERO_ENV).lower() in _TRUTHY


def parse_idle_timeout_seconds(cfg_value: Any,
                               default_minutes: int = DEFAULT_IDLE_TIMEOUT_MINUTES) -> float:
    """Coerce ``scale_to_zero.idle_timeout_minutes`` to seconds. Non-numeric / non-positive /
    non-finite (including minutes overflowing when scaled) degrades to the default (never <= 0:
    instant dormancy; never NaN/inf: silently never idle)."""
    try:
        seconds = float(cfg_value) * 60.0
    except (TypeError, ValueError, OverflowError):  # OverflowError: YAML int too big for float
        seconds = 0.0
    return seconds if 0 < seconds < math.inf else float(default_minutes) * 60.0


def messaging_is_relay_only_or_absent(platforms: Iterable[Any]) -> bool:
    """True iff the only connected platform is RELAY, or there is none. A directly-connected
    platform holds a live socket and cannot scale to zero. Compared by ``.value``/name so this
    module stays enum-import-free."""
    names = {str(getattr(p, "value", p)).strip().lower() for p in platforms}
    names.discard("relay")
    return not names


def should_arm(*, enabled: bool, relay_only_or_absent: bool, wake_url: Optional[str]) -> bool:
    """Arm only if ALL hold: flag on, relay-only/absent messaging, wakeUrl registered
    (a suspended instance with no wake target is a black hole). Otherwise the watcher
    never starts, so a non-opted instance behaves exactly as before."""
    return bool(enabled) and bool(relay_only_or_absent) and bool(wake_url)


def is_idle(*, active_work_count: int, seconds_since_last_inbound: float,
            idle_timeout_seconds: float, has_live_background_work: bool) -> bool:
    """Pure idle predicate: no active work, no inbound within the window, no live background work.
    ``active_work_count`` includes agent turns, session runtime work, cron and API runs. Passing only
    ``len(_running_agents)`` reopens the mid-cron-job suspend hole. Callers that cannot read a
    work source must fail AWAKE (pass a positive sentinel), never fail to 0."""
    return (active_work_count <= 0 and not has_live_background_work
            and seconds_since_last_inbound >= idle_timeout_seconds)


def _delegation_owner_may_be_live(pid, started) -> bool:
    from gateway.status import _pid_exists, get_process_start_time, start_time_fingerprints_match

    # Legacy records may lack an identity. Uncertainty must not authorize suspend.
    if not pid:
        return True
    if not _pid_exists(int(pid)):
        return False
    current = get_process_start_time(int(pid))
    return started is None or current is None or start_time_fingerprints_match(started, current)


def profile_has_durable_work(home: Path, *, now: float) -> bool:
    """Whether a profile's existing turn leases or delegation records show live work.

    The dashboard can run a turn in a process other than the gateway, and that turn outlives its
    client's heartbeat. Opens the store through the storage reader, which loads that profile's config; never
    creates a store or reclaims another process's work. A missing table means no work of its kind; a store that
    cannot be opened or read raises, which keeps the gateway awake."""
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from persistence_assembly import open_persistence_reader
    from process_identity import holder_process_is_dead

    path = home / "state.db"
    try:
        path.stat()
    except FileNotFoundError:
        return False
    try:
        with open_persistence_reader(path, patience_s=0.05, record_init_error=False) as store:
            try:
                store.ready()
            except ValueError as exc:
                # An unknown persistence provider: this profile's work cannot be read, so the machine stays awake.
                _warn_unopenable_once(home, f"{exc}; check persistence.provider in its config.yaml")
                raise
            _unopenable_store_warned.discard(str(home))
            holders = store.coordination.list_unexpired_turn_lease_holders(now=now)
            if holders and any(not holder_process_is_dead(holder) for holder in holders):
                return True
            owners = store.coordination.list_active_delegation_owners()
            return bool(owners) and any(_delegation_owner_may_be_live(o.pid, o.started_at) for o in owners)
    except ConfigBackendUnavailable as exc:
        # A SystemExit subclass, which the idle check's ``except Exception`` would let through: re-raise it as an
        # ordinary error so the gateway stays awake instead of exiting.
        _warn_unopenable_once(home, f"its config cannot be read: {exc}")
        raise RuntimeError(f"config backend cannot serve profile {home}") from exc


def _warn_unopenable_once(home: Path, detail: str) -> None:
    if str(home) not in _unopenable_store_warned:
        _unopenable_store_warned.add(str(home))
        logger.warning("scale-to-zero: the config of profile %s keeps its store from opening (%s). The gateway "
                       "stays awake until it opens.", home, detail)


def has_durable_work() -> bool:
    from hermes_cli.profiles import profiles_to_serve
    from hermes_constants import get_process_hermes_home

    # Suspension freezes every process, including work in a standalone or parked profile's
    # dashboard. Enumerate this install, ignoring any request's scope.
    homes = {home for _name, home in profiles_to_serve(True, include_standalone=True, include_parked=True)}
    homes.add(get_process_hermes_home())
    now = time.time()
    return any(profile_has_durable_work(home, now=now) for home in homes)


def gateway_is_idle(runner) -> bool:
    from gateway.run_runtime import managed_turn_count

    # Drain counters can swallow errors to zero. An unreadable source must keep the gateway awake.
    def read_or_awake(label: str, read: Callable[[], Any], busy: Any) -> Any:
        try:
            return read()
        except Exception:
            logger.debug("scale-to-zero: %s unreadable. Staying awake", label, exc_info=True)
            return busy

    def relay_reply_in_flight() -> bool:
        adapter = runner._relay_adapter_for_dormancy()
        # Classic inbound tasks stay live through the reply send. Durable delivery is
        # covered separately by managed_turn_count below.
        return any(not task.done() for task in getattr(adapter, "_background_tasks", ()))

    cron_count = read_or_awake("cron work count", runner._running_cron_job_count, 1)
    api_count = read_or_awake("api work count", lambda: runner._api_server_hook("active_agent_work_count"), 1)
    # The session authority owns durable turns through settlement and delivery, including the
    # interval after the agent slot is released and before the relay send starts.
    runtime_count = read_or_awake("session runtime work count", lambda: managed_turn_count(runner), 1)
    relay_busy = read_or_awake("relay work", relay_reply_in_flight, True)
    durable_busy = read_or_awake("cross-process work", has_durable_work, True)

    # A connected dashboard/desktop/TUI client is inbound activity. Its marker ages out normally.
    last_inbound = runner._last_inbound_at
    seen = read_or_awake("dashboard heartbeat", dashboard_client_last_seen, time.time())
    if seen is not None and seen > last_inbound:
        last_inbound = seen
    return is_idle(
        active_work_count=runner._running_agent_count() + runtime_count + cron_count + api_count,
        seconds_since_last_inbound=time.time() - last_inbound,
        idle_timeout_seconds=runner._scale_to_zero_idle_timeout_seconds(),
        has_live_background_work=(
            relay_busy or durable_busy or runner._scale_to_zero_has_live_background_work()
        ),
    )


def dashboard_client_heartbeat_path(hermes_home: Optional[os.PathLike | str] = None):
    """Path of the dashboard-client liveness marker under the process's own HERMES_HOME.

    One marker per process, never per profile scope: the gateway's idle watcher reads it with no
    override, so a socket served in a secondary profile's scope must stamp the same file."""
    if hermes_home is None:
        from hermes_constants import get_process_hermes_home
        hermes_home = get_process_hermes_home()
    return Path(hermes_home) / DASHBOARD_CLIENT_HEARTBEAT_REL


def touch_dashboard_client_heartbeat(path: Optional[os.PathLike | str] = None) -> bool:
    """Mark "a dashboard client is attached right now". Best-effort, never raises."""
    try:
        p = dashboard_client_heartbeat_path() if path is None else path
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "a", encoding="utf-8").close()
        os.utime(p, None)
        return True
    except Exception:
        logger.debug("scale-to-zero: dashboard heartbeat touch failed", exc_info=True)
        return False


def dashboard_client_last_seen(path: Optional[os.PathLike | str] = None, *,
                               now: Optional[float] = None) -> Optional[float]:
    """Epoch seconds a dashboard client last sent a WS frame, or None if never. Missing marker ->
    None (steady state when nobody has the dashboard open — NOT fail-awake, or no instance would
    ever sleep). Unreadable marker -> ``now`` (fail-awake, as in ``is_idle``). Clamped to now: an
    NTP step-back can leave the mtime in the future."""
    current = time.time() if now is None else now
    p = dashboard_client_heartbeat_path() if path is None else path
    try:
        return min(os.stat(p).st_mtime, current)
    except FileNotFoundError:
        return None
    except OSError:
        return current


def self_suspend_available(environ: Optional[dict] = None) -> bool:
    """True iff Fly machine identity is present AND the local Machines API socket exists.
    Off-Fly this is False; see ``suspend_available`` for whether some OTHER lever exists
    before concluding the watcher must abstain."""
    return bool(_env_str(environ, FLY_APP_NAME_ENV) and _env_str(environ, FLY_MACHINE_ID_ENV)
                and os.path.exists(FLY_API_SOCKET))


def brokered_sleep_url(environ: Optional[dict] = None) -> Optional[str]:
    """The NAS sleep endpoint to POST, or None when this backend has no broker.

    Validated here rather than at POST time: a malformed value would otherwise let
    the watcher mark draining, hold the re-dial and flip the connector before
    urllib rejected it, quiescing for a suspend that could never happen.
    """
    env = environ if environ is not None else os.environ
    url = str(env.get(SLEEP_URL_ENV, "")).strip()
    if not url:
        return None
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc:
        # Once per process: the watcher calls this every idle tick, and its own
        # no-lever latch sits AFTER this, so an unlatched warning here would
        # repeat for the life of a misconfigured deployment.
        global _malformed_sleep_url_logged
        if not _malformed_sleep_url_logged:
            _malformed_sleep_url_logged = True
            logger.warning(
                "scale-to-zero: ignoring malformed %s (want an absolute https URL)",
                SLEEP_URL_ENV,
            )
        return None
    return url


def suspend_available(environ: Optional[dict] = None) -> bool:
    """Whether ANY suspend lever exists, in-guest or brokered.

    Quiescing without one is worse than not quiescing: the re-dial clears the flip.
    """
    env = environ if environ is not None else os.environ
    return self_suspend_available(env) or brokered_sleep_url(env) is not None


# Must EXCEED the broker's own hard request ceiling (NAS route maxDuration = 30s),
# or we give up while it is still working: the redial hold would be released, the
# re-dial would clear the flip, and its stop would then land on a live destination.
BROKERED_SUSPEND_TIMEOUT_S = 40.0

# Flaps answers a suspend BEFORE the kernel freezes (suspend_self is documented
# fire-and-forget), so the re-dial fence has to outlive the 2xx or a re-dial can
# restore a live destination in the gap. Measured on Fly (gru, shared-cpu-4x/2GB,
# 2026-09-03) across four suspends: the freeze landed 2.25s, 3.83s, 4.06s and
# 4.19s after the 2xx. The gap is a RAM snapshot, so it grows with machine size —
# 5.0s left only 0.81s of margin on the smallest instance and would be too short
# on a larger one, which is the failure this fence exists to prevent.
#
# Sized generously because the fence is NOT paid on wake: the watcher slices it on
# the wall clock (see _scale_to_zero_await_freeze_gap), so an overshoot costs only
# the reconnect delay on the rare flaps-accepted-but-never-froze path, itself
# capped by ws_transport.REDIAL_HOLD_MAX_S.
FLY_FREEZE_GRACE_S = 15.0

# Poll step for that wall-clock slice. Bounds how long after a resume the fence
# lingers before the drain re-dial (the deadline is already past by then).
FLY_FREEZE_GRACE_TICK_S = 0.25


class _Refused:
    """What a suspend lever returns when its request was answered with a refusal.

    Falsy, like the ``False`` a lever returns when it got no usable answer, so a caller that only
    asks "accepted?" need not tell the two apart. Only a refusal makes the watcher wait longer
    before it asks again (``next_suspend_wait``).
    """

    __slots__ = ()

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return "REFUSED"


REFUSED = _Refused()
SuspendAnswer = bool | _Refused

# "Not now" rather than "no": the same request may be accepted as it stands.
_BUSY_STATUSES = frozenset({408, 429, 503})

# Seconds before the watcher asks again after an abandoned suspend, and after the 1st, 2nd, 3rd
# and every later refusal in a row. The cap is the platform reconnect backoff's (gateway.run).
SUSPEND_RETRY_S = 60.0
REFUSAL_BACKOFF_S = (60.0, 120.0, 240.0, 300.0)
_JITTER = 0.1


def suspend_answer(status: int) -> SuspendAnswer:
    """What a suspend endpoint's HTTP status means: True when accepted, ``REFUSED`` when it said
    no, False when it gave no usable answer (busy, a 5xx, or no status at all)."""
    if 200 <= status < 300:
        return True
    if status < 200 or status >= 500 or status in _BUSY_STATUSES:
        return False
    return REFUSED


def next_suspend_wait(refusals: int, answer: SuspendAnswer) -> tuple[int, float]:
    """The refusal streak after a lever's ``answer``, and the seconds to wait before asking again.

    An accepted suspend ends the streak, with nothing to wait for. A refusal extends it and waits
    1, 2, 4, then 5 minutes, give or take a tenth; the watcher asks again on its first look after
    that. The jitter runs both ways because the watcher looks on a fixed interval: a wait that
    could only run long would always land on the look after, and spread nothing. No usable answer
    keeps the flat wait and the streak as it was: a suspend that was accepted may still end as no
    reply when the machine stops before the reply is read, and counting those would make a gateway
    that sleeps fine sleep later and later.
    """
    if answer:
        return 0, 0.0
    if answer is not REFUSED:
        return refusals, SUSPEND_RETRY_S
    refusals += 1
    wait = REFUSAL_BACKOFF_S[min(refusals, len(REFUSAL_BACKOFF_S)) - 1]
    return refusals, random.uniform(wait * (1 - _JITTER), wait * (1 + _JITTER))


def request_brokered_suspend(
    url: str,
    *,
    timeout: float = BROKERED_SUSPEND_TIMEOUT_S,
    opener: Any = None,
) -> SuspendAnswer:
    """POST the NAS sleep URL so NAS stops this machine on our behalf.

    Same contract as ``suspend_self``: never raises, True only on 2xx, fail-awake.
    """
    import urllib.error
    import urllib.request

    from hermes_cli.version_info import hermes_user_agent

    # urllib sets Content-Length itself for a bytes body. Send an explicit User-Agent:
    # the default ``Python-urllib/x.y`` is a banned signature for Cloudflare Browser
    # Integrity Check, which answers 403 (error 1010) before the broker sees the POST and
    # silently keeps the machine awake (#157817).
    # Provenance is optional: a corrupt install stamp can make hermes_user_agent()
    # raise UnicodeDecodeError, but that must never veto the suspend. Fall back to
    # a static, non-`Python-urllib` UA so Cloudflare BIC still sees an explicit
    # signature and the POST goes out (fail-awake).
    try:
        ua = hermes_user_agent()
    except Exception:
        ua = "hermes-agent scale-to-zero"
    request = urllib.request.Request(
        url, data=b"", method="POST", headers={"User-Agent": ua}
    )
    open_url = opener or urllib.request.urlopen
    try:
        with open_url(request, timeout=timeout) as response:
            status = int(getattr(response, "status", 0) or 0)
    except urllib.error.HTTPError as exc:
        # Not retried here: the watcher re-runs on its own interval.
        logger.warning(
            "scale-to-zero: brokered suspend rejected: %s %s",
            exc.code,
            exc.reason,
        )
        return suspend_answer(exc.code)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        logger.warning("scale-to-zero: brokered suspend request failed: %s", exc)
        return False
    answer = suspend_answer(status)
    if answer:
        logger.info("scale-to-zero: machine suspend accepted by NAS (%s)", status)
    else:
        logger.warning("scale-to-zero: brokered suspend returned %s", status)
    return answer


def suspend_self(environ: Optional[dict] = None, *, socket_path: str = FLY_API_SOCKET,
                 timeout: float = 10.0) -> SuspendAnswer:
    """POST /v1/apps/{app}/machines/{id}/suspend on the local flaps socket (the socket is the
    credential). Returns True when flaps accepted (2xx); the kernel then freezes this process
    shortly after, so treat as fire-and-forget. Never raises: a failed suspend leaves the machine
    running (fail-awake). stdlib-only on purpose — a plain unix-socket HTTP/1.1 request, no async
    plumbing to freeze mid-await."""
    app, machine_id = _env_str(environ, FLY_APP_NAME_ENV), _env_str(environ, FLY_MACHINE_ID_ENV)
    if not app or not machine_id:
        logger.warning("scale-to-zero: suspend_self called without Fly machine identity")
        return False
    request = (f"POST /v1/apps/{app}/machines/{machine_id}/suspend HTTP/1.1\r\n"
               "Host: flaps\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(socket_path)
            sock.sendall(request.encode("ascii"))
            response = b""
            while len(response) < 65536 and (chunk := sock.recv(4096)):
                response += chunk
    except OSError as exc:
        logger.warning("scale-to-zero: flaps suspend request failed: %s", exc)
        return False
    status_line = response.split(b"\r\n", 1)[0].decode("ascii", "replace")
    parts = status_line.split()
    answer = suspend_answer(int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0)
    if answer:
        logger.info("scale-to-zero: machine suspend accepted by flaps (%s)", status_line)
    else:
        body = response.split(b"\r\n\r\n", 1)[-1][:500].decode("utf-8", "replace")
        logger.warning("scale-to-zero: flaps suspend rejected: %s %s", status_line,  # health: allow HX017 -- flaps API error body
                       json.dumps(body)[:500])
    return answer
