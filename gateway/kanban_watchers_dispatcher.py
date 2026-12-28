"""Embedded kanban dispatcher: settings resolution and per-tick board work.

``GatewayKanbanWatchersMixin._kanban_dispatcher_watcher`` owns the loop,
the singleton lock and the health telemetry; everything that only needs the
``kanban_db`` module and the resolved settings lives here.
"""

from __future__ import annotations

import contextlib
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

from gateway.kanban_watchers_common import _board_slugs, _cap_int, _positive_int_setting, logger


def _kbc():
    from hermes_cli import kanban_db_connect
    return kanban_db_connect


def _kbd():
    from hermes_cli import kanban_db_dispatch
    return kanban_db_dispatch

_CORRUPT_DB_MARKERS = ("file is not a database", "database disk image is malformed")


@dataclass
class _DispatcherSettings:
    """``kanban.*`` dispatch settings, resolved at boot.

    The concurrency caps (``max_spawn``, ``max_in_progress``,
    ``max_in_progress_per_profile``) are re-read every tick by
    :meth:`_KanbanDispatcher.refresh_caps`; everything else needs a restart.
    """

    interval: float
    max_spawn: Any
    max_in_progress: Optional[int]
    failure_limit: int
    stale_timeout_seconds: int
    reconcile_orphans: bool
    default_assignee: Optional[str]
    max_in_progress_per_profile: Optional[int]


def _resolve_dispatcher_settings(kanban_cfg: dict, kb: Any) -> _DispatcherSettings:
    """Parse and log the dispatcher settings in their established order."""
    try:
        interval = float(kanban_cfg.get("dispatch_interval_seconds", 60) or 60)
    except (ValueError, TypeError):
        logger.warning("kanban dispatcher: invalid dispatch_interval_seconds=%r, using default 60",
                       kanban_cfg.get("dispatch_interval_seconds"))
        interval = 60.0
    interval = max(interval, 1.0)  # sanity floor — tighter than this is a footgun

    max_spawn = kanban_cfg.get("max_spawn")
    if max_spawn is not None:
        logger.info("kanban dispatcher: max_spawn=%s", max_spawn)

    # Cap simultaneously running tasks so slow workers don't pile up and time
    # out. Explicit config wins; otherwise a memory-derived default (unbounded
    # fan-out swap-thrashes small hosts), or None where total memory can't be read.
    max_in_progress = _positive_int_setting(kanban_cfg, "max_in_progress")
    effective_max_in_progress = _kbd().resolve_max_in_progress(max_in_progress)
    if max_in_progress is None and effective_max_in_progress is not None:
        logger.info(
            "kanban dispatcher: kanban.max_in_progress unset; using "
            "memory-derived default max_in_progress=%d "
            "(set kanban.max_in_progress in config.yaml to override)",
            effective_max_in_progress,
        )

    raw_failure_limit = kanban_cfg.get("failure_limit", kb.DEFAULT_FAILURE_LIMIT)
    try:
        failure_limit = int(raw_failure_limit)
    except (TypeError, ValueError):
        logger.warning("kanban dispatcher: invalid kanban.failure_limit=%r; using default %d",
                       raw_failure_limit, kb.DEFAULT_FAILURE_LIMIT)
        failure_limit = kb.DEFAULT_FAILURE_LIMIT
    if failure_limit < 1:
        logger.warning("kanban dispatcher: kanban.failure_limit=%r is below 1; using default %d",
                       raw_failure_limit, kb.DEFAULT_FAILURE_LIMIT)
        failure_limit = kb.DEFAULT_FAILURE_LIMIT

    # 0 disables stale detection.
    raw_stale = kanban_cfg.get("dispatch_stale_timeout_seconds", 0)
    try:
        stale_timeout_seconds = int(raw_stale or 0)
    except (TypeError, ValueError):
        logger.warning("kanban dispatcher: invalid kanban.dispatch_stale_timeout_seconds=%r; "
                       "disabling stale detection", raw_stale)
        stale_timeout_seconds = 0

    # Fallback profile for tasks created without an assignee (e.g. via the
    # dashboard). Empty (the schema default) keeps skipping them.
    # When set, the dispatcher applies it to unassigned ready tasks instead of skipping them indefinitely
    # (#27145). Empty string (the schema default) means "no fallback, keep skipping" — backward-compatible
    # with existing installs.
    default_assignee = (kanban_cfg.get("default_assignee") or "").strip() or None
    if default_assignee:
        logger.info("kanban dispatcher: default_assignee=%r (unassigned ready tasks "
                    "will route to this profile)", default_assignee)

    return _DispatcherSettings(
        interval=interval,
        max_spawn=max_spawn,
        max_in_progress=effective_max_in_progress,
        failure_limit=failure_limit,
        stale_timeout_seconds=stale_timeout_seconds,
        # Requeue 'running' cards with broken claim bookkeeping (zombie-card
        # reconciliation); false keeps orphans frozen for manual forensics.
        reconcile_orphans=bool(kanban_cfg.get("reconcile_orphans", True)),
        default_assignee=default_assignee,
        # Per-profile concurrency cap: no single profile's local model / API
        # quota / browser pool gets overwhelmed by a fan-out.
        max_in_progress_per_profile=_positive_int_setting(kanban_cfg, "max_in_progress_per_profile"),
    )


class _UntrustedCapRead(Exception):
    """This tick's config read cannot replace the live caps; the message names why."""


def _spawn_cap(raw: Any) -> Optional[int]:
    # bool is an int subclass, and ``max_spawn: yes`` is a typo, not a cap of 1.
    if raw is None or (isinstance(raw, int) and not isinstance(raw, bool)):
        return raw
    raise _UntrustedCapRead(f"kanban.max_spawn={raw!r} is not an integer")


def _positive_cap(key: str, raw: Any) -> Optional[int]:
    value = _cap_int(raw)
    if raw is not None and value is None:
        raise _UntrustedCapRead(f"kanban.{key}={raw!r} is not an integer >= 1")
    return value


_LIVE_CAP_PARSERS = {
    "max_spawn": _spawn_cap,
    "max_in_progress": lambda raw: _kbd().resolve_max_in_progress(_positive_cap("max_in_progress", raw)),
    "max_in_progress_per_profile": lambda raw: _positive_cap("max_in_progress_per_profile", raw),
}


def _live_caps(load_config) -> dict:
    """The three caps from a fresh config read; raises ``_UntrustedCapRead`` instead of guessing."""
    from hermes_cli.config import get_config_path, read_raw_config
    from hermes_cli.config_backend import config_cache_version_or_none
    from hermes_cli.config_read_errors import FailedConfigRead
    path = get_config_path()
    try:
        before = config_cache_version_or_none(path)
        raw, cfg = read_raw_config(), load_config()
        after = config_cache_version_or_none(path)
    except Exception as exc:  # health: allow BLE001 -- load_config can raise OSError/YAML/decode mid-write; the last good caps must keep serving
        raise _UntrustedCapRead(f"cannot load config: {exc}") from exc
    # Two reads: a save landing between them pairs one file's checks with another file's caps.
    # The signature catches a save that changed the bytes or the timestamps.
    if before != after:
        raise _UntrustedCapRead("config.yaml changed during the read")
    if isinstance(cfg, FailedConfigRead) or isinstance(raw, FailedConfigRead):
        raise _UntrustedCapRead("config.yaml could not be read")
    if not raw:
        raise _UntrustedCapRead("config.yaml is empty")
    kanban_cfg = cfg.get("kanban")
    # The loader ignores a bare ``kanban:`` (a file cut off mid-save), so check the file itself.
    if not isinstance(kanban_cfg, dict) or ("kanban" in raw and not isinstance(raw["kanban"], dict)):
        raise _UntrustedCapRead("the kanban section is not a mapping")
    # A truncate-then-restore of the same bytes inside one coarse-clock tick leaves the signature
    # unchanged, so the file the checks read must also vouch for the load: the loader never drops
    # a cap the file sets, and a load that did came from the truncated file. A key the managed
    # overlay sets (``null`` included) legitimately replaces the file's value, so it is exempt.
    from hermes_cli.managed_scope import load_managed_config
    managed_kanban = (load_managed_config() or {}).get("kanban")
    managed_keys = managed_kanban.keys() if isinstance(managed_kanban, dict) else ()
    raw_kanban = raw.get("kanban") or {}
    dropped = [key for key in _LIVE_CAP_PARSERS if key not in managed_keys
               and raw_kanban.get(key) is not None and kanban_cfg.get(key) is None]
    if dropped:
        raise _UntrustedCapRead(f"the load lost kanban.{dropped[0]} that config.yaml sets (a save interleaved it)")
    return {key: parse(kanban_cfg.get(key)) for key, parse in _LIVE_CAP_PARSERS.items()}


class _KanbanDispatcher:
    """Per-tick board work for the embedded dispatcher (runs in worker threads).

    Boards are enumerated every tick so a board created mid-run is picked up
    without a restart. Corrupt-looking board DBs are quarantined per
    fingerprint and retried after ``CORRUPT_BOARD_RETRY_AFTER_SECONDS``:
    transient WAL/open races can look like "malformed" for one tick.
    """

    CORRUPT_BOARD_RETRY_AFTER_SECONDS = 300

    def __init__(self, kb: Any, settings: _DispatcherSettings) -> None:
        self.kb = kb
        self.settings = settings
        self.disabled_corrupt_boards: dict[str, tuple[tuple[str, int | None, int | None], float]] = {}
        self._cap_read_warned = False

    def refresh_caps(self, load_config) -> None:
        """Re-read the concurrency caps so a config edit applies on the next tick.

        A frozen boot snapshot meant editing ``kanban.max_in_progress`` needed a
        gateway restart, and a restart strands in-flight workers. A removed key
        returns to its boot meaning (``max_spawn`` unset, the memory-derived
        ``max_in_progress`` default, no per-profile cap). A read that cannot be
        trusted keeps every current cap: an unreadable or empty file (an editor
        mid-save truncates before it writes, and the loader's defaults would
        lift a ``max_spawn: 0`` pause), a ``kanban`` section that is not a
        mapping, or a cap that is not a valid number (a string ``max_spawn``
        made every tick raise). Warned once per bad stretch, not per tick.
        """
        try:
            live = _live_caps(load_config)
        except _UntrustedCapRead as exc:
            if not self._cap_read_warned:
                logger.warning("kanban dispatcher: cap re-read skipped (%s); keeping the current caps", exc)
                self._cap_read_warned = True
            return
        self._cap_read_warned = False
        for key, value in live.items():
            old = getattr(self.settings, key)
            if value != old:
                logger.info("kanban dispatcher: %s %s -> %s (config changed; applies without a restart)",
                            key, old, value)
                setattr(self.settings, key, value)

    def _board_slugs(self) -> list:
        return _board_slugs(self.kb)

    def board_db_fingerprint(self, slug: str) -> tuple[str, int | None, int | None]:
        from hermes_cli import kanban_db as _kb
        with _kb.pin_first_board_resolution():
            path = self.kb.kanban_db_path(slug)
        try:
            resolved = str(path.expanduser().resolve())
        except Exception:
            resolved = str(path)
        try:
            stat = path.stat()
        except OSError:
            return (resolved, None, None)
        return (resolved, stat.st_mtime_ns, stat.st_size)

    def is_corrupt_board_db_error(self, exc: Exception) -> bool:
        if isinstance(exc, _kbc().KanbanDbCorruptError):
            return True
        return isinstance(exc, sqlite3.DatabaseError) and any(m in str(exc).lower() for m in _CORRUPT_DB_MARKERS)

    def _quarantine_lifted(self, slug: str, fingerprint: tuple) -> bool:
        """Return False while *slug* stays quarantined; lift (and log) otherwise."""
        disabled_entry = self.disabled_corrupt_boards.get(slug)
        if disabled_entry is None:
            return True
        disabled_fingerprint, disabled_at = disabled_entry
        age = time.monotonic() - disabled_at
        if disabled_fingerprint == fingerprint and age < self.CORRUPT_BOARD_RETRY_AFTER_SECONDS:
            return False
        if disabled_fingerprint == fingerprint:
            logger.info("kanban dispatcher: board %s database fingerprint unchanged "
                        "after %.0fs quarantine; retrying dispatch", slug, age)
        else:
            logger.info("kanban dispatcher: board %s database changed; retrying dispatch", slug)
        self.disabled_corrupt_boards.pop(slug, None)
        return True

    def tick_once_for_board(self, slug: str) -> Optional[object]:
        """Run one dispatch_once for a specific board.

        The per-board DB is opened explicitly so boards never share a
        connection or claim across each other.
        """
        conn = None
        fingerprint = self.board_db_fingerprint(slug)
        if not self._quarantine_lifted(slug, fingerprint):
            return None
        kwargs = {k: v for k, v in asdict(self.settings).items() if k != "interval"}
        try:
            # No explicit init_db(): connect() runs the migration once per
            # process (see the matching note in the notifier collector).
            # Pin-first: the tick is machine flow — on a box whose env pins
            # HERMES_KANBAN_DB every enumerated slug must resolve to the pinned
            # file, or the dispatcher reads per-slug DBs nobody writes.
            from hermes_cli import kanban_db as _kb
            # Same scope the auto-decompose tick installs: the hook fired by
            # dispatch_once runs off-turn, where get_secret fails closed (#151126).
            with _default_profile_secret_scope(), _kb.pin_first_board_resolution():
                conn = _kbc().connect(board=slug)
                return _kbd().dispatch_once(conn, board=slug, **kwargs)
        except Exception as exc:
            if self.is_corrupt_board_db_error(exc):
                self.disabled_corrupt_boards[slug] = (fingerprint, time.monotonic())
                logger.error(
                    "kanban dispatcher: board %s database %s is not a valid "
                    "SQLite database; pausing dispatch for this board until "
                    "the file changes, the gateway restarts, or the "
                    "quarantine timer expires. Move or restore the file, "
                    "then run `hermes kanban init` if you need a fresh board.",
                    slug, fingerprint[0],
                )
                return None
            logger.exception("kanban dispatcher: tick failed on board %s", slug)
            return None
        finally:
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.close()

    def tick_once(self) -> list[tuple[str, Optional[object]]]:
        """Run one dispatch_once per board. Returns (slug, result) pairs."""
        return [(slug, self.tick_once_for_board(slug)) for slug in self._board_slugs()]

    def ready_nonempty(self) -> bool:
        """Is there a ready+assigned+unclaimed task on ANY board the dispatcher would spawn for?

        Control-plane lanes (e.g. ``orion-cc``) are pulled by terminals via
        ``claim_task`` and never spawnable — a queue full of those is
        "correctly idle", not "stuck". The review column is probed only when
        review dispatch is on (same gate as the dispatcher): a task waiting
        for a human reviewer is idle, not stuck.
        """
        kbd = _kbd()
        _review_probe = kbd.review_dispatch_enabled()
        from hermes_cli import kanban_db as _kb
        with _kb.pin_first_board_resolution():
            for slug in self._board_slugs():
                conn = None
                try:
                    conn = _kbc().connect(board=slug)
                    if kbd.has_spawnable_ready(conn) or (_review_probe and kbd.has_spawnable_review(conn)):
                        return True
                except Exception:
                    continue
                finally:
                    if conn is not None:
                        with contextlib.suppress(Exception):
                            conn.close()
        return False

    def auto_decompose_tick(self, auto_decompose_per_tick: int) -> int:
        """Auto-decompose up to N triage tasks across all boards into ready workgraphs.

        Runs before dispatch fans out; the per-tick cap keeps a bulk triage
        load from burst-spending the aux LLM. Returns the number decomposed.
        """
        try:
            from hermes_cli import kanban_decompose as _decomp
            from hermes_cli.kanban_db import scoped_current_board
        except Exception as exc:  # pragma: no cover
            logger.warning("kanban auto-decompose: import failed (%s); skipping", exc)
            return 0
        attempted = 0
        successes = 0
        from hermes_cli import kanban_db as _kb
        with _default_profile_secret_scope(), _kb.pin_first_board_resolution():
            for slug in self._board_slugs():
                if attempted >= auto_decompose_per_tick:
                    break
                # The decomposer connects with no board kwarg. Pin the board for this context only: an
                # env pin is process-wide, so for the whole aux-LLM call every gateway turn, kanban tool
                # and spawned subprocess that names no board would resolve this one instead.
                with scoped_current_board(slug):
                    try:
                        triage_ids = _decomp.list_triage_ids()
                    except Exception as exc:
                        logger.debug("kanban auto-decompose: list_triage_ids failed on board %s (%s)", slug, exc)
                        triage_ids = []
                    for tid in triage_ids:
                        if attempted >= auto_decompose_per_tick:
                            break
                        # A card inside its durable failure backoff must not eat a
                        # per-tick slot (fresh triage cards would starve behind it).
                        if _in_decompose_backoff(slug, tid):
                            continue
                        attempted += 1
                        successes += self._decompose_one(_decomp, slug, tid)
        return successes

    @staticmethod
    def _decompose_one(_decomp: Any, slug: str, tid: str) -> int:
        """Decompose one triage task; returns 1 on success, 0 otherwise.

        The outcome is typed: a ``terminal`` refusal parks the card at once (no
        attempt is charged); a ``transient`` failure is recorded durably and the
        card is parked once the retry budget is spent. Either way the next tick
        no longer lists the card in triage, so the aux LLM is not paid again.
        """
        try:
            outcome = _decomp.decompose_task(tid, author="auto-decomposer")
        except Exception as exc:
            logger.exception("kanban auto-decompose: decompose_task crashed on %s", tid)
            return _record_decompose_failure(slug, tid, f"crashed: {type(exc).__name__}")
        if outcome.ok:
            if outcome.fanout and outcome.child_ids:
                logger.info("kanban auto-decompose [%s]: %s → %d children", slug, tid, len(outcome.child_ids))
            else:
                logger.info("kanban auto-decompose [%s]: %s → single task (no fanout)", slug, tid)
            return 1
        kind = getattr(outcome, "kind", "") or "transient"
        if kind == "terminal":
            if getattr(outcome, "code", "") == "not_triage":
                # The card left triage on its own (promoted, archived, raced):
                # nothing to park — never block a card that is now ready/running.
                logger.debug("kanban auto-decompose [%s]: %s left triage before decompose (%s)",
                             slug, tid, outcome.reason)
                return 0
            # Both permanent bars (``block_loop`` and ``already_decomposed``)
            # stay true after an unblock: a loop park resumes to work (#122271)
            # and a card that already carries a ``decomposed`` graph can be
            # worked as a single task, never re-decomposed. Sending either back
            # to ``triage`` would only be parked here again on the next tick.
            _park_decompose_refusal(slug, tid, outcome.reason, resume_status="ready")
            return 0
        return _record_decompose_failure(slug, tid, outcome.reason)


def _in_decompose_backoff(slug: str, tid: str) -> bool:
    """True while the card's durable ``next_at`` backoff has not elapsed."""
    from hermes_cli import kanban_decompose_state as dstate
    try:
        wait = dstate.decompose_retry_after(tid)
    except Exception as exc:
        logger.debug("kanban auto-decompose [%s]: %s backoff read failed (%s)", slug, tid, exc)
        return False
    if wait > 0:
        logger.debug("kanban auto-decompose [%s]: %s in decompose backoff for %ds", slug, tid, wait)
        return True
    return False


def _record_decompose_failure(slug: str, tid: str, reason: str) -> int:
    """Record one transient failure durably; park the card once the budget is spent."""
    from hermes_cli import kanban_decompose_state as dstate
    try:
        state = dstate.record_decompose_failure(tid, reason)
    except Exception:
        logger.exception("kanban auto-decompose [%s]: attempt bookkeeping failed on %s", slug, tid)
        return 0
    if state.exhausted:
        _park_decompose_refusal(
            slug, tid,
            f"auto-decompose failed {state.attempts} times in a row; last error: {state.last_reason}",
            resume_status="triage",
        )
        return 0
    # First (and every) failure is visible: a silent debug log is how the
    # original every-tick loop stayed unseen for days (#109566).
    logger.warning(
        "kanban auto-decompose [%s]: %s attempt %d/%d failed (%s); next try after %ds backoff",
        slug, tid, state.attempts, state.limit, state.last_reason,
        max(0, state.next_at - int(time.time())),
    )
    return 0


def _park_decompose_refusal(slug: str, tid: str, reason: str, *, resume_status: str) -> bool:
    """Park a triage card auto-decompose cannot finish as blocked/needs_input.

    A triage card is the decomposer's input queue, not a human queue: the park
    moves it to ``blocked`` with an explanatory comment and a WARNING, so it is
    visible on the board and leaveable through the normal unblock path.
    """
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    next_step = (
        "unblock it to requeue the card for work" if resume_status == "ready"
        else "unblock it to retry decomposition"
    )
    comment = (
        f"Auto-decomposer parked this card (blocked / needs_input): {reason}. "
        f"It will not be retried automatically; {next_step}."
    )
    try:
        with kbc.connect_closing() as conn:
            parked = kb.block_task(
                conn, tid, reason=reason, kind="needs_input", resume_status=resume_status,
                expected_status="triage",
            )
            if parked:
                kb.add_comment(conn, tid, "auto-decomposer", comment)
    except Exception:
        logger.exception("kanban auto-decompose [%s]: failed to park %s", slug, tid)
        return False
    if not parked:
        # The card moved out of triage between the listing and this park: no-op.
        logger.debug("kanban auto-decompose [%s]: %s not parked (left triage); %s", slug, tid, reason)
        return False
    logger.warning(
        "kanban auto-decompose [%s]: %s parked blocked (needs_input): %s", slug, tid, reason,
    )
    return True


@contextlib.contextmanager
def _default_profile_secret_scope():
    """Install the gateway launch profile's secret scope while multiplexing is on.

    The tick runs via ``_to_thread_process_service`` in a fresh context, so no
    per-turn scope exists and ``get_secret`` fails closed. The decomposer's aux
    LLM reads ``auxiliary.*`` from ``get_hermes_home()``, so its credentials come
    from that same home. A single-profile tick binds nothing (process-env reads
    as always) but enters as a ``launch_body``: if a second profile switches the
    gateway to fail-closed mid-tick, its reads resolve the launch profile's keys
    instead of raising ``UnscopedSecretError``.
    """
    from agent.secret_scope import is_multiplex_active, reset_secret_scope, set_secret_scope
    from hermes_constants import get_hermes_home
    from tui_gateway.launch_profile_policy import launch_body, owner_secret_scope

    if not is_multiplex_active():
        with launch_body():
            yield
        return
    token = set_secret_scope(owner_secret_scope(Path(get_hermes_home())), profile_home=str(get_hermes_home()))
    try:
        yield
    finally:
        reset_secret_scope(token)


def _log_spawn_results(results: Optional[list]) -> bool:
    """Log per-board spawn summaries; returns whether any board spawned."""
    any_spawned = False
    for slug, res in (results or []):
        if res is not None and getattr(res, "spawned", None):
            any_spawned = True
            # Quiet by default: an idle gateway stays silent.
            logger.info(
                "kanban dispatcher [%s]: spawned=%d reclaimed=%d "
                "crashed=%d timed_out=%d promoted=%d auto_blocked=%d",
                slug, len(res.spawned), res.reclaimed,
                len(res.crashed) if hasattr(res.crashed, "__len__") else 0,
                len(res.timed_out) if hasattr(res.timed_out, "__len__") else 0,
                res.promoted,
                len(res.auto_blocked) if hasattr(res.auto_blocked, "__len__") else 0,
            )
    return any_spawned
