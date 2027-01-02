"""Bring every idle profile's session store up to this version's schema, at backend startup and after `hermes update`.

A running gateway catches its own store up when it boots. A profile with no running gateway keeps a store that lags the
code until something writes it, and a browse can catch it up only inside a 3 s budget a large store does not meet. This
pass upgrades each such store once with additive DDL (``StoreAdmin.upgrade_declarative_schema``) and leaves every store a
running gateway owns to that gateway.
"""

from __future__ import annotations

import contextvars
import logging
import threading
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _profile_homes() -> list[tuple[str, Path]]:
    """``(name, home)`` for the default home and every live named profile, as Hermes lists them: a profile being
    deleted is not one, and a named profile's process denied the profiles folder sees its own. A folder that cannot be
    listed otherwise is a warning, and the default home is still upgraded. A profile a plugin runs elsewhere is left
    out: the backend that plugin runs writes its home."""
    from hermes_cli.profiles import _get_default_hermes_home, _iter_named_profile_dirs
    from hermes_cli.profiles_run_elsewhere import without_profiles_run_elsewhere

    homes = [("default", _get_default_hermes_home())]
    try:
        homes.extend((home.name, home) for home in _iter_named_profile_dirs())
    except OSError as exc:
        logger.warning("Session store schema upgrade could not list named profiles: %s", exc)
    return without_profiles_run_elsewhere(homes)


def upgrade_profile_store(name: str, home: Path, *, max_scan_bytes: Optional[int] = None) -> Optional[dict[str, Any]]:
    """Upgrade ``home``'s store when it lags and no gateway runs for it; the verb's report, or None when it did not
    run (no store, an empty file, a store this process serves, a running gateway, a backend without physical admin, or
    nothing to add). A lagging store larger than ``max_scan_bytes`` is not verified here: the report says ``deferred``
    and nothing is written.
    A store that cannot be read raises its typed store error; :func:`upgrade_idle_profile_stores` reports it."""
    from gateway.runtime_ownership import live_runtime_owner, process_ownership, runtime_lock_held_elsewhere
    from persistence.core.admin import AdminUnsupported
    from persistence_assembly import open_store_admin, profile_scope

    try:
        size = (home / "state.db").stat().st_size
    except FileNotFoundError:
        return None
    if size == 0 or process_ownership.owns(home):  # a gateway's own served stores are its to upgrade
        return None
    # The lock record outlives a released reservation (this process's own maintenance included): only a flock another
    # process holds, recorded as a runtime and not maintenance, is a running gateway.
    if runtime_lock_held_elsewhere(home) and live_runtime_owner(home) is not None:
        return None
    scope = profile_scope(home=home)
    admin = open_store_admin(scope, read_only=True)
    if isinstance(admin, AdminUnsupported):
        logger.info("Profile '%s': %s store has no schema upgrade; skipped", name, admin.backend_kind)
        return None
    if admin.schema_drift_reason() is None:
        return None
    if max_scan_bytes is not None:
        wal = home / "state.db-wal"  # committed pages not yet checkpointed are scanned too
        if size + (wal.stat().st_size if wal.exists() else 0) > max_scan_bytes:
            return {"upgraded": False, "error": None, "deferred": True}
    writer = open_store_admin(scope, read_only=False)
    if isinstance(writer, AdminUnsupported):
        return None
    report = writer.upgrade_declarative_schema()
    if report["error"]:
        logger.warning("Profile '%s': session store schema upgrade did not run: %s", name, report["error"])
    elif report["upgraded"]:
        logger.info("Profile '%s': session store schema brought up to date", name)
    return report


def upgrade_idle_profile_stores(*, max_scan_bytes: Optional[int] = None) -> dict[str, dict[str, Any]]:
    """Run :func:`upgrade_profile_store` for every profile; ``{name: report}`` for each profile the upgrade ran on or
    deferred. Never raises: a profile that fails is logged as a warning naming it and the error."""
    reports: dict[str, dict[str, Any]] = {}
    try:
        homes = _profile_homes()
    except Exception as exc:  # health: allow BLE001 -- an unreadable profiles root upgrades nothing
        logger.warning("Session store schema upgrade could not list profiles: %s", exc)
        return reports
    for name, home in homes:
        try:
            report = upgrade_profile_store(name, home, max_scan_bytes=max_scan_bytes)
        except Exception as exc:  # health: allow BLE001 -- one profile's failure never stops the others
            report = {"upgraded": False, "error": str(exc) or type(exc).__name__}
            logger.warning("Profile '%s': session store schema upgrade did not run: %s", name, report["error"])
        if report is not None:
            reports[name] = report
    return reports


def start_profile_store_upgrade() -> threading.Event:
    """Run :func:`upgrade_idle_profile_stores` on a daemon thread; the returned event is set when it finishes.
    A daemon, so a long integrity scan never holds up the process's exit; the DDL itself rolls back whole. The pass
    runs in an empty context: a caller inside a request or a profile scope never lends it that profile's home."""
    done = threading.Event()

    def run() -> None:
        try:
            contextvars.Context().run(upgrade_idle_profile_stores)
        finally:
            done.set()

    from agent.memory_provider import spawn_context_thread

    spawn_context_thread(run, name="profile-store-upgrade", daemon=True).start()
    return done
