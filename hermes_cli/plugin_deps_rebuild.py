"""Rebuild enabled plugins' Python packages for a sealed (Store/MSIX) payload's new install (#168426, #167508).

The payload folder carries its version, so every Store update starts a new install key
(``pm.environments.install_key``) with no dependency environment: plugins whose packages were
built for the previous key (DingTalk after it left core, a memory provider) stop importing. A key
carried across versions would select a generation built for the old payload's Python and core
packages, so the new key's environment is rebuilt instead.

One rebuild per install, whatever the number of profiles: boot maintenance (per profile) only
starts a detached child when no rebuild holds the install-wide claim, no failure is in its
backoff window and PM's environment is not current. The child takes the claim without waiting,
rechecks currency under it, runs PM's sync and records completion only once PM reports the
environment current. A failure is recorded with a doubling backoff and the boot step stays owed.
After a verified rebuild, the previous keys' state is reclaimed by PM's own orphan collector
(retention-, lock- and lease-aware), off the boot path.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)

OWED_MESSAGE = ("Plugins' Python packages were not rebuilt after the app update (%s). Run `hermes pm install`, "
                "then restart Hermes.")
_RETRY_SECONDS = 3600.0
_RETRY_MAX_SECONDS = 7 * 24 * 3600.0


def _state_dir() -> Path:
    from pm import paths
    from pm.environments import install_state_dir

    return install_state_dir(paths.repo_root())


def record_path() -> Path:
    return _state_dir() / "plugin-deps-rebuild.json"


def _claim_path() -> Path:
    return _state_dir() / "locks" / "plugin-deps-rebuild.lock"


def read_record() -> dict:
    try:
        data = json.loads(record_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_record(**fields) -> None:
    path = record_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({**fields, "at": time.time()}), encoding="utf-8")
    os.replace(tmp, path)


def in_backoff(record: dict) -> bool:
    if record.get("state") != "failed":
        return False
    failures = min(int(record.get("failures") or 1), 32)
    window = min(_RETRY_SECONDS * 2 ** (failures - 1), _RETRY_MAX_SECONDS)
    return time.time() - float(record.get("at") or 0) < window


def _try_claim() -> int | None:
    """The install-wide rebuild claim, without waiting; None while another process holds it."""
    from pm.filesystem import lock_path

    try:
        return lock_path(_claim_path(), timeout=0, create_dir=True)
    except OSError:
        return None


def claim_free() -> bool:
    fd = _try_claim()
    if fd is None:
        return False
    os.close(fd)
    return True


def step() -> dict:
    """Boot-maintenance step: start the rebuild when owed; ``owed`` until a rebuild is verified."""
    import pm
    from pm.install import lazy_installs_allowed, sealed
    from pm.workspace import enabled_member_dirs

    if not sealed():
        return {"ok": True, "skipped": "not a sealed payload"}
    if not enabled_member_dirs():
        return {"ok": True, "skipped": "no enabled plugin needs packages"}
    if pm.venv_is_current():
        return {"ok": True, "skipped": "current"}
    if not lazy_installs_allowed():
        logger.warning(OWED_MESSAGE, "security.allow_lazy_installs is off")
        return {"ok": True, "skipped": "lazy-installs-disabled"}
    record = read_record()
    if in_backoff(record):
        return {"ok": True, "owed": True, "skipped": "backoff", "error": record.get("error")}
    if not claim_free():
        return {"ok": True, "owed": True, "skipped": "in-flight"}
    from hermes_cli._launchers import runtime_command
    from hermes_cli.default_plugins import _popen_detached
    from pm.paths import install_root

    try:
        _popen_detached(runtime_command(install_root(), ("--scope", "plugin-deps"), module="hermes_cli.post_update"))
    except OSError as exc:  # not started: owed, and retried after the same backoff as a failed rebuild
        return {**_failed(f"could not start the rebuild: {exc}"), "owed": True}
    return {"ok": True, "owed": True, "started": True}


def rebuild() -> dict:
    """The detached child. Exits without work when another rebuild holds the claim."""
    import pm

    fd = _try_claim()
    if fd is None:
        return {"ok": True, "skipped": "in-flight"}
    try:
        # Rechecked under the claim: a child launched before another one's failure was recorded must wait
        # out that backoff like a boot would, not retry at once.
        if in_backoff(record := read_record()):
            return {"ok": True, "skipped": "backoff", "error": record.get("error")}
        if not pm.venv_is_current():
            try:
                # Not explicit: a deliberate `hermes pm install` holding PM's lock is waited for a bounded time,
                # never indefinitely; that refusal is a failure like any other and stays owed.
                pm.sync_venv(explicit=False)
            except Exception as exc:  # health: allow BLE001 -- a detached child records and reports, never raises
                return _failed(str(exc))
            if not pm.venv_is_current():
                return _failed("the rebuilt environment does not match this app's plugins")
        _write_record(state="done")
    finally:
        os.close(fd)
    logger.info("Rebuilt plugins' Python packages for this app version; restart Hermes to load them.")
    _reclaim_previous_installs()
    return {"ok": True}


def _failed(error: str) -> dict:
    failures = int(read_record().get("failures") or 0) + 1
    _write_record(state="failed", failures=failures, error=error)
    logger.warning(OWED_MESSAGE, error)
    return {"ok": False, "error": error}


def _reclaim_previous_installs() -> None:
    """Earlier Store versions' state (their payload folders are gone) through PM's orphan collector."""
    try:
        from pm.environments import installs_root
        from pm.install_states import collect_orphan_install_states

        reclaimed = collect_orphan_install_states(installs_root())
        if reclaimed:
            logger.info("Reclaimed %d dependency state dir(s) of earlier app versions", len(reclaimed))
    except Exception:  # health: allow BLE001 -- reclaiming space never fails a finished rebuild
        logger.debug("Orphan install-state reclaim failed", exc_info=True)
