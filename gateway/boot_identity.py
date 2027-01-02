"""Boot-vs-disk checkout identity for the cron admission skew guard.

A gateway serves the modules it imported at boot. An update that swaps the checkout
without discharging the restart obligation leaves cron fires constructing agents against
a stale cached class (the ``_adopted_turn`` AttributeError class, incident
``1a8d339058591bf8``). The authoritative gateway captures its boot checkout SHA once at
startup (``capture_boot_sha``, from the PID-claim seam in ``gateway/run_bootstrap.py``);
cron admission compares it against the checkout on disk now (``skew_refusal``) and holds
the fire — typed, never ``failed`` — until a restart restores them.

Fail open by construction: a missing or unreadable boot capture, an unresolvable disk SHA,
or an explicit remote gateway never holds a fire. A held fleet is worse than a stale one
for a homelab (design t_06dec010 §7).
"""
from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)

_BOOT_SHA_FILENAME = "boot_sha.json"


def _boot_sha_path():
    from hermes_constants import get_hermes_home

    return get_hermes_home() / "gateway" / _BOOT_SHA_FILENAME


def capture_boot_sha() -> None:
    """Record THIS process's boot checkout SHA (gateway start). The PID-claim winner is the
    authoritative gateway, so the capture always names the current boot. Never raises: a
    failed capture degrades the skew guard to fail-open, never blocks a start."""
    try:
        from hermes_cli.version_info import read_checkout_sha

        sha = read_checkout_sha()
        if not sha:
            return
        path = _boot_sha_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"sha": sha}), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        logger.debug("boot SHA capture failed; skew guard fails open", exc_info=True)


def read_boot_sha():
    """The captured boot SHA, or None when no capture exists or it is unreadable."""
    try:
        record = json.loads(_boot_sha_path().read_text(encoding="utf-8-sig"))
        sha = record.get("sha") if isinstance(record, dict) else None
        return sha if isinstance(sha, str) and sha else None
    except (OSError, ValueError):
        return None


def skew_refusal():
    """The typed skew hold message when the boot SHA differs from the disk HEAD, else None.

    None (fail open) covers: an explicit remote gateway (the local checkout says nothing
    about it), no boot capture, an unresolvable disk SHA, or SHAs in agreement.
    """
    if os.environ.get("HERMES_TUI_GATEWAY_URL", "").strip():
        return None
    boot = read_boot_sha()
    if boot is None:
        return None
    from hermes_cli.version_info import installed_commit_sha

    disk = installed_commit_sha()
    if disk is None or disk == boot:
        return None
    return (
        f"code skew: gateway serves {boot[:12]}, disk {disk[:12]}; restart required — "
        "the running gateway never imported the checkout now on disk, so a fire would "
        "build agents against stale modules. Discharge the restart obligation with "
        "`hermes gateway restart`."
    )