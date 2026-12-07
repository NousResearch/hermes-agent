"""Shared leaf helpers for the ``hermes update`` modules (no Hermes imports; no cycle)."""

import logging
import sys
from contextlib import contextmanager

# Log-record parity with the origin module.
logger = logging.getLogger("hermes_cli.update_cmd")


def _record_stop(reason: str, *, without_receipt: str | None = None) -> None:
    """Name the exit about to stop this update as one closed token (see update_receipt.record_stop_reason).

    ``without_receipt`` (``refused``/``failed``) is for an exit that fires before the receipt
    opens: a metrics row only. The receipt module is read from ``sys.modules``, never imported:
    an older updater can load this tree after the swap while its own, older ``update_receipt``
    (without these calls) stays loaded.
    """
    receipt = sys.modules.get("hermes_cli.update_receipt")
    if without_receipt is None:
        record = getattr(receipt, "record_stop_reason", None)
        if record is not None:
            record(reason)
    elif (record := getattr(receipt, "record_stop_without_receipt", None)) is not None:
        record(reason, without_receipt)


@contextmanager
def _best_effort(message: str):
    """Run a non-critical update step; swallow ``Exception`` and log it at debug.

    The updater must never die on bookkeeping (receipt, notices, cache seeds):
    ``message`` is the ``%s``-style debug line the inline ``try/except`` used.
    """
    try:
        yield
    except Exception as exc:
        logger.debug(message, exc)


def _announce_force_venv_noop(args) -> None:
    """Say out loud that ``--force-venv`` did nothing, when a real apply was started with it (#124907).

    The flag stays parseable for old Windows scripts, but the venv-holder refusal it was documented
    to bypass is retired (PM prepares dependency generations instead of mutating a running venv), so
    a scripted run must not believe a guard was bypassed. ``--force`` is deliberately not mentioned:
    it still stops the owned gateways at once on Linux/macOS.
    """
    if getattr(args, "force_venv", False):
        print("→ --force-venv is accepted for compatibility and currently does nothing "
              "(updates no longer refuse on processes running from the venv).")
        print()
