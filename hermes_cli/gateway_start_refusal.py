"""A gateway's own reason for refusing to start, left for the client that asked for the start.

A service manager keeps a start's exit to itself, and a dead child says only that it died, so the refusing gateway
writes its reason to ``<home>/logs/gateway-start-refusal.json``. Only a refusal every start of that build repeats
belongs here: a client that reads one stops waiting. A record explains the starts asked for before it was written,
never a later failure, so nothing has to delete it.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time

from utils import atomic_json_write

logger = logging.getLogger(__name__)

# The ``drain_reason`` of a gateway that refused with its control socket already up: its record explains the drain.
START_REFUSED = "start_refused"


@dataclass(frozen=True)
class StartRefusal:
    reason_code: str
    detail: str


def _record_path(home: Path) -> Path:
    return home / "logs" / "gateway-start-refusal.json"


def record_start_refusal(home: Path, reason_code: str, detail: str) -> bool:
    """Best effort: the boot already fails with the refusal itself. False: it could not be written."""
    path = _record_path(home)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(path, {"at": time.time(), "reason_code": reason_code, "detail": detail})
        return True
    except OSError:
        logger.debug("could not record why the gateway refused to start", exc_info=True)
        return False


def start_refusal_since(home: Path, asked_at: float) -> StartRefusal | None:
    """The refusal *home*'s gateway recorded since *asked_at* (``time.time()``), else None."""
    try:
        record = json.loads(_record_path(home).read_text(encoding="utf-8-sig"))
        written, reason_code, detail = record["at"], record["reason_code"], record["detail"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not (isinstance(written, (int, float)) and isinstance(reason_code, str) and isinstance(detail, str)):
        return None
    # A clock set back leaves an old record in the future: that one is not this start's either.
    return StartRefusal(reason_code, detail) if asked_at <= written <= time.time() else None
