"""Opt-in record of the browser's URL decisions (``browser.decision_log``, off by default).

One JSON line per decision in ``<HERMES_HOME>/logs/browser_decisions.jsonl``: time, host, decision
(``allow`` / ``deny`` = the website blocklist / ``blocked`` = a safety floor) and the floor's name. Never
the URL path, query, fragment or userinfo, page text, cookies or form values: the log answers "which
sites did the agent open or get refused" without keeping what was in them. Lines older than 30 days are
dropped whenever a new one is written. ``hermes browser decisions`` shows it, ``--clear`` deletes it.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Optional

from browser.session_cloud import browser_cfg
from hermes_constants import get_hermes_home
from utils.env import is_truthy_value

logger = logging.getLogger(__name__)

RETENTION_S = 30 * 24 * 3600
_FILENAME = "browser_decisions.jsonl"
_lock = threading.Lock()


def log_path() -> Path:
    return get_hermes_home() / "logs" / _FILENAME


def enabled() -> bool:
    return bool(browser_cfg("decision_log", False, is_truthy_value))


def decision_host(url: str) -> str:
    """The URL's host only (lowercased, no port, userinfo, path, query or fragment)."""
    try:
        parts = urllib.parse.urlsplit(url if "://" in url else "//" + url.lstrip("/\\"))
        return (parts.hostname or "").strip(".") or "unknown"
    except ValueError:
        return "unknown"


def _fresh(line: str, cutoff: float) -> bool:
    try:
        return float(json.loads(line).get("ts", 0)) >= cutoff
    except (ValueError, AttributeError, TypeError):
        return False


def _prune(path: Path, cutoff: float) -> None:
    """Rewrite ``path`` without lines older than ``cutoff``; cheap no-op when the oldest line is fresh."""
    try:
        with path.open(encoding="utf-8-sig") as fh:
            first = fh.readline()
            if not first or _fresh(first, cutoff):
                return
            kept = [line for line in [first, *fh] if _fresh(line, cutoff)]
    except FileNotFoundError:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(kept), encoding="utf-8")
    os.replace(tmp, path)


def record(url: str, decision: str, reason: str = "", *, now: Optional[float] = None) -> None:
    """Append one decision when ``browser.decision_log`` is on. Never raises into the browser path."""
    try:
        if not enabled():
            return
        ts = time.time() if now is None else now
        entry = {"ts": round(ts, 3), "host": decision_host(url), "decision": decision}
        if reason:
            entry["reason"] = reason
        path = log_path()
        with _lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            _prune(path, ts - RETENTION_S)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True) + "\n")
    except (OSError, ValueError) as exc:  # logging must never block or break browsing
        logger.debug("browser decision log write failed: %s", exc)


def read_entries(*, now: Optional[float] = None) -> list[dict]:
    """Entries within the retention window, oldest first."""
    cutoff = (time.time() if now is None else now) - RETENTION_S
    try:
        lines = log_path().read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return []
    return [json.loads(line) for line in lines if _fresh(line, cutoff)]


def clear() -> bool:
    """Delete the log; True when there was one."""
    with _lock:
        try:
            log_path().unlink()
            return True
        except FileNotFoundError:
            return False
