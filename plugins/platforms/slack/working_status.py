"""Log a rejected Slack working-status update without exposing its response body.

The typing refresh re-sends the status every few seconds for the whole turn, so a write Slack
rejects fails on every tick. The first rejection per (workspace, Slack error) is a WARNING that
names the method and Slack's error code; repeats stay at DEBUG.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)


def log_status_failure(
    warned: set[tuple[str, str]], team_id: str, fail_label: str, exc: Exception) -> None:
    """WARNING the first time ``team_id`` hits this error, DEBUG after; ``warned`` holds the (team,
    error) pairs already reported. The error is Slack's ``error`` field, else the exception type."""
    response = getattr(exc, "response", None)  # SlackApiError: a SlackResponse (``.data``) or dict
    payload = response if isinstance(response, dict) else getattr(response, "data", None)
    # Exception strings include the full Slack response. Log only a short code, even at DEBUG.
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", error):
        error = type(exc).__name__
    key = (team_id, error)
    level = logging.DEBUG if key in warned else logging.WARNING
    warned.add(key)
    logger.log(level, "[Slack] assistant.threads.setStatus %s (%s) in workspace %s; "
               "working-status line not updated", fail_label, error, team_id or "-")
