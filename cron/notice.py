"""What a connected destination (email, Telegram, Slack, ...) receives for a finished cron run.

Two independent knobs: the global push flag (``cron.delivery.notify``: whether a live send rings)
and the per-routine ``notice`` override (``cron.jobs_tristate.NOTICE_MODES``): the whole report
(``full``, the default), a link to the run's Inbox item, a short preview plus that link, or nothing.
The notice shapes only result deliveries to connected destinations: the Inbox, a room, Bot Chat
and a local chat always get the whole report, and a failure alert is never shaped or muted by it.
"""
from __future__ import annotations

from typing import Optional

from cron import inbox
from hermes_constants import get_hermes_home, profile_name_for_home


def push_enabled(cfg: Optional[dict]) -> bool:
    """Resolve ``cron.delivery.notify`` (default True). Only an explicit ``False`` disables; a
    missing/malformed section keeps the default so a typo cannot silently mute briefs."""
    try:
        cron_cfg = (cfg or {}).get("cron")
        delivery_cfg = cron_cfg.get("delivery") if isinstance(cron_cfg, dict) else None
        return not isinstance(delivery_cfg, dict) or delivery_cfg.get("notify", True) is not False
    except Exception:
        return True


def result_link(job: dict) -> Optional[str]:
    """The run's Inbox item as a ``hermes://open/<session>`` link (opens it in Hermes Desktop), or
    None when this fire has no run session. A non-default profile rides as ``?profile=``."""
    from persistence_assembly import open_persistence, profile_scope
    session_id = inbox._run_session(open_persistence(profile_scope()), job)
    if not session_id:
        return None
    profile = profile_name_for_home(get_hermes_home())
    return f"hermes://open/{session_id}" + (f"?profile={profile}" if profile not in (None, "default") else "")


def finish_delivery(job: dict, *, all_suppressed: bool, notice_text: Optional[str],
                    delivery_errors: list, policy_drop_errors: list) -> None:
    # Filter-time drops apply to every target; report them once. A run whose every target was
    # suppressed sent nothing, so there is no drop to report; nor does a reduced notice, which
    # sends connected destinations no attachments at all.
    if all_suppressed:
        job["_notification_all_targets_suppressed"] = True
    elif notice_text is None:
        delivery_errors.extend(policy_drop_errors)


def connected_text(job: dict, report: str, *, for_failure: bool) -> Optional[str]:
    """The text a connected destination gets instead of the report: None = send the report as
    usual, ``""`` = send nothing (``silent``), else the notice."""
    mode = job.get("notice")
    if for_failure or mode in (None, "full"):
        return None
    if mode == "silent":
        return ""
    link = result_link(job)
    where = f"Full report in your Hermes Inbox: {link}" if link else "Full report in your Hermes Inbox."
    name = job.get("name") or job.get("id")
    if mode == "link":
        return f"{name} finished. {where}"
    text = " ".join(str(report or "").split())
    preview = text if len(text) <= inbox.PREVIEW_CHARS else text[: inbox.PREVIEW_CHARS].rstrip() + "…"
    return f"{name} finished:\n{preview}\n\n{where}"
