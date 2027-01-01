"""The ``inbox`` delivery target: a finished cron run's own session filed into its profile's Inbox.

The run session the scheduler already created for this fire (``gateway/session_cron.py``) IS the inbox
item: nothing is copied. Filing stamps one marker on that row's ``model_config`` (``cron_inbox``: job id,
job name, delivery time and a preview of the final response) and marks the row unread through the same
``last_read_at`` watermark every session uses, so read state is backend-side and shared by every client
(Desktop, the Web app, a future mobile app). ``gateway/session_inbox.py`` serves the list and mark-read
RPCs and the one-time continuation of a finished item as an interactive chat.

Default: a job created from a Desktop/Web chat that is not the canonical Bot Chat, with ``deliver``
omitted or ``origin``, delivers to ``inbox`` (``default_deliver``; the cronjob tool skips it for a
script-only job, which writes no run session). Bot Chat origins keep bot-chat delivery; CLI/TUI
origins keep the local-chat note.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Optional

logger = logging.getLogger("cron.scheduler")

INBOX_PLATFORM = "inbox"
# ``model_config`` key of a filed run session; its presence is what makes the row an inbox item.
INBOX_MARKER = "cron_inbox"
PREVIEW_CHARS = 280
# Creation sources whose non-Bot-Chat jobs default to the inbox (``gateway.session_policy.SURFACES``
# labels). Data, not code: a client with its own inbox surface adds its label here.
INBOX_DEFAULT_SOURCES = frozenset({"gui"})


def is_inbox_token(part: str) -> bool:
    return (part or "").strip().lower() == INBOX_PLATFORM


def script_job_error(no_agent: bool, *delivers: Optional[str]) -> Optional[str]:
    """The refusal for an ``inbox`` target on a script-only job, else None: a ``no_agent`` fire writes
    no run session, so filing would fail on every fire."""
    if no_agent and any(is_inbox_token(part) for deliver in delivers for part in str(deliver or "").split(",")):
        return ("deliver 'inbox' needs an agent run: a no_agent (script-only) job writes no run session "
                "for the Inbox to file, so every fire would fail delivery. Use 'local', 'origin' or a "
                "platform target instead.")
    return None


def inbox_target() -> dict:
    return {"platform": INBOX_PLATFORM, "chat_id": "", "thread_id": None}


def target_for(job: dict, creating_chat: Callable[[], Optional[dict]]) -> Optional[dict]:
    """The Inbox target, or the chat that created the job for a fire that failed before its run session
    existed (a refused admission): that notice has nothing to file, and ``origin`` is where it went before
    the Inbox default. A job not firing (no execution id) resolves to the Inbox."""
    if not job.get("execution_id"):
        return inbox_target()
    from persistence_assembly import open_persistence, profile_scope
    if _run_session(open_persistence(profile_scope()), job):
        return inbox_target()
    logger.info("Job '%s': no run session to file into the Inbox; delivering to its creating chat", job.get("id"))
    return creating_chat()


def default_deliver(deliver: Optional[str]) -> Optional[str]:
    """``inbox`` for an omitted / ``origin`` deliver created from a Desktop/Web chat that is not the
    canonical Bot Chat (the creating turn's frozen policy says which surface it is); else *deliver*."""
    if deliver not in (None, "", "origin"):
        return deliver
    from gateway.session_policy import active_policy
    policy = active_policy()
    if policy is None or policy.source not in INBOX_DEFAULT_SOURCES or _in_bot_chat():
        return deliver
    return INBOX_PLATFORM


def _in_bot_chat() -> bool:
    """Whether the creating session is the profile's canonical Bot Chat (titled exactly ``Bot Chat``)."""
    from gateway.session_context import get_session_env
    from bots.roster_probe import BOT_CHAT_TITLE
    session_id = get_session_env("HERMES_SESSION_ID")
    if not session_id:
        return False
    try:
        from persistence_assembly import open_persistence, profile_scope
        store = open_persistence(profile_scope())
        lineage_root = store.lineage.lineage(session_id)
        ids = {session_id, *(lineage_root or ())}
        return any(store.sessions.get_title(sid) == BOT_CHAT_TITLE for sid in ids)
    except Exception:  # health: allow BLE001 -- an unreadable title keeps the default delivery
        # Fail CLOSED: an unreadable title cannot prove this is NOT the canonical Bot Chat, and filing
        # there would move a human conversation's turns into the Inbox. Keep the job's own target, which
        # is what an old profile without the marker gets.
        logger.warning("inbox default: Bot Chat check failed for %s; keeping the requested deliver target",
                       session_id, exc_info=True)
        return True


def file_run(job: dict, content: str, *, for_failure: bool = False) -> Optional[str]:
    """File this fire's run session into the inbox. None once filed, else the error. A failure is marked,
    except the notice that a finished run's result could not be sent elsewhere: that run did not fail."""
    from persistence_assembly import open_persistence, profile_scope
    store = open_persistence(profile_scope())
    session_id = _run_session(store, job)
    if not session_id:
        return "inbox: this run has no session to file"
    from cron.scheduler_failure_copy import is_failure_notice
    from gateway.text_preview import plain_preview
    # Cleaned before the cut, while line breaks still tell a list or table from text. A notice stays verbatim.
    text = str(content or "")
    preview = (" ".join(text.split()) if is_failure_notice(text) else plain_preview(text))[:PREVIEW_CHARS].rstrip()
    # Write at the conversation's LIVE TIP, not at the id the run started with: a run that compressed
    # continues on a child, and the scheduled output belongs to the transcript the user will open. The
    # tip is returned so the unread watermark lands on the same row.
    tip = store.sessions.patch_model_config_at_tip(session_id, {INBOX_MARKER: {
        "job_id": job.get("id"), "job_name": job.get("name") or job.get("id"),
        "delivered_at": time.time(), "preview": preview, "preview_plain": True,
        **({"failed": True} if for_failure and not job.get("_delivery_failure_notice") else {})}})
    store.sessions.set_read(tip, False)
    return None


def _run_session(store, job: dict) -> Optional[str]:
    """This fire's run session: the job's run whose execution is this fire's (delivery runs in the
    firing scheduler's thread, outside the owner's execution context)."""
    from persistence.conversation.sessions import SessionWindow
    execution_id = job.get("execution_id")
    if not execution_id:
        return None
    runs = store.sessions.list_cron_job_runs(str(job["id"]), SessionWindow(limit=20))
    return next((str(run.entry.session.session_id) for run in runs if run.cron_execution_id == execution_id), None)
