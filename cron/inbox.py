"""The ``inbox`` delivery target: a finished cron run's own session filed into its profile's Inbox.

An agent run's session IS the inbox item. An explicit script report has no agent session, so the
profile owner reserves a finished one when draining the queue. Both use ``cron_inbox`` (job id,
job name, delivery time and a preview of the final response) and mark the row unread through the same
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
from pathlib import Path
from typing import Optional

from cron.jobs_normalize import _normalize_deliver_value

logger = logging.getLogger("cron.scheduler")

INBOX_PLATFORM = "inbox"
OWNER_PENDING = "inbox: waiting for profile owner"
# ``model_config`` key of a filed run session; its presence is what makes the row an inbox item.
INBOX_MARKER = "cron_inbox"
PREVIEW_CHARS = 280
# Creation sources whose non-Bot-Chat jobs default to the inbox (``gateway.session_policy.SURFACES``
# labels). Data, not code: a client with its own inbox surface adds its label here.
INBOX_DEFAULT_SOURCES = frozenset({"gui"})


def is_inbox_token(part: str) -> bool:
    return (part or "").strip().lower() == INBOX_PLATFORM


def script_job_error(no_agent: bool, deliver, failure_deliver, *, inherited=False) -> Optional[str]:
    """Do not turn an agent job's GUI default into script publication by accident."""
    if not no_agent:
        return None
    success = _normalize_deliver_value(deliver)
    failure = _normalize_deliver_value(failure_deliver)
    if any(is_inbox_token(part) for part in failure.split(',')):
        return "no_agent jobs cannot file failures in the Inbox."
    if any(is_inbox_token(part) for part in success.split(',')) and (inherited or not is_inbox_token(success)):
        return "For a no_agent report, explicitly set deliver to 'inbox' alone."
    return None


def inbox_target() -> dict:
    return {"platform": INBOX_PLATFORM, "chat_id": "", "thread_id": None}


def target_for(job: dict, creating_chat: Callable[[], Optional[dict]]) -> Optional[dict]:
    """The Inbox target, or the chat that created the job for a fire that failed before its run session
    existed (a refused admission): that notice has nothing to file, and ``origin`` is where it went before
    the Inbox default. A job not firing (no execution id) resolves to the Inbox."""
    if job.get("no_agent") or not job.get("execution_id"):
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


def script_inbox(job: dict) -> bool:
    """Only a standalone, explicitly selected success lane can publish a script report."""
    return bool(job.get('no_agent') and is_inbox_token(_normalize_deliver_value(job.get('deliver'))))


def script_failure(job: dict, output: str) -> str:
    """Keep diagnostics out of manual replies and notices without merging unrelated failures."""
    if not script_inbox(job):
        return output
    from cron.incidents import script_failure_key

    job['_script_failure_key'] = script_failure_key(output)
    return 'Script failed; see local cron output.'


def script_workdir(value: object) -> Optional[str]:
    """Only reuse a canonical job directory, never resolve a relative path or follow a replaced link."""
    if not isinstance(value, str) or not Path(value).is_absolute():
        return None
    path = Path(value)
    try:
        return value if path.is_dir() and str(path.resolve(strict=True)) == value else None
    except (OSError, RuntimeError, ValueError):
        return None


def _marker(job: dict, content: str) -> dict:
    return {INBOX_MARKER: {
        "job_id": job.get("id"), "job_name": job.get("name") or job.get("id"),
        "delivered_at": time.time(), "preview": " ".join(str(content or "").split())[:PREVIEW_CHARS]}}


def file_run(job: dict, content: str) -> Optional[str]:
    """File this fire's run session into the inbox. None once filed, else the error."""
    from persistence_assembly import open_persistence, profile_scope
    if job.get('no_agent'):
        from gateway.session_cron import file_script_report
        from hermes_constants import get_hermes_home
        from persistence.authority.bindings import FinishedReport
        from persistence.core.errors import AuthorityRefusal
        if not script_inbox(job) or not job.get('execution_id'):
            return 'inbox: missing script delivery identity'
        marker = _marker(job, content)
        marker[INBOX_MARKER]['script_execution_id'] = job['execution_id']
        try:
            return file_script_report(get_hermes_home(), job['id'], job['execution_id'],
                                      FinishedReport(content, marker), workdir=script_workdir(job.get('workdir')))
        except AuthorityRefusal as exc:
            if exc.reason in {'runtime_retired', 'stale_epoch'}:
                return OWNER_PENDING
            raise
    store = open_persistence(profile_scope())
    session_id = _run_session(store, job)
    if not session_id:
        return "inbox: this run has no session to file"
    # Write at the conversation's LIVE TIP, not at the id the run started with: a run that compressed
    # continues on a child, and the scheduled output belongs to the transcript the user will open. The
    # tip is returned so the unread watermark lands on the same row.
    tip = store.sessions.patch_model_config_at_tip(session_id, _marker(job, content))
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
