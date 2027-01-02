"""What watching is doing now, for ``hermes connectors watch`` and the ``awareness.status`` RPC."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Optional

from awareness import consent, store
from awareness.check import limits
from awareness.feeds import FEEDS
from cron import jobs
from hermes_time import now as hermes_now


def _iso(epoch: Optional[float]) -> Optional[str]:
    return datetime.fromtimestamp(epoch, UTC).isoformat(timespec="seconds") if epoch else None


def _next_digest(now: datetime) -> str:
    due = datetime.combine(now.date(), limits().digest_at, now.tzinfo)
    return (due if now < due else due + timedelta(days=1)).isoformat(timespec="seconds")


def status() -> dict[str, Any]:
    accounts = consent.watched()
    if not accounts:  # nothing watched: no store is created just to say so
        return {"accounts": [], "watchable_apps": list(FEEDS), "alerts_today": 0, "waiting_for_digest": 0,
                "next_digest_at": None, "watch_refusal": consent.refusal()}
    now = hermes_now()
    job = consent.find_job()
    paused = job is None or not jobs.is_job_runnable(job)
    rows = {account.key: store.account_row(account.key) for account in accounts}
    called = consent.names(accounts)
    today = store.runs("alert", now.date().isoformat())
    return {
        "accounts": [{
            "key": a.key, "label": called[a.key], "app": a.app or rows[a.key].get("app"), "connection_id": a.connection_id,
            "mcp_server": a.mcp_server, "last_ok_at": _iso(rows[a.key].get("last_ok_at")),
            "error": rows[a.key].get("error"), "sign_in": bool(rows[a.key].get("sign_in")), "paused": paused} for a in accounts],
        "watchable_apps": list(FEEDS), "alerts_today": today.get("ok", 0) + today.get("open", 0),
        "waiting_for_digest": store.count("digest"), "next_digest_at": _next_digest(now), "watch_refusal": None}
