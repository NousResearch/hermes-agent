"""Which old Bot Chat rows the scheduler delivered, proven from the stores.

Reports delivered before producers declared a presentation share their row kind with prompts people sent
through the API, and anyone can paste a report, so neither the kind nor the text says who wrote a row.
The row's ``gateway_input_owner`` does: it hashes the route and ``bot:<delivery id>``, and the delivery id
hashes the job and the run. A run in the cron ledger, the admission under its id and the row's owner
therefore agree for a delivered report only. Both hashes are spelled out here because they are the
stored format of those releases. No proof (the run left the ledger, the home moved) leaves a row as it is.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any, Iterator

from session_rules.bot_chat_cron import is_undeclared_cron_brief
from session_rules.display_kinds import notice_presentation

logger = logging.getLogger(__name__)


def _owner_of(message: Any) -> str | None:
    if not isinstance(message, dict) or not is_undeclared_cron_brief(message):
        return None
    metadata = message.get("display_metadata")
    owner = metadata.get("gateway_input_owner") if isinstance(metadata, dict) else None
    return owner if isinstance(owner, str) else None


def _delivery_ids(home: Path) -> Iterator[str]:
    """The Bot Chat delivery id every run still in a ledger of this machine's profiles would have used."""
    from hermes_cli.profiles import _get_profiles_root
    root = _get_profiles_root()
    for source in dict.fromkeys(path.resolve() for path in (home, root.parent, *root.glob("*"))):
        ledger = source / "cron" / "executions.db"
        if not ledger.is_file():
            continue
        with closing(sqlite3.connect(f"{ledger.as_uri()}?mode=ro", uri=True, timeout=1)) as conn:
            runs = conn.execute("SELECT job_id, id FROM executions").fetchall()
        for job_id, run_id in runs:
            identity = json.dumps([str(source), job_id, run_id, str(home)], ensure_ascii=False, separators=(",", ":"))
            yield hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _delivered(home: Path, wanted: set[str]) -> set[str]:
    from persistence_assembly import open_persistence_reader
    found: set[str] = set()
    with open_persistence_reader(home) as store:
        for delivery_id in _delivery_ids(home):
            request_id = f"bot:{delivery_id}"
            for row in store.admissions.match(request_id=request_id):
                chat = row.target_session_id
                for profile in (None, home.name if home.parent.name == "profiles" else "default"):
                    route = json.dumps(["local", profile, None, chat, None, request_id])
                    found.add(str(uuid.uuid5(uuid.NAMESPACE_URL, route)))
            if wanted <= found:
                break
    return found & wanted


def declare_delivered_reports(messages: list, home: Path | str | None) -> list:
    """*messages* with each old report the scheduler provably delivered declared a notice, as new ones are
    stored. A display copy: the stored rows and what the model reads do not change."""
    wanted = {owner for message in messages if (owner := _owner_of(message))}
    if not wanted:
        return messages
    from hermes_constants import get_hermes_home
    try:
        delivered = _delivered(Path(home or get_hermes_home()).resolve(), wanted)
    except Exception:  # unreadable evidence is no evidence; the history still opens
        logger.debug("old cron reports left as stored: no readable delivery record", exc_info=True)
        return messages
    return [{**message, "display_metadata": {**message["display_metadata"], **notice_presentation()}}
            if _owner_of(message) in delivered else message for message in messages]
