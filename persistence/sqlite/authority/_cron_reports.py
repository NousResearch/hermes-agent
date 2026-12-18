"""SQLite steps shared by cron report preflight, admission and materialization."""
import time

from persistence.authority.cron_reports import REPORT_PRINCIPAL, REPORT_RECEIPT_PREFIX
from persistence.core.errors import AuthorityRefusal
from session_rules.legacy_local import same_owner

from ..conversation._store.detached_results import append_completion_note
from ..conversation._store.local import API_BINDING_PREFIX, POLICY_PREFIX
from ..conversation.sessions import session_record
from ..gateway import _web_push_policy, _web_push_store
from ._binding_history import authorize_history, same_history_owner
from ._runtime import _session


def checked_target(conn, root, target):
    from ._admission_store import _canonical_chain

    chain = _canonical_chain(conn, root)
    if target.pinned not in chain:
        raise AuthorityRefusal("not_found")
    tip = chain[-1]
    anchor = _session(conn, root)
    bound = conn.execute(
        "SELECT 1 FROM state_meta WHERE key IN (?,?) AND json_valid(value)",
        (POLICY_PREFIX + root, API_BINDING_PREFIX + root),
    ).fetchone()
    if not bound and not (anchor["session_key"] and target.has_message_route(session_record(dict(anchor)))):
        raise AuthorityRefusal("session_read_only")
    for sid in {root, target.pinned, tip}:
        row = _session(conn, sid)
        if row["profile_name"] not in (None, "", target.profile):
            raise AuthorityRefusal("profile_mismatch")
        if row["source"] in {"cron", "subagent"} or not same_history_owner(conn, root, sid, target.owner):
            raise AuthorityRefusal("permission_denied")
        if not (same_owner(row["user_id"], target.actor.subject, target.owner)
                or authorize_history(conn, target.actor, sid, owner=target.owner)):
            raise AuthorityRefusal("permission_denied")
    return tip


def materialize(holder, conn, root, queued, target, candidates):
    if queued["principal_id"] != REPORT_PRINCIPAL:
        raise AuthorityRefusal("permission_denied")
    payload = queued["payload"]
    descriptor = payload["cron_report_v1"]
    if descriptor["pinned"] != target.pinned:
        raise AuthorityRefusal("permission_denied")
    event_id = descriptor["id"]
    frame = None
    try:
        tip = checked_target(conn, root, target)
    except AuthorityRefusal as exc:
        if exc.reason not in {"not_found", "permission_denied", "profile_mismatch", "session_read_only"}:
            raise
        status, outcome = "undelivered", "rejected"
    else:
        note = append_completion_note(holder, tip, queued["admission_id"], payload["text"],
                                      "internal_notification", {"cron_report": event_id}, connection=conn)
        _enqueue(conn, root, note, event_id, target.actor.subject, candidates)
        timestamp = conn.execute("SELECT timestamp FROM messages WHERE id=?", (note,)).fetchone()[0]
        frame = {"id": event_id, "row_id": note, "content": payload["text"], "timestamp": timestamp}
        status, outcome = "materialized", "completed"
    conn.execute("INSERT INTO state_meta(key,value) VALUES (?,?)", (REPORT_RECEIPT_PREFIX + event_id, status))
    conn.execute("UPDATE session_admissions SET payload_json=json_remove(payload_json,'$.text') WHERE admission_id=?",
                 (queued["admission_id"],))
    return outcome, frame


def _enqueue(conn, root, note, event_id, owner, candidates):
    if not candidates or not _web_push_policy.turn_alert_allowed(conn, root):
        return
    now = time.time()
    for candidate in candidates:
        row = _web_push_store.subscription(conn, candidate["device"], candidate["owner"], candidate["login"],
                                          candidate["vapid"], candidate["grant"])
        if (row is not None and row["authority_owner"] == owner and row["version"] == candidate["version"]
                and row["profile_grant"] == candidate["profile_grant"]):
            _web_push_store.enqueue_report(conn, root, note, event_id, owner, row, now)
