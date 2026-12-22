"""Profile database state. The admission and settlement callers own their transactions."""
from hashlib import sha256
import time
from uuid import uuid4

from persistence.gateway.web_push import PREVIEW_ANSWER_SOURCE_LIMIT, PREVIEW_TITLE_SOURCE_LIMIT


GRACE_SECONDS = 3
TTL_SECONDS = 3600
_FAILURE_PREVIEW = "The response could not be completed."


def device_grant(conn, device):
    row = conn.execute("SELECT owner, generation, login FROM web_push_devices WHERE device=?", (device,)).fetchone()
    return tuple(row) if row is not None else (None, 0, None)


def enroll_device(conn, device, owner, login, profile):
    current, grant, recorded_login = device_grant(conn, device)
    # A different owner may take over only after a known login generation has ended.
    if current not in (None, owner) and recorded_login in (None, login):
        return None
    if current is not None and recorded_login != login:
        grant += 1
    conn.execute("""INSERT INTO web_push_devices (device,owner,generation,login) VALUES (?,?,?,?)
                    ON CONFLICT(device) DO UPDATE SET
                    owner=excluded.owner, generation=excluded.generation, login=excluded.login""",
                 (device, owner, grant, login))
    conn.execute("INSERT OR IGNORE INTO web_push_profile_grants VALUES (?,?,0)", (device, profile))
    return grant, profile_grant(conn, device, profile)


def revoke_device(conn, device, owner, login):
    current, grant, recorded_login = device_grant(conn, device)
    if current is not None and (current != owner or recorded_login not in (None, login)):
        return False
    conn.execute("""INSERT INTO web_push_devices (device,owner,generation) VALUES (?,NULL,?)
                    ON CONFLICT(device) DO UPDATE SET owner=NULL, generation=excluded.generation, login=NULL""",
                 (device, grant + 1))
    local = conn.execute(
        "SELECT version FROM web_push_subscriptions WHERE device=? AND owner=? AND grant<=?",
        (device, owner, grant)).fetchone()
    if local is not None:
        retire(conn, device, local["version"])
    return True


def profile_grant(conn, device, profile):
    row = conn.execute("SELECT generation FROM web_push_profile_grants WHERE device=? AND profile=?",
                       (device, profile)).fetchone()
    return row["generation"] if row is not None else 0


def revoke_profile(conn, device, owner, login, profile):
    # The profile database can be unavailable; the dispatcher still checks this fence on return.
    current, _, recorded_login = device_grant(conn, device)
    if (current, recorded_login) != (owner, login):
        return None
    row = conn.execute("""UPDATE web_push_profile_grants SET generation=generation+1
                          WHERE device=? AND profile=? RETURNING generation""", (device, profile)).fetchone()
    return row["generation"] if row is not None else None


def subscription(conn, device, owner, login, vapid, grant=0):
    return conn.execute(
        """SELECT * FROM web_push_subscriptions
           WHERE device=? AND owner=? AND login=? AND vapid=? AND grant=?""",
        (device, owner, login, vapid, grant)).fetchone()


def set_preview(conn, row, preview):
    saved = conn.execute("""UPDATE web_push_subscriptions SET preview=?
                            WHERE device=? AND version=? RETURNING preview""",
                         (preview, row["device"], row["version"])).fetchone()
    return bool(saved["preview"]) if saved is not None else None


def subscribe(conn, device, owner, login, vapid, endpoint, sealed, now, *, material='', grant=0, profile_grant=0,
              authority_owner=None):
    current = conn.execute("SELECT * FROM web_push_subscriptions WHERE device=?", (device,)).fetchone()
    if current is not None and ((current["grant"], current["profile_grant"]) > (grant, profile_grant) or (
        current["grant"] == grant and current["owner"] != owner
    )):
        return None
    occupied = conn.execute("SELECT device FROM web_push_subscriptions WHERE endpoint=?", (endpoint,)).fetchone()
    if occupied is not None and occupied["device"] != device:
        return None
    if current is not None:
        same = (current["login"], current["vapid"], current["endpoint"], current["material"],
                current["grant"], current["profile_grant"]) == (login, vapid, endpoint, material, grant, profile_grant)
        if same:
            conn.execute("UPDATE web_push_subscriptions SET sealed=?, updated_at=?, authority_owner=? WHERE device=?",
                         (sealed, now, authority_owner, device))
            return current["version"]
        retire(conn, device, current["version"])
    version = uuid4().hex
    conn.execute("""INSERT INTO web_push_subscriptions
                    (device,owner,login,vapid,endpoint,version,material,sealed,updated_at,grant,profile_grant,authority_owner)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                 (device, owner, login, vapid, endpoint, version, material, sealed, now, grant, profile_grant, authority_owner))
    return version


def retire(conn, device, version):
    conn.execute("DELETE FROM web_push_subscriptions WHERE device=? AND version=?", (device, version))
    # Keep admission bindings until settlement so disabling cannot switch a running turn to local delivery.
    conn.execute("UPDATE web_push_outbox SET due_at=NULL WHERE device=? AND version=? AND due_at IS NOT NULL",
                 (device, version))


def revoke(conn, device, owner, login, *, before_profile_grant):
    row = conn.execute("""SELECT version FROM web_push_subscriptions
                          WHERE device=? AND owner=? AND login=? AND profile_grant<?""",
                       (device, owner, login, before_profile_grant)).fetchone()
    if row is None:
        return False
    retire(conn, device, row["version"])
    return True


def bind(conn, admission, device, owner, login, vapid, *, grant=0, version=None):
    row = subscription(conn, device, owner, login, vapid, grant)
    if row is not None and (version is None or row["version"] == version):
        conn.execute("INSERT INTO web_push_outbox(id,device,version) VALUES (?,?,?)",
                     (admission, device, row["version"]))


def annotate(conn, row):
    if row is not None and conn.execute("SELECT 1 FROM web_push_outbox WHERE id=?",
                                        (row["admission_id"],)).fetchone():
        row["web_push"] = True
    return row


def settled(conn, row, outcome):
    if outcome not in {"completed", "failed"}:
        return
    if not conn.execute("SELECT 1 FROM web_push_outbox WHERE id=?", (row["admission_id"],)).fetchone():
        return
    from ._web_push_policy import turn_alert_allowed
    if not turn_alert_allowed(conn, row["target_session_id"]):
        return
    now = time.time()
    conn.execute(
        """UPDATE web_push_outbox SET session_id=?, due_at=?, expires_at=?
           WHERE id=? AND expires_at IS NULL AND EXISTS (
               SELECT 1 FROM web_push_subscriptions s
               WHERE s.device=web_push_outbox.device AND s.version=web_push_outbox.version)""",
        (row["target_session_id"], now + GRACE_SECONDS, now + TTL_SECONDS, row["admission_id"]))



def enqueue_report(conn, session_id, note_id, event_id, owner, row, now):
    delivery_id = sha256(f'{event_id}:{row["device"]}:{row["version"]}'.encode()).hexdigest()[:32]
    conn.execute(
        """INSERT INTO web_push_outbox(id,device,version,session_id,due_at,expires_at)
           VALUES (?,?,?,?,?,?)""",
        (delivery_id, row["device"], row["version"], session_id, now + GRACE_SECONDS, now + TTL_SECONDS))
    conn.execute("INSERT INTO web_push_cron_reports VALUES (?,?,?,?)", (delivery_id, event_id, note_id, owner))


def test_delivery(conn, device, owner, login, vapid, now, *, grant=0, version=None):
    row = subscription(conn, device, owner, login, vapid, grant)
    if row is None or (version is not None and row["version"] != version):
        return "inactive"
    prior = conn.execute(
        "SELECT due_at FROM web_push_outbox WHERE device=? AND version=? AND session_id IS NULL AND expires_at>?",
        (device, row["version"], now),
    ).fetchone()
    if prior is not None:
        return "queued" if prior["due_at"] is not None else "recent"
    conn.execute("INSERT INTO web_push_outbox(id,device,version,due_at,expires_at) VALUES (?,?,?,?,?)",
                 (uuid4().hex, device, row["version"], now, now + 30))
    return "queued"


def seen(conn, event_id, device, owner, login):
    return conn.execute(
        """UPDATE web_push_outbox SET due_at=NULL
           WHERE (id=? OR id IN (SELECT delivery_id FROM web_push_cron_reports WHERE report_id=?))
           AND device=? AND session_id IS NOT NULL AND attempts=0 AND due_at>?
           AND EXISTS (SELECT 1 FROM web_push_subscriptions s
                       WHERE s.device=? AND s.version=web_push_outbox.version AND s.owner=? AND s.login=?
                       AND NOT EXISTS (SELECT 1 FROM web_push_cron_reports r WHERE r.delivery_id=web_push_outbox.id
                                       AND r.authority_owner IS NOT s.authority_owner))""",
        (event_id, event_id, device, time.time(), device, owner, login)).rowcount == 1


def click_target(conn, row, event_id, session_id, now):
    return conn.execute(
        """SELECT 1 FROM web_push_outbox q JOIN sessions s ON s.id=q.session_id
           JOIN web_push_subscriptions sub ON sub.device=q.device AND sub.version=q.version
           WHERE q.id=? AND q.session_id=? AND q.device=? AND q.version=?
           AND q.attempts>0 AND q.expires_at>?""",
        (event_id, session_id, row["device"], row["version"], now)).fetchone() is not None


def next_delivery(conn, now):
    return conn.execute(
        """SELECT q.*, s.sealed, s.login, s.vapid, s.owner, s.grant, s.profile_grant,
                  r.note_id, r.authority_owner AS report_owner FROM web_push_outbox q
           LEFT JOIN web_push_cron_reports r ON r.delivery_id=q.id
           JOIN web_push_subscriptions s ON s.device=q.device AND s.version=q.version
           WHERE q.due_at<=? AND q.expires_at>? ORDER BY q.due_at LIMIT 1""", (now, now)).fetchone()


def claim(conn, now):
    row = next_delivery(conn, now)
    if row is not None:
        conn.execute("UPDATE web_push_outbox SET attempts=attempts+1, due_at=? WHERE id=?",
                     (now + 90, row["id"]))
    return row


def finish(conn, row, retry_at):
    conn.execute(
        """UPDATE web_push_outbox SET due_at=? WHERE id=? AND version=? AND due_at IS NOT NULL""",
        (retry_at, row["id"], row["version"]))


def prune(conn, now):
    conn.execute(
        """DELETE FROM web_push_outbox WHERE expires_at<=? OR
           (expires_at IS NULL AND NOT EXISTS (
               SELECT 1 FROM session_admissions a WHERE a.admission_id=web_push_outbox.id
               AND a.status IN ('queued','started','unknown')))""", (now,))
    conn.execute("DELETE FROM web_push_cron_reports WHERE delivery_id NOT IN (SELECT id FROM web_push_outbox)")


def dispatch_preview(conn, row):
    from ._web_push_policy import turn_alert_allowed
    if not turn_alert_allowed(conn, row["session_id"]):
        return None
    current = conn.execute(
        """SELECT s.preview FROM web_push_outbox q JOIN web_push_subscriptions s
           ON q.device=s.device AND q.version=s.version
           WHERE q.id=? AND q.version=? AND q.due_at IS NOT NULL
           AND NOT EXISTS (SELECT 1 FROM web_push_cron_reports r WHERE r.delivery_id=q.id
                           AND r.authority_owner IS NOT s.authority_owner)""",
        (row["id"], row["version"])).fetchone()
    return bool(current["preview"]) if current is not None else None


def preview_source(conn, row):
    from ..conversation._store.terminal import RESULT_PREFIX

    if dict(row).get("note_id") is not None:
        return conn.execute(
            """SELECT substr(s.title,1,?) AS title, substr(m.content,1,?) AS answer
               FROM sessions s JOIN messages m ON m.id=?
               WHERE s.id=? AND json_extract(m.display_metadata,'$.cron_report')=
                 (SELECT report_id FROM web_push_cron_reports WHERE delivery_id=?)""",
            (PREVIEW_TITLE_SOURCE_LIMIT + 1, PREVIEW_ANSWER_SOURCE_LIMIT + 1,
             row["note_id"], row["session_id"], row["id"])).fetchone()

    # A failed turn's stored result can contain provider errors even in final_response.
    # Build its preview from the exact terminal receipt and fixed user-facing copy.
    failed = conn.execute(
        """SELECT substr(s.title, 1, ?) AS title, ? AS answer
           FROM session_admissions a JOIN sessions s ON s.id=a.target_session_id
           WHERE a.admission_id=? AND s.id=? AND a.status='terminal' AND a.outcome='failed'""",
        (PREVIEW_TITLE_SOURCE_LIMIT + 1, _FAILURE_PREVIEW, row["id"], row["session_id"]),
    ).fetchone()
    if failed is not None:
        return failed

    # Read only the exact settlement's final response. Never fall back to recent messages.
    return conn.execute(
        """SELECT substr(s.title, 1, ?) AS title,
                  substr(json_extract(r.value, '$.result.final_response'), 1, ?) AS answer
           FROM sessions s JOIN state_meta r ON r.key=?
           JOIN session_admissions a ON a.admission_id=? AND a.target_session_id=s.id
           WHERE s.id=? AND a.status='terminal' AND a.outcome='completed'
             AND CASE WHEN json_valid(r.value) THEN json_type(r.value, '$.result.final_response') END='text'""",
        (PREVIEW_TITLE_SOURCE_LIMIT + 1, PREVIEW_ANSWER_SOURCE_LIMIT + 1,
         RESULT_PREFIX + row["id"], row["id"], row["session_id"])).fetchone()
