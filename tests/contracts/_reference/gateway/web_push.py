"""In-memory Web Push enrollment, notification policy and delivery state."""

from dataclasses import dataclass, field
from hashlib import sha256
import json
import time
from uuid import uuid4

from persistence.core.errors import AuthorityRefusal, STORE_FAILURES
from persistence.gateway.web_push import (
    MODES,
    PREVIEW_ANSWER_SOURCE_LIMIT,
    PREVIEW_TITLE_SOURCE_LIMIT,
    EnrollmentUnconfirmed,
)

from .._authority import authority_state, session_runtime
from ..authority import admissions_rows as admissions
from ..authority.bindings_lineage import local_conversation_ids, local_lineage_owner
from ..backend import register_repository
from ..housekeeping.state_meta import state_meta_table

_DEFAULT = "gateway.web_push.response_ready_default.v1"


class _EnrollmentRefused(Exception):
    """The selected profile did not accept the subscription."""


@dataclass
class PushState:
    devices: dict = field(default_factory=dict)
    grants: dict = field(default_factory=dict)
    subscriptions: dict = field(default_factory=dict)
    outbox: dict = field(default_factory=dict)

    def cancel(self, session_ids):
        for row in self.outbox.values():
            if row["session_id"] in session_ids:
                row["due_at"] = None

    def active(self, device, owner, login, vapid, grant):
        row = self.subscriptions.get(device)
        if row and (row["owner"], row["login"], row["vapid"], row["grant"]) == (owner, login, vapid, grant):
            return row
        return None

    def retire(self, device, version):
        row = self.subscriptions.get(device)
        if row and row["version"] == version:
            del self.subscriptions[device]
        for delivery in self.outbox.values():
            if (delivery["device"], delivery["version"]) == (device, version):
                delivery["due_at"] = None

    def enqueue(self, delivery_id, row, *, session_id=None, due_at=None, expires_at=None, **report):
        self.outbox[delivery_id] = {
            "id": delivery_id, "device": row["device"], "version": row["version"],
            "session_id": session_id, "due_at": due_at, "expires_at": expires_at,
            "attempts": 0, **report,
        }

    def delivery_subscription(self, delivery):
        row = self.subscriptions.get(delivery["device"])
        return row if row and row["version"] == delivery["version"] else None


def push_state(tables):
    if "web_push" not in tables:
        tables["web_push"] = PushState()
    return tables["web_push"]


def has_outbox(tables, admission):
    push = tables.get("web_push")
    return push is not None and admission["admission_id"] in push.outbox


def profile_default(metadata):
    value = metadata.get(_DEFAULT)
    return {"enabled": False, "revision": 0} if value is None else json.loads(value)


def read_policy(tables, authority, session_id):
    sessions = tables.get("sessions", {})
    owner = local_lineage_owner(authority["meta"], sessions, session_id)
    row = admissions.require_session(tables, owner)
    mode = row.get("response_ready", "inherit")
    default = "on" if profile_default(tables.get("state_meta", {}))["enabled"] else "off"
    return owner, {"mode": mode, "default": default, "effective": default if mode == "inherit" else mode}


def turn_alert_allowed(tables, authority, session_id):
    if session_id is None:
        return True
    try:
        return read_policy(tables, authority, session_id)[1]["effective"] == "on"
    except AuthorityRefusal:
        return False


def change_policy(tables, authority, session_id, mode):
    if not isinstance(mode, str) or mode not in MODES:
        raise AuthorityRefusal("invalid_params")
    owner, _ = read_policy(tables, authority, session_id)
    tables["sessions"][owner]["response_ready"] = mode
    saved = read_policy(tables, authority, owner)[1]
    if saved["effective"] == "off":
        push_state(tables).cancel(local_conversation_ids(authority["meta"], tables["sessions"], owner))
    return owner, saved


def bind_admission(tables, admission, target):
    push = push_state(tables)
    row = push.active(target.device, target.owner, target.login, target.vapid, target.grant)
    if row and row["version"] == target.version:
        push.enqueue(admission["admission_id"], row)
        return True
    return False


def settle_admission(tables, authority, admission, outcome):
    if outcome not in {"completed", "failed"}:
        return
    if not has_outbox(tables, admission):
        return
    push = push_state(tables)
    session = admission["target_session_id"]
    row = push.outbox.get(admission["admission_id"])
    if (row and row["expires_at"] is None and push.delivery_subscription(row)
            and turn_alert_allowed(tables, authority, session)):
        now = time.time()
        row.update(session_id=session, due_at=now + 3, expires_at=now + 3600)


def enqueue_report(tables, authority, session, note, event, owner, candidates):
    if not candidates or not turn_alert_allowed(tables, authority, session):
        return
    push = push_state(tables)
    now = time.time()
    for candidate in candidates:
        row = push.active(candidate["device"], candidate["owner"], candidate["login"], candidate["vapid"], candidate["grant"])
        if row and (row["authority_owner"], row["version"], row["profile_grant"]) == (
                owner, candidate["version"], candidate["profile_grant"]):
            delivery = sha256(f'{event}:{row["device"]}:{row["version"]}'.encode()).hexdigest()[:32]
            push.enqueue(delivery, row, session_id=session, due_at=now + 3, expires_at=now + 3600,
                         note_id=note, report_id=event, report_owner=owner)


class InMemoryWebPushRepository:
    def __init__(self, store):
        self._store = store
        self._tables = store.scope_store(store.scope)

    @property
    def _push(self):
        return push_state(self._tables)

    @property
    def _authority(self):
        return authority_state(self._store, self._store.scope)

    def active(self, target):
        row = self._push.active(target.device, target.owner, target.login, target.vapid, target.grant)
        return dict(row) if row else None

    def grants(self, device, profile):
        return self._push.devices.get(device, (None, 0, None)), self._push.grants.get((device, profile), 0)

    def install(self, enrollment, epoch, accept, grant, profile_grant):
        if not accept():
            return None
        if epoch is not None:
            self._authority.require_epoch(self._authority.snapshot, epoch)
        push = self._push
        device = enrollment.device
        current = push.subscriptions.get(device)
        if current and ((current["grant"], current["profile_grant"]) > (grant, profile_grant)
                        or (current["grant"] == grant and current["owner"] != enrollment.owner)):
            return None
        if any(row["endpoint"] == enrollment.endpoint_hash for key, row in push.subscriptions.items() if key != device):
            return None
        row = {
            "device": device, "owner": enrollment.owner, "login": enrollment.login, "vapid": enrollment.vapid,
            "endpoint": enrollment.endpoint_hash, "material": enrollment.material, "grant": grant,
            "profile_grant": profile_grant,
        }
        if current and all(current[key] == value for key, value in row.items()):
            current.update(sealed=enrollment.sealed, updated_at=enrollment.now, authority_owner=enrollment.authority_owner)
            return current["version"]
        if current:
            push.retire(device, current["version"])
        version = uuid4().hex
        push.subscriptions[device] = dict(row, version=version, preview=False, sealed=enrollment.sealed,
                                          updated_at=enrollment.now, authority_owner=enrollment.authority_owner)
        return version

    def enroll(self, enrollment, profile, epoch, accept, install_elsewhere=None):
        if not accept():
            return None
        device = enrollment.device
        owner, grant, login = self._push.devices.get(device, (None, 0, None))
        if owner not in (None, enrollment.owner) and login in (None, enrollment.login):
            return None
        grant += int(owner is not None and login != enrollment.login)
        profile_grant = self._push.grants.get((device, profile), 0)
        try:
            with self._authority.guarded():
                self._push.devices[device] = (enrollment.owner, grant, enrollment.login)
                self._push.grants.setdefault((device, profile), profile_grant)
                version = (install_elsewhere(grant, profile_grant) if install_elsewhere is not None
                           else self.install(enrollment, epoch, accept, grant, profile_grant))
                if version is None:
                    raise _EnrollmentRefused
        except _EnrollmentRefused:
            return None
        except (*STORE_FAILURES, OSError) as exc:
            raise EnrollmentUnconfirmed from exc
        return grant

    def revoke_device(self, device, owner, login):
        current, grant, saved_login = self._push.devices.get(device, (None, 0, None))
        if current is not None and (current != owner or saved_login not in (None, login)):
            return False
        self._push.devices[device] = (None, grant + 1, None)
        row = self._push.subscriptions.get(device)
        if row and row["owner"] == owner and row["grant"] <= grant:
            self._push.retire(device, row["version"])
        return True

    def revoke_proven(self, device, prove):
        owner, grant, login = self._push.devices.get(device, (None, 0, None))
        if prove(owner, grant, login):
            self.revoke_device(device, owner, login)

    def revoke_profile(self, device, owner, login, profile):
        current, _, saved_login = self._push.devices.get(device, (None, 0, None))
        key = device, profile
        if (current, saved_login) != (owner, login) or key not in self._push.grants:
            return None
        self._push.grants[key] += 1
        return self._push.grants[key]

    def revoke(self, device, owner, login, before_profile_grant):
        row = self._push.subscriptions.get(device)
        if not row or (row["owner"], row["login"]) != (owner, login) or row["profile_grant"] >= before_profile_grant:
            return False
        self.retire(device, row["version"])
        return True

    def retire(self, device, version):
        self._push.retire(device, version)

    def installation_candidates(self, owner, login, vapid):
        return [dict(row) for row in self._push.subscriptions.values()
                if (row["authority_owner"], row["login"], row["vapid"]) == (owner, login, vapid)]

    def click_target(self, target, profile_grant, event_id, session_id, now):
        sub = self.active(target)
        row = self._push.outbox.get(event_id)
        return bool(sub and row and sub["profile_grant"] == profile_grant and session_id in self._tables.get("sessions", {})
                    and (row["device"], row["version"], row["session_id"]) == (sub["device"], sub["version"], session_id)
                    and row["attempts"] > 0 and row["expires_at"] > now)

    def set_preview(self, row, preview):
        current = self._push.delivery_subscription(row)
        if current is None:
            return None
        current["preview"] = bool(preview)
        return current["preview"]

    def test_delivery(self, target, now):
        row = self.active(target)
        if row is None or row["version"] != target.version:
            return "inactive"
        for old in self._push.outbox.values():
            if (old["device"], old["version"], old["session_id"]) == (row["device"], row["version"], None) and (
                    old["expires_at"] is not None and old["expires_at"] > now):
                return "queued" if old["due_at"] is not None else "recent"
        self._push.enqueue(uuid4().hex, row, due_at=now, expires_at=now + 30)
        return "queued"

    def _next(self, now):
        push = self._push
        eligible = [row for row in push.outbox.values() if row["due_at"] is not None
                    and row["due_at"] <= now < row["expires_at"] and push.delivery_subscription(row)]
        return min(eligible, key=lambda row: row["due_at"], default=None)

    def next_ready(self, now):
        return self._next(now) is not None

    def claim(self, now):
        row = self._next(now)
        if row is None:
            return None
        sub = self._push.delivery_subscription(row)
        status = dict(note_id=None, report_owner=None)
        status.update(row)
        status.update({k: sub[k] for k in ("sealed", "login", "vapid", "owner", "grant", "profile_grant")})
        row.update(attempts=row["attempts"] + 1, due_at=now + 90)
        return status

    def dispatch_preview(self, row):
        push = self._push
        current = push.outbox.get(row["id"])
        if not current or current["version"] != row["version"] or current["due_at"] is None:
            return None
        if not turn_alert_allowed(self._tables, self._authority.snapshot, row["session_id"]):
            return None
        sub = push.delivery_subscription(current)
        if not sub or ("report_owner" in current and current["report_owner"] != sub["authority_owner"]):
            return None
        return sub["preview"]

    def preview_data(self, row):
        preview = self.dispatch_preview(row)
        if not preview or row["session_id"] is None:
            return preview, None
        authority = self._authority.snapshot
        current = self._push.outbox[row["id"]]
        if current.get("note_id") is not None:
            # A later compression can move the report row to a different segment.
            from ..conversation.transcript_store import rows_of

            transcripts = self._tables.get("messages", {}).get("transcripts", {})
            answer = next((note.message.content for _, note in rows_of(self._store, self._store.scope, transcripts)
                           if note.id == current["note_id"] and (note.message.display_metadata or {}).get("cron_report")
                           == current["report_id"]), None)
        else:
            turn = authority["admissions"].get(row["id"])
            if not turn or turn["status"] != "terminal":
                return preview, None
            if turn["outcome"] == "failed":
                answer = "The response could not be completed."
            elif turn["outcome"] == "completed":
                saved = authority["meta"].get(admissions._result_key(row["id"])) or {}
                answer = (saved.get("result") or {}).get("final_response")
            else:
                return preview, None
        if not isinstance(answer, str):
            return preview, None
        title = self._tables["sessions"][row["session_id"]].get("title")
        return preview, {"title": title[:PREVIEW_TITLE_SOURCE_LIMIT + 1] if title else title,
                         "answer": answer[:PREVIEW_ANSWER_SOURCE_LIMIT + 1]}

    def finish(self, row, retry_at):
        current = self._push.outbox.get(row["id"])
        if current and current["version"] == row["version"] and current["due_at"] is not None:
            current["due_at"] = retry_at

    def prune(self, now):
        push = self._push
        admissions = self._authority.snapshot["admissions"]
        for key, row in list(push.outbox.items()):
            expires = row["expires_at"]
            if (expires is not None and expires <= now) or (expires is None and (
                    admissions.get(key, {}).get("status") not in {"queued", "started", "unknown"})):
                del push.outbox[key]

    def seen(self, event_id, device, owner, login):
        push = self._push
        now = time.time()
        matches = 0
        for row in push.outbox.values():
            if event_id not in (row["id"], row.get("report_id")) or row["device"] != device or row["session_id"] is None:
                continue
            if row["attempts"] or row["due_at"] is None or row["due_at"] <= now:
                continue
            sub = push.delivery_subscription(row)
            if sub and (sub["owner"], sub["login"]) == (owner, login) and (
                    "report_owner" not in row or row["report_owner"] == sub["authority_owner"]):
                row["due_at"] = None
                matches += 1
        return matches == 1

    def claimed_policy(self, *, admission_id, epoch, generation, session_id, principal, mode, authorize):
        state = self._authority
        authority = state.snapshot
        state.require_epoch(authority, epoch)
        row = authority["admissions"].get(admission_id)
        runtime = authority["sessions"].get(session_id, {})
        if not row or not row["response_ready_control"] or not authorize() or (
            row["status"], row["owner_epoch"], row["generation"], row["target_session_id"],
            row["principal_id"], runtime.get("generation")
        ) != ("started", epoch, generation, session_id, principal, generation):
            raise AuthorityRefusal("permission_denied")
        if mode is None:
            return read_policy(self._tables, authority, session_id)[1]
        with state.guarded():
            owner, saved = change_policy(self._tables, authority, session_id, mode)
            session_runtime(authority, owner)["revision"] += 1
            return saved

    def policy(self, session_id):
        authority = self._authority.snapshot
        owner, saved = read_policy(self._tables, authority, session_id)
        return {**saved, "revision": authority["sessions"].get(owner, {}).get("revision", 0)}

    def profile_default(self):
        return profile_default(state_meta_table(self._store, self._store.scope))

    def change_profile_default(self, epoch, enabled, revision, check_owner):
        check_owner()
        state = self._authority
        with state.transaction() as staged:
            state.require_epoch(staged.authority, epoch)
            metadata = staged.scope.setdefault("state_meta", {})
            current = profile_default(metadata)
            if current["revision"] != revision:
                raise AuthorityRefusal("revision_conflict")
            if current["enabled"] == enabled:
                return current
            saved = {"enabled": enabled, "revision": revision + 1}
            metadata[_DEFAULT] = json.dumps(saved)
            if not enabled:
                push = push_state(staged.scope)
                inherited = {row["session_id"] for row in push.outbox.values()
                             if row["due_at"] is not None and row["session_id"] in staged.scope.get("sessions", {})
                             and read_policy(staged.scope, staged.authority, row["session_id"])[1]["mode"] == "inherit"}
                push.cancel(inherited)
            return saved


register_repository("web_push", InMemoryWebPushRepository)
