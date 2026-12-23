"""SQLite Web Push repository for the handle's profile."""
from __future__ import annotations

from contextlib import contextmanager

from persistence.core.errors import AuthorityRefusal, STORE_FAILURES
from persistence.gateway.web_push import EnrollmentUnconfirmed

from .._backend import register_repository, translated
from ..authority._runtime import _epoch
from . import _web_push_policy as policy
from . import _web_push_store as db


class _EnrollmentRefused(Exception):
    """Abort the control write when there was no profile acceptance."""


class SQLiteWebPushRepository:
    def __init__(self, store):
        self._store = store

    @contextmanager
    def _read(self):
        with translated(), self._store.holder()._read_ctx() as conn:
            yield conn

    def _write(self, operation, *args, **kwargs):
        with translated():
            return self._store.holder()._execute_write(lambda conn: operation(conn, *args, **kwargs))

    @staticmethod
    def _active(conn, target):
        return db.subscription(conn, target.device, target.owner, target.login, target.vapid, target.grant)

    def active(self, target):
        with self._read() as conn:
            return self._active(conn, target)

    def grants(self, device, profile):
        with self._read() as conn:
            return db.device_grant(conn, device), db.profile_grant(conn, device, profile)

    @staticmethod
    def _install(conn, enrollment, epoch, accept, grant, profile_grant):
        if not accept():
            return None
        if epoch is not None:
            _epoch(conn, epoch)
        return db.subscribe(
            conn, enrollment.device, enrollment.owner, enrollment.login, enrollment.vapid,
            enrollment.endpoint_hash, enrollment.sealed, enrollment.now, material=enrollment.material,
            grant=grant, profile_grant=profile_grant, authority_owner=enrollment.authority_owner,
        )

    def install(self, enrollment, epoch, accept, grant, profile_grant):
        return self._write(self._install, enrollment, epoch, accept, grant, profile_grant)

    def enroll(self, enrollment, profile, epoch, accept, install_elsewhere=None):
        attempted = False

        def enroll(conn):
            nonlocal attempted
            if attempted and install_elsewhere is not None:
                raise EnrollmentUnconfirmed
            if not accept():
                return None
            grants = db.enroll_device(conn, enrollment.device, enrollment.owner, enrollment.login, profile)
            if grants is None:
                return None
            attempted = True
            version = (install_elsewhere(*grants) if install_elsewhere is not None
                       else self._install(conn, enrollment, epoch, accept, *grants))
            if version is None:
                raise _EnrollmentRefused
            return grants[0]

        try:
            return self._write(enroll)
        except _EnrollmentRefused:
            return None
        except (*STORE_FAILURES, OSError) as exc:
            if attempted:
                raise EnrollmentUnconfirmed from exc
            raise

    def revoke_device(self, device, owner, login):
        return self._write(db.revoke_device, device, owner, login)

    def revoke_proven(self, device, prove):
        def revoke(conn):
            owner, grant, login = db.device_grant(conn, device)
            if prove(owner, grant, login):
                db.revoke_device(conn, device, owner, login)
        self._write(revoke)

    def revoke_profile(self, device, owner, login, profile):
        return self._write(db.revoke_profile, device, owner, login, profile)

    def revoke(self, device, owner, login, before_profile_grant):
        return self._write(db.revoke, device, owner, login, before_profile_grant=before_profile_grant)

    def retire(self, device, version):
        self._write(db.retire, device, version)

    def installation_candidates(self, owner, login, vapid):
        with self._read() as conn:
            return conn.execute(
                "SELECT * FROM web_push_subscriptions WHERE authority_owner=? AND login=? AND vapid=?",
                (owner, login, vapid),
            ).fetchall()

    def click_target(self, target, profile_grant, event_id, session_id, now):
        with self._read() as conn:
            row = self._active(conn, target)
            return bool(row is not None and row["profile_grant"] == profile_grant
                        and db.click_target(conn, row, event_id, session_id, now))

    def set_preview(self, row, preview):
        return self._write(db.set_preview, row, preview)

    def test_delivery(self, target, now):
        return self._write(db.test_delivery, target.device, target.owner, target.login, target.vapid,
                           now, grant=target.grant, version=target.version)

    def next_ready(self, now):
        with self._read() as conn:
            return db.next_delivery(conn, now) is not None

    def claim(self, now):
        return self._write(db.claim, now)

    def preview_data(self, row):
        with self._read() as conn:
            allowed = db.dispatch_preview(conn, row)
            return allowed, db.preview_source(conn, row) if allowed and row["session_id"] else None

    def dispatch_preview(self, row):
        with self._read() as conn:
            return db.dispatch_preview(conn, row)

    def finish(self, row, retry_at):
        self._write(db.finish, row, retry_at)

    def prune(self, now):
        self._write(db.prune, now)

    def seen(self, event_id, device, owner, login):
        return self._write(db.seen, event_id, device, owner, login)

    def claimed_policy(self, *, admission_id, epoch, generation, session_id, principal, mode, authorize):
        def read_or_change(conn):
            _epoch(conn, epoch)
            current = conn.execute(
                """SELECT a.status, a.owner_epoch, a.generation, a.target_session_id, a.principal_id,
                          a.response_ready_control, s.runtime_generation
                   FROM session_admissions a JOIN sessions s ON s.id=a.target_session_id
                   WHERE a.admission_id=?""", (admission_id,)).fetchone()
            if (current is None or not current["response_ready_control"] or not authorize()
                    or tuple(current[key] for key in ("status", "owner_epoch", "generation", "target_session_id",
                                                       "principal_id", "runtime_generation"))
                       != ("started", epoch, generation, session_id, principal, generation)):
                raise AuthorityRefusal("permission_denied")
            if mode is None:
                return policy.read_policy(conn, session_id)[1]
            owner, saved = policy.change_policy(conn, session_id, mode)
            conn.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?", (owner,))
            return saved

        if mode is not None:
            return self._write(read_or_change)
        with self._read() as conn:
            return read_or_change(conn)

    def policy(self, session_id):
        with self._read() as conn:
            return policy.read_policy(conn, session_id, include_revision=True)[1]

    def profile_default(self):
        with self._read() as conn:
            return policy.profile_default(conn)

    def change_profile_default(self, epoch, enabled, revision, check_owner):
        def change(conn):
            check_owner()
            _epoch(conn, epoch)
            return policy.change_profile_default(conn, enabled, revision)
        return self._write(change)


register_repository("web_push", SQLiteWebPushRepository, {})
