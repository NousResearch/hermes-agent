"""Reference target authorization and materialization of a finished cron report."""

from persistence.authority.cron_reports import REPORT_PRINCIPAL, REPORT_RECEIPT_PREFIX
from persistence.core.errors import AuthorityRefusal, ProofRejected
from session_rules.legacy_local import same_owner

from ..gateway.web_push import enqueue_report
from . import admissions_rows as rows
from .bindings_lineage import RECEIPT_PREFIX, decode
from .mutation_guards import _same_history_owner

_TERMINAL_REFUSALS = {"not_found", "permission_denied", "profile_mismatch", "session_read_only"}


class CronReportMixin:
    def validate_cron_report(self, root, target):
        tables = self._tables()
        authority = self._state().snapshot
        anchor = rows.require_session(tables, root)
        lineage = [root]
        for _ in range(100):
            child = self._backend.lineage._chain_step(self._backend.scope, tables["sessions"], lineage[-1])
            if child is None:
                break
            if child in lineage:
                raise AuthorityRefusal("admission_conflict")
            lineage.append(child)
        else:
            raise AuthorityRefusal("admission_conflict")
        if target.pinned not in lineage:
            raise AuthorityRefusal("not_found")

        try:
            local = isinstance(decode(authority["meta"].get(RECEIPT_PREFIX + root)), dict)
        except ValueError:
            local = False
        bound = local or root in tables.get("api_bindings", {}).get("receipts", {})
        if not bound and not (anchor["session_key"] and target.has_message_route(self._backend.sessions.get(root))):
            raise AuthorityRefusal("session_read_only")
        for sid in {root, target.pinned, lineage[-1]}:
            row = tables["sessions"][sid]
            if row["profile_name"] not in (None, "", target.profile):
                raise AuthorityRefusal("profile_mismatch")
            if row["source"] in {"cron", "subagent"} or not _same_history_owner(
                    authority["meta"], tables["sessions"], root, sid, target.owner):
                raise AuthorityRefusal("permission_denied")
            if same_owner(row["user_id"], target.actor.subject, target.owner):
                continue
            try:
                allowed = self._backend.bindings.authorize_history(
                    session_id=sid, profile_id=target.actor.profile_id, subject=target.actor.subject,
                    may_create=target.actor.may_create, owner=target.owner)
            except ProofRejected as exc:
                raise AuthorityRefusal("permission_denied") from exc
            if not allowed:
                raise AuthorityRefusal("permission_denied")
        return lineage[-1]

    def materialize_cron_report(self, *, epoch, session_id, head, gate, target, candidates):
        state = self._state()
        with state.guarded():
            queued = self._claim_head(state.snapshot, self._tables(), epoch, session_id, gate, head)
            if queued is False or queued is None:
                return queued
            if queued["principal_id"] != REPORT_PRINCIPAL:
                raise AuthorityRefusal("permission_denied")
            descriptor = queued["payload"]["cron_report_v1"]
            if descriptor["pinned"] != target.pinned:
                raise AuthorityRefusal("permission_denied")
            event = descriptor["id"]
            frame = None
            try:
                tip = self.validate_cron_report(session_id, target)
            except AuthorityRefusal as exc:
                if exc.reason not in _TERMINAL_REFUSALS:
                    raise
                status, outcome = "undelivered", "rejected"
            else:
                text = queued["payload"]["text"]
                note = self._backend.messages.append_completion_note(
                    tip, queued["admission_id"], text, "internal_notification", {"cron_report": event})
                from ..conversation.transcript_store import rows_of

                timestamp = next(row.message.timestamp for _, row in rows_of(self._backend, self._backend.scope, (tip,))
                                 if row.id == note)
                enqueue_report(self._tables(), state.snapshot, session_id, note, event, target.actor.subject, candidates)
                frame = {"id": event, "row_id": note, "content": text, "timestamp": timestamp}
                status, outcome = "materialized", "completed"

            authority = state.snapshot
            row = authority["admissions"][queued["admission_id"]]
            self._backend.state_meta.set(REPORT_RECEIPT_PREFIX + event, status)
            row["payload"].pop("text", None)
            row.update(status="terminal", owner_epoch=epoch, outcome=outcome)
            rows.bump_revision(authority, session_id)
            return rows.record(row), frame
