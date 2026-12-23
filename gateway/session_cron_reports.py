"""Publication of a captured cron report on a profile owner's existing FIFO."""

from functools import partial
from hashlib import sha256

from gateway.session_contract import SessionActor, SessionRef
from gateway.session_persistence import authority_persistence, owner_rule
from persistence.authority.cron_reports import CronReportTarget, REPORT_PRINCIPAL, REPORT_RECEIPT_PREFIX
from persistence.authority.runtime import HistoryActor
from persistence.core.errors import AuthorityRefusal


def report_payload(row):
    if row is not None and row["principal_id"] == REPORT_PRINCIPAL:
        return row["payload"].get("cron_report_v1")
    return None


def _identity(report):
    return sha256(f'{report["execution_id"]}:{report["target_session_id"]}'.encode()).hexdigest()[:32]


def target_proof(profile_id, pinned):
    from gateway.session_authorities import served_profile_name
    from gateway.session_route_recovery import _messaging_platform, _row_source

    profile = served_profile_name(profile_id)
    rule = owner_rule()

    def routed(row):
        platform = _messaging_platform(row.source)
        return platform is not None and _row_source(row, platform, profile) is not None

    return CronReportTarget(pinned, profile, HistoryActor(profile_id, rule.host_subject, None, True), rule, routed)


async def admit_report(authority, report):
    from gateway.session_authorities import owner_scope, require_serving
    from gateway.session_runtime_workers import tracked_write

    event_id = _identity(report)
    with owner_scope(authority, force_profile_scope=True):
        require_serving(authority)
        store = authority_persistence(authority)
        saved = await store.aio.state_meta.get(REPORT_RECEIPT_PREFIX + event_id)
        if saved:
            return saved
        pinned = report["target_session_id"]
        root = authority.logical_owner(pinned)
        ref = SessionRef(authority.profile_id, root)
        target = target_proof(authority.profile_id, pinned)
        actor = SessionActor(target.actor.subject, authority.profile_id, frozenset({"session:submit"}), REPORT_PRINCIPAL)
        try:
            await store.aio.admissions.validate_cron_report(root, target)
            authority.authorize(actor, ref, "session:submit")
            await tracked_write(authority, partial(
                store.admissions.admit, epoch=authority.epoch, principal_id=REPORT_PRINCIPAL,
                session_id=root, request_id=event_id, payload={
                    "text": report["content"],
                    "cron_report_v1": {"id": event_id, "pinned": pinned},
                }, gate=authority.gate_refusal(), cron_report_target=target),
                after=partial(authority._schedule_admitted, ref))
        except AuthorityRefusal as exc:
            if exc.reason in {"not_found", "permission_denied", "profile_mismatch", "session_read_only"}:
                return "undelivered"
        return "pending"


def claim_report(authority, ref, row):
    from gateway.session_authority import admission_row

    descriptor = report_payload(row)
    target = target_proof(authority.profile_id, descriptor["pinned"])
    push = getattr(authority.runner, "web_push", None)
    candidates = push.report_installations(authority, target.actor.subject) if push is not None else []
    result = authority_persistence(authority).admissions.materialize_cron_report(
        epoch=authority.epoch, session_id=ref.session_id, gate=authority.gate_refusal(),
        head=row["admission_id"], target=target, candidates=candidates)
    if result is False or result is None:
        return result
    settled, frame = result
    return {**admission_row(settled), "cron_report": frame}


async def claim_if_report(authority, ref, live, first):
    """If *first* is a cron report admission, claim/materialize it and return ``(result,)``; else None."""
    if report_payload(first) is None:
        return None
    if await authority._classic_turn_holds(live.route):
        return ('classic_busy',)
    from gateway.session_runtime_workers import tracked_write
    live.rescan = False
    row = await tracked_write(authority, partial(claim_report, authority, ref, first))
    return (False if row is None and live.rescan else row,)


async def finish_report(authority, ref, live, row) -> bool:
    """Publish a terminal cron report admission on *live* and return True if handled."""
    if row['status'] != 'terminal' or report_payload(row) is None:
        return False
    if row['outcome'] == 'completed':
        refresh = getattr(authority.runner, '_refresh_agent_cache_message_count', None)
        if refresh is not None:
            from gateway.session_authorities import owner_scope
            with owner_scope(authority, force_profile_scope=True):
                await refresh(live.route, authority.physical_target(ref))
    authority._publish_pending(ref, cron_report=row.get('cron_report'))
    return True
