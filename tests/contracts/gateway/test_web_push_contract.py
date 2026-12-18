"""The public profile-bound Web Push repository and its typed authority integration."""

from dataclasses import replace
import time

import pytest

from persistence import AuthorityRefusal, FenceStale, StaleFenceKind
from persistence.authority.cron_reports import REPORT_PRINCIPAL, REPORT_RECEIPT_PREFIX, CronReportTarget
from persistence.authority.runtime import HistoryActor, parse_mutation
from persistence.authority.vocabulary import OwnerRule
from persistence.conversation.sessions import NewSession
from persistence.gateway.web_push import PushAdmissionTarget, PushEnrollment

_OWNER = "uid:101"
_SESSION = "synthetic-chat"


def _chat(store, session=_SESSION):
    store.sessions.create(NewSession(session_id=session, source="telegram", user_id=_OWNER,
                                     chat_id="synthetic", session_key="agent:main:telegram:dm:synthetic"))


def _enrollment():
    return PushEnrollment("phone", "login-subject", "login", "vapid", "endpoint-hash", "material",
                          b"synthetic-sealed", time.time(), _OWNER)


def _install(store, epoch):
    enrollment = _enrollment()
    grant = store.web_push.enroll(enrollment, store.owner_profile, epoch, lambda: True)
    assert grant == 0
    assert store.web_push.grants(enrollment.device, store.owner_profile) == ((enrollment.owner, 0, enrollment.login), 0)
    candidate, = store.web_push.installation_candidates(_OWNER, enrollment.login, enrollment.vapid)
    return PushAdmissionTarget(enrollment.device, enrollment.owner, enrollment.login, enrollment.vapid,
                               grant, candidate["version"])


def _mutate(store, epoch, mode, revision, request):
    return store.runtime.mutate(epoch, principal_id=_OWNER, session_id=_SESSION, request_id=request,
                                expected_revision=revision, command=parse_mutation("response_ready", {"mode": mode}),
                                owner=None)


def test_response_ready_dispatch_is_receipted_and_fenced(backend, scope_a, scope_b):
    store = backend.open(scope_a)
    sibling = backend.open(scope_b)
    _chat(store)
    _chat(sibling)
    epoch = store.runtime.begin_epoch(instance_id="response-ready")
    assert store.web_push.policy(_SESSION) == {"mode": "inherit", "default": "off", "effective": "off", "revision": 0}
    outcome = _mutate(store, epoch, "on", 0, "enable")
    assert outcome.result["response_ready_policy"] == {"mode": "on", "default": "off", "effective": "on"}
    assert outcome.result["revision"] == 1
    replay = _mutate(store, epoch, "on", 0, "enable")
    assert replay.replayed and replay.result == outcome.result
    with pytest.raises(FenceStale) as stale:
        _mutate(store, epoch, "off", 0, "stale")
    assert stale.value.kind is StaleFenceKind.REVISION_CONFLICT
    assert not store.runtime.has_mutation_receipt(_OWNER, _SESSION, "stale")
    assert store.web_push.change_profile_default(epoch, True, 0, lambda: None) == {"enabled": True, "revision": 1}
    _mutate(store, epoch, "inherit", 1, "inherit")
    assert store.web_push.policy(_SESSION) == {"mode": "inherit", "default": "on", "effective": "on", "revision": 2}
    assert sibling.web_push.policy(_SESSION) == {"mode": "inherit", "default": "off", "effective": "off", "revision": 0}


def test_enrollment_refusal_leaves_control_grant_unchanged_and_profile_revoke_retires_version(backend, scope_a, scope_b):
    store = backend.open(scope_a)
    profile = store.owner_profile
    epoch = store.runtime.begin_epoch(instance_id="enrollment")
    assert store.web_push.enroll(_enrollment(), profile, epoch, lambda: True, lambda *_: None) is None
    assert store.web_push.grants("phone", profile) == ((None, 0, None), 0)
    target = _install(store, epoch)
    assert store.web_push.set_preview(store.web_push.active(target), True) is True
    assert store.web_push.enroll(_enrollment(), profile, epoch, lambda: True) == 0
    assert bool(store.web_push.active(target)["preview"]) is True
    assert backend.open(scope_b).web_push.active(target) is None
    assert store.web_push.revoke_profile("phone", "another", "login", profile) is None
    fence = store.web_push.revoke_profile("phone", target.owner, target.login, profile)
    assert fence == 1 and store.web_push.revoke("phone", target.owner, target.login, fence)
    assert store.web_push.active(target) is None
    assert store.web_push.test_delivery(target, time.time()) == "inactive"
    assert store.web_push.enroll(_enrollment(), profile, epoch, lambda: True) == 0
    current = store.web_push.active(target)
    assert current["version"] != target.version and current["profile_grant"] == fence
    assert store.web_push.test_delivery(replace(target, version=current["version"]), time.time()) == "queued"


def test_failed_bound_turn_has_safe_preview_and_off_cancels_pending_row(backend, scope_a):
    store = backend.open(scope_a)
    _chat(store)
    epoch = store.runtime.begin_epoch(instance_id="bound-turn")
    _mutate(store, epoch, "on", 0, "enable")
    target = _install(store, epoch)
    assert store.web_push.set_preview(store.web_push.active(target), True) is True
    admission, created = store.admissions.admit(
        epoch=epoch, principal_id=_OWNER, session_id=_SESSION, request_id="ask", payload={"text": "Test"},
        response_ready_control=True, push_target=target)
    assert created and admission.web_push and admission.response_ready_control
    assert store.admissions.get(admission_id=admission.admission_id).web_push
    claim = store.admissions.claim(epoch=epoch, session_id=_SESSION)
    assert claim.web_push and claim.response_ready_control
    policy_args = dict(admission_id=claim.admission_id, epoch=epoch, generation=claim.generation,
                       session_id=_SESSION, principal=_OWNER, mode=None)
    with pytest.raises(AuthorityRefusal, match="^permission_denied$"):
        store.web_push.claimed_policy(**policy_args, authorize=lambda: False)
    assert store.web_push.claimed_policy(**policy_args, authorize=lambda: True)["effective"] == "on"
    terminal = store.admissions.settle(epoch=epoch, admission_id=claim.admission_id, generation=claim.generation,
                                       outcome="failed", result={"result": {"final_response": "fixture-canary"}})
    assert terminal.web_push and terminal.outcome == "failed"
    now = time.time() + 10
    delivery = store.web_push.claim(now)
    assert delivery["id"] == claim.admission_id
    preview, data = store.web_push.preview_data(delivery)
    assert preview is True and data["answer"] == "The response could not be completed."
    assert store.web_push.click_target(target, 0, claim.admission_id, _SESSION, now)
    revision = store.web_push.policy(_SESSION)["revision"]
    _mutate(store, epoch, "off", revision, "disable")
    assert store.web_push.dispatch_preview(delivery) is None
    store.web_push.finish(delivery, now + 20)
    _mutate(store, epoch, "on", revision + 1, "reenable")
    assert not store.web_push.next_ready(now + 120)


def test_cron_report_materializes_exactly_once_with_current_delivery_scope(backend, scope_a, scope_b):
    store = backend.open(scope_a)
    _chat(store)
    _chat(store, "other")
    epoch = store.runtime.begin_epoch(instance_id="finished-report")
    _mutate(store, epoch, "on", 0, "enable")
    installed = _install(store, epoch)
    assert store.web_push.set_preview(store.web_push.active(installed), True) is True

    actor = HistoryActor(scope_a.hermes_home_key, _OWNER, None, True)
    target = CronReportTarget(_SESSION, store.owner_profile, actor,
                              OwnerRule(_OWNER, frozenset(), frozenset({"telegram"})),
                              lambda row: row.chat_id == "synthetic")
    assert store.admissions.validate_cron_report(_SESSION, target) == _SESSION
    with pytest.raises(AuthorityRefusal, match="^not_found$"):
        store.admissions.validate_cron_report(_SESSION, replace(target, pinned="other"))
    with pytest.raises(AuthorityRefusal, match="^profile_mismatch$"):
        store.admissions.validate_cron_report(_SESSION, replace(target, profile="unrelated"))
    with pytest.raises(AuthorityRefusal, match="^not_found$"):
        backend.open(scope_b).admissions.validate_cron_report(_SESSION, target)

    event = "synthetic-report"
    admission_args = dict(epoch=epoch, principal_id=REPORT_PRINCIPAL, session_id=_SESSION, request_id=event,
                          payload={"text": "Finished report", "cron_report_v1": {"id": event, "pinned": _SESSION}})
    with pytest.raises(AuthorityRefusal, match="^permission_denied$"):
        store.admissions.admit(**admission_args)
    receipt, _ = store.admissions.admit(**admission_args, cron_report_target=target)
    with pytest.raises(AuthorityRefusal, match="^permission_denied$"):
        store.admissions.claim(epoch=epoch, session_id=_SESSION)

    candidates = store.web_push.installation_candidates(_OWNER, installed.login, installed.vapid)
    args = dict(epoch=epoch, session_id=_SESSION, head=receipt.admission_id, gate=None, target=target,
                candidates=[*candidates, dict(candidates[0], version="stale")])
    with pytest.raises(AuthorityRefusal, match="^permission_denied$"):
        store.admissions.materialize_cron_report(**dict(args, target=replace(target, pinned="other")))
    assert not store.messages.read_transcript(_SESSION)
    terminal, frame = store.admissions.materialize_cron_report(**args)
    assert (terminal.outcome, frame["content"]) == ("completed", "Finished report")
    assert "text" not in terminal.payload
    assert store.state_meta.get(REPORT_RECEIPT_PREFIX + event) == "materialized"
    assert store.admissions.materialize_cron_report(**args) is False
    rows = store.messages.read_transcript(_SESSION)
    assert [(row.display_kind, row.content) for row in rows] == [("internal_notification", "Finished report")]
    now = time.time() + 10
    delivery = store.web_push.claim(now)
    assert delivery["device"] == installed.device and delivery["note_id"] == frame["row_id"]
    assert store.web_push.preview_data(delivery)[1]["answer"] == "Finished report"
    assert store.web_push.claim(now) is None


def test_a_report_whose_route_is_no_longer_authorized_is_terminal_without_a_note(backend, scope_a):
    store = backend.open(scope_a)
    _chat(store)
    epoch = store.runtime.begin_epoch(instance_id="unauthorized-report")
    target = CronReportTarget(_SESSION, store.owner_profile,
                              HistoryActor(scope_a.hermes_home_key, _OWNER, None, True),
                              OwnerRule(_OWNER, frozenset(), frozenset({"telegram"})), lambda _: True)
    event = "declined-report"
    receipt, _ = store.admissions.admit(
        epoch=epoch, principal_id=REPORT_PRINCIPAL, session_id=_SESSION, request_id=event,
        payload={"text": "Must stay out of history", "cron_report_v1": {"id": event, "pinned": _SESSION}},
        cron_report_target=target)
    terminal, frame = store.admissions.materialize_cron_report(
        epoch=epoch, session_id=_SESSION, head=receipt.admission_id, gate=None, candidates=[],
        target=replace(target, has_message_route=lambda _: False))
    assert (terminal.status, terminal.outcome, frame) == ("terminal", "rejected", None)
    assert "text" not in terminal.payload
    assert not store.messages.read_transcript(_SESSION)
    assert store.state_meta.get(REPORT_RECEIPT_PREFIX + event) == "undelivered"
    assert not store.web_push.next_ready(time.time() + 10)
