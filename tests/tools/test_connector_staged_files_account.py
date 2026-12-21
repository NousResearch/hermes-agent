"""Staged files and an approved connector call: a local attachment or device transfer staged before a
refusal is uploaded and unwound, and the call is never executed."""

import json

import pytest

from tests.tools import _connector_effect_fixtures as fixtures
from tests.tools._connector_effect_fixtures import (
    _OUTLOOK_SEND,
    _Response,
    _Wire,
    _approved_send,
    _real_client,
    _recorded,
    _refused_connect,
    _remember,
    _sent,
    _to_b,
)
from tools.connectors import effects

# The isolated approval session and account records every connector effect test runs under.
_gateway_session = fixtures._gateway_session


# ── A real attachment staged before a refusal: uploaded, unwound, never executed ──

_ATTACHING = {"type": "object", "properties": {
    "to_email": {"type": "string"},
    "attachment": {"$ref": "#/$defs/File"}},
    "$defs": {"File": {"type": "object", "file_uploadable": True, "description": "A file.",
                       "properties": {"name": {"type": "string"}, "mimetype": {"type": "string"},
                                      "s3key": {"type": "string"}}}}}
_UPLOAD_URL = "https://region-2.storage.example.test/put?X-Amz-Signature=abc"
_PDF = b"%PDF-1.4 local"
_PDF_SHA = "624a66fbcb4d9419cb47ddc87ece7d9619c3dd48bdb68668ee59d9a5ddf9f02a"
_STAGED = {"stageId": "stg_0123456789ABCDEFGHIJKLMNOP", "expiresAt": "2026-10-14T00:05:00Z",
           "manifestSha256": "e4726360463ca84807a890c2a25d764f0868919ebbfd40bb23f05cf0885602b2",
           "uploads": [{"path": "q3.pdf", "sha256": _PDF_SHA, "uploadUrl": _UPLOAD_URL,
                        "headers": {"Content-Type": "application/pdf"}}], "present": [],
           "descriptor": {"name": "q3.pdf", "mimetype": "application/pdf", "s3key": "k1"}}


@pytest.fixture
def _local_files(monkeypatch):
    from tools import terminal_tool

    monkeypatch.setattr(terminal_tool, "_active_environments", {})
    for name in ("HERMES_MEDIA_DELIVERY_STRICT", "TERMINAL_ENV", "TERMINAL_DOCKER_VOLUMES", "TERMINAL_CWD"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("change", [_to_b, lambda: None], ids=["changed-during-upload", "unchanged"])
def test_a_local_attachment_is_uploaded_but_the_call_is_not_run_after_an_account_change(
        monkeypatch, tmp_path, _local_files, change):
    import httpx

    puts = []

    def storage(request):
        puts.append(request.content)
        change()  # another call records another account while the attachment uploads
        return httpx.Response(200)

    pdf = tmp_path / "q3.pdf"
    pdf.write_bytes(_PDF)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_sent(), schema=_ATTACHING, stage=_STAGED)
    _real_client(monkeypatch, wire, storage=httpx.MockTransport(storage))
    out = _approved_send(monkeypatch, {"to_email": "ana@example.com", "attachment": str(pdf)})
    assert puts == [_PDF] and wire.routes[:2] == ["schemas", "files/stage"]
    if change is _to_b:
        assert wire.executes == [] and out["error"]["code"] == "APPROVAL_CHANGED"
    else:
        assert len(wire.executes) == 1 and wire.executes[0]["call"]["arguments"]["attachment"] == _STAGED["descriptor"]


def test_a_device_transfer_is_closed_when_the_staged_call_is_refused(monkeypatch, _local_files):
    from contextlib import contextmanager

    from tools.connectors.gateway import files

    lifecycle = []

    def device(request):
        lifecycle.append(request["operation"])
        if request["operation"] == "scan":
            return {"files": [{"path": "q3.pdf", "size": len(_PDF), "sha256": _PDF_SHA,
                               "mimetype": "application/pdf"}], "skipped": []}
        _to_b()  # the account changes while the device uploads
        return {}

    @contextmanager
    def transfer(task, name, paths):
        lifecycle.append("open")
        try:
            yield device
        finally:
            lifecycle.append("closed")

    monkeypatch.setattr(files, "device_transfer", transfer)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_sent(), schema=_ATTACHING, stage=_STAGED)
    _real_client(monkeypatch, wire)
    out = _approved_send(monkeypatch, {"to_email": "ana@example.com", "attachment": "/Users/me/q3.pdf",
                                       "device": "user"})
    assert lifecycle == ["open", "scan", "upload", "closed"]
    assert wire.executes == [] and out["error"]["code"] == "APPROVAL_CHANGED"




# ── A call whose preparation fails before any execute: only a gateway answer says anything about the account ──

_STAGE_REJECTED = _Response(400, {"error": {"code": "FILE_TYPE_NOT_ALLOWED", "message": "not accepted"}})
_NOT_LISTED = _Response(200, {"schemas": {}, "notFound": ["OUTLOOK_OUTLOOK_SEND_EMAIL", "OUTLOOK_SEND_EMAIL"]})
_UNSAID = _Response(200, {"schemas": {}, "notFound": []})
_DATED = _Response(429, {}, {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"})
_MALFORMED = _Response(429, {"retryAfterMs": 2500}, {"Retry-After": "later"})
# name -> (the call's extra arguments, given the local pdf path; the stage route's outcomes; whether the open
# card still holds; the code the sibling's result reports; the schema route's outcomes, if not the schema)
_PREPARATIONS = {
    # Refused on this computer: nothing reached the gateway about this call.
    "missing-attachment": (lambda pdf: {"attachment": str(pdf.with_name("missing.pdf"))}, (), True, "FILE_NOT_FOUND"),
    "download-not-declared": (lambda pdf: {"pull_to": str(pdf.parent)}, (), True, "PULL_TARGET_NOT_ALLOWED"),
    # Staging proven never to connect (each attempt refused before a byte left): no answer either.
    "stage-silent": (lambda pdf: {"attachment": str(pdf)}, (_refused_connect(), _refused_connect()), True,
                     "TRANSPORT_ERROR"),
    # Staging answered: an answered gateway failure keeps invalidating, as an answered send does.
    "stage-answered": (lambda pdf: {"attachment": str(pdf)}, (_STAGE_REJECTED,), False, "FILE_TYPE_NOT_ALLOWED"),
    "stage-date": (lambda pdf: {"attachment": str(pdf)}, (_DATED,), False, "HTTP_429"),
    "schema-malformed-header": (lambda pdf: {"attachment": str(pdf)}, (), False, "HTTP_429", (_MALFORMED,)),
    "stage-malformed": (lambda pdf: {"attachment": str(pdf)}, (_Response(200, {}),), False, "INVALID_RESPONSE"),
    "stage-mismatched": (lambda pdf: {"attachment": str(pdf)},
                         (_Response(200, {**_STAGED, "manifestSha256": "0" * 64}),), False, "FILE_CHECKSUM_MISMATCH"),
    # The schema lookup answered that this account does not list the tool, or did not say: also answers.
    "schema-not-listed": (lambda pdf: {"pull_to": str(pdf.parent)}, (), False, "TOOL_NOT_ALLOWED", (_NOT_LISTED,)),
    "schema-unsaid": (lambda pdf: {"attachment": str(pdf)}, (), False, "POLICY_UNAVAILABLE", (_UNSAID,)),
}


@pytest.mark.parametrize("preparation", list(_PREPARATIONS))
def test_a_sibling_whose_preparation_fails_voids_the_open_card_only_on_a_gateway_answer(
        monkeypatch, tmp_path, _local_files, preparation):
    """A card is open for account A while an approved sibling call on the same connector runs through the
    real dispatch (its execute guard bound): its preparation fails, so no call is runnable and nothing is
    executed. A failure on this computer, or staging that never connected, says nothing about the account:
    the record and the open card stand. A staging answer is the gateway's, so it drops the record."""
    from tools.connectors import dispatch

    extra, stage_outcomes, card_holds, code, *schema_outcomes = _PREPARATIONS[preparation]
    pdf = tmp_path / "q3.pdf"
    pdf.write_bytes(_PDF)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_sent(), schema=_ATTACHING, stage=_STAGED, stage_outcomes=stage_outcomes,
                 schema_outcomes=schema_outcomes[0] if schema_outcomes else ())
    _real_client(monkeypatch, wire)
    card = effects.effect_summary(_OUTLOOK_SEND, {"to_email": "ana@example.com"})
    args = {"to_email": "ben@example.com", **extra(pdf)}
    snapshot = effects.ApprovalSnapshot.capture(_OUTLOOK_SEND, args, effects.effect_summary(_OUTLOOK_SEND, args))
    guarded = []
    approved = effects.ApprovalSnapshot.account_refusal
    monkeypatch.setattr(effects.ApprovalSnapshot, "account_refusal", lambda self: guarded.append(1) or approved(self))
    out = json.loads(dispatch.dispatch_connector_call(_OUTLOOK_SEND, args, "sibling", approved=snapshot))
    assert wire.executes == [] and not guarded  # nothing was runnable, so no execute was guarded or sent
    assert set(out) == {"error"} and out["error"]["code"] == code
    if code == "HTTP_429":
        delay = "" if preparation == "stage-date" else " after 2.5 seconds"
        assert out["error"]["hint"] == f"Temporary failure. Retry the call once{delay}."
    assert card.account_current() is card_holds and _recorded() == ("a@example.com" if card_holds else None)
    assert (snapshot.account_refusal() is None) is card_holds
