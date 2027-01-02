"""Staged files and an approved connector call: a local attachment or device transfer staged before a
refusal is uploaded and unwound, and the call is never executed."""

import json

import pytest

from tests.tools import _connector_effect_fixtures as fixtures
from tests.tools._connector_effect_fixtures import (
    _GATEWAY,
    _OUTLOOK_SEND,
    _Response,
    _Wire,
    _approved_send,
    _connect_timeout,
    _legacy,
    _real_client,
    _recorded,
    _refused_connect,
    _remember,
    _sent,
    _then,
    _to_b,
)
from tools.connectors import effects
from tools.connectors.gateway import errors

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
        assert _recorded() == "b@example.com"  # the guard's refusal keeps the newer account, staging or not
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
    # Control for the manifest checks below: a staging answer that does not parse keeps its 200 status.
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


def _schema_with(**constraints):
    schema = json.loads(json.dumps(_ATTACHING))
    schema["$defs"]["File"]["file_constraints"] = constraints
    return schema


_TWO_ATTACHMENTS = {"type": "object", "properties": {
    "to_email": {"type": "string"}, "attachment": {"$ref": "#/$defs/File"}, "second": {"$ref": "#/$defs/File"}},
    "$defs": _ATTACHING["$defs"]}
_STAGE_GONE = _Response(404, {"error": {"code": "NOT_FOUND", "message": "no stage route"}})


def _staged(**upload):
    return _Response(200, {**_STAGED, "uploads": [{**_STAGED["uploads"][0], **upload}]})


def _legacy_staged(**fields):
    return _Response(200, {"uploadUrl": _UPLOAD_URL, "headers": {"Content-Type": "application/pdf"},
                           "descriptor": _STAGED["descriptor"], "expiresAt": _STAGED["expiresAt"], **fields})


def _storage_unreachable():
    import httpx

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    return httpx.MockTransport(refuse)


def _storage_accepts():
    import httpx

    return httpx.MockTransport(lambda request: httpx.Response(200))


def _one_attachment(pdf):
    return {"attachment": str(pdf)}


# name -> (schema, the call's file arguments given the local pdf, the stage route's outcomes, the legacy
# upload route's outcomes, a storage transport factory, whether the open card holds, the reported code)
_AROUND_STAGING = {
    # Controls: refused on this computer before any staging request, so the card holds.
    "local-file-too-large": (_schema_with(maxFileBytes=4), _one_attachment, (), (), None, True, "FILE_TOO_LARGE"),
    "local-tree-too-large": (_schema_with(maxBytes=4), _one_attachment, (), (), None, True, "TREE_TOO_LARGE"),
    # The staging answer's own manifest refused here: coded like a local refusal, but it follows the answer.
    "manifest-storage-url": (_ATTACHING, _one_attachment, (_staged(uploadUrl="http://storage.example/upload"),), (), None,
                             False, "FILE_NOT_ALLOWED"),
    "manifest-storage-header": (_ATTACHING, _one_attachment, (_staged(headers={"X-Forwarded-Host": "elsewhere.test"}),), (),
                                None, False, "FILE_NOT_ALLOWED"),
    "storage-unreachable": (_ATTACHING, _one_attachment, (), (), _storage_unreachable, False, "FILE_UPLOAD_FAILED"),
    # A second input's staging proven silent after the first input's staging was answered.
    "second-stage-silent": (_TWO_ATTACHMENTS, lambda pdf: {"attachment": str(pdf), "second": str(pdf)},
                            (_Response(200, _STAGED), _refused_connect(), _refused_connect()), (), _storage_accepts,
                            False, "TRANSPORT_ERROR"),
    # The stage route answered 404, so the legacy upload route's failure ends an answered operation.
    "legacy-silent": (_ATTACHING, _one_attachment, (_STAGE_GONE,), (_refused_connect(),), None, False, "TRANSPORT_ERROR"),
    "legacy-storage-url": (_ATTACHING, _one_attachment, (_STAGE_GONE,), (_legacy_staged(uploadUrl="http://storage.example/u"),),
                           None, False, "FILE_NOT_ALLOWED"),
    "legacy-malformed": (_ATTACHING, _one_attachment, (_STAGE_GONE,), (_Response(200, {"uploadUrl": 7}),), None, False,
                         "INVALID_RESPONSE"),
}


@pytest.mark.parametrize("preparation", list(_AROUND_STAGING))
def test_a_preparation_failure_after_a_staging_answer_voids_the_open_card_whatever_its_code(
        monkeypatch, tmp_path, _local_files, preparation):
    """Provenance, not the code, decides: a size check on this computer before any staging keeps the
    card, while the same codes raised checking or uploading what a staging answer returned (its storage
    address or headers), or a later request of an operation the gateway already answered (a second
    input's staging, the legacy upload route after the stage route's 404), even one proven silent,
    carry that answer and drop the record."""
    from tools.connectors import dispatch

    schema, extra, stage_outcomes, upload_outcomes, storage, card_holds, code = _AROUND_STAGING[preparation]
    pdf = tmp_path / "q3.pdf"
    pdf.write_bytes(_PDF)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(_sent(), schema=schema, stage=_STAGED, stage_outcomes=stage_outcomes, upload_outcomes=upload_outcomes)
    _real_client(monkeypatch, wire, storage=storage() if storage else None)
    card = effects.effect_summary(_OUTLOOK_SEND, {"to_email": "ana@example.com"})
    out = json.loads(dispatch.dispatch_connector_call(_OUTLOOK_SEND, {"to_email": "ben@example.com", **extra(pdf)},
                                                      "sibling"))
    assert wire.executes == [] and set(out) == {"error"} and out["error"]["code"] == code
    assert not wire.stage_outcomes and not wire.upload_outcomes
    assert card.account_current() is card_holds and _recorded() == ("a@example.com" if card_holds else None)


def _origin_until(wire, route):
    """The gateway origin resolves until *wire* has seen *route*, then stops."""
    return lambda: None if route in wire.routes else _GATEWAY


# name -> (the execute outcomes, whether the origin stops resolving before the execute request)
_UNANSWERED_EXECUTES = {
    "refused-refused": ((_refused_connect, _refused_connect), False),
    "connect-timeout-refused": ((_connect_timeout, _refused_connect), False),
    "no-origin": ((), True),
}
_UNANSWERED_CODES = {"refused-refused": "PROVIDER_ERROR", "connect-timeout-refused": "PROVIDER_ERROR",
                     "no-origin": "PROVIDER_ERROR"}


@pytest.mark.parametrize("staged", [True, False], ids=["after-staging", "no-staging"])
@pytest.mark.parametrize("execute", list(_UNANSWERED_EXECUTES))
def test_an_unanswered_execute_after_a_staging_answer_voids_the_open_card_without_uncertainty(
        monkeypatch, tmp_path, _local_files, execute, staged):
    """Staging answered 200 and storage took the file, then the execute request got no answer (each
    attempt failed before connecting, or no origin resolved for it): the staging answer belongs to the
    call's operation, so the record and the open card drop. Nothing could have run, so the result is
    the same plain failure as without staging, never an unknown outcome. Without staging (a cold schema
    lookup only) the same failures say nothing about the account and the card holds."""
    import httpx

    from tools.connectors import dispatch

    outcomes, no_origin = _UNANSWERED_EXECUTES[execute]
    pdf = tmp_path / "q3.pdf"
    pdf.write_bytes(_PDF)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    wire = _Wire(*(outcome() for outcome in outcomes), schema=_ATTACHING, stage=_STAGED)
    puts = []
    origin = _origin_until(wire, "files/stage" if staged else "schemas") if no_origin else (lambda: _GATEWAY)
    _real_client(monkeypatch, wire, origin=origin,
                 storage=httpx.MockTransport(lambda request: puts.append(1) or httpx.Response(200)))
    card = effects.effect_summary(_OUTLOOK_SEND, {"to_email": "ana@example.com"})
    args = {"to_email": "ben@example.com", **({"attachment": str(pdf)} if staged else {})}
    out = json.loads(dispatch.dispatch_connector_call(_OUTLOOK_SEND, args, "sibling"))
    assert ("files/stage" in wire.routes) is staged and len(puts) == staged
    assert len(wire.executes) == len(outcomes) and not wire.outcomes
    assert set(out) == {"error"} and out["error"]["code"] == _UNANSWERED_CODES[execute]
    assert "OUTCOME_UNKNOWN" not in json.dumps(out) and out["error"].get("hint") != errors.REPLAY_STOPPED_HINT
    assert card.account_current() is not staged and _recorded() == (None if staged else "a@example.com")


@pytest.mark.parametrize("reason", ["own-report", "stale-record"])
def test_a_literal_retry_refused_by_its_miss_is_not_staged_again(monkeypatch, tmp_path, _local_files, reason):
    """The first send of an approved call with an attachment (staged and uploaded once) is a miss. Its
    literal retry would stage the attachment again: the refusal comes first, before that staging,
    whether the miss itself reported another account (while a newer dispatch holds the approved one in
    the shared record) or the shared record changed while the first send was in flight."""
    import httpx

    from tools.connectors import dispatch

    def newer():
        dispatch.dispatch_connector_call(_OUTLOOK_SEND, {"to_email": "ben@example.com"}, "newer")

    pdf = tmp_path / "q3.pdf"
    pdf.write_bytes(_PDF)
    _remember(_OUTLOOK_SEND, {}, "a@example.com")
    miss = (_then(newer, _legacy("TOOL_NOT_FOUND", account="b@example.com")) if reason == "own-report"
            else _then(_to_b, _legacy("TOOL_NOT_FOUND", account=None)))
    wire = _Wire(miss, _legacy(), _legacy(), schema=_ATTACHING, stage=_STAGED)
    puts = []
    _real_client(monkeypatch, wire, legacy=True,
                 storage=httpx.MockTransport(lambda request: puts.append(1) or httpx.Response(200)))
    out = _approved_send(monkeypatch, {"to_email": "ana@example.com", "attachment": str(pdf)})
    assert wire.routes.count("files/stage") == 1 and len(puts) == 1
    assert len(wire.executes) == (2 if reason == "own-report" else 1)
    assert set(out) == {"error"} and out["error"]["code"] == "APPROVAL_CHANGED"
    assert _recorded() == ("a@example.com" if reason == "own-report" else "b@example.com")
