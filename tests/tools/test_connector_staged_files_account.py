"""Staged files and an approved connector call: a local attachment or device transfer staged before a
refusal is uploaded and unwound, and the call is never executed."""

import pytest

from tests.tools import _connector_effect_fixtures as fixtures
from tests.tools._connector_effect_fixtures import (
    _OUTLOOK_SEND,
    _Wire,
    _approved_send,
    _real_client,
    _remember,
    _sent,
    _to_b,
)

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
