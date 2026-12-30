"""Teams personal-chat document consent regression tests; no live SDK calls or network."""

from __future__ import annotations

import asyncio
import errno
import importlib
import json
import logging
import sys
import types
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel

from plugins.platforms.teams import adapter as teams_adapter
from plugins.platforms.teams.adapter import TeamsAdapter

PERSONAL = "a:1personal-chat-id"
GROUP = "19:abc@thread.v2"
PDF = b"%PDF-1.4 hello"


class _PydanticContext(BaseModel):
    hermes_file_token: str


class _StubAttachment:
    def __init__(self, content_type=None, content=None, content_url=None, name=None):
        self.content_type = content_type
        self.content = content
        self.content_url = content_url
        self.name = name


class _StubMessageActivityInput:
    def __init__(self):
        self.attachments = []

    def add_attachments(self, *attachments):
        self.attachments.extend(attachments)
        return self


def _real_teams_api():
    mod = sys.modules.get("microsoft_teams.api")
    if mod is None:
        try:
            mod = importlib.import_module("microsoft_teams.api")
        except ImportError:
            return None
    return mod if getattr(mod, "__file__", None) else None


@pytest.fixture(autouse=True)
def _teams_api(monkeypatch):
    if _real_teams_api() is not None:
        return
    api = types.ModuleType("microsoft_teams.api")
    api.Attachment = _StubAttachment
    api.MessageActivityInput = _StubMessageActivityInput
    monkeypatch.setitem(sys.modules, "microsoft_teams", sys.modules.get("microsoft_teams") or types.ModuleType("microsoft_teams"))
    monkeypatch.setitem(sys.modules, "microsoft_teams.api", api)


def _run(coro):
    return asyncio.run(coro)


def _adapter(tmp_path, conv_type: str | None = None, chat_id: str = PERSONAL):
    inst = object.__new__(TeamsAdapter)
    inst._app = object()
    inst._conv_refs = {}
    if conv_type:
        inst._conv_refs[chat_id] = SimpleNamespace(conversation=SimpleNamespace(conversation_type=conv_type))
    inst._file_consent_dir = lambda: tmp_path
    inst._card_action_denied = lambda from_account, **kw: None
    inst.sent_activities = []
    inst.sent_texts = []

    async def _via(chat, activity, fallback):
        inst.sent_activities.append((chat, activity))
        return SimpleNamespace(id="m1")

    async def _send(chat, text, *a, **kw):
        inst.sent_texts.append((chat, text))

    inst._send_via_conv_ref = _via
    inst.send = _send
    return inst


def _attachments(activity):
    return list(getattr(activity, "attachments", None) or [])


def _offer(inst, tmp_path, name="report.pdf", body=PDF):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    f = src / name
    f.write_bytes(body)
    result = _run(inst.send_document(PERSONAL, str(f), caption="Q3 report"))
    assert result.success, result.error
    card = _attachments(inst.sent_activities[-1][1])[0]
    return card, card.content["acceptContext"]["hermes_file_token"]


def _invoke(token, action="accept", chat_id=PERSONAL, upload_url="https://tenant-my.sharepoint.com/upload/s1?tempauth=fixture",
            context=None):
    return SimpleNamespace(
        conversation_ref=SimpleNamespace(conversation=SimpleNamespace(conversation_type="personal")),
        activity=SimpleNamespace(
            from_=SimpleNamespace(id="u-lucas", aad_object_id="u-lucas"),
            conversation=SimpleNamespace(id=chat_id),
            value=SimpleNamespace(
                action=action,
                context={"hermes_file_token": token} if context is None else context,
                upload_info=SimpleNamespace(
                    name="report.pdf", upload_url=upload_url,
                    content_url="https://tenant-my.sharepoint.com/personal/x/report.pdf",
                    unique_id="UID-1", file_type="pdf"),
            ),
        ),
    )


async def _answer(inst, ctx):
    await inst._on_file_consent(ctx)
    for task in list(getattr(inst, "_file_consent_tasks", ())):
        await task


class TestOffer:
    def test_personal_chat_sends_consent_card_and_snapshots(self, tmp_path) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        card, token = _offer(inst, tmp_path)
        assert card.content_type == teams_adapter._FILE_CONSENT_CARD_TYPE
        assert card.content["sizeInBytes"] == len(PDF)
        assert card.content["description"] == "Q3 report"
        assert card.content["declineContext"] == {"hermes_file_token": token}
        assert teams_adapter._FILE_CONSENT_TOKEN_RE.match(token)
        assert (tmp_path / f"{token}.bin").read_bytes() == PDF
        meta = json.loads((tmp_path / f"{token}.json").read_text())
        assert meta["chat_id"] == PERSONAL and meta["name"] == "report.pdf"

    def test_file_name_overrides_path_basename(self, tmp_path) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        f = tmp_path / "tmp123.bin"
        f.write_bytes(b"x")
        result = _run(inst.send_document(PERSONAL, str(f), file_name="Budget.xlsx"))
        assert result.success
        assert _attachments(inst.sent_activities[-1][1])[0].name == "Budget.xlsx"

    def test_group_chat_fails_without_retry_and_sends_nothing(self, tmp_path) -> None:
        inst = _adapter(tmp_path, conv_type="groupChat", chat_id=GROUP)
        f = tmp_path / "report.pdf"
        f.write_bytes(b"data")
        result = _run(inst.send_document(GROUP, str(f)))
        assert not result.success and result.retryable is False
        assert inst.sent_activities == []

    def test_uncached_group_id_is_not_personal(self, tmp_path) -> None:
        inst = _adapter(tmp_path)
        assert inst._is_personal_chat(GROUP) is False
        assert inst._is_personal_chat(PERSONAL) is True
        assert inst._is_personal_chat("19:u1_u2@unq.gbl.spaces") is True

    def test_empty_file_refused_and_cleaned(self, tmp_path) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        f = tmp_path / "empty.pdf"
        f.write_bytes(b"")
        result = _run(inst.send_document(PERSONAL, str(f)))
        assert not result.success and result.retryable is False
        assert list(tmp_path.glob("*.bin")) == [] and inst.sent_activities == []

    def test_missing_source_file_is_not_retryable(self, tmp_path) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        result = _run(inst.send_document(PERSONAL, str(tmp_path / "gone.pdf")))
        assert not result.success and result.retryable is False
        assert list(tmp_path.glob("*.bin")) == [] and inst.sent_activities == []

    def test_local_image_still_uses_data_uri(self, tmp_path) -> None:
        inst = _adapter(tmp_path, conv_type="groupChat", chat_id=GROUP)
        f = tmp_path / "chart.png"
        f.write_bytes(b"\x89PNG")
        result = _run(inst.send_image(GROUP, str(f)))
        assert result.success
        att = _attachments(inst.sent_activities[-1][1])[0]
        assert att.content_url.startswith("data:image/png;base64,")

    def test_offer_carries_no_inline_file_bytes(self, tmp_path) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _offer(inst, tmp_path)
        assert not any((a.content_url or "").startswith("data:") for a in _attachments(inst.sent_activities[-1][1]))


class TestConsentInvoke:
    @pytest.fixture
    def uploads(self, monkeypatch):
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            content_range = request.headers["Content-Range"]
            seen.append((content_range, request.content))
            span, total = content_range.removeprefix("bytes ").split("/")
            last = int(span.split("-")[1])
            return httpx.Response(201 if last + 1 == int(total) else 202)

        real = httpx.AsyncClient
        monkeypatch.setattr("utils.url_safety.create_ssrf_safe_async_client",
                            lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
        return seen

    def test_accept_uploads_sends_file_info_and_cleans(self, tmp_path, uploads) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token)))
        assert uploads == [("bytes 0-13/14", PDF)]
        info = _attachments(inst.sent_activities[-1][1])[0]
        assert info.content_type == teams_adapter._FILE_INFO_CARD_TYPE
        assert info.content == {"uniqueId": "UID-1", "fileType": "pdf"}
        assert info.content_url.endswith("/report.pdf")
        assert not list(tmp_path.glob(f"{token}*"))

    def test_chunks_carry_content_range(self, tmp_path, uploads, monkeypatch) -> None:
        monkeypatch.setattr(teams_adapter, "_FILE_UPLOAD_CHUNK_BYTES", 5)
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path, body=b"0123456789ab")
        _run(_answer(inst, _invoke(token)))
        assert [r for r, _ in uploads] == ["bytes 0-4/12", "bytes 5-9/12", "bytes 10-11/12"]
        assert b"".join(c for _, c in uploads) == b"0123456789ab"

    def test_second_accept_does_not_upload_twice(self, tmp_path, uploads) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token)))
        _run(_answer(inst, _invoke(token)))
        assert len(uploads) == 1
        assert "expired or was already answered" in inst.sent_texts[-1][1]

    def test_accept_retry_while_uploading_is_silent(self, tmp_path, monkeypatch) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        uploads = []

        async def check_retry():
            started = asyncio.Event()
            release = asyncio.Event()

            async def upload(_url, path):
                uploads.append(path.read_bytes())
                started.set()
                await release.wait()

            monkeypatch.setattr(inst, "_upload_to_consent_url", upload)
            await inst._on_file_consent(_invoke(token))
            task, = inst._file_consent_tasks
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                await inst._on_file_consent(_invoke(token))
                assert inst.sent_texts == []
                assert inst._file_consent_tasks == {task}
            finally:
                release.set()
                await task

        _run(check_retry())
        assert uploads == [PDF]
        assert len(inst.sent_activities) == 2  # one offer and one download card
        assert not list(tmp_path.glob(f"{token}*"))

    def test_decline_drops_snapshot_without_upload_and_says_so(self, tmp_path, uploads) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token, action="decline")))
        assert uploads == [] and not list(tmp_path.glob(f"{token}*"))
        assert "declined" in inst.sent_texts[-1][1]
        assert len(inst.sent_activities) == 1  # the offer card only, never a file card

    def test_bad_token_is_ignored(self, tmp_path, uploads) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke("../../etc/passwd")))
        assert uploads == [] and (tmp_path / f"{token}.json").exists()

    def test_unauthorized_clicker_cannot_consume_offer(self, tmp_path, uploads) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        inst._card_action_denied = lambda from_account, **kw: "Not authorized."
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token)))
        assert uploads == [] and (tmp_path / f"{token}.json").exists()
        assert inst.sent_texts[-1][1] == "Not authorized."

    def test_answer_from_another_chat_is_refused(self, tmp_path, uploads) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token, chat_id="a:other-chat")))
        assert uploads == [] and (tmp_path / f"{token}.json").exists()

    def test_non_https_upload_url_reports_failure(self, tmp_path, uploads) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token, upload_url="http://evil.example/upload")))
        assert uploads == []
        assert not list(tmp_path.glob(f"{token}*"))

    def test_non_sharepoint_upload_host_is_refused(self, tmp_path, uploads) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token, upload_url="https://sharepoint.com.evil.example/upload")))
        assert uploads == []
        assert not list(tmp_path.glob(f"{token}*"))

    @pytest.mark.parametrize("make_context", [
        lambda token: SimpleNamespace(hermes_file_token=token),
        lambda token: _PydanticContext(hermes_file_token=token),
    ], ids=["namespace", "pydantic"])
    def test_model_object_context_carries_the_token(self, tmp_path, uploads, make_context) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token, context=make_context(token))))
        assert uploads == [("bytes 0-13/14", PDF)]
        assert not list(tmp_path.glob(f"{token}*"))

    @pytest.mark.parametrize("host", ["contoso.sharepoint.de.attacker.com", "evilsharepoint.cn"])
    def test_sovereign_look_alike_upload_host_is_refused(self, tmp_path, uploads, host) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token, upload_url=f"https://{host}/upload/s1")))
        assert uploads == []

    def test_unreadable_metadata_after_claim_tells_the_member(self, tmp_path, uploads, caplog) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        (tmp_path / f"{token}.json").write_text("{not json", encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            _run(_answer(inst, _invoke(token)))
        assert uploads == []
        assert "could not be processed" in inst.sent_texts[-1][1]
        assert (tmp_path / f"{token}.json").exists()
        assert token not in " ".join(r.getMessage() for r in caplog.records)

    def test_missing_allowlist_refusal_names_file_delivery(self, tmp_path, uploads, monkeypatch) -> None:
        monkeypatch.setattr(teams_adapter, "_get_scoped_secret", lambda key, default="": "")
        inst = _adapter(tmp_path, conv_type="personal")
        del inst._card_action_denied  # the real default-deny gate
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token)))
        assert uploads == [] and (tmp_path / f"{token}.json").exists()
        assert inst.sent_texts[-1][1] == teams_adapter._FILE_CONSENT_REQUIRES_ALLOWLIST
        assert "Approval" not in inst.sent_texts[-1][1]

    def test_rejected_chunk_reports_failure(self, tmp_path, monkeypatch) -> None:
        real = httpx.AsyncClient
        monkeypatch.setattr("utils.url_safety.create_ssrf_safe_async_client", lambda **kw: real(
            transport=httpx.MockTransport(lambda r: httpx.Response(403, text="quota")), **kw))
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token)))
        text = inst.sent_texts[-1][1]
        assert "Could not deliver the Teams file" in text and "HTTP 403" in text
        assert "quota" not in text and "sharepoint.com" not in text
        assert not list(tmp_path.glob(f"{token}*"))


class TestCleanupFaults:
    """A filesystem fault while cleaning up a consent offer must not escape. The
    fileConsent invoke has to answer HTTP 200, and the background delivery task
    must not die inside its ``finally`` with the delivery failure still unreported.
    """

    def test_drop_file_consent_tolerates_a_failing_unlink(self, tmp_path) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        token = "tok-unlink"
        (tmp_path / f"{token}.bin").mkdir()  # unlink() -> IsADirectoryError, not FileNotFoundError
        (tmp_path / f"{token}.json").write_text("{}", encoding="utf-8")
        (tmp_path / f"{token}.claimed").write_text("{}", encoding="utf-8")
        assert inst._drop_file_consent(token) is None
        assert (tmp_path / f"{token}.bin").is_dir()  # the faulting entry stays
        assert not list(tmp_path.glob(f"{token}.json"))  # and the loop keeps going
        assert not list(tmp_path.glob(f"{token}.claimed"))

    def test_drop_file_consent_tolerates_a_failing_directory_lookup(self, tmp_path, monkeypatch) -> None:
        inst = _adapter(tmp_path, conv_type="personal")

        def _boom():
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(inst, "_file_consent_dir", _boom)
        assert inst._drop_file_consent("tok-enospc") is None

    def test_decline_answers_even_when_the_cleanup_faults(self, tmp_path, monkeypatch) -> None:
        """End to end on the decline branch: the cleanup fault is swallowed, so the
        invoke returns 200 and the member still gets the decline note."""
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        real = inst._file_consent_dir
        calls = []

        def _flaky():
            calls.append(1)
            if len(calls) > 1:  # the claim succeeds, the cleanup hits the fault
                raise OSError(errno.ENOSPC, "No space left on device")
            return real()

        monkeypatch.setattr(inst, "_file_consent_dir", _flaky)
        assert _run(_answer(inst, _invoke(token, action="decline"))) is None
        assert len(calls) == 2
        assert "declined" in inst.sent_texts[-1][1]

    def test_invoke_answers_even_when_the_consent_directory_is_unusable(self, tmp_path, monkeypatch) -> None:
        """The claim itself is outside the caller's protection: an unusable consent
        directory must log and drop the click, never escape the invoke."""
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)

        def _boom():
            raise OSError(errno.EACCES, "Permission denied")

        monkeypatch.setattr(inst, "_file_consent_dir", _boom)
        assert _run(_answer(inst, _invoke(token))) is None
        assert (tmp_path / f"{token}.json").exists()  # the offer is untouched, only unclaimable
        assert "could not be processed" in inst.sent_texts[-1][1]

    def test_claim_fault_log_does_not_carry_the_token_path(self, tmp_path, monkeypatch, caplog) -> None:
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)

        def _rename(src, dst):
            raise OSError(errno.EIO, "Input/output error", str(src), None, str(dst))

        monkeypatch.setattr("plugins.platforms.teams.adapter.os.rename", _rename)
        with caplog.at_level(logging.WARNING):
            assert _run(_answer(inst, _invoke(token))) is None
        logged = " ".join(r.getMessage() for r in caplog.records)
        assert "could not read or claim" in logged
        assert token not in logged


class TestOfferLimits:
    def test_refuses_unsigned_upload_without_network(self, tmp_path, monkeypatch):
        def no_network(**kwargs):
            pytest.fail("The unsigned consent callback must not trigger a request.")

        monkeypatch.setattr("utils.url_safety.create_ssrf_safe_async_client", no_network)
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token, upload_url="https://tenant-my.sharepoint.com/upload/s1")))
        assert "did not supply a supported signed upload URL" in inst.sent_texts[-1][1]
        assert not list(tmp_path.glob(f"{token}*"))

    def test_oversized_file_is_not_staged(self, tmp_path, monkeypatch):
        monkeypatch.setattr(teams_adapter, "_FILE_CONSENT_MAX_BYTES", 3)
        inst = _adapter(tmp_path, conv_type="personal")
        file = tmp_path / "report.txt"
        file.write_bytes(b"over")
        result = _run(inst.send_document(PERSONAL, str(file)))
        assert not result.success and not result.retryable
        assert not list(tmp_path.glob("*.bin"))

    def test_decline_from_another_conversation_does_not_consume_offer(self, tmp_path):
        inst = _adapter(tmp_path, conv_type="personal")
        _, token = _offer(inst, tmp_path)
        _run(_answer(inst, _invoke(token, action="decline", chat_id="a:other-chat")))
        assert (tmp_path / f"{token}.json").is_file()
