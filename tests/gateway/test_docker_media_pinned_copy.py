"""A Docker sandbox can rewrite its bind-mounted workspace while the gateway is still sending the
final text: the file a MEDIA path was approved for must be the one the transport uploads, even if
a directory on that path is later replaced by a link to somewhere the delivery policy refuses."""

import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from terminal_backends import docker as docker_env
from terminal_backends import docker_ownership

pytestmark = pytest.mark.platforms("linux")


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="t"), Platform.TELEGRAM)

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="m")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


@pytest.fixture(params=["sandbox", "operator_volume"])
def workspace(request, monkeypatch, tmp_path):
    """A readable file in the container's /workspace (Hermes' own sandbox dir, or a host directory
    the operator mounted there), plus a same-named file outside it."""
    sandbox = tmp_path / ".hermes" / "sandboxes" / "docker" / "default"
    (sandbox / "home").mkdir(parents=True)
    host = sandbox / "workspace" if request.param == "sandbox" else tmp_path / "project"
    (host / "out").mkdir(parents=True)
    (host / "out" / "report.txt").write_text("workspace-copy")
    if request.param == "operator_volume":
        monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", f'["{host}:/workspace"]')
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "report.txt").write_text("not-for-delivery")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("TERMINAL_ENV", "docker")

    def no_docker(cmd, **_kw):  # a readable file never needs the Docker CLI
        raise AssertionError(f"unexpected docker call: {cmd}")
    monkeypatch.setattr(docker_ownership, "run_capture", no_docker)
    monkeypatch.setattr(docker_ownership.subprocess, "run", no_docker)
    monkeypatch.setattr(docker_env, "find_docker", lambda: None)

    def swap(link_target=elsewhere):  # what a process inside the container can do to its own bind mount
        out = host / "out"
        out.rename(host / "out.old")
        out.symlink_to(link_target)
    return swap


async def _extract(text, cleanup):
    event = MessageEvent(text="send it", source=SessionSource(platform=Platform.TELEGRAM, chat_id="c"))
    return await _Adapter()._extract_response_content(text, event, "", is_ephemeral_response=False, cleanup=cleanup)


@pytest.mark.asyncio
async def test_transport_reads_the_approved_file_after_a_later_directory_swap(workspace):
    with ExitStack() as cleanup:
        out = await _extract("done MEDIA:/workspace/out/report.txt", cleanup)
        workspace()  # while the final text is still being sent
        [(attachment, _voice)] = out.media_files
        assert Path(attachment).read_text() == "workspace-copy"
        assert not Path(attachment).stat().st_mode & 0o077
    assert not Path(attachment).exists()


@pytest.mark.asyncio
async def test_closing_staged_media_from_another_thread_still_removes_the_copies(workspace):
    """An abandoned turn is closed off its own context: the staged-path reset cannot apply there,
    but it must not raise out of ``close()`` and skip the turn's remaining cleanup."""
    import threading

    cleanup = ExitStack()
    ran = []
    cleanup.callback(ran.append, "turn cleanup")
    out = await _extract("done MEDIA:/workspace/out/report.txt", cleanup)
    [(attachment, _voice)] = out.media_files
    assert attachment in BasePlatformAdapter.staged_media_paths.get()
    errors = []

    def close():
        try:
            cleanup.close()
        except BaseException as e:
            errors.append(e)
    worker = threading.Thread(target=close)
    worker.start()
    worker.join()
    assert errors == []
    assert ran == ["turn cleanup"]
    assert not Path(attachment).exists()


@pytest.mark.asyncio
async def test_in_context_close_restores_the_staged_paths(workspace):
    before = BasePlatformAdapter.staged_media_paths.get()
    with ExitStack() as cleanup:
        out = await _extract("done MEDIA:/workspace/out/report.txt", cleanup)
        assert out.media_files[0][0] in BasePlatformAdapter.staged_media_paths.get()
    assert BasePlatformAdapter.staged_media_paths.get() == before


@pytest.mark.asyncio
@pytest.mark.parametrize("link_to", ["elsewhere", "nothing_yet"])
async def test_path_changed_between_validation_and_pinning_is_not_sent(workspace, monkeypatch, tmp_path, link_to):
    validate = BasePlatformAdapter.filter_media_delivery_paths

    def validate_then_swap(*args, **kwargs):
        kept = validate(*args, **kwargs)
        assert kept, "the workspace file must pass validation"
        # "nothing_yet": a dangling link now, which the container can point anywhere before upload.
        workspace(tmp_path / "elsewhere" if link_to == "elsewhere" else tmp_path / "later")
        return kept
    monkeypatch.setattr(BasePlatformAdapter, "filter_media_delivery_paths", staticmethod(validate_then_swap))

    with ExitStack() as cleanup:
        out = await _extract("done MEDIA:/workspace/out/report.txt", cleanup)
        contents = [Path(p).read_text() for p, _ in out.media_files]
    assert out.text_content == "done"
    assert "not-for-delivery" not in contents
    assert out.media_files == []


@pytest.mark.asyncio
async def test_missing_attachment_gets_one_delivery_notice(workspace, monkeypatch):
    validate = BasePlatformAdapter.filter_media_delivery_paths

    def remove_after_validation(*args, **kwargs):
        kept = validate(*args, **kwargs)
        Path(kept[0][0]).unlink()
        return kept

    monkeypatch.setattr(BasePlatformAdapter, "filter_media_delivery_paths", staticmethod(remove_after_validation))
    adapter = _Adapter()
    warning = AsyncMock(return_value=SendResult(success=True))
    monkeypatch.setattr(adapter, "emit_warning", warning)
    monkeypatch.setattr(adapter, "send_document", AsyncMock(return_value=SendResult(success=False)))
    event = MessageEvent(text="send it", source=SessionSource(platform=Platform.TELEGRAM, chat_id="c"))
    with ExitStack() as cleanup:
        out = await _extract("MEDIA:/workspace/out/report.txt", cleanup)
        assert not out.text_content
        await adapter._deliver_attachments(event, out, {}, anything_sent=False, record_delivery=lambda _: None)
    warning.assert_awaited_once()


async def _reply(adapter, event, reply):
    with ExitStack() as cleanup:
        out = await adapter._extract_response_content(reply, event, "", is_ephemeral_response=False, cleanup=cleanup)
        assert out.text_content == ("done" if "done" in reply else "")
        await adapter._deliver_attachments(
            event, out, {}, anything_sent=bool(out.text_content), record_delivery=lambda _: None)


async def _streamed_reply(adapter, event, reply):
    from gateway.run import GatewayRunner
    await object.__new__(GatewayRunner)._deliver_media_from_response(reply, event, adapter, {})


async def _background_task(adapter, event, reply):
    from unittest.mock import MagicMock, patch
    from tests.gateway.test_background_command import _make_runner
    runner = _make_runner()
    runner.adapters[Platform.TELEGRAM] = adapter
    agent = MagicMock()
    agent.run_conversation.return_value = {"final_response": reply, "messages": []}
    with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "test-key"}), \
            patch("gateway.run._load_gateway_config", return_value={}), \
            patch("run_agent.AIAgent", return_value=agent):
        await runner._run_background_task("report", event.source, "bg_test")


async def _kanban_artifact(adapter, event, reply):
    from gateway.kanban_watchers import GatewayKanbanWatchersMixin
    await GatewayKanbanWatchersMixin._deliver_kanban_artifacts(
        None, adapter=adapter, chat_id="c", metadata={}, event_payload={"artifacts": [_approved()]}, task=None)


@pytest.mark.asyncio
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads mode-0 files")
@pytest.mark.parametrize("deliver", [_reply, _streamed_reply, _background_task, _kanban_artifact])
async def test_attachment_the_gateway_cannot_read_is_reported_not_sent(workspace, monkeypatch, deliver):
    """The container decides whether its file is readable, so an unreadable one must not reach the
    transport by name either: the directory can still be replaced before the upload opens it."""
    Path(_approved()).chmod(0)
    adapter = _Adapter()
    uploaded = []

    async def send_document(chat_id, file_path, metadata=None, **_kw):
        workspace()
        uploaded.append(Path(file_path).read_text())
        return SendResult(success=True)
    monkeypatch.setattr(adapter, "send_document", send_document)
    warning = AsyncMock(return_value=SendResult(success=True))
    monkeypatch.setattr(adapter, "emit_warning", warning)

    event = MessageEvent(text="send it", source=SessionSource(platform=Platform.TELEGRAM, chat_id="c"))
    await deliver(adapter, event, "done\nMEDIA:/workspace/out/report.txt")
    assert uploaded == []
    warning.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("deliver", [_reply, _streamed_reply, _background_task])
@pytest.mark.parametrize("is_bot, notices", [(False, 1), (True, 0)])
async def test_skipped_attachment_notice_is_the_only_message_and_not_for_a_bot(
        workspace, monkeypatch, caplog, deliver, is_bot, notices):
    """A task that answered with only an attachment did respond, and a bot peer would answer the notice."""
    validate = BasePlatformAdapter.filter_media_delivery_paths

    def remove_after_validation(*args, **kwargs):
        kept = validate(*args, **kwargs)
        Path(kept[0][0]).unlink()
        return kept
    monkeypatch.setattr(BasePlatformAdapter, "filter_media_delivery_paths", staticmethod(remove_after_validation))
    adapter = _Adapter()
    send = AsyncMock(return_value=SendResult(success=True))
    monkeypatch.setattr(adapter, "send", send)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c", is_bot=is_bot)
    await deliver(adapter, MessageEvent(text="send it", source=source), "MEDIA:/workspace/out/report.txt")
    assert send.await_count == notices
    assert "response_delivery_dropped" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed, admitted", [(True, False), (False, False), (False, True)])
@pytest.mark.parametrize("terminal_is_bot, notices", [(False, 1), (True, 0)])
async def test_queued_chain_notice_follows_the_author_its_last_reply_answers(
        workspace, monkeypatch, tmp_path, streamed, admitted, terminal_is_bot, notices):
    """A reply to a queued chain answers its last message, so that author decides, not the opener.
    An ``admitted`` turn runs on a restored copy; the adapter sends from the event it still holds."""
    from tests.gateway.test_gateway_silence_tokens import _runner

    def source(is_bot):
        return SessionSource(platform=Platform.TELEGRAM, chat_id="c", chat_type="group", is_bot=is_bot)
    Path(_approved()).unlink()
    monkeypatch.setattr(BasePlatformAdapter, "filter_media_delivery_paths",
                        staticmethod(lambda files, *_a, **_kw: list(files)))
    adapter = _Adapter()
    warning = AsyncMock(return_value=SendResult(success=True))
    monkeypatch.setattr(adapter, "emit_warning", warning)
    runner = _runner(monkeypatch, tmp_path)
    runner.adapters = {Platform.TELEGRAM: adapter}
    reply = "done\nMEDIA:/workspace/out/report.txt"
    runner._run_agent = AsyncMock(return_value={
        "final_response": reply, "tools": [], "history_offset": 0, "last_prompt_tokens": 0, "api_calls": 1,
        "failed": False, "already_sent": streamed, "queued_terminal_inbound_id": "43",
        "queued_terminal_source": source(terminal_is_bot), "queued_terminal_reply_private": False,
        "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": reply}]})
    opener = MessageEvent(text="send it", source=source(not terminal_is_bot), message_id="42")
    response = await runner._handle_message_with_agent(
        opener, opener.source, "agent:main:telegram:group:c", 1)
    assert (response is None) == streamed
    if response:
        waiting = opener
        if admitted:
            from types import SimpleNamespace
            from gateway.session_ingress import _hand_over_turn_marker
            waiting = MessageEvent(text="send it", source=opener.source, message_id="42")
            await _hand_over_turn_marker(SimpleNamespace(marker_adopters={"row": waiting}), "row", opener)
        await _reply(adapter, waiting, response)
    assert warning.await_count == notices


def _approved(path="/workspace/out/report.txt"):
    [(host_path, _voice)] = BasePlatformAdapter.filter_media_delivery_paths([(path, False)])
    return host_path


@pytest.fixture
def standalone_uploads(workspace, monkeypatch):
    """Contents the standalone Telegram sender uploads, read after the container relinks its mount."""
    from gateway.outbound import send as outbound
    uploaded = []

    async def telegram_sender(pconfig, chat_id, message, *, media_files, **_kw):
        workspace()
        uploaded.extend(Path(p).read_text() for p, _ in media_files)
        return {"success": True}
    monkeypatch.setattr(outbound, "_plugin_standalone_sender", lambda _name: (telegram_sender, None))
    return uploaded


def _send_report(message="done\nMEDIA:/workspace/out/report.txt"):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import patch
    from gateway.outbound.send import send_message_tool
    telegram = PlatformConfig(enabled=True, token="t")
    config = SimpleNamespace(platforms={Platform.TELEGRAM: telegram}, get_home_channel=lambda _platform: None)
    with patch("gateway.config.load_gateway_config", return_value=config), \
            patch("tools.context.is_interrupted", return_value=False), \
            patch("gateway.outbound.send.run_async", side_effect=asyncio.run), \
            patch("gateway.mirror.mirror_to_session", return_value=True):
        return send_message_tool(
            {"action": "send", "target": "telegram:12345", "message": message})


def test_send_message_uploads_the_approved_file(standalone_uploads):
    import json
    result = json.loads(_send_report())
    assert result["success"] is True
    assert standalone_uploads == ["workspace-copy"]


@pytest.mark.parametrize("media_only", [False, True])
def test_send_reports_attachment_lost_after_validation(standalone_uploads, monkeypatch, media_only):
    import json
    from hermes_cli.send_cmd import _emit_result
    validate = BasePlatformAdapter.filter_media_delivery_paths

    def remove_report(*args, **kwargs):
        kept = validate(*args, **kwargs)
        Path(kept[0][0]).unlink()
        return kept

    if media_only:
        Path(_approved()).with_name("other.txt").write_text("remaining")
    monkeypatch.setattr(BasePlatformAdapter, "filter_media_delivery_paths", staticmethod(remove_report))
    mirror = []
    monkeypatch.setattr("gateway.outbound.send._mirror_sent_message", lambda _, __, text, ___: mirror.append(text))
    if media_only:
        raw = _send_report("MEDIA:/workspace/out/report.txt\nMEDIA:/workspace/out/other.txt")
    else:
        raw = _send_report()
    result = json.loads(raw)
    assert mirror == (["[Sent document attachment]"] if media_only else ["done"])
    assert _emit_result(raw, json_mode=False, quiet=False) == 1
    assert standalone_uploads == (["remaining"] if media_only else [])
    assert result["success"] is False and result["partial_success"] is True
    assert result["media_dropped"] == [{"path": "report.txt", "reason": "changed after validation"}]


def test_cron_standalone_lane_uploads_the_approved_file(standalone_uploads):
    import cron.scheduler_delivery as sd
    fields = {name: None for name in sd._TargetDelivery.__dataclass_fields__}
    fields.update(job={"id": "job"}, platform=Platform.TELEGRAM, platform_name="telegram", chat_id="c",
                  pconfig=PlatformConfig(enabled=True, token="t"))
    result, err = sd._standalone_send(sd._TargetDelivery(**fields), "done", [(_approved(), False)])
    assert (result, err) == ({"success": True}, None)
    assert standalone_uploads == ["workspace-copy"]


def _cron_live_send(swap_before_upload):
    import asyncio
    import threading
    from cron.scheduler_delivery_media import _send_media_via_adapter
    uploaded = []

    class LiveAdapter:
        platform = Platform.TELEGRAM

        async def send_document(self, chat_id, file_path, metadata=None):
            swap_before_upload()
            uploaded.append(Path(file_path).read_text())
            return SendResult(success=True)

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        errors = _send_media_via_adapter(
            LiveAdapter(), "c", [("/workspace/out/report.txt", False)], None, loop, {"id": "job"})
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()
    return errors, uploaded


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads mode-0 files")
@pytest.mark.parametrize("suppressed", [False, True])
@pytest.mark.parametrize("lost", [1, 2])
def test_cron_live_adapter_tells_the_chat_once_about_skipped_attachments(workspace, monkeypatch, lost, suppressed):
    """The platform never sees a skipped attachment, so the job itself must tell the chat: once per
    target, on the attachments' own route, while the run status still names every file."""
    import asyncio
    import threading
    from types import SimpleNamespace
    import cron.scheduler_delivery as sd
    report = Path(_approved())
    names = ["report.txt", "second.txt"][:lost]
    for name in [*names, "kept.txt"]:
        report.with_name(name).write_text(name)
        report.with_name(name).chmod(0 if name in names else 0o600)
    media = [(str(report.with_name(name)), False) for name in [*names, "kept.txt"]]
    monkeypatch.setattr("gateway.warning_notifications.warning_notifications_enabled", lambda *_a, **_kw: not suppressed)
    adapter = _Adapter()
    uploaded = []

    async def send_document(chat_id, file_path, metadata=None, **_kw):
        uploaded.append(Path(file_path).read_text())
        return SendResult(success=True)
    monkeypatch.setattr(adapter, "send_document", send_document)
    send = AsyncMock(return_value=SendResult(success=True))
    monkeypatch.setattr(adapter, "send", send)
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    fields = {name: None for name in sd._TargetDelivery.__dataclass_fields__}
    fields.update(job={"id": "job"}, platform=Platform.TELEGRAM, platform_name="telegram", chat_id="c",
                  config=SimpleNamespace(get_home_channel=lambda _p: None), runtime_adapter=adapter, loop=loop)
    errors = []
    try:
        sd._live_send_media(sd._TargetDelivery(**fields), {"thread_id": "7"}, media, errors, [])
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()
    assert uploaded == ["kept.txt"]
    assert len(errors) == lost and all("changed after validation" in e for e in errors)
    assert [(c.args[0], c.kwargs["metadata"]) for c in send.await_args_list] == (
        [] if suppressed else [("c", {"thread_id": "7"})])


_GONE = "Bad Request: message thread not found"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads mode-0 files")
@pytest.mark.parametrize("names, refused, expected", [
    # A skipped file says nothing about the topic: what was sent decides, and only that is sent again.
    (["skipped.txt", "kept.txt"], {"kept.txt": _GONE, "notice": _GONE},
     [("kept.txt", "7"), "recreate", ("kept.txt", "8"), ("notice", "8")]),
    # Nothing was sent, so the notice is what finds the topic gone.
    (["skipped.txt"], {"notice": _GONE}, [("notice", "7"), "recreate", ("notice", "8")]),
    # A file that was sent keeps its topic, whatever becomes of the notice.
    (["skipped.txt", "kept.txt"], {"notice": _GONE}, [("kept.txt", "7"), ("notice", "7")]),
    # A file's own name is not the platform's answer.
    (["thread not found.txt"], {"notice": "Forbidden"}, [("notice", "7")]),
    (["thread not found.txt", "kept, thread not found.txt"],
     {"kept, thread not found.txt": "Forbidden", "notice": "Forbidden"},
     [("kept, thread not found.txt", "7"), ("notice", "7")]),
])
def test_cron_recreates_a_deleted_topic_although_an_attachment_was_skipped(
        workspace, monkeypatch, names, refused, expected):
    """A media-only job aimed at a named Telegram DM topic that was deleted: the files that can be
    sent and one notice reach the recreated topic, once each."""
    import asyncio
    import threading
    from types import SimpleNamespace
    from cron.scheduler import _deliver_result
    report = Path(_approved())
    for name in names:
        report.with_name(name).write_text(name)
        report.with_name(name).chmod(0o600 if name.startswith("kept") else 0)
    monkeypatch.setattr("gateway.warning_notifications.warning_notifications_enabled", lambda *_a, **_kw: True)
    calls = []

    class Topics(_Adapter):
        async def ensure_dm_topic(self, chat_id, name, force_create=False):
            if force_create:
                calls.append("recreate")
            return "8" if force_create else "7"

        def _answer(self, what, metadata):
            calls.append((what, metadata["thread_id"]))
            error = refused.get(what) if metadata["thread_id"] == "7" else None
            return SendResult(success=error is None, message_id="m", error=error)

        async def send(self, chat_id, content, reply_to=None, metadata=None):
            return self._answer("notice", metadata)

        async def send_document(self, chat_id, file_path, metadata=None, **_kw):
            return self._answer(Path(file_path).read_text(), metadata)

    config = SimpleNamespace(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)},
                             get_home_channel=lambda _p: None)
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda *_a, **_kw: config)
    monkeypatch.setattr(BasePlatformAdapter, "extract_media", staticmethod(
        lambda _content: ([(str(report.with_name(name)), False) for name in names], "")))
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        error = _deliver_result({"id": "job", "name": "job", "deliver": "telegram:722341991:Reports"},
                                "MEDIA:x", adapters={Platform.TELEGRAM: Topics()}, loop=loop)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()
    assert calls == expected
    assert error.count("changed after validation") == 1
    assert ("kept" in error) == ("Forbidden" in error)


def test_cron_live_adapter_uploads_the_approved_file(workspace):
    assert _cron_live_send(workspace) == ([], ["workspace-copy"])


def test_cron_attachment_changed_before_pinning_is_reported_not_sent(workspace, monkeypatch):
    validate = BasePlatformAdapter.filter_media_delivery_paths

    def validate_then_swap(*args, **kwargs):
        kept = validate(*args, **kwargs)
        workspace()
        return kept
    monkeypatch.setattr(BasePlatformAdapter, "filter_media_delivery_paths", staticmethod(validate_then_swap))

    errors, uploaded = _cron_live_send(lambda: None)
    assert uploaded == []
    assert any("changed after validation" in e for e in errors)


@pytest.mark.asyncio
async def test_kanban_artifact_upload_sends_the_approved_file(workspace, monkeypatch):
    from gateway.kanban_watchers import GatewayKanbanWatchersMixin
    adapter = _Adapter()
    uploaded = []

    async def send_document(chat_id, file_path, metadata=None, **_kw):
        workspace()
        uploaded.append(Path(file_path).read_text())
        return SendResult(success=True)
    monkeypatch.setattr(adapter, "send_document", send_document)

    await GatewayKanbanWatchersMixin._deliver_kanban_artifacts(
        None, adapter=adapter, chat_id="c", metadata={}, event_payload={"artifacts": [_approved()]}, task=None)
    assert uploaded == ["workspace-copy"]


def test_api_server_inlines_the_approved_image(workspace, monkeypatch, tmp_path):
    import base64
    from gateway.platforms import api_server
    host_dir = Path(_approved()).parent
    (host_dir / "chart.png").write_bytes(b"workspace-png")
    (tmp_path / "elsewhere" / "chart.png").write_bytes(b"not-for-delivery")
    validate = api_server.validate_media_delivery_path

    def validate_then_swap(path, *args, **kwargs):
        safe = validate(path, *args, **kwargs)
        assert safe, "the workspace image must pass validation"
        workspace()
        return safe
    monkeypatch.setattr(api_server, "validate_media_delivery_path", validate_then_swap)

    inlined = api_server._resolve_media_to_data_urls("MEDIA:/workspace/out/chart.png")
    assert base64.b64encode(b"not-for-delivery").decode() not in inlined
    assert inlined == "MEDIA:/workspace/out/chart.png"


def _cron_standalone_send(platform, media_path):
    import cron.scheduler_delivery as sd
    fields = {name: None for name in sd._TargetDelivery.__dataclass_fields__}
    fields.update(job={"id": "job"}, platform=platform, platform_name=platform.value, chat_id="c",
                  pconfig=PlatformConfig(enabled=True, token="t"))
    return sd._standalone_send(sd._TargetDelivery(**fields), "done", [(media_path, False)])


def test_attachment_gone_before_pinning_is_reported_by_the_standalone_lane(standalone_uploads):
    approved = _approved()
    Path(approved).unlink()
    result, err = _cron_standalone_send(Platform.TELEGRAM, approved)
    assert err is None and standalone_uploads == []
    assert result["warnings"] == ["1 attachment(s) changed after validation and were not sent"]


def test_photon_standalone_sends_the_pinned_copy_under_a_strict_allowlist(workspace, monkeypatch):
    from types import SimpleNamespace
    from gateway import media_policy
    from gateway.outbound import send as outbound
    from plugins.platforms.photon import adapter as photon
    approved = _approved()
    monkeypatch.setattr(media_policy, "media_delivery_allow_dirs", lambda: str(Path(approved).parent))
    monkeypatch.setattr(media_policy, "media_delivery_strict", lambda: True)
    monkeypatch.setattr(media_policy, "media_delivery_trust_recent", lambda: False)
    monkeypatch.setattr(outbound, "_plugin_standalone_sender", lambda _name: (photon._standalone_send, None))
    monkeypatch.setattr(photon, "_get_scoped_secret", lambda name, *_a: "12345" if "SIDECAR" in name else "")
    posted = []

    async def post(_client, url, *, json, **_kw):
        posted.append((url.rsplit("/", 1)[-1], Path(json["path"]).read_text() if "path" in json else None))
        return SimpleNamespace(status_code=200, json=lambda: {"ok": True, "messageId": "m"})
    monkeypatch.setattr(photon.httpx.AsyncClient, "post", post)

    result, err = _cron_standalone_send(Platform("photon"), approved)
    assert (err, result["success"]) == (None, True)
    assert ("send-attachment", "workspace-copy") in posted
