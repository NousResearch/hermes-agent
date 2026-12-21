"""A Docker sandbox can rewrite its bind-mounted workspace while the gateway is still sending the
final text: the file a MEDIA path was approved for must be the one the transport uploads, even if
a directory on that path is later replaced by a link to somewhere the delivery policy refuses."""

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
