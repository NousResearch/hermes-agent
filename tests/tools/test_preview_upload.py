import json

import pytest

from tools import preview_upload as uploads
from tools.drive_preview_tool import drive_preview_tool


@pytest.fixture
def staged(tmp_path, monkeypatch):
    folder = tmp_path / "preview-uploads"
    folder.mkdir()
    path = folder / "sample.pdf"
    path.write_bytes(b"%PDF-1.4")
    grant = {"file": path.name, "url": "https://example.org/job", "selector": "#cv"}
    monkeypatch.setattr(uploads, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(uploads, "_grants", lambda: {"sample": grant})
    return path, grant


def test_inline_executor_forwards_upload_alias(staged):
    from types import SimpleNamespace

    from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext

    calls = []
    agent = SimpleNamespace(
        drive_preview_callback=lambda p: calls.append(p) or '{"success":true}'
    )
    result = INLINE_TOOL_EXECUTORS["drive_preview"](
        agent,
        {"action": "upload", "upload": "sample"},
        InlineToolContext(effective_task_id="test"),
    )
    assert json.loads(result) == {"success": True}
    assert calls[0]["upload"]["name"] == "sample.pdf"


def send(**kwargs):
    calls = []
    result = drive_preview_tool(
        action="upload",
        callback=lambda p: calls.append(p) or '{"success":true}',
        **kwargs,
    )
    return calls, json.loads(result)


def test_upload(staged):
    calls, result = send(upload="sample")
    assert result == {"success": True}
    assert calls == [
        {
            "action": "upload",
            "upload": {
                "name": "sample.pdf",
                "mime": "application/pdf",
                "data": "JVBERi0xLjQ=",
                "url": "https://example.org/job",
                "selector": "#cv",
            },
        }
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"upload": "../sample"},
        {"upload": "sample", "selector": "input"},
        {"upload": "sample", "submit": True},
    ],
)
def test_no_model_overrides(staged, kwargs):
    assert not send(**kwargs)[0]


def test_invalid_grants(staged):
    path, grant = staged
    for update in (
        {"file": "../sample.pdf"},
        {"url": "http://example.org/"},
        {"selector": ""},
    ):
        original = grant.copy()
        grant.update(update)
        assert not send(upload="sample")[0]
        grant.update(original)
    path.write_bytes(b"x" * (uploads.MAX_BYTES + 1))
    assert not send(upload="sample")[0]
    path.unlink()
    assert not send(upload="sample")[0]
    target = path.parent / "other.pdf"
    target.write_bytes(b"private")
    path.symlink_to(target)
    assert not send(upload="sample")[0]


def test_transport_error_does_not_echo_payload(staged):
    def fail(payload):
        raise RuntimeError(str(payload))

    result = drive_preview_tool(action="upload", upload="sample", callback=fail)
    assert "JVBER" not in result and "sample.pdf" not in result
