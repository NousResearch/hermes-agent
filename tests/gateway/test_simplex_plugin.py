"""Tests for the SimpleX Chat platform-plugin adapter.

Loaded via the ``_plugin_adapter_loader`` helper so this lives under
``plugin_adapter_simplex`` in ``sys.modules`` and cannot collide with
sibling platform-plugin tests in the same process.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from plugins.platforms.simplex.outbound_media import deliverable_media
from tests.gateway._plugin_adapter_loader import load_plugin_adapter

_simplex = load_plugin_adapter("simplex")

SimplexAdapter = _simplex.SimplexAdapter
check_requirements = _simplex.check_requirements
validate_config = _simplex.validate_config
is_connected = _simplex.is_connected
register = _simplex.register
_env_enablement = _simplex._env_enablement
_standalone_send = _simplex._standalone_send
_is_image_ext = _simplex._is_image_ext
_is_audio_ext = _simplex._is_audio_ext
_CORR_PREFIX = _simplex._CORR_PREFIX


# ---------------------------------------------------------------------------
# 2. check_requirements / validate_config / is_connected
# ---------------------------------------------------------------------------


def test_validate_config_uses_env_or_extra():
    from gateway.config import PlatformConfig
    # Empty extra + no env → invalid
    cfg = PlatformConfig(enabled=True)
    assert validate_config(cfg) is False
    # extra-only path → valid
    cfg2 = PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"})
    assert validate_config(cfg2) is True


# ---------------------------------------------------------------------------
# 3. _env_enablement seeds PlatformConfig.extra
# ---------------------------------------------------------------------------


def test_env_enablement_seeds_home_channel(monkeypatch):
    monkeypatch.setenv("SIMPLEX_WS_URL", "ws://127.0.0.1:5225")
    monkeypatch.setenv("SIMPLEX_HOME_CHANNEL", "42")
    monkeypatch.setenv("SIMPLEX_HOME_CHANNEL_NAME", "Personal")
    seed = _env_enablement()
    assert seed["home_channel"] == {"chat_id": "42", "name": "Personal"}


# ---------------------------------------------------------------------------
# 6. Correlation IDs
# ---------------------------------------------------------------------------


def test_corr_id_pending_set_self_trims():
    from gateway.config import PlatformConfig
    cfg = PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"})
    adapter = SimplexAdapter(cfg)
    adapter._max_pending_corr = 4
    for _ in range(10):
        adapter._make_corr_id()
    # After many additions, the pending set should be bounded by the trim
    # logic — at most one trim window above the cap.
    assert len(adapter._pending_corr_ids) <= adapter._max_pending_corr + 1


# ---------------------------------------------------------------------------
# 7. Outbound send (mocked WS)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_send_dm():
    """DMs use the structured ``/_send @<id> json [...]`` form.

    The bare ``@<id> text`` chat-command form is unreliable — the
    daemon silently drops messages when it cannot resolve the display
    name.  The structured ``/_send`` form addresses by ID and
    survives newlines/quoting through ``json.dumps``, matching what
    ``send_image`` and ``send_document`` already do.
    """
    from gateway.config import PlatformConfig
    cfg = PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"})
    adapter = SimplexAdapter(cfg)

    async def send_and_reply(raw_payload):
        payload = json.loads(raw_payload)
        await adapter._handle_event(
            {
                "corrId": payload["corrId"],
                "resp": {
                    "type": "newChatItems",
                    "chatItems": [{"chatItem": {"meta": {"itemId": 4188}}}],
                },
            }
        )

    mock_ws = AsyncMock()
    mock_ws.send.side_effect = send_and_reply
    adapter._ws = mock_ws

    result = await adapter.send("contact-42", "Hello, SimpleX!")
    mock_ws.send.assert_called_once()
    payload = json.loads(mock_ws.send.call_args[0][0])
    assert payload["cmd"].startswith("/_send @contact-42 json ")
    msg_content = json.loads(payload["cmd"].split(" json ", 1)[1])[0][
        "msgContent"
    ]
    assert msg_content == {"type": "text", "text": "Hello, SimpleX!"}
    assert payload["corrId"].startswith(_CORR_PREFIX)
    assert result.success is True
    assert result.message_id == "4188"



@pytest.mark.asyncio
async def test_send_group():
    """Groups use the structured ``/_send #<id> json [...]`` form.

    The bracket chat-command form ``#[<id>] text`` *looks* like an exact
    ID match in the daemon docs but is parsed as a display-name lookup
    — so messages to groups whose display name isn't literally the ID
    silently drop. The structured ``/_send`` form addresses by numeric
    ID and survives newlines/quoting through ``json.dumps``.
    """
    from gateway.config import PlatformConfig
    cfg = PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"})
    adapter = SimplexAdapter(cfg)

    async def send_and_reply(raw_payload):
        payload = json.loads(raw_payload)
        await adapter._handle_event(
            {
                "corrId": payload["corrId"],
                "resp": {
                    "type": "newChatItems",
                    "chatItems": [{"chatItem": {"meta": {"itemId": 4188}}}],
                },
            }
        )

    mock_ws = AsyncMock()
    mock_ws.send.side_effect = send_and_reply
    adapter._ws = mock_ws

    result = await adapter.send("group:grp-99", "Hello, group!")
    payload = json.loads(mock_ws.send.call_args[0][0])
    assert payload["cmd"].startswith("/_send #grp-99 json ")
    msg_content = json.loads(payload["cmd"].split(" json ", 1)[1])[0][
        "msgContent"
    ]
    assert msg_content == {"type": "text", "text": "Hello, group!"}
    assert result.success is True
    assert result.message_id == "4188"


@pytest.mark.asyncio
async def test_send_returns_failure_when_disconnected_or_ws_errors():
    from gateway.config import PlatformConfig

    cfg = PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"})
    adapter = SimplexAdapter(cfg)
    disconnected = await adapter.send("contact-42", "hi")
    assert disconnected.success is False
    assert disconnected.retryable is True

    adapter._ws = AsyncMock()
    adapter._ws.send.side_effect = OSError("broken pipe")
    result = await adapter.send("contact-42", "hi")
    assert result.success is False
    assert result.retryable is True
    assert "broken pipe" in (result.error or "")


@pytest.mark.asyncio
async def test_send_surfaces_chat_cmd_error_and_handles_timeout_or_no_items():
    from gateway.config import PlatformConfig

    cfg = PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"})
    adapter = SimplexAdapter(cfg)
    adapter._send_reply_timeout = 0.02
    adapter._ws = AsyncMock()

    async def reply_with(resp):
        async def _cb(raw_payload):
            payload = json.loads(raw_payload)
            await adapter._handle_event({"corrId": payload["corrId"], "resp": resp})

        return _cb

    # Real SimpleX ErrorStore shape: chatError.storeError (not errorType.errorStore)
    adapter._ws.send.side_effect = await reply_with({
        "type": "chatCmdError",
        "chatError": {"type": "errorStore", "storeError": {"type": "largeMsg"}},
    })
    err_result = await adapter.send("contact-42", "oversized")
    assert err_result.success is False
    assert err_result.retryable is False
    assert "errorStore.largeMsg" in (err_result.error or "")

    # Real SimpleX ErrorAgent shape
    adapter._ws.send.side_effect = await reply_with({
        "type": "chatCmdError",
        "chatError": {"type": "errorAgent", "agentError": {"type": "CMD"}},
    })
    agent_err = await adapter.send("contact-42", "agent fail")
    assert agent_err.success is False
    assert "errorAgent.CMD" in (agent_err.error or "")

    # Real SimpleX Error (ChatErrorType) shape
    adapter._ws.send.side_effect = await reply_with({
        "type": "chatCmdError",
        "chatError": {"type": "error", "errorType": {"type": "fileNotApproved", "fileId": 22}},
    })
    type_err = await adapter.send("contact-42", "file fail")
    assert type_err.success is False
    assert "fileNotApproved" in (type_err.error or "")

    adapter._ws.send.side_effect = None
    timeout_result = await adapter.send("contact-42", "no reply")
    assert timeout_result.success is True
    assert timeout_result.message_id is None

    adapter._ws.send.side_effect = await reply_with({"type": "ok"})
    no_items_result = await adapter.send("contact-42", "ok reply")
    assert no_items_result.success is True
    assert no_items_result.message_id is None


@pytest.mark.asyncio
async def test_send_items_returns_item_id_and_surfaces_chat_cmd_error():
    from gateway.config import PlatformConfig

    cfg = PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"})
    adapter = SimplexAdapter(cfg)

    disconnected = await adapter._send_items("contact-42", [{"msgContent": {"type": "text", "text": "x"}}], "err")
    assert disconnected.success is False
    assert disconnected.retryable is True

    adapter._ws = AsyncMock()

    async def reply_with_id(raw_payload):
        payload = json.loads(raw_payload)
        await adapter._handle_event(
            {
                "corrId": payload["corrId"],
                "resp": {
                    "type": "newChatItems",
                    "chatItems": [{"chatItem": {"meta": {"itemId": 7712}}}],
                },
            }
        )

    adapter._ws.send.side_effect = reply_with_id
    ok = await adapter._send_items("contact-42", [{"msgContent": {"type": "text", "text": "x"}}], "err")
    assert ok.success is True
    assert ok.message_id == "7712"

    async def reply_cmd_error(raw_payload):
        payload = json.loads(raw_payload)
        await adapter._handle_event(
            {
                "corrId": payload["corrId"],
                "resp": {"type": "chatCmdError", "chatError": {"type": "noChat"}},
            }
        )

    adapter._ws.send.side_effect = reply_cmd_error
    bad = await adapter._send_items("contact-42", [{"msgContent": {"type": "text", "text": "x"}}], "err")
    assert bad.success is False
    assert "noChat" in (bad.error or "")


@pytest.mark.asyncio
async def test_send_text_and_media_returns_last_message_id_and_cancellation_cleans_pending(tmp_path):
    import asyncio
    from unittest.mock import patch
    from gateway.config import PlatformConfig
    from gateway.platforms.base import SendResult

    doc = tmp_path / "doc.pdf"
    doc.write_bytes(b"%PDF-1.4 synthetic")

    cfg = PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"})
    adapter = SimplexAdapter(cfg)
    adapter._ws = AsyncMock()

    async def reply_with_text_id(raw_payload):
        payload = json.loads(raw_payload)
        await adapter._handle_event(
            {
                "corrId": payload["corrId"],
                "resp": {
                    "type": "newChatItems",
                    "chatItems": [{"chatItem": {"meta": {"itemId": 100}}}],
                },
            }
        )

    adapter._ws.send.side_effect = reply_with_text_id
    with patch.object(adapter, "send_document", return_value=SendResult(success=True, message_id="200")):
        res = await adapter.send("contact-42", f"hello MEDIA:{doc}")
    assert res.success is True
    assert res.message_id == "200"

    # Cancelling an in-flight command must still pop its pending_responses entry.
    adapter._ws.send.side_effect = None
    task = asyncio.create_task(adapter._send_command_checked("/contacts", timeout=5.0))
    await asyncio.sleep(0)
    assert len(adapter._pending_responses) == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert adapter._pending_responses == {}


@pytest.mark.parametrize(("mode", "color"), [
    ("RGBA", (255, 0, 0, 128)),
    ("LA", (128, 128)),
    ("P", 0),
])
def test_prepare_image_flattens_jpeg_incompatible_modes(tmp_path, mode, color):
    from PIL import Image

    image_path = tmp_path / f"{mode}.png"
    image = Image.new(mode, (256, 128), color)
    if mode == "P":
        image.putpalette([255, 0, 0] + [0, 0, 0] * 255)
        image.info["transparency"] = 0
    image.save(image_path)

    prepared_path, thumb_uri = SimplexAdapter._prepare_image(str(image_path))

    assert prepared_path == str(image_path)
    encoded = thumb_uri.removeprefix(_simplex._THUMB_URI_PREFIX)
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as thumbnail:
        assert thumbnail.mode == "RGB"
        assert thumbnail.size == (128, 64)


@pytest.mark.asyncio
async def test_send_image_reports_thumbnail_preparation_failure(tmp_path, monkeypatch):
    adapter = _adapter_with_ws()
    image_path = tmp_path / "broken.png"
    image_path.write_bytes(b"not an image")
    monkeypatch.setattr(adapter, "_prepare_image", MagicMock(side_effect=OSError("bad image")))
    adapter._send_items = AsyncMock()

    result = await adapter.send_image_file("contact-42", str(image_path))

    assert result.success is False
    assert result.error == "Failed to prepare image: bad image"
    adapter._send_items.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_uploads_only_paths_the_delivery_filter_accepts(tmp_path, monkeypatch):
    """send() gets text whose refused MEDIA tags were left in on purpose; it must not upload them."""
    import os
    from gateway.platforms.base import SendResult

    home = tmp_path / "hermes"
    (home / "auth").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    env_file, auth_file, oauth_file = home / ".env", home / "auth.json", home / "auth" / "google_oauth.json"
    env_file.write_text("FAKE_KEY=synthetic")
    auth_file.write_text('{"token": "synthetic"}')
    oauth_file.write_text('{"token": "synthetic"}')
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF-1.4 synthetic")

    adapter = _adapter_with_ws()
    adapter.send_document = AsyncMock(return_value=SendResult(success=True))
    adapter.send_voice = AsyncMock(return_value=SendResult(success=True))
    text = (f"here MEDIA:{env_file}\nMEDIA:{auth_file}\nMEDIA:{report}\n"
            f"example:\n```\nMEDIA:{oauth_file}\n```\n")

    result = await adapter.send("contact-42", text)

    assert result.success is True
    uploaded = [c.args[1] for c in adapter.send_document.await_args_list + adapter.send_voice.await_args_list]
    assert [os.path.realpath(p) for p in uploaded] == [os.path.realpath(report)]


def _recording_adapter(runner=None):
    """An adapter whose real send_voice / send_document reach a recorded daemon command."""
    from gateway.platforms.base import SendResult

    adapter = _adapter_with_ws()
    adapter.gateway_runner = runner
    adapter._send_items = AsyncMock(return_value=SendResult(success=True))
    return adapter


def _sent(adapter):
    """``([(msgContent type, file name)], [text])`` handed to the daemon."""
    items = [call.args[1][0] for call in adapter._send_items.await_args_list]
    files = [(i["msgContent"]["type"], Path(i.get("filePath") or i["fileSource"]["filePath"]).name) for i in items]
    commands = [json.loads(call.args[0])["cmd"] for call in adapter._ws.send.await_args_list]
    return files, [json.loads(cmd.split(" json ", 1)[1])[0]["msgContent"]["text"] for cmd in commands]


@pytest.mark.asyncio
async def test_send_uploads_accepted_files_and_leaves_other_text_alone(tmp_path):
    for name in ("note.ogg", "build.weird", "Makefile"):
        (tmp_path / name).write_text("x")
    adapter = _recording_adapter()

    await adapter.send("4", f"ok MEDIA:{tmp_path}/note.ogg MEDIA:{tmp_path}/build.weird MEDIA:{tmp_path}/Makefile")
    files, [text] = _sent(adapter)
    assert sorted(files) == [("file", "Makefile"), ("file", "build.weird"), ("voice", "note.ogg")]
    assert text.strip() == "ok"

    adapter = _recording_adapter()
    refused = f"MEDIA:{tmp_path}/missing.pdf"  # nothing to upload: the message must not vanish
    assert (await adapter.send("4", refused)).success
    assert _sent(adapter) == ([], [refused])


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_id, route, caller", [
    ("4", {"chat_id": "4"}, None),
    ("4", {"user_id": "4"}, None),
    ("group:7", {"user_id": "member"}, None),
    ("4", {"chat_id": "4", "profile": "other"}, "work"),
], ids=["routed-chat", "routed-contact", "routed-group-member", "calling-profile"])
async def test_send_applies_the_policy_of_every_profile_behind_the_text(tmp_path, monkeypatch, chat_id, route, caller):
    """``gateway.strict`` of the profile that wrote the text decides, not only the launch profile's."""
    import os
    from contextlib import nullcontext
    from gateway.config import GatewayConfig
    from gateway.profile_routing import parse_profile_routes
    from gateway.run import GatewayRunner, _profile_runtime_scope

    root = tmp_path / "hermes"
    work = root / "profiles" / "work"
    for home in (work, root / "profiles" / "other"):
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("{}")
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").write_text("{}")
    old = tmp_path / "old.weird"
    old.write_text("x")
    os.utime(old, (1, 1))  # outside strict mode's recency window
    routes = parse_profile_routes([{"name": "r", "platform": "simplex", "profile": "work", **route}])
    adapter = _recording_adapter(GatewayRunner(GatewayConfig(multiplex_profiles=True, profile_routes=routes)))

    for strict, files in (("false", [("file", "old.weird")]), ("true", [])):
        (work / "config.yaml").write_text(f"gateway:\n  strict: {strict}\n")
        adapter._send_items.reset_mock()
        with _profile_runtime_scope(work) if caller else nullcontext():
            await adapter.send(chat_id, f"see MEDIA:{old}")
        assert _sent(adapter)[0] == files


def _group_runner(root, members):
    """A runner whose *members* each reach a profile of the same name through a ``user_id`` route."""
    from gateway.config import GatewayConfig
    from gateway.profile_routing import parse_profile_routes
    from gateway.run import GatewayRunner

    for home in (root, *(root / "profiles" / name for name in members)):
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_text("{}")
    return GatewayRunner(GatewayConfig(multiplex_profiles=True, profile_routes=parse_profile_routes(
        [{"name": name, "platform": "simplex", "user_id": name, "profile": name} for name in members])))


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["malformed", "backend-down"])
async def test_send_keeps_the_text_when_a_profile_policy_cannot_be_read(tmp_path, monkeypatch, caplog, failure):
    """One member's broken config holds back the file, never the message to everyone else."""
    from hermes_cli import config_backend

    root = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(root))
    report = tmp_path / "report.pdf"
    report.write_text("x")
    adapter = _recording_adapter(_group_runner(root, ["healthy", "broken"]))
    text = f"done, see MEDIA:{report}"
    await adapter.send("group:7", text)
    assert _sent(adapter)[0] == [("file", "report.pdf")]

    config = root / "profiles" / "broken" / "config.yaml"
    if failure == "malformed":
        config.write_text("gateway: [unclosed\n")
    else:
        read = config_backend.read_config_doc_readonly

        def down(path, *args, **kwargs):
            if Path(path) == config:
                raise config_backend.ConfigBackendUnavailable("backend down")
            return read(path, *args, **kwargs)
        monkeypatch.setattr(config_backend, "read_config_doc_readonly", down)
    adapter._send_items.reset_mock()
    adapter._ws.send.reset_mock()

    assert (await adapter.send("group:7", text)).success
    assert _sent(adapter) == ([], [text])
    assert "cannot apply a profile's delivery policy" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_id, route", [("4", {"chat_id": "4"}), ("group:7", {"user_id": "member"})],
                         ids=["chat", "group-member"])
@pytest.mark.parametrize("state", ["deleted", "parked"])
async def test_send_holds_files_back_when_a_routed_profile_is_not_served(
        tmp_path, monkeypatch, caplog, chat_id, route, state):
    """A route to a profile this gateway does not serve must not fall back to the caller's policy."""
    from gateway.config import GatewayConfig
    from gateway.profile_routing import parse_profile_routes
    from gateway.run import GatewayRunner

    root = tmp_path / "hermes"
    root.mkdir()
    (root / "config.yaml").write_text("{}")
    if state == "parked":
        work = root / "profiles" / "work"
        work.mkdir(parents=True)
        (work / "config.yaml").write_text("gateway:\n  strict: true\n")
        (work / "gateway.parked").touch()
    monkeypatch.setenv("HERMES_HOME", str(root))
    report = tmp_path / "report.pdf"
    report.write_text("x")
    routes = parse_profile_routes([{"name": "r", "platform": "simplex", "profile": "work", **route}])
    adapter = _recording_adapter(GatewayRunner(GatewayConfig(multiplex_profiles=True, profile_routes=routes)))

    text = f"see MEDIA:{report}"
    assert (await adapter.send(chat_id, text)).success
    assert _sent(adapter) == ([], [text])
    assert "routed profile 'work' is not served" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("caller, in_routed, sent", [
    ("routed", True, "routed"), ("other", True, None), ("other", False, None)],
    ids=["same-profile", "both-have-it", "only-the-caller-has-it"])
async def test_send_never_reads_a_container_path_with_another_profiles_mounts(
        tmp_path, monkeypatch, caller, in_routed, sent):
    """Two Docker profiles mount ``/output``: the tag names a file only if both read it as the same one."""
    from gateway.config import GatewayConfig
    from gateway.profile_routing import parse_profile_routes
    from gateway.run import GatewayRunner, _profile_runtime_scope

    root = tmp_path / "hermes"
    for name in ("routed", "other"):
        out = tmp_path / f"out_{name}"
        out.mkdir()
        if in_routed or name == "other":
            (out / "x.pdf").write_text(name)
        home = root / "profiles" / name
        home.mkdir(parents=True)
        (home / "config.yaml").write_text(json.dumps(
            {"terminal": {"backend": "docker", "docker_volumes": [f"{out}:/output"]}}))
    (root / "config.yaml").write_text("{}")
    monkeypatch.setenv("HERMES_HOME", str(root))
    routes = parse_profile_routes([{"name": "r", "platform": "simplex", "profile": "routed", "chat_id": "4"}])
    adapter = _recording_adapter(GatewayRunner(GatewayConfig(multiplex_profiles=True, profile_routes=routes)))

    with _profile_runtime_scope(root / "profiles" / caller):
        assert (await adapter.send("4", "see MEDIA:/output/x.pdf")).success
    uploaded = [Path(call.args[1][0]["filePath"]).read_text() for call in adapter._send_items.await_args_list]
    assert uploaded == ([sent] if sent else [])
    assert _sent(adapter)[1] == ["see" if sent else "see MEDIA:/output/x.pdf"]


@pytest.mark.asyncio
async def test_send_looks_up_remote_files_off_the_event_loop(tmp_path, monkeypatch):
    import threading
    from gateway import media_fetch

    copy = tmp_path / "copy.pdf"
    copy.write_text("x")
    threads = []
    monkeypatch.setattr(media_fetch, "fetch_remote_media",
                        lambda raw: threads.append(threading.get_ident()) or str(copy))
    adapter = _recording_adapter()

    await adapter.send("4", "see MEDIA:/sandbox/only.pdf")
    assert _sent(adapter) == ([("file", "copy.pdf")], ["see"])
    assert len(threads) == 1 and threads[0] != threading.get_ident()


@pytest.mark.asyncio
async def test_repeated_tags_for_one_remote_file_send_it_once(tmp_path, monkeypatch):
    """Every fetch makes a copy with a new name, so the copies cannot be matched up afterwards."""
    from gateway import media_fetch

    fetched = []

    def fetch(raw):
        fetched.append(raw)
        copy = tmp_path / f"copy{len(fetched)}.pdf"
        copy.write_text("x")
        return str(copy)
    monkeypatch.setattr(media_fetch, "fetch_remote_media", fetch)
    adapter = _recording_adapter()

    await adapter.send("4", "see MEDIA:/sandbox/a.pdf and MEDIA:/sandbox/b.pdf, again MEDIA:/sandbox/a.pdf")
    assert fetched == ["/sandbox/a.pdf", "/sandbox/b.pdf"]
    files, [text] = _sent(adapter)
    assert files == [("file", "copy1.pdf"), ("file", "copy2.pdf")]
    assert "MEDIA:" not in text


@pytest.mark.asyncio
async def test_a_later_text_does_not_overtake_one_whose_files_are_being_checked(monkeypatch):
    import threading
    from gateway import media_fetch

    looking, found = threading.Event(), threading.Event()
    monkeypatch.setattr(media_fetch, "fetch_remote_media", lambda raw: looking.set() or found.wait(10) and None)
    adapter = _recording_adapter()
    first = asyncio.create_task(adapter.send("4", "first MEDIA:/sandbox/a.pdf"))
    try:
        assert await asyncio.to_thread(looking.wait, 10)
        second = asyncio.create_task(adapter.send("4", "second"))
        await asyncio.wait_for(adapter.send("5", "other chat"), 10)  # only the same chat waits
        assert _sent(adapter)[1] == ["other chat"]
    finally:
        found.set()
    await asyncio.gather(first, second)
    assert _sent(adapter)[1] == ["other chat", "first MEDIA:/sandbox/a.pdf", "second"]


@pytest.mark.asyncio
async def test_a_slow_file_lookup_does_not_hold_up_the_chat(monkeypatch, caplog):
    import threading
    from gateway import media_fetch

    found = threading.Event()
    monkeypatch.setattr(media_fetch, "fetch_remote_media", lambda raw: found.wait(30) and None)
    monkeypatch.setattr(_simplex, "_FILE_CHECK_SECONDS", 0.05)
    adapter = _recording_adapter()
    try:
        results = await asyncio.wait_for(asyncio.gather(
            adapter.send("4", "first MEDIA:/sandbox/a.pdf"), adapter.send("4", "second")), 5)
    finally:
        found.set()
    assert all(result.success for result in results)
    assert _sent(adapter) == ([], ["first MEDIA:/sandbox/a.pdf", "second"])
    assert "timed out" in caplog.text


@pytest.mark.asyncio
async def test_a_remote_file_is_not_fetched_when_another_profile_can_be_behind_the_text(tmp_path, monkeypatch):
    """The fetched copy lands in an allowed directory, so a strict profile could no longer refuse it."""
    from gateway import media_fetch
    from gateway.run import _profile_runtime_scope

    root = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(root))
    adapter = _recording_adapter(_group_runner(root, ["writer", "strict"]))
    (root / "profiles" / "strict" / "config.yaml").write_text("gateway:\n  strict: true\n")
    copy = root / "cache" / "documents" / "copy.pdf"
    copy.parent.mkdir(parents=True)
    copy.write_text("x")
    monkeypatch.setattr(media_fetch, "fetch_remote_media", lambda raw: str(copy))

    with _profile_runtime_scope(root / "profiles" / "writer"):
        await adapter.send("group:7", "see MEDIA:/sandbox/only.pdf")
    assert _sent(adapter) == ([], ["see MEDIA:/sandbox/only.pdf"])


@pytest.mark.asyncio
@pytest.mark.parametrize("text, left", [
    ("a MEDIA:{d}/missing.pdf b MEDIA:{d}/ok.pdf c", "a MEDIA:{d}/missing.pdf b  c"),
    ("MEDIA:{d}/ok.pdfMEDIA:{d}/missing.pdf", "MEDIA:{d}/missing.pdf"),
    ("MEDIA:{d}/missing.pdfMEDIA:{d}/ok.pdf", "MEDIA:{d}/missing.pdf"),
    ("MEDIA:{d}/.env\nMEDIA:{d}/ok.pdf\nagain `MEDIA:{d}/ok.pdf`", "MEDIA:{d}/.env\n\nagain"),
], ids=["spaced", "glued-after", "glued-before", "refused-and-repeated"])
async def test_send_removes_only_the_tags_it_uploads(tmp_path, text, left):
    """A dropped file's tag stays readable instead of vanishing next to an accepted one."""
    (tmp_path / "ok.pdf").write_text("x")
    (tmp_path / ".env").write_text("K=synthetic")
    adapter = _recording_adapter()

    assert (await adapter.send("4", text.format(d=tmp_path))).success
    assert _sent(adapter) == ([("file", "ok.pdf")], [left.format(d=tmp_path)])


@pytest.mark.asyncio
async def test_send_leaves_tags_in_stored_json_alone(tmp_path):
    """The whole message decides what is stored text, not each tag on its own."""
    (tmp_path / "ok.pdf").write_text("x")
    adapter = _recording_adapter()
    text = f"""{{"result": "MEDIA:'{tmp_path}/ok.pdf' then MEDIA:{tmp_path}/ok.pdf"}}"""

    await adapter.send("4", text)
    assert _sent(adapter) == ([], [text])


def test_group_member_policies_are_read_in_route_order(tmp_path, monkeypatch):
    members = ["m5", "m1", "m4", "m2", "m6", "m3"]
    root = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(root))
    adapter = _recording_adapter(_group_runner(root, members))
    judged = []
    scope = adapter.gateway_runner._media_delivery_scope_for_source
    monkeypatch.setattr(adapter.gateway_runner, "_media_delivery_scope_for_source",
                        lambda source: judged.append(source.user_id) or scope(source))

    deliverable_media(adapter, "group:7", "see MEDIA:/nowhere/x.pdf")
    assert judged == [None, *members]


# ---------------------------------------------------------------------------
# 7b. Channel directory enumeration (list_channels)
# ---------------------------------------------------------------------------


def _adapter_with_ws():
    from gateway.config import PlatformConfig
    cfg = PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"})
    adapter = SimplexAdapter(cfg)
    adapter._ws = AsyncMock()
    adapter._send_reply_timeout = 0.01
    return adapter


@pytest.mark.asyncio
async def test_list_channels_contacts_and_groups():
    adapter = _adapter_with_ws()

    async def fake_send_command(command, timeout=30.0):
        if command == "/contacts":
            return {
                "contacts": [
                    {"contactId": 1, "localDisplayName": "alice"},
                    {"contactId": 2, "profile": {"displayName": "bob"}},
                    "garbage",
                ]
            }
        if command == "/groups":
            return {
                "groups": [
                    {"groupId": 7, "localDisplayName": "friends"},
                    # [groupInfo, groupSummary] pair form
                    [{"groupId": 9, "groupProfile": {"displayName": "work"}}, {}],
                ]
            }
        return None

    adapter._send_command = fake_send_command
    channels = await adapter.list_channels()

    assert {"id": "alice", "name": "alice", "type": "dm"} in channels
    assert {"id": "bob", "name": "bob", "type": "dm"} in channels
    assert {"id": "group:7", "name": "friends", "type": "group"} in channels
    assert {"id": "group:9", "name": "work", "type": "group"} in channels


@pytest.mark.asyncio
async def test_list_channels_returns_none_when_disconnected():
    """None (not []) so the directory falls back to session discovery."""
    from gateway.config import PlatformConfig
    cfg = PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"})
    adapter = SimplexAdapter(cfg)
    assert adapter._ws is None
    assert await adapter.list_channels() is None


@pytest.mark.asyncio
async def test_list_channels_returns_none_on_contacts_timeout():
    adapter = _adapter_with_ws()

    async def fake_send_command(command, timeout=30.0):
        return None  # daemon unresponsive

    adapter._send_command = fake_send_command
    assert await adapter.list_channels() is None


# ---------------------------------------------------------------------------
# 9. Standalone (out-of-process) send for cron
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_standalone_send_missing_websockets(monkeypatch):
    """When websockets is unimportable, return a clean error dict.

    Implementation detail: the standalone path does ``import websockets``
    inside the function body. We simulate the package being absent by
    pulling it out of ``sys.modules`` and pointing the finder at None.
    """
    import sys
    saved_websockets = sys.modules.pop("websockets", None)
    saved_meta = list(sys.meta_path)

    class _Blocker:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name == "websockets" or name.startswith("websockets."):
                raise ImportError("websockets blocked for test")

    sys.meta_path.insert(0, _Blocker())
    try:
        pconfig = MagicMock()
        pconfig.extra = {"ws_url": "ws://localhost:5225"}
        result = await _standalone_send(pconfig, "contact-42", "hi")
        assert isinstance(result, dict)
        assert "error" in result
        assert "websockets" in result["error"]
    finally:
        sys.meta_path[:] = saved_meta
        if saved_websockets is not None:
            sys.modules["websockets"] = saved_websockets


@pytest.mark.asyncio
async def test_standalone_send_defaults_to_local_daemon(monkeypatch):
    monkeypatch.delenv("SIMPLEX_WS_URL", raising=False)
    pconfig = MagicMock()
    pconfig.extra = {}

    sent_payloads = []

    class DummyWs:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

        async def send(self, payload):
            sent_payloads.append(json.loads(payload))

    def fake_connect(url, **kwargs):
        assert url == "ws://127.0.0.1:5225"
        assert kwargs["open_timeout"] == 10
        assert kwargs["close_timeout"] == 5
        return DummyWs()

    import websockets
    monkeypatch.setattr(websockets, "connect", fake_connect)

    result = await _standalone_send(pconfig, "contact-42", "hi")
    assert result == {"success": True, "platform": "simplex", "chat_id": "contact-42"}
    assert sent_payloads[0]["cmd"].startswith("/_send @contact-42 json ")
    msg_content = json.loads(
        sent_payloads[0]["cmd"].split(" json ", 1)[1]
    )[0]["msgContent"]
    assert msg_content == {"type": "text", "text": "hi"}


@pytest.mark.asyncio
async def test_health_monitor_does_not_reconnect_quiet_healthy_ws(monkeypatch):
    from gateway.config import PlatformConfig
    cfg = PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"})
    adapter = SimplexAdapter(cfg)
    adapter._running = True
    adapter._last_ws_activity = 0
    adapter._ws = AsyncMock()

    monkeypatch.setattr(_simplex, "HEALTH_CHECK_INTERVAL", 0.01)
    monkeypatch.setattr(_simplex, "HEALTH_CHECK_STALE_THRESHOLD", 0.01)

    task = asyncio.create_task(adapter._health_monitor())
    await asyncio.sleep(0.03)
    adapter._running = False
    await asyncio.wait_for(task, timeout=1)

    adapter._ws.close.assert_not_called()




# ---------------------------------------------------------------------------
# Inbound attachment message type classification
# ---------------------------------------------------------------------------

def _make_file_chat_item(file_path: str, file_name: str, file_id: int = 7) -> dict:
    """Minimal direct-chat rcvMsgContent item carrying a completed file."""
    return {
        "chatInfo": {
            "type": "direct",
            "contact": {"contactId": 42, "localDisplayName": "tester"},
        },
        "chatItem": {
            "chatDir": {"type": "directRcv"},
            "meta": {"itemTs": "2026-01-01T00:00:00Z"},
            "content": {
                "type": "rcvMsgContent",
                "msgContent": {"type": "file", "text": "here you go"},
            },
            "file": {
                "fileId": file_id,
                "fileName": file_name,
                "fileSource": {"filePath": file_path},
            },
        },
    }


def _pending_file_chat_item(file_name: str, file_id: int = 7) -> dict:
    """The same item as newChatItems delivers it: XFTP download still in flight, no path."""
    item = _make_file_chat_item("", file_name)
    item["chatItem"]["file"] = {"fileId": file_id, "fileName": file_name}
    return item


def _rcv_file_complete(file_path: str, file_name: str) -> dict:
    return {"resp": {"type": "rcvFileComplete", "chatItem": _make_file_chat_item(file_path, file_name)}}


def _file_adapter():
    adapter = _adapter_with_ws()
    adapter.handle_message = AsyncMock()
    adapter.set_authorization_check(lambda *_args: True)
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file_name, message_type",
    [("photo.jpg", "PHOTO"), ("order.pdf", "DOCUMENT"), ("note.m4a", "VOICE")],
)
async def test_incomplete_file_is_delivered_on_rcv_file_complete(tmp_path, file_name, message_type):
    from gateway.platforms.base import MessageType

    adapter = _file_adapter()
    await adapter._handle_chat_item(_pending_file_chat_item(file_name))

    adapter.handle_message.assert_not_awaited()
    assert "direct:42:7" in adapter._pending_file_transfers
    sent = json.loads(adapter._ws.send.await_args.args[0])
    assert sent["cmd"] == "/freceive 7"

    path = str(tmp_path / file_name)
    await adapter._handle_event(_rcv_file_complete(path, file_name))

    adapter.handle_message.assert_awaited_once()
    event = adapter.handle_message.await_args.args[0]
    assert event.media_urls == [path]
    assert event.media_filenames == [file_name]
    assert event.message_type == getattr(MessageType, message_type)
    assert event.text == "here you go"
    assert "direct:42:7" not in adapter._pending_file_transfers
    await adapter.disconnect()


@pytest.mark.asyncio
async def test_rcv_file_complete_before_new_chat_items_delivers_once(tmp_path):
    """XFTP downloads start on rcvFileDescrReady, so completion can overtake newChatItems."""
    adapter = _file_adapter()
    path = tmp_path / "photo.jpg"
    path.write_bytes(b"\xff\xd8\xff\xd9")

    await adapter._handle_event(_rcv_file_complete(str(path), "photo.jpg"))
    adapter.handle_message.assert_awaited_once()
    assert adapter.handle_message.await_args.args[0].media_urls == [str(path)]

    # The late newChatItems, with or without the completed path, must not deliver it again
    # nor start a second transfer.
    adapter._ws.send.reset_mock()
    await adapter._handle_chat_item(_pending_file_chat_item("photo.jpg"))
    await adapter._handle_chat_item(_make_file_chat_item(str(path), "photo.jpg"))
    adapter.handle_message.assert_awaited_once()
    adapter._ws.send.assert_not_awaited()
    assert adapter._pending_file_transfers == {}


@pytest.mark.asyncio
async def test_completed_file_in_new_chat_items_is_not_redelivered(tmp_path):
    adapter = _file_adapter()
    path = tmp_path / "order.pdf"
    path.write_bytes(b"%PDF-1.4\n")

    await adapter._handle_chat_item(_make_file_chat_item(str(path), "order.pdf"))
    await adapter._handle_event(_rcv_file_complete(str(path), "order.pdf"))

    adapter.handle_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_rcv_file_complete_without_path_delivers_nothing():
    adapter = _file_adapter()
    await adapter._handle_chat_item(_pending_file_chat_item("photo.jpg"))
    await adapter._handle_event(_rcv_file_complete("", "photo.jpg"))

    adapter.handle_message.assert_not_awaited()
    assert "direct:42:7" in adapter._pending_file_transfers
    await adapter.disconnect()


def test_delivered_file_ids_are_bounded():
    adapter = _adapter_with_ws()
    adapter._max_delivered_files = 3
    for file_id in range(5):
        assert adapter._mark_file_delivered(f"direct:42:{file_id}")
    assert list(adapter._delivered_file_ids) == ["direct:42:2", "direct:42:3", "direct:42:4"]
    assert not adapter._mark_file_delivered("direct:42:4")




# ---------------------------------------------------------------------------
# Multiplex secondary-profile scope
# ---------------------------------------------------------------------------
#
# Every SIMPLEX_* read (auto_accept / group_allowed in __init__, ws_url in the
# registry gates, everything in _env_enablement) went through raw os.getenv,
# which under multiplexing holds the DEFAULT profile's YAML-to-env bridge
# output -- a secondary profile silently borrowed the default's daemon URL,
# group allowlist and auto-accept setting. Reads now go through the module's
# ``_get_scoped_secret`` (profile .env AND extra both honored; scoped miss
# fails closed; unscoped default profile keeps env precedence).


@pytest.fixture
def multiplex_scope():
    """Install multiplex + a secondary-profile secret scope; restore after."""
    from agent.secret_scope import (
        reset_secret_scope,
        set_multiplex_active,
        set_secret_scope,
    )

    tokens = []

    def install(scope=None):
        set_multiplex_active(True)
        tokens.append(set_secret_scope(scope or {}))

    yield install
    for token in reversed(tokens):
        reset_secret_scope(token)
    set_multiplex_active(False)


@pytest.fixture
def default_profile_env(monkeypatch):
    """The default profile's YAML-to-env bridge output in os.environ."""
    monkeypatch.setenv("SIMPLEX_WS_URL", "ws://default:5225")
    monkeypatch.setenv("SIMPLEX_GROUP_ALLOWED", "*")
    monkeypatch.setenv("SIMPLEX_AUTO_ACCEPT", "true")


def test_multiplex_scoped_miss_does_not_borrow_default_profile_env(
    multiplex_scope, default_profile_env
):
    """A secondary profile with no SimpleX config of its own must not be
    auto-enabled off the default's daemon URL, nor inherit its wide-open
    group allowlist."""
    from gateway.config import PlatformConfig

    multiplex_scope({"SOMETHING_ELSE": "x"})
    assert _env_enablement() is None
    assert check_requirements() is False
    assert is_connected(PlatformConfig(enabled=True, extra={})) is False
    adapter = SimplexAdapter(PlatformConfig(enabled=True, extra={"auto_accept": False}))
    assert adapter.group_allow_from == set()
    assert adapter.auto_accept is False


def test_multiplex_scope_reads_profile_own_env_not_default(
    multiplex_scope, default_profile_env
):
    """A secondary profile's own .env (installed as the scope) is honored --
    the extra-only shape would have ignored it."""
    multiplex_scope({"SIMPLEX_WS_URL": "ws://profile:5225", "SIMPLEX_GROUP_ALLOWED": "g1"})
    seeded = _env_enablement()
    assert seeded == {"ws_url": "ws://profile:5225", "group_allowed": "g1"}
    assert check_requirements() is True


@pytest.mark.asyncio
async def test_name_allowlist_warning_once_scoped_even_if_first_connect_fails(monkeypatch, caplog):
    """Name entries in SIMPLEX_ALLOWED_USERS are ignored by authz, so connect()
    warns -- exactly once per process for this profile/value, read the way authz
    reads it (the profile scope, not the default profile's os.environ), and even
    when the first connect fails. Reconnects build a FRESH adapter each attempt
    (gateway/run_adapters.py), so the dedup cannot live on the instance."""
    import logging

    import websockets
    from agent.secret_scope import reset_secret_scope, set_multiplex_active, set_secret_scope
    from gateway.config import PlatformConfig

    monkeypatch.setenv("SIMPLEX_ALLOWED_USERS", "bob")  # default profile's bridge output
    monkeypatch.setattr(_simplex, "_NAME_ALLOWLIST_WARNED", set())

    class DummyWs:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return None

    attempts = []

    def fake_connect(url, **kwargs):
        attempts.append(url)
        if len(attempts) == 1:
            raise OSError("daemon down")
        return DummyWs()

    async def _idle():
        return None

    def _fresh_adapter():
        adapter = SimplexAdapter(PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"}))
        monkeypatch.setattr(adapter, "_ws_listener", _idle)
        monkeypatch.setattr(adapter, "_health_monitor", _idle)
        return adapter

    monkeypatch.setattr(websockets, "connect", fake_connect)

    # Scope set inside the test: a sync fixture's ContextVar token can't be reset from here.
    set_multiplex_active(True)
    token = set_secret_scope({"SIMPLEX_ALLOWED_USERS": "4, alice"})
    try:
        with caplog.at_level(logging.WARNING):
            assert await _fresh_adapter().connect() is False  # cold boot, daemon down
            retry = _fresh_adapter()  # the reconnect watcher builds a new adapter
            assert await retry.connect(is_reconnect=True) is True
        await retry.disconnect()
    finally:
        reset_secret_scope(token)
        set_multiplex_active(False)

    warnings = [r.getMessage() for r in caplog.records if "not numeric contactIds" in r.getMessage()]
    assert len(warnings) == 1
    assert "['alice']" in warnings[0]
    assert "bob" not in warnings[0]


# ---------------------------------------------------------------------------
# Received-file path resolution (extra.files_folder)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "daemon_path", ["/srv/pic.jpg", "C:/srv/pic.jpg"], ids=["posix", "drive"]
)
async def test_absolute_file_path_not_rewritten(tmp_path, daemon_path):
    """Paths the daemon already reports as absolute must pass through
    untouched, in either POSIX or drive-letter flavor (a remote daemon may
    run on a different OS than the gateway host)."""
    from gateway.config import PlatformConfig

    cfg = PlatformConfig(
        enabled=True,
        extra={"ws_url": "ws://localhost:5225", "files_folder": str(tmp_path)},
    )
    adapter = SimplexAdapter(cfg)
    dispatched = []

    async def _capture(event):
        dispatched.append(event)

    adapter.handle_message = _capture
    await adapter._handle_chat_item(_make_file_chat_item(daemon_path, "pic.jpg"))

    assert dispatched[0].media_urls == [daemon_path]


@pytest.mark.platforms("windows")
@pytest.mark.asyncio
async def test_posix_absolute_path_not_rewritten_on_windows_host():
    """On a Windows host ``os.path`` is ``ntpath`` and judges the daemon's
    POSIX-absolute path relative; it must not be joined under files_folder
    (yielding a bogus ``C:/srv/pic.jpg`` that does not exist on either side)."""
    from gateway.config import PlatformConfig

    cfg = PlatformConfig(
        enabled=True,
        extra={"ws_url": "ws://localhost:5225", "files_folder": "C:\\spool\\simplex"},
    )
    adapter = SimplexAdapter(cfg)
    dispatched = []

    async def _capture(event):
        dispatched.append(event)

    adapter.handle_message = _capture
    await adapter._handle_chat_item(_make_file_chat_item("/srv/pic.jpg", "pic.jpg"))

    assert dispatched[0].media_urls == ["/srv/pic.jpg"]


@pytest.mark.asyncio
async def test_relative_file_path_without_base_warns_once(caplog):
    """No files_folder configured — the path passes through unchanged and the
    misconfiguration is surfaced once instead of failing later as an opaque
    'Audio file not found'."""
    import logging as _logging
    from gateway.config import PlatformConfig

    cfg = PlatformConfig(enabled=True, extra={"ws_url": "ws://localhost:5225"})
    adapter = SimplexAdapter(cfg)
    dispatched = []

    async def _capture(event):
        dispatched.append(event)

    adapter.handle_message = _capture
    with caplog.at_level(_logging.WARNING, logger=_simplex.__name__):
        await adapter._handle_chat_item(_make_file_chat_item("voice_1.m4a", "voice_1.m4a", file_id=1))
        await adapter._handle_chat_item(_make_file_chat_item("voice_2.m4a", "voice_2.m4a", file_id=2))

    assert dispatched[0].media_urls == ["voice_1.m4a"]
    assert dispatched[1].media_urls == ["voice_2.m4a"]
    warnings = [r for r in caplog.records if "files_folder" in r.getMessage()]
    assert len(warnings) == 1
