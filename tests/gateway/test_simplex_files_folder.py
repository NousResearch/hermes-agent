"""SimpleX ``platforms.simplex.extra.files_folder``: daemon-relative received-file paths become absolute.

A daemon started with ``--files-folder`` reports ``fileSource.filePath`` relative to that folder (#130867).
Real config loader, real adapter, real event dispatch; only the daemon WebSocket write and the
gateway's message sink are substituted.
"""
import contextlib
import os
import posixpath

import pytest

from agent.secret_scope import set_multiplex_active
from gateway.config import GatewayConfig, Platform, PlatformConfig, load_gateway_config
from hermes_cli.plugins import discover_plugins

OWNER = 4


@pytest.fixture(autouse=True)
def _plugins():
    discover_plugins()


def _chat_item(*, file_id, file_name, file_path=None, msg_type="file", text="hi"):
    file_info = {"fileId": file_id, "fileName": file_name}
    if file_path is not None:
        file_info["fileSource"] = {"filePath": file_path}
    return {
        "chatInfo": {"type": "direct", "contact": {"contactId": OWNER, "localDisplayName": "owner"}},
        "chatItem": {
            "chatDir": {"type": "directRcv"},
            "meta": {"itemTs": "2026-01-01T00:00:00Z"},
            "content": {"type": "rcvMsgContent", "msgContent": {"type": msg_type, "text": text}},
            "file": file_info,
        },
    }


def _wire(adapter, tmp_path, monkeypatch):
    """Wire the real GatewayRunner authorization check (as startup does); capture sends and events."""
    from gateway.pairing import PairingStore
    from gateway.run import GatewayRunner

    for key in ("GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS", "SIMPLEX_ALLOW_ALL_USERS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SIMPLEX_ALLOWED_USERS", str(OWNER))
    monkeypatch.setattr("gateway.pairing.PAIRING_DIR", tmp_path / "pairing")
    sent, events = [], []

    async def send(command):
        sent.append(command)

    async def capture(event):
        events.append(event)

    adapter._send_fire_and_forget = send
    adapter.handle_message = capture
    platform = Platform("simplex")
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={platform: adapter.config})
    runner.adapters = {platform: adapter}
    runner.pairing_store = PairingStore()
    adapter.set_authorization_check(runner._make_adapter_auth_check(platform))
    return sent, events


def _adapter(extra):
    from plugins.platforms.simplex.adapter import SimplexAdapter
    return SimplexAdapter(PlatformConfig(enabled=True, extra={"ws_url": "ws://127.0.0.1:1", **extra}))


async def _deliver(adapter, item):
    await adapter._handle_event({"resp": {"type": "newChatItems", "chatItems": [item]}})


@pytest.mark.asyncio
async def test_unset_files_folder_keeps_main_behavior(tmp_path, monkeypatch):
    """No files_folder: relative and absolute paths reach the gateway exactly as the daemon sent them."""
    adapter = _adapter({})
    _sent, events = _wire(adapter, tmp_path, monkeypatch)
    for file_id, path in enumerate(("pic.jpg", "/srv/pic.jpg", "C:/srv/pic.jpg"), start=1):
        await _deliver(adapter, _chat_item(file_id=file_id, file_name="pic.jpg", file_path=path))
    assert [e.media_urls for e in events] == [["pic.jpg"], ["/srv/pic.jpg"], ["C:/srv/pic.jpg"]]


@pytest.mark.asyncio
async def test_deferred_voice_note_completes_with_joined_absolute_path(tmp_path, monkeypatch):
    """A voice note parked until rcvFileComplete is replayed with the base joined, not the bare name."""
    folder = tmp_path / "files"
    adapter = _adapter({"files_folder": str(folder)})
    sent, events = _wire(adapter, tmp_path, monkeypatch)

    await _deliver(adapter, _chat_item(file_id=22, file_name="voice_1.m4a", msg_type="voice", text=""))
    assert sent == ["/freceive 22"] and events == []  # parked, not dispatched

    done = _chat_item(file_id=22, file_name="voice_1.m4a", file_path="voice_1.m4a", msg_type="voice", text="")
    await adapter._handle_event({"resp": {"type": "rcvFileComplete", "chatItem": done}})

    assert [e.media_urls for e in events] == [[posixpath.join(str(folder), "voice_1.m4a")]]
    assert os.path.isabs(events[0].media_urls[0])


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """(launch_home, secondary_home); ``~`` resolves to tmp_path; multiplex off on exit."""
    launch = tmp_path / "launch"
    secondary = launch / "profiles" / "b2"
    secondary.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    yield launch, secondary
    set_multiplex_active(False)


def _simplex_yaml(files_folder=None):
    extra = "      ws_url: ws://127.0.0.1:1\n"
    if files_folder is not None:
        extra += f"      files_folder: {files_folder}\n"
    return f"platforms:\n  simplex:\n    enabled: true\n    extra:\n{extra}"


def _build_from_loader():
    """The registered plugin factory, as ``create_adapter`` calls it (its ``websockets`` dependency probe is
    skipped: the test env does not ship the package and no connection is made)."""
    from gateway.platform_registry import platform_registry
    cfg = load_gateway_config().platforms[Platform("simplex")]
    entry = platform_registry.get("simplex")
    assert entry is not None, "SimpleX plugin did not register"
    return entry.adapter_factory(cfg)


@pytest.mark.asyncio
async def test_config_yaml_files_folder_reaches_adapter_expanded(homes, tmp_path, monkeypatch):
    """config.yaml ``platforms.simplex.extra.files_folder: ~/x`` → the gateway loader → registry-built
    adapter → a relative daemon path becomes an absolute path under the expanded folder."""
    launch, _ = homes
    (launch / "config.yaml").write_text(_simplex_yaml("~/x"), encoding="utf-8")
    adapter = _build_from_loader()
    assert adapter.files_folder == str(tmp_path / "x")

    _sent, events = _wire(adapter, tmp_path, monkeypatch)
    await _deliver(adapter, _chat_item(file_id=5, file_name="pic.jpg", file_path="pic.jpg"))
    assert events[0].media_urls == [str(tmp_path / "x" / "pic.jpg")]


@contextlib.contextmanager
def _secondary_scope(home):
    from gateway.run import _profile_runtime_scope
    set_multiplex_active(True)
    try:
        with _profile_runtime_scope(home, prepared_secret_scope={}):
            yield
    finally:
        set_multiplex_active(False)


def test_multiplexed_secondary_uses_its_own_files_folder(homes, tmp_path):
    """A secondary profile reads files_folder from its own config.yaml, never the launch profile's."""
    launch, secondary = homes
    (launch / "config.yaml").write_text(_simplex_yaml("/launch/files"), encoding="utf-8")
    assert _build_from_loader().files_folder == "/launch/files"

    (secondary / "config.yaml").write_text(_simplex_yaml("~/b2-files"), encoding="utf-8")
    with _secondary_scope(secondary):
        assert _build_from_loader().files_folder == str(tmp_path / "b2-files")

    (secondary / "config.yaml").write_text(_simplex_yaml(), encoding="utf-8")
    with _secondary_scope(secondary):
        assert _build_from_loader().files_folder == ""  # unset stays unset; no launch-profile borrow
