"""With a sandboxed terminal a reply attaches a host file only from the Hermes caches, a mounted folder
or ``gateway.media_delivery_allow_dirs``; any other path is the sandbox's, and a refusal is reported."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from gateway import media_fetch
from gateway.config import Platform, PlatformConfig
from gateway.kanban_watchers import GatewayKanbanWatchersMixin
from gateway.platforms import base
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_cli import send_cmd
from hermes_constants import get_default_hermes_root, reset_hermes_home_override, set_hermes_home_override
from tests.gateway.test_background_command import _make_runner
from tools import tts_tool
from tools.browser_use_cli import _workspace_dir
from tools.registry import registry

SETTING = "gateway.media_delivery_allow_dirs"


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="t"), Platform.TELEGRAM)
        self.sent: list[str] = []
        self.uploaded: list[str] = []

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(content)
        return SendResult(success=True, message_id="m")

    async def send_document(self, chat_id, file_path, **_kw):
        self.uploaded.append(Path(file_path).read_text())
        return SendResult(success=True, message_id="d")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A host with one old document, one file in the Hermes document cache and one project folder."""
    home = tmp_path / "home"
    hermes_home = home / ".hermes"
    paths = {"document": home / "Documents" / "notes.txt", "cached": hermes_home / "cache" / "documents" / "made.txt",
             "project": home / "project" / "report.txt"}
    for name, path in paths.items():
        path.parent.mkdir(parents=True)
        path.write_text(name)
    for var in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(var, str(home))
    # The mount guard also reads the OS account's profiles, from the password database, not HOME.
    monkeypatch.setattr("hermes_constants._account_home", lambda: home)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setattr(base, "_HERMES_HOME", hermes_home)
    monkeypatch.setattr(base, "_HERMES_ROOT", hermes_home)
    monkeypatch.setattr(base, "MEDIA_DELIVERY_SAFE_ROOTS", (paths["cached"].parent,))
    monkeypatch.setattr(base, "DOCUMENT_CACHE_DIR", paths["cached"].parent)
    for var in ("TERMINAL_DOCKER_VOLUMES", "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "HERMES_MEDIA_ALLOW_DIRS",
                "HERMES_MEDIA_DELIVERY_STRICT"):
        monkeypatch.delenv(var, raising=False)
    return SimpleNamespace(home=home, **paths)


@contextmanager
def _active_home(home):
    token = set_hermes_home_override(str(home))
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _event():
    return MessageEvent(text="hi", source=SessionSource(platform=Platform.TELEGRAM, chat_id="c"))


async def _reply(text):
    adapter = _Adapter()
    out = await adapter._extract_response_content(text, _event(), "", is_ephemeral_response=False)
    await adapter._deliver_attachments(_event(), out, {}, anything_sent=True, record_delivery=lambda _: None)
    return adapter


async def _streamed_reply(text):
    adapter = _Adapter()
    runner = SimpleNamespace(_thread_metadata_for_source=lambda *_a: {}, _reply_anchor_for_event=lambda _e: None)
    await GatewayRunner._deliver_media_from_response(runner, text, _event(), adapter)
    return adapter


async def _kanban_artifact(text, task=None):
    adapter = _Adapter()
    await GatewayKanbanWatchersMixin()._deliver_kanban_artifacts(
        adapter=adapter, chat_id="c", metadata={}, event_payload={"artifacts": [text.removeprefix("MEDIA:")]}, task=task)
    return adapter


def _assert_refused(adapter, name="notes.txt"):
    assert adapter.uploaded == []
    [notice] = adapter.sent
    assert name in notice and SETTING in notice


@pytest.mark.asyncio
@pytest.mark.parametrize("deliver", [_reply, _streamed_reply, _kanban_artifact])
@pytest.mark.parametrize("backend", ["docker", "ssh", "modal"])
async def test_unmounted_host_file_is_refused_and_reported(host, monkeypatch, backend, deliver):
    monkeypatch.setenv("TERMINAL_ENV", backend)
    _assert_refused(await deliver(f"MEDIA:{host.document}"))
    assert (await deliver(f"MEDIA:{host.cached}")).uploaded == ["cached"]

    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(host.document.parent))
    allowed = await deliver(f"MEDIA:{host.document}")
    assert (allowed.uploaded, allowed.sent) == (["document"], [])


@pytest.mark.asyncio
async def test_background_reply_reports_a_refused_file(host, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    agent, adapter, runner = MagicMock(), _Adapter(), _make_runner()
    agent.run_conversation.return_value = {"final_response": f"Done. MEDIA:{host.document}", "messages": []}
    monkeypatch.setattr("run_agent.AIAgent", lambda **_kw: agent)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", lambda **_kw: {"api_key": "test-key"})
    monkeypatch.setattr("gateway.run._load_gateway_config", dict)
    runner.adapters[Platform.TELEGRAM] = adapter
    await runner._run_background_task("write it", _event().source, "bg_test")
    assert adapter.uploaded == []
    [notice] = [text for text in adapter.sent if SETTING in text]
    assert "notes.txt" in notice


@pytest.mark.asyncio
async def test_refused_bare_path_is_reported_and_unlisted_extension_stays_in_the_text(host, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    _assert_refused(await _reply(f"Saved to {host.document} for you."))
    notes = host.document.with_name("notes.weird")
    notes.write_text("x")
    out = await _Adapter()._extract_response_content(f"MEDIA:{notes}", _event(), "", is_ephemeral_response=False)
    assert (out.media_files, out.local_files) == ([], []) and str(notes) in out.text_content


@pytest.mark.asyncio
@pytest.mark.platforms("posix")
@pytest.mark.parametrize("backend", ["docker", "ssh"])
@pytest.mark.parametrize("profile", ["", "profiles/work"])
async def test_browser_exec_workspace_file_is_attached(host, monkeypatch, backend, profile):
    """``browser_exec`` runs on this host and tells the model to save files in this folder."""
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.delenv("BH_AGENT_WORKSPACE", raising=False)
    with _active_home(host.home / ".hermes" / profile):
        saved = Path(_workspace_dir("t1")) / "page.txt"
    saved.write_text("page")
    assert (await _reply(f"MEDIA:{saved}")).uploaded == ["page"]
    (link := saved.with_name("link.txt")).symlink_to(host.document)
    _assert_refused(await _reply(f"MEDIA:{link}"), "link.txt")


@pytest.mark.asyncio
@pytest.mark.parametrize("persistent", ["true", "false"])
async def test_kanban_card_workspace_mounted_in_the_worker_is_attachable(host, monkeypatch, persistent):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", persistent)
    monkeypatch.setenv("TERMINAL_CWD", str(host.home / "Documents"))  # the gateway's own cwd, not the card's
    card = SimpleNamespace(result=None, workspace_path=str(host.project.parent))
    _assert_refused(await _kanban_artifact(str(host.project), card), "report.txt")
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    assert (await _kanban_artifact(str(host.project), card)).uploaded == ["project"]
    (host.home / "other.txt").write_text("other")
    _assert_refused(await _kanban_artifact(str(host.home / "other.txt"), card), "other.txt")
    # The terminal never mounts a home folder, so a card that names one shares nothing.
    card.workspace_path = str(host.home)
    _assert_refused(await _kanban_artifact(str(host.home / "other.txt"), card), "other.txt")


@pytest.mark.asyncio
@pytest.mark.parametrize("volumes", [[], ["named:/workspace"]])
async def test_cwd_is_shared_only_while_no_volume_owns_the_workspace(host, monkeypatch, volumes):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    monkeypatch.setenv("TERMINAL_CWD", str(host.document.parent))
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps(volumes))
    card = SimpleNamespace(result=None, workspace_path=str(host.project.parent))
    for path, task in ((host.document, None), (host.document, card), (host.project, card)):
        adapter = await _kanban_artifact(str(path), task)
        if volumes:
            _assert_refused(adapter, path.name)
        else:
            assert adapter.uploaded == [path.read_text()]


@pytest.mark.asyncio
async def test_skill_asset_is_attached_from_docker(host, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    external = host.home / "team-skills"
    for folder in (host.home / ".hermes" / "skills", external):
        asset = folder / "brand" / "assets" / "logo.txt"
        asset.parent.mkdir(parents=True)
        asset.write_text(folder.name)
    (host.home / ".hermes" / "config.yaml").write_text(json.dumps({"skills": {"external_dirs": [str(external)]}}))
    assert (await _reply("MEDIA:~/.hermes/skills/brand/assets/logo.txt")).uploaded == ["skills"]
    assert (await _reply(f"MEDIA:{external}/brand/assets/logo.txt")).uploaded == ["team-skills"]


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", base._LEGACY_CACHE_DIRS)
async def test_legacy_cache_folder_of_another_profile_is_attachable(host, monkeypatch, legacy):
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    folder = host.home / ".hermes" / "profiles" / "work" / legacy
    folder.mkdir(parents=True)
    (folder / "made.txt").write_text(legacy)
    with _active_home(folder.parent):
        assert legacy != "audio_cache" or Path(tts_tool._default_output_dir()) == folder
        assert (await _reply(f"MEDIA:{folder}/made.txt")).uploaded == [legacy]


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["docker", "ssh", "modal"])
@pytest.mark.parametrize("cache", ["cache/generated", "audio_cache", base.CONNECTOR_DOWNLOADS_SUBDIR])
async def test_default_profile_cache_is_attachable_from_a_named_profile_gateway(host, monkeypatch, backend, cache):
    root = host.home / ".hermes"
    launch = root / "profiles" / "work"
    launch.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr(base, "_HERMES_HOME", launch)
    monkeypatch.setattr(base, "_HERMES_ROOT", get_default_hermes_root())
    monkeypatch.setattr(base, "MEDIA_DELIVERY_SAFE_ROOTS", (launch / "cache" / "documents",))
    monkeypatch.setenv("TERMINAL_ENV", backend)
    made = root / cache / "chart.txt"
    made.parent.mkdir(parents=True)
    made.write_text("chart")
    assert (await _reply(f"MEDIA:{made}")).uploaded == ["chart"]
    assert (await _kanban_artifact(str(made))).uploaded == ["chart"]
    (root / "notes.txt").write_text("x")
    _assert_refused(await _reply(f"MEDIA:{root}/notes.txt"))


@pytest.mark.asyncio
async def test_local_backend_and_credential_paths_are_unchanged(host, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    assert (await _reply(f"MEDIA:{host.document}")).uploaded == ["document"]
    # A denied path gets no advice to allow its folder.
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    key = host.home / ".ssh" / "key.txt"
    key.parent.mkdir()
    key.write_text("x")
    adapter = await _reply(f"MEDIA:{key}")
    assert (adapter.uploaded, adapter.sent) == ([], [])


@pytest.mark.asyncio
async def test_strict_mode_does_not_trust_a_fresh_host_file(host, monkeypatch):
    monkeypatch.setenv("HERMES_MEDIA_DELIVERY_STRICT", "1")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    assert (await _reply(f"MEDIA:{host.document}")).uploaded == ["document"]
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    _assert_refused(await _reply(f"MEDIA:{host.document}"))


@pytest.mark.asyncio
@pytest.mark.platforms("posix")
@pytest.mark.parametrize("persistent", ["true", "false"])
@pytest.mark.parametrize("mount", ["volume", "cwd"])
async def test_mounted_folder_is_attachable_by_its_host_path(host, monkeypatch, mount, persistent):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", persistent)
    if mount == "volume":
        monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps([f"{host.project.parent}:/data"]))
        assert (await _reply("MEDIA:/data/report.txt")).uploaded == ["project"]
    else:
        monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
        monkeypatch.setenv("TERMINAL_CWD", str(host.project.parent))
    assert (await _reply(f"MEDIA:{host.project}")).uploaded == ["project"]
    # Docker's mounts say nothing about another backend's filesystem.
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    _assert_refused(await _reply(f"MEDIA:{host.project}"), "report.txt")


@pytest.mark.asyncio
@pytest.mark.platforms("posix")
async def test_same_path_is_read_from_the_sandbox(host, monkeypatch):
    class Remote:
        _remote_home = "/home/agent"

        def fetch_realpath(self, path):
            return path

        def fetch_file(self, path, dest, *, max_bytes):
            Path(dest).write_text(f"sandbox copy of {Path(path).name}")

    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setattr(media_fetch, "_active_remote_env", Remote)
    adapter = await _reply(f"MEDIA:{host.document}")
    assert (adapter.uploaded, adapter.sent) == (["sandbox copy of notes.txt"], [])


def test_hermes_send_attaches_the_file_the_user_names(host, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    kept = []

    def send_message_tool(args):
        media, _text = BasePlatformAdapter.extract_media(args["message"])
        kept.extend(path for path, _voice in BasePlatformAdapter.filter_media_delivery_paths(media))
        return json.dumps({"success": True})

    monkeypatch.setattr("gateway.outbound.send.send_message_tool", send_message_tool)
    monkeypatch.setattr(send_cmd, "_load_hermes_env", lambda: None)
    parser = argparse.ArgumentParser()
    send_cmd.register_send_subparser(parser.add_subparsers())
    args = parser.parse_args(["send", "--to", "telegram:1", f"MEDIA:{host.document}"])
    with pytest.raises(SystemExit) as done:
        send_cmd.cmd_send(args)
    assert done.value.code == 0
    assert kept == [str(host.document.resolve())]
    assert base.validate_media_delivery_path(str(host.document)) is None  # only inside the command


def test_adapter_recheck_keeps_files_hermes_made_itself(host, monkeypatch):
    """Photon re-checks every upload, including a voice reply or a ``/save`` export in the temp dir."""
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    assert BasePlatformAdapter.validate_media_delivery_path(str(host.document)) == str(host.document.resolve())


@pytest.mark.parametrize("backend", ["docker", "ssh", "local"])
def test_text_to_speech_output_path_follows_the_same_rule(host, monkeypatch, backend):
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.setattr(tts_tool, "text_to_speech_tool", lambda **kw: json.dumps({"success": True, "to": kw["output_path"]}))

    def speak(**args):
        entry = registry.get_entry("text_to_speech")
        return json.loads(entry.handler({"text": "hello", **args}))

    outside = str(host.home / "music" / "a.mp3")
    refused = speak(output_path=outside)
    if backend == "local":
        assert refused == {"success": True, "to": outside}
    else:
        assert refused["success"] is False
        assert SETTING in refused["error"] and tts_tool._default_output_dir() in refused["error"]
    assert speak(output_path=str(host.cached.with_name("a.mp3")))["success"] is True
    assert speak()["success"] is True
