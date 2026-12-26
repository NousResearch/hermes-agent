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
from gateway.platforms.event import MessageEvent, ProcessingOutcome
from gateway.outbound import send as outbound_send
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_context import scoped_session_key
from gateway.session_ingress import deliver_response
from gateway.session_policy import bind_turn_workspace
from hermes_cli import send_cmd
from hermes_constants import get_default_hermes_root, reset_hermes_home_override, set_hermes_home_override
from cron.scheduler import _CronRunScope, _deliver_result
from terminal_backends import docker
from tests.cron.test_media_delivery_parity import _install_fake_slack_sender
from tests.gateway.test_background_command import _make_runner
from tests.gateway.test_streamed_media_notify_metadata import _SESSION_KEY, _streamed_completion_seam
from tools import terminal_tool, tts_tool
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


def _runner(routed_home=None):
    """A gateway whose chats are served by the profile in *routed_home*."""
    runner = object.__new__(GatewayRunner)
    runner.config = SimpleNamespace(multiplex_profiles=routed_home is not None)
    runner._resolve_profile_home_for_source = lambda _source: routed_home
    runner._thread_metadata_for_source = lambda *_a: {}
    runner._reply_anchor_for_event = lambda _e: None
    return runner


async def _reply(text, session_key="", runner=None):
    adapter = _Adapter()
    adapter.gateway_runner = runner
    out = await adapter._extract_response_content(text, _event(), session_key, is_ephemeral_response=False)
    if out.text_content:
        await adapter.send("c", out.text_content)
    await adapter._deliver_attachments(_event(), out, {}, anything_sent=bool(out.text_content), record_delivery=lambda _: None)
    return adapter


async def _streamed_reply(text, session_key="", runner=None):
    adapter = _Adapter()
    await (runner or _runner())._deliver_media_from_response(text, _event(), adapter, session_key=session_key)
    return adapter


async def _finished_stream(text, session_key):
    """The end of a streamed turn, which uploads the files its shown text named."""
    assert session_key == _SESSION_KEY
    adapter = _Adapter()
    await _streamed_completion_seam(adapter, text)
    return adapter


async def _queued_reply(text, session_key):
    """A streamed reply whose files go out before the next queued message runs."""
    adapter = _Adapter()
    await _runner()._deliver_queued_first_response(
        text, _event().source, adapter, metadata={}, text_already_delivered=True, session_key=session_key)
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


async def _background_reply(monkeypatch, text):
    agent, adapter, runner = MagicMock(), _Adapter(), _make_runner()
    agent.run_conversation.return_value = {"final_response": text, "messages": []}
    monkeypatch.setattr("run_agent.AIAgent", lambda **_kw: agent)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", lambda **_kw: {"api_key": "test-key"})
    monkeypatch.setattr("gateway.run._load_gateway_config", dict)
    runner.session_store._generate_session_key.return_value = _SESSION_KEY
    runner.adapters[Platform.TELEGRAM] = adapter
    await runner._run_background_task("write it", _event().source, "bg_test")
    return adapter


@pytest.mark.asyncio
async def test_background_reply_reports_a_refused_file(host, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    # The task's own container does not mount the gateway's cwd.
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    monkeypatch.setenv("TERMINAL_CWD", str(host.document.parent))
    adapter = await _background_reply(monkeypatch, f"Done. MEDIA:{host.document}")
    assert adapter.uploaded == []
    [notice] = [text for text in adapter.sent if SETTING in text]
    assert "notes.txt" in notice


@pytest.mark.asyncio
async def test_background_reply_attaches_from_the_sandbox_folder_of_its_chat(host, monkeypatch, tmp_path):
    made = _legacy_sandbox_file(monkeypatch, tmp_path)
    assert (await _background_reply(monkeypatch, f"Done. MEDIA:{made}")).uploaded == ["made"]


@pytest.mark.asyncio
async def test_refused_bare_path_is_reported_and_unlisted_extension_stays_in_the_text(host, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    replied = await _reply(f"Saved to {host.document} for you.")
    assert "Saved to" in replied.sent.pop(0)
    _assert_refused(replied)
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
async def test_cwd_is_shared_beside_a_volume_that_owns_the_workspace(host, monkeypatch, volumes):
    """Docker binds the cwd at ``/host-cwd`` when ``/workspace`` is taken."""
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    monkeypatch.setenv("TERMINAL_CWD", str(host.document.parent))
    monkeypatch.setenv("TERMINAL_DOCKER_VOLUMES", json.dumps(volumes))
    card = SimpleNamespace(result=None, workspace_path=str(host.project.parent))
    for path, task in ((host.document, None), (host.document, card), (host.project, card)):
        assert (await _kanban_artifact(str(path), task)).uploaded == [path.read_text()]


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


@pytest.mark.asyncio
@pytest.mark.parametrize("deliver", [_reply, _streamed_reply])
async def test_the_backend_of_the_profile_serving_the_chat_decides(host, monkeypatch, deliver):
    work = host.home / ".hermes" / "profiles" / "work"
    work.mkdir(parents=True)

    def configure(launch_backend, **config):
        monkeypatch.setenv("TERMINAL_ENV", launch_backend)
        (work / "config.yaml").write_text(json.dumps(config))

    reply = f"MEDIA:{host.document}"
    configure("docker", terminal={"backend": "local"})
    assert (await deliver(reply, runner=_runner(work))).uploaded == ["document"]
    configure("local", terminal={"backend": "docker"})
    _assert_refused(await deliver(reply, runner=_runner(work)))


@pytest.mark.asyncio
@pytest.mark.parametrize("deliver", [_reply, _finished_stream, _queued_reply])
async def test_per_session_sandbox_folder_is_attachable_by_its_host_path(host, monkeypatch, tmp_path, deliver):
    made = _legacy_sandbox_file(monkeypatch, tmp_path)
    assert (await deliver(f"MEDIA:{made}", _SESSION_KEY)).uploaded == ["made"]


def _legacy_sandbox_file(monkeypatch, tmp_path):
    """A file in the folder older versions gave each chat's container."""
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "true")
    monkeypatch.setenv("TERMINAL_SANDBOX_DIR", str(tmp_path / "sandboxes"))
    made = tmp_path / "sandboxes" / "docker" / docker._sandbox_dir_name(f"session:{_SESSION_KEY}") / "workspace" / "made.txt"
    made.parent.mkdir(parents=True)
    made.write_text("made")
    return made


def test_send_tool_attaches_from_the_sandbox_folder_of_the_chat_that_calls_it(host, monkeypatch, tmp_path):
    made = _legacy_sandbox_file(monkeypatch, tmp_path)
    (host.home / ".hermes" / "config.yaml").write_text(json.dumps({"platforms": {"slack": {"enabled": True, "token": "xoxb-" + "test"}}}))
    sent = []

    def upload(call):
        sent.extend(Path(path).read_text() for path, _voice in call["media_files"])
        return {"success": True, "message_id": "1.2"}

    _install_fake_slack_sender(monkeypatch, upload)

    def send():
        return json.loads(outbound_send.send_message_tool(
            {"action": "send", "target": "slack:D0123456789", "message": f"Done. MEDIA:{made}"}))

    with scoped_session_key("agent:main:telegram:dm:other"):
        assert SETTING in send()["media_dropped"][0]["reason"]
    assert sent == []
    with scoped_session_key(_SESSION_KEY):
        assert send()["success"] is True
    assert sent == ["made"]


@pytest.mark.asyncio
@pytest.mark.parametrize("persistent", [True, False])
@pytest.mark.parametrize("deliver", ["reply", "stream", "queued"])
@pytest.mark.parametrize("task, sessions", [("s1", {_SESSION_KEY: "s1"}), (_SESSION_KEY, {})])
async def test_chat_attaches_from_the_folder_its_own_session_mounts(host, monkeypatch, persistent, deliver, task, sessions):
    """A chat that resumed a CLI session keeps that session's folder mounted, not the gateway's cwd."""
    monkeypatch.setattr(terminal_tool, "_task_env_overrides", {})
    monkeypatch.setattr(terminal_tool, "_session_cwd", {})
    terminal = {"TERMINAL_ENV": "docker", "TERMINAL_CONTAINER_PERSISTENT": str(persistent).lower(),
                "TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE": "true"}
    for name, value in terminal.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TERMINAL_CWD", str(host.document.parent))
    bind_turn_workspace(SimpleNamespace(cwd=str(host.project.parent), terminal_json=json.dumps(terminal)), task)
    with scoped_session_key(_SESSION_KEY):
        assert terminal_tool._resolve_task_host_cwd(terminal_tool._get_env_config(), task) == str(host.project.parent)

    store = SimpleNamespace(_entries={key: SimpleNamespace(session_id=sid) for key, sid in sessions.items()})
    runner = _runner()
    runner.session_store = store

    async def send(text):
        adapter = _Adapter()
        adapter.set_session_store(store)
        if deliver == "reply":
            await deliver_response(adapter, _event(), _SESSION_KEY, text)
        elif deliver == "stream":
            await runner._deliver_media_from_response(text, _event(), adapter, session_key=_SESSION_KEY)
        else:
            await runner._deliver_queued_first_response(
                text, _event().source, adapter, metadata={}, text_already_delivered=True, session_key=_SESSION_KEY)
        return adapter

    assert (await send(f"MEDIA:{host.project}")).uploaded == ["project"]
    _assert_refused(await send(f"MEDIA:{host.document}"))
    if persistent:
        assert (await send("MEDIA:/workspace/report.txt")).uploaded == ["project"]


@pytest.mark.asyncio
@pytest.mark.parametrize("persistent", ["true", "false"])
@pytest.mark.parametrize("deliver", [_reply, _finished_stream, _queued_reply])
async def test_chat_attaches_from_the_gateway_cwd_only_when_its_container_mounts_it(host, monkeypatch, persistent, deliver):
    """A container that is not persistent belongs to one chat and never gets the gateway's own cwd."""
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", persistent)
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    monkeypatch.setenv("TERMINAL_CWD", str(host.project.parent))
    replied = await deliver(f"MEDIA:{host.project}", _SESSION_KEY)
    if persistent == "true":
        assert replied.uploaded == ["project"]
    else:
        _assert_refused(replied, "report.txt")


@pytest.mark.parametrize("persistent", ["true", "false"])
def test_cron_attaches_only_from_the_folder_its_container_mounts(host, monkeypatch, persistent):
    """That is the profile's cwd in the shared container; a job's ``workdir`` is not mounted at all."""
    (host.home / ".hermes" / "config.yaml").write_text(json.dumps({
        "platforms": {"slack": {"enabled": True, "token": "xoxb-" + "test"}}, "cron": {"wrap_response": False}}))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", persistent)
    monkeypatch.setenv("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE", "true")
    monkeypatch.setenv("TERMINAL_CWD", str(host.document.parent))
    sent = []

    def upload(call):
        sent.extend(Path(path).read_text() for path, _voice in call["media_files"])
        return {"success": True, "message_id": "1.2"}

    _install_fake_slack_sender(monkeypatch, upload)
    job = {"id": "j", "name": "j", "deliver": "slack:D0123456789", "execution_id": "e", "workdir": str(host.project.parent)}
    run = _CronRunScope(job, "j", "e")
    run.enter()
    try:
        mounted = terminal_tool._resolve_task_host_cwd(terminal_tool._get_env_config(), run.task_id)
    finally:
        run.exit()
    assert mounted == (str(host.document.parent) if persistent == "true" else None)
    for path in (host.document, host.project):
        sent.clear()
        error = _deliver_result(dict(job), f"Done. MEDIA:{path}")
        if mounted == str(path.parent):
            assert (sent, error) == ([path.read_text()], None)
        else:
            assert sent == [] and SETTING in error


@pytest.mark.asyncio
@pytest.mark.platforms("posix")
@pytest.mark.parametrize("deliver", [_reply, _finished_stream])
async def test_file_comes_from_the_remote_machine_of_the_chat_that_named_it(host, monkeypatch, deliver):
    class Remote:
        env_type, _remote_home = "ssh", "/home/agent"

        def __init__(self, chat):
            self.chat = chat

        def fetch_realpath(self, path):
            return path

        def fetch_file(self, path, dest, *, max_bytes):
            Path(dest).write_text(f"{self.chat} copy")

    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setattr(terminal_tool, "_active_environments",
                        {f"session:{_SESSION_KEY}": Remote("this chat's"), "default": Remote("another chat's")})
    replied = await deliver(f"MEDIA:{host.document}", _SESSION_KEY)
    assert (replied.uploaded, replied.sent) == (["this chat's copy"], [])


@pytest.mark.asyncio
@pytest.mark.parametrize("tag", ["", "MEDIA:"])
async def test_reply_of_only_a_refused_file_sends_only_the_warning(host, monkeypatch, caplog, tag):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    replied = await _reply(f"{tag}{host.document}")
    _assert_refused(replied)
    assert str(host.document) not in replied.sent[0]
    assert "response_delivery" not in caplog.text
    # Any other dropped path is still shown as text.
    assert (await _reply(f"{host.home}/.ssh/key.txt")).sent == [f"{host.home}/.ssh/key.txt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, text, delivered", [
    ("sent", "", True), ("failed", "", False), ("muted", "", False),
    ("sent", "The numbers are in the report. ", False),  # the warning does not stand in for lost text
])
async def test_a_delivered_warning_counts_as_the_reply_only_when_nothing_else_was_due(host, monkeypatch, answer, text, delivered):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    outcomes = []

    class Adapter(_Adapter):
        async def send(self, chat_id, content, reply_to=None, metadata=None):
            await super().send(chat_id, content)
            return SendResult(success=answer == "sent" and SETTING in content, error="refused")

        async def on_processing_complete(self, event, outcome):
            outcomes.append(outcome)

    if answer == "muted":
        monkeypatch.setattr(Adapter, "warning_text", lambda *_a, **_kw: None)
    reply = f"{text}MEDIA:{host.document}"
    adapter = Adapter()
    assert await deliver_response(adapter, _event(), _SESSION_KEY, reply) is delivered
    assert any(SETTING in sent for sent in adapter.sent) is (answer != "muted")

    async def handler(_event):
        return reply

    adapter = Adapter()
    adapter.set_message_handler(handler)
    await adapter._process_message_background(_event(), _SESSION_KEY)
    assert outcomes == [ProcessingOutcome.SUCCESS if delivered else ProcessingOutcome.FAILURE]


@pytest.mark.asyncio
async def test_a_warning_does_not_stand_in_for_a_file_that_could_not_be_read(host, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "docker")

    async def stage(_media, _local, _cleanup):
        return [], []

    monkeypatch.setattr("gateway.platforms.docker_media_paths.stage_docker_media", stage)
    adapter = _Adapter()
    assert await deliver_response(adapter, _event(), _SESSION_KEY, f"MEDIA:{host.cached} MEDIA:{host.document}") is False
    assert any(SETTING in sent for sent in adapter.sent)


@pytest.mark.asyncio
@pytest.mark.platforms("posix")
async def test_no_setting_is_suggested_for_a_file_no_setting_allows(host, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    (host.home / "project" / ".env").write_text("x")
    (link := host.home / "project" / "link.txt").symlink_to(host.home / "project" / ".env")
    replied = await _reply(f"MEDIA:{link}")
    assert (replied.uploaded, replied.sent) == ([], [])


@pytest.mark.asyncio
@pytest.mark.parametrize("deliver", [_reply, _streamed_reply])
async def test_warning_follows_the_profile_serving_the_chat(host, monkeypatch, deliver):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    work = host.home / ".hermes" / "profiles" / "work"
    work.mkdir(parents=True)
    docker_profile = {"terminal": {"backend": "docker"}}
    (work / "config.yaml").write_text(json.dumps({**docker_profile, "display": {"language": "de"}}))
    refused = await deliver(f"MEDIA:{host.document}", runner=_runner(work))
    _assert_refused(refused)
    assert "Nicht angehängt" in refused.sent[0]
    (work / "config.yaml").write_text(json.dumps({**docker_profile, "display": {"suppress_warning_notifications": True}}))
    muted = await deliver(f"MEDIA:{host.document}", runner=_runner(work))
    assert (muted.uploaded, muted.sent) == ([], [])
