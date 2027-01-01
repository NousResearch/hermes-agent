"""MEDIA tags pointing into a remote terminal sandbox are fetched for delivery (#466).

The host cannot see files an agent writes inside an ssh/modal/daytona sandbox, so
``filter_media_delivery_paths`` used to drop them silently. With a remote backend active the path is
pulled through the environment's ``fetch_file`` into the document cache — after the SAME denylist
the host applies, so a sandbox path (or a symlink) at ``~/.ssh/...`` never crosses.
"""

import asyncio
import contextlib
import threading
from pathlib import Path

import pytest

from gateway import media_fetch
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner, _async_profile_runtime_scope
from gateway.session import SessionSource
from gateway.session_context import clear_session_vars, set_session_vars
from hermes_constants import get_hermes_home
from terminal_backends.environment import BaseEnvironment, FileFetchError
from tools import terminal_tool


class _FakeRemoteEnv:
    """Stands in for a live SSHEnvironment: a tiny remote filesystem + symlink table."""

    _remote_home = "/home/agent"

    def __init__(self):
        self.files = {"/home/agent/out/report.txt": b"hello from sandbox",
                      "/home/agent/.ssh/id_rsa": b"SECRET", "/home/agent/app/.ENV": b"API_KEY=SECRET"}
        self.links = {"/home/agent/out/innocent.txt": "/home/agent/.ssh/id_rsa",
                      "/home/agent/out/notes.txt": "/home/agent/app/.ENV"}
        self.fetched: list = []

    def fetch_realpath(self, remote_path):
        return self.links.get(remote_path, remote_path)

    def fetch_file(self, remote_path, local_dest, *, max_bytes):
        self.fetched.append(remote_path)
        if remote_path not in self.files:
            raise FileFetchError("missing")
        Path(local_dest).write_bytes(self.files[remote_path])


@pytest.fixture
def remote_env(monkeypatch, tmp_path):
    env = _FakeRemoteEnv()
    monkeypatch.setattr(media_fetch, "_active_remote_env", lambda: env)
    monkeypatch.setattr("gateway.platforms.base.DOCUMENT_CACHE_DIR", tmp_path / "cache" / "documents")
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (tmp_path / "cache" / "documents",))
    return env


def test_sandbox_artifact_is_fetched_but_credentials_and_symlinks_to_them_are_not(remote_env):
    media = [("/home/agent/out/report.txt", False), ("/home/agent/out/innocent.txt", False),
             ("/home/agent/.ssh/id_rsa", False), ("~/out/report.txt", False)]
    delivered = BasePlatformAdapter.filter_media_delivery_paths(media)

    assert [Path(p).read_bytes() for p, _ in delivered] == [b"hello from sandbox", b"hello from sandbox"]
    assert all(Path(p).name.endswith("_report.txt") for p, _ in delivered)
    # The credential file and the symlink that resolves to it were refused BEFORE any bytes moved.
    assert remote_env.fetched == ["/home/agent/out/report.txt", "/home/agent/out/report.txt"]


@pytest.mark.parametrize("remote_home", ["/home/agent", None])
def test_named_profile_credential_files_in_the_sandbox_are_not_fetched(remote_env, monkeypatch, remote_home):
    """A sandbox that is itself a Hermes install keeps named profiles under ``~/.hermes/profiles/``;
    their credential stores (and links into them) are refused like the root home's, and their other
    files still deliver. Both with a known sandbox home and with the any-component fallback."""
    monkeypatch.setattr(remote_env, "_remote_home", remote_home, raising=False)
    profile = "/home/agent/.hermes/profiles/worker"
    remote_env.files.update({f"{profile}/auth.json": b"SECRET", f"{profile}/sessions/s.json": b"SECRET",
                             f"{profile}/out/plot.txt": b"chart", "/home/agent/.hermes/auth.json": b"SECRET"})
    remote_env.links["/home/agent/out/chart-link.txt"] = f"{profile}/auth.json"
    media = [(f"{profile}/auth.json", False), (f"{profile}/sessions/s.json", False),
             ("/home/agent/.hermes/auth.json", False), ("/home/agent/out/chart-link.txt", False),
             (f"{profile}/out/plot.txt", False)]
    delivered = BasePlatformAdapter.filter_media_delivery_paths(media)

    assert [Path(p).read_bytes() for p, _ in delivered] == [b"chart"]
    assert remote_env.fetched == [f"{profile}/out/plot.txt"]


@pytest.mark.parametrize("remote_home", ["/srv/.hermes/profiles/ops/home/agent", None])
def test_profile_credentials_are_refused_when_the_home_itself_sits_under_a_profile(remote_home):
    """An outer ``.hermes/profiles/<name>`` in the home's own path must not hide the inner one."""
    home = "/srv/.hermes/profiles/ops/home/agent"
    assert media_fetch.remote_path_is_denied(f"{home}/.hermes/profiles/worker/auth.json", remote_home)
    assert not media_fetch.remote_path_is_denied(f"{home}/.hermes/profiles/worker/out/plot.txt", remote_home)


def test_sandbox_project_env_file_is_not_fetched(remote_env):
    """The fetched copy is renamed, so the host basename rule must be applied to the sandbox path
    (and its symlink target) before any bytes move (#59044)."""
    media = [("/home/agent/app/.ENV", False), ("/home/agent/out/notes.txt", False)]
    assert BasePlatformAdapter.filter_media_delivery_paths(media) == []
    assert remote_env.fetched == []


def test_local_backend_and_strict_mode_do_not_fetch(monkeypatch, tmp_path, remote_env):
    """Strict mode keeps its recency gate: a fetched copy would land in an allowlisted root and skip it."""
    monkeypatch.setenv("HERMES_MEDIA_DELIVERY_STRICT", "1")
    assert BasePlatformAdapter.filter_media_delivery_paths([("/home/agent/out/report.txt", False)]) == []
    monkeypatch.delenv("HERMES_MEDIA_DELIVERY_STRICT")
    monkeypatch.setattr(media_fetch, "_active_remote_env", lambda: None)
    assert BasePlatformAdapter.filter_media_delivery_paths([(str(tmp_path / "nope.txt"), False)]) == []
    assert remote_env.fetched == []


_SESSION_KEY = "agent:main:telegram:dm:1"


class _Adapter(BasePlatformAdapter):
    """Delivers through the real reply chain and keeps the bytes of each uploaded document."""

    def __init__(self, runner=None):
        super().__init__(PlatformConfig(enabled=True, token="t"), Platform.TELEGRAM)
        self.gateway_runner = runner
        self.documents: list[bytes] = []

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="m")

    async def send_document(self, chat_id, file_path, **kwargs):
        self.documents.append(Path(file_path).read_bytes())
        return SendResult(success=True, message_id="d")

    async def _keep_typing(self, chat_id, interval=2.0, metadata=None, stop_event=None):
        await (stop_event or asyncio.Event()).wait()


async def _uploads_of_a_turn(adapter, sandbox, *, profile_home=None, path="MEDIA:/home/agent/out/report.txt"):
    """Run one turn that brings *sandbox* up under the turn's own key, as the terminal tool does, and
    answers with a file in it. The session context is cleared before the reply is delivered."""
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm", user_id="1",
                           profile=profile_home.name if profile_home else None)

    async def handler(event):
        async with _async_profile_runtime_scope(profile_home) if profile_home else contextlib.nullcontext():
            tokens = set_session_vars(platform="telegram", session_key=_SESSION_KEY, session_id="own")
            try:
                terminal_tool._active_environments[terminal_tool._resolve_container_task_id("own")] = sandbox
                return f"The report is attached.\n{path}"
            finally:
                clear_session_vars(tokens)

    adapter.set_message_handler(handler)
    event = MessageEvent(text="report?", message_type=MessageType.TEXT, message_id="m1", source=source)
    await adapter._process_message_background(event, _SESSION_KEY)
    return adapter.documents


@pytest.fixture
def ssh_gateway(monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setattr(terminal_tool, "_active_environments", {})


@pytest.mark.asyncio
@pytest.mark.parametrize("routed", [False, True], ids=["single-profile", "routed-profile"])
async def test_reply_file_is_fetched_from_the_sandbox_of_the_turn_that_made_it(ssh_gateway, monkeypatch, routed):
    """The reply is delivered after the turn cleared its session context, so the delivery's own
    session key has to lead to the sandbox (#130875), also for a routed profile (#163326), whose file
    stays in that profile's own cache."""
    runner = profile_home = None
    if routed:
        monkeypatch.setenv("TERMINAL_ENV", "local")  # the launch profile's backend
        profile_home = get_hermes_home() / "profiles" / "sandboxed"
        profile_home.mkdir(parents=True)
        (profile_home / "config.yaml").write_text("terminal:\n  backend: ssh\n", encoding="utf-8")
        runner = GatewayRunner(GatewayConfig(multiplex_profiles=True))

    uploads = await _uploads_of_a_turn(_Adapter(runner), _FakeRemoteEnv(), profile_home=profile_home)

    assert uploads == [b"hello from sandbox"]
    cache = (profile_home or get_hermes_home()) / "cache" / "documents"
    assert len(list(cache.glob("remote_*_report.txt"))) == 1


@pytest.mark.parametrize("backend, other_key", [("ssh", "default"), ("docker", "other-session")])
def test_reply_file_is_never_read_from_another_sessions_sandbox(ssh_gateway, monkeypatch, backend, other_key):
    """With its own sandbox gone a reply delivers nothing: not the file a cron job left in the shared
    ``default`` sandbox, nor the one of the session whose id this process ran last."""
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "false")  # docker: one sandbox per session id
    monkeypatch.setenv("HERMES_SESSION_ID", "other-session")
    other = terminal_tool._active_environments[other_key] = _FakeRemoteEnv()

    media = [("/home/agent/out/report.txt", False)]
    assert BasePlatformAdapter.filter_media_delivery_paths(media, session_key=_SESSION_KEY) == []
    assert other.fetched == []


@pytest.mark.asyncio
@pytest.mark.parametrize("tag", ["MEDIA:", ""], ids=["media-tag", "bare-path"])
async def test_fetching_a_reply_file_does_not_hold_the_gateway_loop(ssh_gateway, tmp_path, tag):
    """A fetch may take minutes on a slow link; every other chat runs on the same event loop. A bare path
    gets there if the local file disappears between extraction and delivery validation."""
    host_file = tmp_path / "report.txt"
    if not tag:
        host_file.write_text("host copy", encoding="utf-8")
    loop, loop_ran = asyncio.get_running_loop(), threading.Event()

    class _SlowRemoteEnv(_FakeRemoteEnv):
        def fetch_file(self, remote_path, local_dest, *, max_bytes):
            loop.call_soon_threadsafe(loop_ran.set)
            if not loop_ran.wait(5):
                raise FileFetchError("the event loop was blocked during the fetch")
            super().fetch_file(remote_path, local_dest, max_bytes=max_bytes)

    class _LoopAdapter(_Adapter):
        def extract_local_files(self, content):
            files, cleaned = super().extract_local_files(content)
            if not tag:
                host_file.unlink(missing_ok=True)
            return files, cleaned

    sandbox = _SlowRemoteEnv()
    sandbox.files[str(host_file)] = b"hello from sandbox"
    uploads = await _uploads_of_a_turn(_LoopAdapter(), sandbox, path=f"{tag}{host_file}")
    assert uploads == [b"hello from sandbox"]


class _ScriptedEnv(BaseEnvironment):
    """Runs the fetch command through a real shell so the transport (marker fencing, in-sandbox
    size bound, base64 round-trip) is exercised end to end."""

    def __init__(self):
        pass

    def cleanup(self):
        pass

    def execute(self, command, cwd="", **kwargs):
        import subprocess
        proc = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=False)
        return {"output": "echo login-noise\n" + proc.stdout + proc.stderr, "returncode": proc.returncode}


def test_fetch_file_round_trips_bytes_and_enforces_the_in_sandbox_size_cap(tmp_path):
    src = tmp_path / "artifact.bin"
    src.write_bytes(bytes(range(256)) * 40)
    dest = tmp_path / "copy.bin"
    env = _ScriptedEnv()

    env.fetch_file(str(src), dest, max_bytes=len(src.read_bytes()))
    assert dest.read_bytes() == src.read_bytes()

    with pytest.raises(FileFetchError, match="exceeds"):
        env.fetch_file(str(src), dest, max_bytes=100)
    with pytest.raises(FileFetchError, match="could not read"):
        env.fetch_file(str(tmp_path), dest, max_bytes=100)  # a directory is not a regular file
