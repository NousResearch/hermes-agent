"""MEDIA files a live root Docker sandbox restricted (``chmod 600``) reach the gateway: reply
extraction hands that one file back to the host user through the container, which keeps its
hardening, off the event loop and without ever losing the reply text."""

import asyncio
from contextlib import ExitStack
from pathlib import Path
import json
import os
import subprocess
import threading
import shutil
import sys

if sys.platform == "linux":
    import fcntl  # windows-footgun: ok — Linux-only fixture

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from terminal_backends import docker as docker_env
from terminal_backends import docker_ownership

# Root reads a mode-0 file, so the permission premise only holds for an unprivileged gateway.
pytestmark = [pytest.mark.platforms("linux"),
              pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads mode-0 files")]


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="t"), Platform.DISCORD)

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True, message_id="m")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


def _fake_docker(monkeypatch, sandbox, *, user: str = "", ps_timeout: bool = False):
    """A live root sandbox container mounting ``sandbox``; ``exec ... chown`` really makes the host
    file readable (as the container's root would), so the gateway's later read is the real check."""
    calls = []
    info = {"Config": {"User": user}, "HostConfig": {"CapAdd": ["CHOWN"]}, "Image": "sha256:img",
            "Mounts": [{"Type": "bind", "Source": str(sandbox / "workspace"), "Destination": "/workspace"},
                       {"Type": "bind", "Source": str(sandbox / "home"), "Destination": "/root"}]}

    def _capture(cmd, **_kw):
        calls.append((cmd, threading.current_thread()))
        if ps_timeout and cmd[1] == "ps":
            raise subprocess.TimeoutExpired(cmd, 10)
        out = {"info": "[name=seccomp,profile=builtin]", "ps": "live-cid\n", "inspect": json.dumps([info])}[cmd[1]]
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    def _run(cmd, **_kw):
        calls.append((cmd, threading.current_thread()))
        target = cmd[cmd.index("-P") + 1]
        (sandbox / "workspace" / os.path.relpath(target, "/workspace")).chmod(0o600)
        return subprocess.CompletedProcess(cmd, 0, stdout=target.encode() + b"\0", stderr=b"")

    docker_ownership._remapping_cache.clear()
    monkeypatch.setattr(docker_ownership, "run_capture", _capture)
    monkeypatch.setattr(docker_ownership.subprocess, "run", _run)
    monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    return calls


def _sandbox_file(monkeypatch, tmp_path):
    sandbox = tmp_path / ".hermes" / "sandboxes" / "docker" / "default"
    (sandbox / "workspace").mkdir(parents=True)
    (sandbox / "home").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    target = sandbox / "workspace" / "test.txt"
    target.write_text("top-secret")
    target.chmod(0)  # what root's 0600 file is to the gateway user: unreadable
    return sandbox, target


async def _extract(text: str, cleanup):
    event = MessageEvent(text="send it", source=SessionSource(platform=Platform.DISCORD, chat_id="c"))
    return await _Adapter()._extract_response_content(text, event, "", is_ephemeral_response=False, cleanup=cleanup)


@pytest.mark.asyncio
@pytest.mark.parametrize("user, delivered", [("", True), ("1000:1000", False)])
async def test_unreadable_sandbox_media_is_handed_back_before_delivery(monkeypatch, tmp_path, user, delivered):
    sandbox, target = _sandbox_file(monkeypatch, tmp_path)
    calls = _fake_docker(monkeypatch, sandbox, user=user)

    with ExitStack() as cleanup:
        out = await _extract("here MEDIA:/workspace/test.txt", cleanup)
        if delivered:
            attachment = Path(out.media_files[0][0])
            assert attachment.read_text() == "top-secret"
            assert not attachment.stat().st_mode & 0o077
        else:
            assert out.media_files == [(str(target.resolve()), False)]
    assert calls and all(t is not threading.main_thread() for _, t in calls), "Docker CLI ran on the event loop"
    execs = [c for c, _ in calls if c[1] == "exec"]
    if delivered:
        assert target.read_text() == "top-secret"
        assert execs and execs[0][execs[0].index("-P") + 1] == "/workspace/test.txt"
        assert b"/workspace/test.txt\0" in (sandbox / docker_ownership.HANDBACK_RECORD).read_bytes()
    else:  # a non-root sandbox's files are already the host user's: nothing is chowned
        assert not execs and not os.access(target, os.R_OK)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["docker_ps_timeout", "record_unwritable"])
async def test_failed_handback_keeps_the_reply(monkeypatch, tmp_path, failure):
    sandbox, target = _sandbox_file(monkeypatch, tmp_path)
    _fake_docker(monkeypatch, sandbox, ps_timeout=failure == "docker_ps_timeout")
    if failure == "record_unwritable":
        (sandbox / docker_ownership.HANDBACK_RECORD).mkdir()  # open("ab") raises IsADirectoryError

    with ExitStack() as cleanup:
        out = await _extract("the report is attached MEDIA:/workspace/test.txt", cleanup)

    assert out.text_content == "the report is attached"
    assert out.media_files == [(str(target.resolve()), False)]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["sent", "failed", "cancelled", "resend"])
async def test_attach_during_delivery_cannot_reclaim_the_attachment(monkeypatch, tmp_path, outcome):
    sandbox, target = _sandbox_file(monkeypatch, tmp_path)
    _fake_docker(monkeypatch, sandbox)
    mounts = [(str(sandbox / "workspace"), "/workspace")]
    path = b"/workspace/test.txt"

    def reclaim(exe, container, paths, owner, deadline):
        if owner == "0:0" and path in paths:
            target.chmod(0)
        return True

    monkeypatch.setattr(docker_ownership, "_walk", lambda *args: [path])
    monkeypatch.setattr(docker_ownership, "_chown", reclaim)
    if outcome == "resend":  # An earlier handback has left a readable, reclaimable file.
        target.chmod(0o600)
        (sandbox / docker_ownership.HANDBACK_RECORD).write_bytes(path + b"\0")
    adapter = _Adapter()
    event = MessageEvent(text="send", source=SessionSource(platform=Platform.DISCORD, chat_id="c"))
    seen, contents = [], []

    async def send_document(*, file_path, **kwargs):
        docker_ownership.reclaim_sandbox_files("docker", "live-cid", mounts)
        attachment = Path(file_path)
        seen.append(attachment)
        contents.append(attachment.read_bytes())
        if outcome == "cancelled":
            raise asyncio.CancelledError
        if outcome == "failed":
            raise OSError("offline")
        return SendResult(success=True)

    monkeypatch.setattr(adapter, "send_document", send_document)
    runner = object.__new__(GatewayRunner)
    send = runner._deliver_media_from_response("MEDIA:/workspace/test.txt", event, adapter, {})
    if outcome == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            await send
    else:
        await send
    assert not os.access(target, os.R_OK)
    [attachment] = seen
    assert (attachment.name, contents) == (target.name, [b"top-secret"])
    assert not attachment.parent.exists()


@pytest.mark.asyncio
async def test_reclaim_waits_for_open_but_not_for_copy(monkeypatch, tmp_path):
    sandbox, target = _sandbox_file(monkeypatch, tmp_path)
    _fake_docker(monkeypatch, sandbox)
    mounts = [(str(sandbox / "workspace"), "/workspace")]
    attempted, finished = threading.Event(), threading.Event()
    docker, flock, copy = docker_ownership._docker, fcntl.flock, shutil.copyfileobj

    def attach():
        try:
            docker_ownership.reclaim_sandbox_files("docker", "live-cid", mounts)
        finally:
            attempted.set()
            finished.set()

    contender = threading.Thread(target=attach)

    def observe_lock(fd, op):
        if threading.current_thread() is contender:
            try:
                return flock(fd, op | fcntl.LOCK_NB)
            except BlockingIOError:
                attempted.set()  # actually contended, not just scheduled
        return flock(fd, op)

    def after_chown(*args, **kwargs):
        result = docker(*args, **kwargs)
        contender.start()
        assert attempted.wait(5)
        assert not finished.is_set()
        return result

    def during_copy(source, output):
        assert finished.wait(5)
        assert not os.access(target, os.R_OK)
        copy(source, output)

    monkeypatch.setattr(fcntl, "flock", observe_lock)
    monkeypatch.setattr(docker_ownership, "_docker", after_chown)
    monkeypatch.setattr(docker_ownership, "_walk", lambda *args: [b"/workspace/test.txt"])
    monkeypatch.setattr(docker_ownership, "_chown", lambda *args: target.chmod(0) is None)
    monkeypatch.setattr(shutil, "copyfileobj", during_copy)
    with ExitStack() as cleanup:
        out = await _extract("MEDIA:/workspace/test.txt", cleanup)
        assert Path(out.media_files[0][0]).read_bytes() == b"top-secret"
    contender.join(5)
