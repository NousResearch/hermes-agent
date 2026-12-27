"""Behavioral tests for isolated Linux Webapp listener socket ownership (HACORE-891).

Only the live acceptor child may hold the listening TCP socket FD at rest. When the acceptor dies
while replacement is withheld, fresh TCP connects must fail with ECONNREFUSED (including across
failed recovery retries), while existing accepted connections stay alive and recovery rebinds once
the acceptor helper is available again. Normal hot replacement hands off seamlessly, and a failed
replacement while the previous acceptor is alive keeps the previous acceptor serving.
"""

from __future__ import annotations

import asyncio
import errno
import os
from pathlib import Path
import shutil
import signal
import socket
from types import SimpleNamespace

import pytest

from gateway.listener import owner as owner_mod
from tests.waiting import async_wait_until, pid_gone


class _EchoProtocol(asyncio.Protocol):
    def __init__(self, **_kwargs):
        self._transport: asyncio.WriteTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        assert isinstance(transport, asyncio.WriteTransport)
        self._transport = transport

    def data_received(self, data: bytes) -> None:
        if self._transport is not None:
            self._transport.write(data)


def _bind_loopback() -> tuple[socket.socket, int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    sock.setblocking(False)
    return sock, sock.getsockname()[1]


def _fake_server():
    return SimpleNamespace(
        should_exit=False,
        config=SimpleNamespace(http_protocol_class=_EchoProtocol, backlog=16),
        server_state=None,
        lifespan=SimpleNamespace(state={}),
    )


def _stage_helper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    helper_dir = tmp_path / "listener"
    helper_dir.mkdir()
    real_accept = Path(owner_mod.__file__).with_name("accept.py")
    staged = helper_dir / "accept.py"
    shutil.copyfile(real_accept, staged)
    monkeypatch.setattr(owner_mod, "__file__", str(helper_dir / "owner.py"))
    return staged


def _probe_tcp_sync(port: int) -> str:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return "connected"
    except ConnectionRefusedError:
        return "refused"


async def _echo_once(port: int, payload: bytes) -> bytes:
    reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), timeout=5.0)
    try:
        writer.write(payload)
        await writer.drain()
        return await asyncio.wait_for(reader.readexactly(len(payload)), timeout=5.0)
    finally:
        writer.close()
        await writer.wait_closed()


async def _roundtrip(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, payload: bytes) -> bytes:
    writer.write(payload)
    await writer.drain()
    return await asyncio.wait_for(reader.readexactly(len(payload)), timeout=5.0)


@pytest.mark.platforms("linux")
def test_dead_listener_with_replacement_withheld_refuses_tcp_and_recovers(tmp_path, monkeypatch):
    helper = _stage_helper(tmp_path, monkeypatch)
    held = helper.with_name("accept.py.hold")

    async def scenario() -> None:
        listener, port = _bind_loopback()
        owner = owner_mod.ListenerOwner(listener, _fake_server())
        withhold_active = False
        retry_attempts = 0
        retry_probes: list[str] = []
        real_exec = asyncio.create_subprocess_exec

        async def spy_exec(*args, **kwargs):
            nonlocal retry_attempts
            if withhold_active:
                retry_attempts += 1
                retry_probes.append(_probe_tcp_sync(port))
                proc = await real_exec(*args, **kwargs)
                retry_probes.append(_probe_tcp_sync(port))
                return proc
            return await real_exec(*args, **kwargs)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spy_exec)
        active_writer: asyncio.StreamWriter | None = None
        try:
            first = await owner.replace(None)
            assert first > 1
            active_reader, active_writer = await asyncio.wait_for(
                asyncio.open_connection("127.0.0.1", port), timeout=5.0,
            )
            assert await _roundtrip(active_reader, active_writer, b"ping1") == b"ping1"

            second = await owner.replace(first)
            assert second != first and owner.pid == second
            assert await _echo_once(port, b"ping2") == b"ping2"
            assert await _roundtrip(active_reader, active_writer, b"ping3") == b"ping3"

            helper.rename(held)
            with pytest.raises((OSError, RuntimeError)):
                await owner.replace(second)
            assert owner.pid == second
            assert await _echo_once(port, b"ping4") == b"ping4"

            withhold_active = True
            os.kill(second, signal.SIGKILL)
            await async_wait_until(
                lambda: owner.pid is None and pid_gone(second),
                timeout=10.0, what="killed acceptor to exit and clear listener pid",
            )
            assert _probe_tcp_sync(port) == "refused"
            await async_wait_until(
                lambda: retry_attempts >= 2,
                timeout=10.0, what="recovery loop to retry spawning withheld acceptor",
            )
            assert retry_probes and all(status == "refused" for status in retry_probes), retry_probes
            assert _probe_tcp_sync(port) == "refused"
            assert await _roundtrip(active_reader, active_writer, b"ping5") == b"ping5"

            withhold_active = False
            held.rename(helper)
            third = await async_wait_until(
                lambda: owner.pid,
                timeout=10.0, what="replacement acceptor after restoring helper",
            )
            assert third not in {first, second}
            assert await _echo_once(port, b"ping6") == b"ping6"
            assert await _roundtrip(active_reader, active_writer, b"ping7") == b"ping7"
        finally:
            if active_writer is not None:
                active_writer.close()
                await active_writer.wait_closed()
            await owner.close()
            listener.close()
        assert _probe_tcp_sync(port) == "refused"

    asyncio.run(scenario())


@pytest.mark.platforms("linux")
def test_isolated_listener_exclusive_bind_and_failed_activation_release_port(tmp_path, monkeypatch):
    helper = _stage_helper(tmp_path, monkeypatch)
    held = helper.with_name("accept.py.hold")

    async def scenario() -> None:
        listener_fail, port_fail = _bind_loopback()
        owner_fail = owner_mod.ListenerOwner(listener_fail, _fake_server())
        helper.rename(held)
        try:
            with pytest.raises((OSError, RuntimeError)):
                await owner_fail.replace(None)
            assert owner_fail.pid is None
            assert _probe_tcp_sync(port_fail) == "refused"
        finally:
            await owner_fail.close()
            listener_fail.close()

        held.rename(helper)
        listener, port = _bind_loopback()
        owner = owner_mod.ListenerOwner(listener, _fake_server())
        try:
            first = await owner.replace(None)
            assert await _echo_once(port, b"ok") == b"ok"

            rival = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                rival.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                with pytest.raises(OSError) as exc_info:
                    rival.bind(("127.0.0.1", port))
                    rival.listen(1)
                assert exc_info.value.errno == errno.EADDRINUSE
            finally:
                rival.close()

            helper.rename(held)
            helper.write_text(
                "import os, socket, sys\n"
                "with socket.socket(fileno=int(sys.argv[-1])) as lease:\n"
                "    lease.sendall(b'ready:2')\n"
                "    _, fds, _, _ = socket.recv_fds(lease, 16, 1, socket.MSG_CMSG_CLOEXEC)\n"
                "    for fd in fds:\n"
                "        os.close(fd)\n"
                "    raise SystemExit(2)\n",
                encoding="utf-8",
            )
            with pytest.raises((OSError, RuntimeError)):
                await owner.replace(first)
            assert owner.pid == first
            assert await _echo_once(port, b"kept") == b"kept"

            helper.unlink()
            os.kill(first, signal.SIGKILL)
            await async_wait_until(
                lambda: owner.pid is None and pid_gone(first),
                timeout=10.0, what="original acceptor to exit",
            )
            assert _probe_tcp_sync(port) == "refused"
        finally:
            await owner.close()
            listener.close()

    asyncio.run(scenario())


@pytest.mark.platforms("linux")
def test_stopped_acceptor_times_out_lend_and_keeps_serving_after_continue(tmp_path, monkeypatch):
    helper = _stage_helper(tmp_path, monkeypatch)

    async def scenario() -> None:
        listener, port = _bind_loopback()
        owner = owner_mod.ListenerOwner(listener, _fake_server())
        first: int | None = None
        try:
            first = await owner.replace(None)
            assert await _echo_once(port, b"before") == b"before"
            os.kill(first, signal.SIGSTOP)
            with pytest.raises(RuntimeError, match="did not hand back"):
                await owner.replace(first)
            assert owner.pid == first
            os.kill(first, signal.SIGCONT)
            assert await _echo_once(port, b"after") == b"after"
            helper.unlink()
            pid = first
            os.kill(pid, signal.SIGKILL)
            await async_wait_until(
                lambda: owner.pid is None and pid_gone(pid),
                timeout=10.0, what="resumed acceptor to exit",
            )
            first = None
            assert _probe_tcp_sync(port) == "refused"
        finally:
            if first is not None:
                try:
                    os.kill(first, signal.SIGCONT)
                except ProcessLookupError:
                    pass
            await owner.close()
            listener.close()

    asyncio.run(scenario())
