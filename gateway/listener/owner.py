"""Replace just the accept loop, never the authenticated app, sockets in use, or control server."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import socket
import sys

logger = logging.getLogger(__name__)


@dataclass
class _Worker:
    process: asyncio.subprocess.Process
    channel: socket.socket
    lent: asyncio.Future[socket.socket] | None = None

    async def retire(self) -> None:
        # Let the child finish sending already accepted sockets before closing the receive end.
        with suppress(OSError):
            self.channel.shutdown(socket.SHUT_WR)
        try:
            await asyncio.wait_for(self.process.wait(), 2)
        except TimeoutError:
            with suppress(ProcessLookupError):
                self.process.kill()
            await self.process.wait()


async def _spawn() -> _Worker:
    owner, peer = socket.socketpair(type=socket.SOCK_SEQPACKET)
    owner.setblocking(False)
    try:
        with peer:
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-I", "-S", str(Path(__file__).with_name("accept.py")),
                str(peer.fileno()), pass_fds=(peer.fileno(),),
                stdin=asyncio.subprocess.DEVNULL, env={}, cwd="/",
            )
        worker = _Worker(process, owner)
        try:
            ready = await asyncio.wait_for(asyncio.get_running_loop().sock_recv(owner, 32), 4)
            if ready != b"ready:2" or process.returncode is not None:
                raise RuntimeError("Webapp acceptor failed its startup handshake")
        except BaseException:
            await worker.retire()
            raise
        return worker
    except BaseException:
        owner.close()
        raise


async def _confirm(worker: _Worker) -> None:
    try:
        ack = await asyncio.wait_for(asyncio.get_running_loop().sock_recv(worker.channel, 32), 1.5)
    except TimeoutError as exc:
        raise RuntimeError("Webapp acceptor failed to activate") from exc
    if ack != b"ok:2" or worker.process.returncode is not None:
        raise RuntimeError("Webapp acceptor failed to activate")


def _close_fds(fds: list[int]) -> None:
    for fd in fds:
        with suppress(OSError):
            os.close(fd)


class ListenerOwner:
    """Only the live acceptor holds the listening socket; without one, fresh TCP connects get ECONNREFUSED."""

    def __init__(self, listener: socket.socket, server):
        self._address: tuple[str, int] = listener.getsockname()[:2]
        self._family = listener.family
        self._backlog: int = server.config.backlog
        self._initial_listener: socket.socket | None = listener
        self._server = server
        self._worker: _Worker | None = None
        self._lock = asyncio.Lock()
        self._closed = asyncio.Event()
        self._receivers: set[asyncio.Task] = set()
        self._recovery: asyncio.Task | None = None

    @property
    def pid(self) -> int | None:
        worker = self._worker
        return worker.process.pid if worker else None

    def _close_initial(self) -> None:
        listener, self._initial_listener = self._initial_listener, None
        if listener is not None:
            listener.close()

    def _take_or_bind_listener(self) -> socket.socket:
        listener, self._initial_listener = self._initial_listener, None
        if listener is not None and listener.fileno() != -1:
            return listener
        listener = socket.socket(self._family, socket.SOCK_STREAM)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(self._address)
            listener.listen(self._backlog)
            listener.setblocking(False)
        except BaseException:
            listener.close()
            raise
        return listener

    @staticmethod
    def _deliver_lent(worker: _Worker, fd: int) -> None:
        sock = socket.socket(fileno=fd)
        sock.set_inheritable(False)
        pending = worker.lent
        if pending is not None and not pending.done():
            pending.set_result(sock)
        else:
            sock.close()

    async def _lend(self, worker: _Worker) -> socket.socket:
        pending: asyncio.Future[socket.socket] = asyncio.get_running_loop().create_future()
        worker.lent = pending
        sock: socket.socket | None = None
        try:
            worker.channel.sendall(b"lend")
            sock = await asyncio.wait_for(asyncio.shield(pending), 1.5)
            return sock
        except TimeoutError as exc:
            raise RuntimeError("Webapp acceptor did not hand back the listening socket") from exc
        finally:
            if worker.lent is pending:
                worker.lent = None
            if sock is None and pending.done() and not pending.cancelled() and pending.exception() is None:
                pending.result().close()

    def _protocol(self):
        # Mirror uvicorn.Server.startup's factory, including its connection and request accounting.
        server = self._server
        return server.config.http_protocol_class(
            config=server.config, server_state=server.server_state, app_state=server.lifespan.state,
        )

    async def _receive(self, worker: _Worker) -> None:
        loop = asyncio.get_running_loop()
        channel = worker.channel
        try:
            while True:
                ready = asyncio.Event()
                loop.add_reader(channel, ready.set)
                try:
                    await ready.wait()
                finally:
                    loop.remove_reader(channel)
                data, fds, _, _ = socket.recv_fds(channel, 1, 1, socket.MSG_CMSG_CLOEXEC)
                if not data:
                    _close_fds(fds)
                    return
                if not fds:
                    logger.warning("Webapp connection dropped: descriptor not received")
                    continue
                if data == b"l":
                    self._deliver_lent(worker, fds[0])
                    continue
                if data != b"c":
                    _close_fds(fds)
                    continue
                conn = socket.socket(fileno=fds[0])
                try:
                    conn.set_inheritable(False)
                    conn.setblocking(False)
                    await loop.connect_accepted_socket(self._protocol, conn)
                except OSError:
                    conn.close()  # peer disconnected during transfer
                except BaseException:
                    conn.close()
                    raise
        except OSError:
            logger.warning("Webapp acceptor channel lost", exc_info=True)
        finally:
            channel.close()
            pending = worker.lent
            if pending is not None and not pending.done():
                pending.set_exception(ConnectionResetError("Webapp acceptor exited"))
            if self._worker is worker and not self._closed.is_set():
                self._worker = None
                self._recovery = asyncio.create_task(self._recover(worker))

    async def _recover(self, lost: _Worker) -> None:
        await lost.retire()
        delay = 0.25
        while not self._closed.is_set() and self._worker is None and not self._server.should_exit:
            # Bound the spawn rate even if the helper repeatedly dies just after the handshake.
            with suppress(TimeoutError):
                await asyncio.wait_for(self._closed.wait(), delay)
                return
            try:
                await self.replace(None)
            except (OSError, RuntimeError):
                delay = min(delay * 2, 5)
                logger.warning("Could not replace Webapp acceptor; retrying in %ss", delay, exc_info=True)

    async def _activate(self, candidate: _Worker, previous: _Worker | None) -> None:
        if self._closed.is_set() or self._server.should_exit or self._worker is not previous:
            raise RuntimeError("Listener changed or shutting down")
        # Bind only after the candidate signals ready:2 so failed retries never open TCP_LISTEN.
        listener = await self._lend(previous) if previous is not None else self._take_or_bind_listener()
        with listener:
            socket.send_fds(candidate.channel, [b"go"], [listener.fileno()])
        await _confirm(candidate)

    async def replace(self, expected_pid: int | None) -> int:
        async with self._lock:
            if self._closed.is_set() or self._server.should_exit or expected_pid != self.pid:
                raise RuntimeError("Listener changed or shutting down")
            previous = self._worker
            try:
                candidate = await _spawn()
            except BaseException:
                if previous is None:
                    self._close_initial()
                raise
            try:
                await self._activate(candidate, previous)
            except BaseException:
                if previous is None:
                    self._close_initial()
                try:
                    await candidate.retire()
                finally:
                    candidate.channel.close()
                raise
            self._worker = candidate
            task = asyncio.create_task(self._receive(candidate), name="webapp-accepted-sockets")
            self._receivers.add(task)
            task.add_done_callback(self._receivers.discard)
            if previous is not None:
                await previous.retire()
            return candidate.process.pid

    async def close(self) -> None:
        async with self._lock:
            self._closed.set()
            self._close_initial()
            if self._worker is not None:
                await self._worker.retire()
                self._worker = None
        if self._recovery is not None:
            await self._recovery
        await asyncio.gather(*self._receivers)
