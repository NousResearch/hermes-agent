"""Bounded capture of both cron script pipes, with complete-line previews."""

from __future__ import annotations

import logging
import os
import selectors
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, suppress

logger = logging.getLogger("cron.scheduler")
_CHUNK = 16 * 1024


class _Stream:
    def __init__(self, name: str, limit: int, spool_limit: int):
        self.name = name
        self.limit = limit
        self.spool_limit = spool_limit
        self.size = 0
        self.head = bytearray()
        self.tail = bytearray()
        self.spool = None
        self.spool_path = None
        self.spool_dir = None

    @property
    def truncated(self) -> bool:
        return self.size > self.limit

    def feed(self, chunk: bytes) -> None:
        was_truncated = self.truncated
        self.size += len(chunk)
        if self.spool_limit and self.truncated:
            try:
                if self.size > self.spool_limit:
                    self.discard_spool()
                else:
                    if not was_truncated:
                        self.spool_dir = tempfile.mkdtemp(prefix="hermes-cron-output-")
                        self.spool = tempfile.NamedTemporaryFile(
                            mode="wb", dir=self.spool_dir, prefix=f"{self.name}-", suffix=".log",
                            delete=False,
                        )
                        self.spool_path = self.spool.name
                        self.spool.write(self.head)
                        self.spool.write(self.tail)
                    if self.spool is not None:
                        self.spool.write(chunk)
            except OSError:
                logger.warning("Could not save complete cron script %s", self.name)
                self.discard_spool()
        head_room = max(0, self.limit // 2 - len(self.head))
        self.head.extend(chunk[:head_room])
        self.tail.extend(chunk[head_room:])
        del self.tail[:max(0, len(self.tail) - (self.limit - len(self.head)))]

    def finish(self) -> None:
        if self.spool is not None:
            try:
                self.spool.close()
            except OSError:
                self.discard_spool()
                logger.warning("Could not finish complete cron script %s log", self.name)
            else:
                self.spool = None
                logger.info("Complete cron script %s saved locally to %s", self.name, self.spool_path)
                self.spool_path = None
                self.spool_dir = None

    def discard_spool(self) -> None:
        if self.spool is not None:
            with suppress(OSError):
                self.spool.close()
            self.spool = None
        if self.spool_path is not None:
            with suppress(OSError):
                os.unlink(self.spool_path)
            self.spool_path = None
        if self.spool_dir is not None:
            with suppress(OSError):
                os.rmdir(self.spool_dir)
            self.spool_dir = None

    def text(self, encoding: str) -> str:
        """Decode the full stream or preview only whole lines around a truncation notice."""
        def decode(value: bytes | bytearray) -> str:
            return value.decode(encoding, errors="replace").replace("\r\n", "\n").replace("\r", "\n")

        if not self.truncated:
            return decode(self.head + self.tail)
        notice = f"[{self.name} truncated: {self.size} bytes received, cap {self.limit} bytes]"
        # Exact-value redaction cannot match a credential split by either cut.
        head, newline, _ = self.head.rpartition(b"\n")
        tail = self.tail.partition(b"\n")[2]
        return decode(head + newline) + notice + ("\n" + decode(tail) if tail else "")


if sys.platform == "win32":
    import _winapi
    import msvcrt

    def _read_windows_pipe(fd: int) -> bytes | None:
        try:
            available, _ = _winapi.PeekNamedPipe(msvcrt.get_osfhandle(fd))
            return os.read(fd, min(available, _CHUNK)) if available else None
        except BrokenPipeError:
            return b""


def capture_script_output(
    proc: subprocess.Popen, limit: int, spool_limit: int, deadline: float, cancelled, terminate,
    *, observe_stderr=None,
) -> tuple[_Stream, _Stream] | None:
    """Return both streams, or None on cancellation or timeout. Always close both pipes."""
    stdout, stderr = (_Stream(name, limit, spool_limit) for name in ("stdout", "stderr"))
    with ExitStack() as cleanup:
        pipes = {}
        for pipe, stream in ((proc.stdout, stdout), (proc.stderr, stderr)):
            cleanup.callback(pipe.close)
            cleanup.callback(stream.discard_spool)
            pipes[pipe.fileno()] = stream
        selector = None
        if sys.platform != "win32":
            selector = cleanup.enter_context(selectors.DefaultSelector())
            for fd in pipes:
                os.set_blocking(fd, False)
                selector.register(fd, selectors.EVENT_READ)

        while pipes or proc.poll() is None:
            remaining = deadline - time.monotonic()
            if cancelled() or remaining <= 0:
                terminate(proc)
                return None
            if not pipes:
                with suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=min(0.1, remaining))
                continue
            ready = (
                [key.fd for key, _ in selector.select(min(0.1, remaining))]
                if selector is not None else list(pipes)
            )
            received = False
            for fd in ready:
                try:
                    data = os.read(fd, _CHUNK) if selector is not None else _read_windows_pipe(fd)
                except BlockingIOError:
                    continue
                if data is None:
                    continue
                received = True
                if data:
                    stream = pipes[fd]
                    if stream is stderr and observe_stderr is not None:
                        observe_stderr(data)
                    stream.feed(data)
                else:
                    del pipes[fd]
                    if selector is not None:
                        selector.unregister(fd)
            if selector is None and not received:
                time.sleep(min(0.01, remaining))

        stdout.finish()
        stderr.finish()
        return stdout, stderr
