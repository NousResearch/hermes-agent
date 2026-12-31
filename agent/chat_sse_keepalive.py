"""Finish HTTP/1.1 framing before the SDK stops at an SSE [DONE] event."""
import re
import threading
import weakref

import httpx

from agent.agent_runtime_helpers import _shutdown_socket, _socket_from_response

_DONE = re.compile(rb"(?:^|\n)data: ?\[DONE\]\r?\n\r?\n\Z")
_EOF_BUDGET = 0.1


class _GuardedStream(httpx.SyncByteStream):
    """Disarm the watchdog before httpx can release this socket to another request."""

    def __init__(self, stream):
        self.stream = stream
        self.lock = threading.Lock()
        self.closed = False

    def __iter__(self):
        return iter(self.stream)

    def close(self):
        with self.lock:
            self.closed = True
        self.stream.close()

    def interrupt(self, sock):
        with self.lock:
            if not self.closed:
                _shutdown_socket(sock)


def _finish(chunks, guard, sock):
    tail = b""
    for chunk in chunks:
        tail = (tail + chunk[-32:])[-32:]
        if not _DONE.search(tail):
            yield chunk
            continue

        # One decoded read normally consumes the gzip trailer and the zero
        # chunk. Keep reads on the owning thread. Neither a stalled peer nor a
        # broken trailer should discard a completed answer or cause a retry.
        timer = threading.Timer(_EOF_BUDGET, guard.interrupt, args=(sock,))
        timer.daemon = True
        try:
            timer.start()
        except RuntimeError:
            # Thread creation can fail during shutdown. Preserve SDK behavior.
            yield chunk
            yield from chunks
            return
        try:
            extra = next(chunks, None)
        except (httpx.TransportError, httpx.DecodingError, OSError):
            extra = None
        finally:
            timer.cancel()
            timer.join()
        yield chunk
        if extra is not None:
            yield extra
            yield from chunks
        return


def finish_chat_sse(response):
    """Only sync HTTP/1.1 chat streams with a dedicated, interruptible socket."""
    if not isinstance(response, httpx.Response) or response.http_version != "HTTP/1.1":
        return
    headers = response.headers
    if (headers.get("content-type", "").split(";")[0].strip().lower() != "text/event-stream"
            or headers.get("connection", "").lower() == "close"
            or headers.get("transfer-encoding", "").lower() != "chunked"
            or not isinstance(response.stream, httpx.SyncByteStream)
            or getattr(response.iter_bytes, "__func__", None) is not httpx.Response.iter_bytes):
        return
    sock = _socket_from_response(response)
    if not callable(getattr(sock, "shutdown", None)):
        return
    guard = response.stream = _GuardedStream(response.stream)
    owner = weakref.ref(response)

    def decoded(chunk_size=None):
        return _finish(httpx.Response.iter_bytes(owner(), chunk_size), guard, sock)

    response.iter_bytes = decoded
