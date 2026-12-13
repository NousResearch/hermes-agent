"""The shared download opener must not serialize TLS handshakes across threads."""

import threading

from pm import downloader


def _contexts_seen_by_threads(count):
    seen, barrier = [], threading.Barrier(count)

    def worker():
        barrier.wait()  # all threads alive at once, so none can reuse a finished thread's context
        opener = downloader._OPENER
        opener.open  # noqa: B018 -- attribute exists on the public surface
        seen.append(_ssl_context_of(opener))

    threads = [threading.Thread(target=worker) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return seen


def _ssl_context_of(opener):
    # Force this thread's lazily built opener, then read its HTTPS handler's context.
    try:
        opener.open("http://127.0.0.1:1/", timeout=0.1)
    except OSError:
        pass
    director = opener._local.opener
    return next(handler._tls for handler in director.handlers if isinstance(handler, downloader._HTTPSHandler))


def test_each_thread_gets_its_own_ssl_context():
    contexts = _contexts_seen_by_threads(4)

    assert len({id(context) for context in contexts}) == 4


def test_one_thread_reuses_its_context():
    first = _ssl_context_of(downloader._OPENER)
    second = _ssl_context_of(downloader._OPENER)

    assert first is second
