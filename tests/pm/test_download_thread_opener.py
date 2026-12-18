"""The shared download opener must not serialize TLS handshakes across threads."""

import threading

from pm import downloader


def test_live_threads_do_not_share_a_tls_context(monkeypatch):
    by_thread, lock, barrier = {}, threading.Lock(), threading.Barrier(4)

    def https_open(handler, req):
        with lock:
            by_thread.setdefault(threading.get_ident(), []).append(handler._tls)
        raise OSError("stop before the network")

    monkeypatch.setattr(downloader._HTTPSHandler, "https_open", https_open)

    def worker():
        barrier.wait()
        for _ in range(2):
            try:
                downloader._OPENER.open("https://127.0.0.1:1/")
            except OSError:
                pass

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(by_thread) == 4
    assert all(len(contexts) == 2 and contexts[0] is contexts[1] for contexts in by_thread.values())
    assert len({id(contexts[0]) for contexts in by_thread.values()}) == 4
