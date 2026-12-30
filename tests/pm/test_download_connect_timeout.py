"""A host that never answers a connect yields to the pinned mirror in seconds, not minutes."""
import hashlib
import socket
import threading
import time

import pytest

from pm import downloader
from pm.downloader import Download, Source
from tests.pm._range_server import RangeHandler, dl_server, url


@pytest.fixture
def dead_host():
    """A loopback listener whose accept queue is full: Linux drops the next SYN, as a dead route does."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(0)
    port = listener.getsockname()[1]
    queued = []
    for _ in range(4):
        client = socket.socket()
        client.setblocking(False)
        try:
            client.connect(("127.0.0.1", port))
        except BlockingIOError:
            pass
        queued.append(client)
    yield f"http://127.0.0.1:{port}"
    for client in queued:
        client.close()
    listener.close()


def _run(download: Download, seconds: float) -> list:
    outcome: list = []
    worker = threading.Thread(target=lambda: outcome.append(download.run()), daemon=True)
    worker.start()
    worker.join(seconds)
    return outcome


@pytest.mark.platforms("linux")
def test_dead_primary_falls_back_to_mirror_within_the_connect_bound(tmp_path, dl_server, dead_host, monkeypatch):  # health: allow F811 -- pytest injects the imported dl_server fixture by parameter name
    monkeypatch.setattr(downloader, "_CONNECT_TIMEOUT", 0.5)
    payload = b"pinned tool archive" * 64
    RangeHandler.payloads = {"/mirror": payload}
    destination = tmp_path / "tool.tar.gz"
    source = Source(f"{dead_host}/tool.tar.gz", destination, hashlib.sha256(payload).hexdigest(),
                    fallbacks=(url(dl_server, "/mirror"),))
    # Four bounded connects plus 1+2+4 s of backoff; the read timeout alone would take 4 x 60 s.
    assert _run(Download([source], partials_dir=tmp_path / "partials", connections=1), 25) == [[destination]]
    assert destination.read_bytes() == payload


def test_a_slow_answer_still_gets_the_read_timeout(tmp_path, dl_server, monkeypatch):  # health: allow F811 -- pytest injects the imported dl_server fixture by parameter name
    monkeypatch.setattr(downloader, "_CONNECT_TIMEOUT", 0.2)
    payload = b"slow but alive" * 64
    RangeHandler.payloads = {"/slow": payload}
    original = RangeHandler.do_GET

    def respond_late(handler):
        time.sleep(0.6)  # health: allow HX013 -- a server slower than the connect bound IS the behaviour under test
        original(handler)

    monkeypatch.setattr(RangeHandler, "do_GET", respond_late)
    destination = tmp_path / "slow.bin"
    source = Source(url(dl_server, "/slow"), destination, hashlib.sha256(payload).hexdigest())
    Download([source], partials_dir=tmp_path / "partials", connections=1).run()
    assert destination.read_bytes() == payload
