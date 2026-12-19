"""First ownership probes share process capacity, not a per-profile allowance."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from types import SimpleNamespace

import gateway.session_hosted_service as hosted


def test_boot_scans_share_capacity_but_later_reads_do_not_wait(monkeypatch):
    # Fill every slot and watch another caller reach the gate, without sleeps.
    gate = hosted._FIRST_ROOM_SCANS
    limit = hosted.background_read_concurrency()
    waiting, full, release = Event(), Event(), Event()
    lock = Lock()
    entered = 0

    class ObservedGate:
        def __enter__(self):
            if not gate.acquire(blocking=False):
                waiting.set()
                assert gate.acquire(timeout=10)

        def __exit__(self, *_):
            gate.release()

    monkeypatch.setattr(hosted, '_FIRST_ROOM_SCANS', ObservedGate())
    monkeypatch.setattr(hosted, 'authority_persistence', lambda owner: owner)

    def rooms():
        nonlocal entered
        with lock:
            entered += 1
            if entered == limit:
                full.set()
        assert release.wait(10)
        return ()

    def profile(read):
        repo = SimpleNamespace(owned_rooms=read)
        return SimpleNamespace(authority=SimpleNamespace(hosted_rooms=repo))

    scan = hosted.CanonicalHostedRoomService.bindings
    warm = profile(lambda: ())
    assert scan(warm) == ()
    with ThreadPoolExecutor(max_workers=limit + 1) as pool:
        try:
            tasks = [pool.submit(scan, profile(rooms)) for _ in range(limit + 1)]
            assert full.wait(5) and waiting.wait(5)
            assert entered == limit
            assert scan(warm) == ()
        finally:
            release.set()
        assert all(task.result() == () for task in tasks)
    assert entered == limit + 1
