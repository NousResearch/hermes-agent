"""#153727: a gateway's idle full collection skips the heap that was alive at boot, and still frees what
closed agents leave behind after it."""

from __future__ import annotations

import gc
import weakref

from hermes_cli import mem_trim


def test_idle_collection_after_boot_freeze_scans_only_new_objects_and_frees_their_cycles(monkeypatch):
    from agent.review_idle_queue import QUEUE

    class Agent:
        self_ref: object = None

    monkeypatch.setattr(mem_trim, "_config_settings", lambda: (True, 60.0, 10, 50.0))
    monkeypatch.setattr(mem_trim, "IDLE_COLLECT_AFTER_SECONDS", 0.0)
    monkeypatch.setattr(QUEUE, "quiet_period", lambda: (999.0, 123.0))
    monkeypatch.setattr(mem_trim, "_idle_collected_for", None)
    boot_heap = [[{"k": i}] for i in range(20000)]
    already_frozen = gc.get_freeze_count()  # the forked test runner freezes its own import heap
    try:
        assert mem_trim.freeze_boot_heap(reason="test") >= len(boot_heap)
        closed = Agent()
        closed.self_ref = closed  # a closed agent's reference cycle, made after boot
        gone = weakref.ref(closed)
        del closed
        mem_trim.trim_memory_when_idle(reason="test")
        assert gone() is None
    finally:
        if not already_frozen:
            gc.unfreeze()
