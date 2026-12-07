"""A sweep never splits a local reset conversation when a compression segment of it is kept, and
never deletes a compression parent whose continuation that whole-conversation rule kept
(``retire_prunable`` iterates ``filter_quiet`` and the whole-conversation rule to a fixed point)."""

from __future__ import annotations

import json
import time

from persistence.sqlite.conversation._store.local import POLICY_PREFIX


def _ghost(sid, old, **extra):
    return {"id": sid, "source": "tui", "started_at": old, "ended_at": old + 1, "end_reason": "completed",
            "model": "m", "messages": [], **extra}


def _seed_conversation(store, owner, lineage):
    receipt = json.dumps({"session_id": owner, "lineage": list(lineage)})
    store.holder()._execute_write(lambda conn: conn.execute(
        "INSERT INTO state_meta(key, value) VALUES (?, ?)", (POLICY_PREFIX + owner, receipt)))


def _alive(store, *ids):
    return {sid: store.sessions.get(sid) is not None for sid in ids}


def test_ghost_sweep_keeps_the_reset_ancestor_of_a_kept_compression_segment(backend, scope_a, tmp_path):
    store = backend.open(scope_a)
    old = time.time() - 3 * 86400
    assert store.maintenance.import_sessions([
        _ghost("conv-root", old),
        _ghost("conv-seg", old, end_reason="compression"),
        {"id": "conv-cont", "source": "tui", "started_at": old + 2, "ended_at": old + 3, "end_reason": "completed",
         "model": "m", "parent_session_id": "conv-seg",
         "messages": [{"role": "user", "content": "continued", "timestamp": old + 2}]},
    ]).imported == 3
    _seed_conversation(store, "conv-root", ["conv-root", "conv-seg"])

    assert store.maintenance.prune_empty_ghost_sessions(media_root=str(tmp_path)) == ()
    assert _alive(store, "conv-root", "conv-seg", "conv-cont") == dict.fromkeys(
        ("conv-root", "conv-seg", "conv-cont"), True)


def test_ghost_sweep_keeps_a_compression_parent_whose_continuation_the_conversation_rule_kept(
        backend, scope_a, tmp_path):
    """Needs a second ``filter_quiet`` pass: keeping ``conv-root`` (its conversation's other segment
    is kept) leaves ``comp-parent`` with a surviving continuation."""
    store = backend.open(scope_a)
    old = time.time() - 3 * 86400
    assert store.maintenance.import_sessions([
        _ghost("comp-parent", old, end_reason="compression"),
        _ghost("conv-root", old + 2, parent_session_id="comp-parent"),
        _ghost("conv-seg", old + 4, end_reason="compression"),
        {"id": "conv-cont", "source": "tui", "started_at": old + 6, "ended_at": old + 7, "end_reason": "completed",
         "model": "m", "parent_session_id": "conv-seg",
         "messages": [{"role": "user", "content": "continued", "timestamp": old + 6}]},
    ]).imported == 4
    _seed_conversation(store, "conv-root", ["conv-root", "conv-seg"])

    assert store.maintenance.prune_empty_ghost_sessions(media_root=str(tmp_path)) == ()
    assert _alive(store, "comp-parent", "conv-root", "conv-seg") == dict.fromkeys(
        ("comp-parent", "conv-root", "conv-seg"), True)
    assert store.sessions.get("conv-root").parent_session_id == "comp-parent"
