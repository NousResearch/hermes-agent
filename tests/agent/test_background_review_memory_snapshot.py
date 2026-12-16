"""LIFE-054: a background review consolidates the memory it started from, never a correction
another session wrote while it ran.

Two ``MemoryStore`` instances share one temp memory dir (the review's session and, say, Desktop).
The review is spawned, the second store corrects a fact, then the review's fork patches that fact
by its old text. On base the patch is resolved (and pinned) against the live file at staging or
apply time, so it lands on the corrected entry and overwrites it. Bound to the review-start
snapshot it is refused, while an edit to an untouched entry still goes through.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import agent.background_review as bg
from agent.inline_tool_executors import InlineToolContext, _memory
from tools.memory_tool import MemoryStore
from tools.skill_provenance import (
    reset_current_write_origin, reset_review_attended, set_current_write_origin, set_review_attended)

ORIGINAL = "Deploy target is staging-east"
CORRECTED = "Deploy target is prod-west (corrected from Desktop)"
UNRELATED = "Prefers short status updates"


def _correct(other):
    assert other.patch("memory", "staging-east", "prod-west (corrected from Desktop)")["success"]


def _drive_review(store, other, *, explicit, correct="during", prompt=None):
    """Spawn a review over ``store``, correct ORIGINAL from ``other`` mid-review (or, with
    *correct* ``"before"``, before the spawn; ``"done"``: already corrected), then let the fork patch the stale fact and an unrelated
    one through the real inline memory executor. *prompt* is the parent's cached system prompt."""
    parent = SimpleNamespace(_memory_store=store, model="m", provider="p", session_id="s1", platform="cli",
                             _cached_system_prompt=prompt)
    if correct == "before":
        _correct(other)
    run = bg._BackgroundReviewRun()
    bg.spawn_background_review_thread(parent, [], review_memory=True, review_run=run, explicit=explicit)
    fork = SimpleNamespace(model="m", provider="p", _memory_store=store, _memory_manager=None,
                           _memory_enabled=True, _user_profile_enabled=True, _session_messages=[], release_clients=lambda: None)
    results = []

    def run_conversation(**_):
        # turn_context binds these per tool loop from the fork's attributes.
        origin, attended = set_current_write_origin("background_review"), set_review_attended(explicit)
        try:
            if correct == "during":
                _correct(other)
            # A consolidation that folds the deploy fact (selected by a span the correction kept)
            # into a merged entry, then an edit to an entry nobody touched.
            for ops in ([{"action": "remove", "old_text": "Deploy target"},
                         {"action": "add", "content": "Deploy: staging-east, canary first"}],
                        [{"action": "patch", "old_text": "short status", "content": "short, bulleted status"}]):
                args = {"target": "memory", "operations": ops}
                results.append(json.loads(_memory(fork, args, InlineToolContext(effective_task_id="t"))))
        finally:
            reset_review_attended(attended)
            reset_current_write_origin(origin)

    fork.run_conversation = run_conversation
    with patch.object(bg, "build_cache_parity_fork", return_value=(fork, {}, False)), \
         patch.object(bg, "_plugin_skips_skill_review", return_value=False), \
         patch.object(bg, "_track_review_fork", lambda *a, **k: None), \
         patch.object(bg, "_record_review_usage_to_parent", lambda *a, **k: None):
        bg._run_review_fork(parent, [], "review", None, run, bg._ReviewForkState(),
                            review_memory=True, explicit=explicit)
    return results


@pytest.mark.parametrize("explicit", [False, True], ids=["unattended-stages", "refine-applies"])
def test_correction_written_during_review_survives_every_apply_path(tmp_path, monkeypatch, explicit):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path / "memories")
    store, other = MemoryStore(), MemoryStore()
    store.load_from_disk()
    other.load_from_disk()
    assert store.apply_batch("memory", [{"action": "add", "content": ORIGINAL},
                                        {"action": "add", "content": UNRELATED}])["success"]
    from approval.write_approval import MEMORY, list_pending

    stale, unrelated = _drive_review(store, other, explicit=explicit)

    # Approve whatever the unattended review staged, as a user clearing /memory pending would.
    from tools.memory_tool import apply_memory_pending
    for record in list_pending(MEMORY):
        apply_memory_pending(record["payload"], other)
    # The correction survives; the unrelated entry's edit landed (staged + approved, or applied).
    entries = MemoryStore._read_file(tmp_path / "memories" / "MEMORY.md")
    assert entries == [CORRECTED, "Prefers short, bulleted status updates"]
    # The fold of the corrected fact was refused outright: nothing written, nothing staged.
    assert stale["success"] is False and "after this review started" in stale["error"]
    assert unrelated["success"] is True and bool(unrelated.get("staged")) is not explicit


@pytest.mark.parametrize("explicit", [False, True], ids=["unattended-stages", "refine-applies"])
@pytest.mark.parametrize("resumed", [False, True], ids=["fresh-session", "resumed-session"])
def test_correction_written_before_the_review_forked_survives(tmp_path, monkeypatch, explicit, resumed):
    """The fork judges the parent's frozen memory block, not the live file: a correction another
    session wrote after that block froze (but before the review spawned) is one the review never
    saw, so it may not fold it away. A resumed session restores its stored prompt verbatim, so the
    block it shows can predate even this process's own load of the store."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path / "memories")
    seed, other = MemoryStore(), MemoryStore()
    seed.load_from_disk()
    other.load_from_disk()
    assert seed.apply_batch("memory", [{"action": "add", "content": ORIGINAL},
                                       {"action": "add", "content": UNRELATED}])["success"]
    store, prompt = MemoryStore(), None
    store.load_from_disk()  # the parent's session starts: its prompt shows ORIGINAL
    if resumed:  # the stored prompt froze ORIGINAL; this process loads after the correction
        prompt = f"You are Hermes.\n\n{store.format_for_system_prompt('memory')}\n\nTimezone: UTC"
        _correct(other)
        store = MemoryStore()
        store.load_from_disk()
    from approval.write_approval import MEMORY, list_pending
    from tools.memory_tool import apply_memory_pending

    stale, unrelated = _drive_review(store, other, explicit=explicit, correct="done" if resumed else "before",
                                     prompt=prompt)

    for record in list_pending(MEMORY):
        apply_memory_pending(record["payload"], other)
    entries = MemoryStore._read_file(tmp_path / "memories" / "MEMORY.md")
    assert entries == [CORRECTED, "Prefers short, bulleted status updates"]
    assert stale["success"] is False and not stale.get("staged")
    assert unrelated["success"] is True and bool(unrelated.get("staged")) is not explicit
