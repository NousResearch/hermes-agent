"""Canonical ``prepare_compress`` tail-rewind and carried-message metadata (regression for #155151).

``prepare_compress`` must strip ``_compaction_tail`` markers before publication, report an accurate
``tail_count`` (including any ``/compress here N`` verbatim tail), and emit only post-summary
verbatim ``carried_messages`` (never pre-middle protected head rows, summary carriers, or restated
in-flight user turns) so in-place compaction rewinds carried tail originals without inverting the
protected head behind summarized middle turns.
"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

from agent.context_compressor import (
    _COMPACTION_TAIL_MARKER,
    _INFLIGHT_TASK_REPLAY_HEADER,
    SUMMARY_PREFIX,
    _SUMMARY_END_MARKER,
    ContextCompressor,
)
from gateway import session_mutation_compress as compress
from persistence.conversation.messages import TranscriptRead, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


def _authority(store):
    runner = SimpleNamespace(
        _resolve_session_agent_runtime=lambda **_kw: ("test/model", {}),
        _cached_agent_for=lambda _route: None,
    )
    authority = SimpleNamespace(runner=runner, persistence=store, profile_id=str(store.scope.profile_dir))
    live = SimpleNamespace(source=SimpleNamespace(platform="cli"), route="agent:main:cli")
    snapshot = {"receipt": {"policy": {}}, "target": "s1"}
    return authority, live, snapshot


def _patch_policy(monkeypatch, *, in_place: bool = True):
    monkeypatch.setattr(
        "gateway.session_policy.restore_policy",
        lambda _policy: SimpleNamespace(
            safe_mode=False,
            config=lambda _authority: {"compression": {"in_place": in_place, "protect_first_n": 2, "protect_last_n": 2}},
        ),
    )
    monkeypatch.setattr("gateway.session_policy.policy_scope", lambda _policy, authority=None: nullcontext())


def _seed_turns(store, count: int = 5):
    seed_session(store, "s1", "cli", model="test/model")
    rows = []
    for i in range(count):
        rows.append({"role": "user", "content": f"user turn {i}", "timestamp": 100.0 + i * 2})
        rows.append({"role": "assistant", "content": f"assistant turn {i}", "timestamp": 101.0 + i * 2})
    seed_messages(store, "s1", *rows)


def test_prepare_compress_pops_tail_markers_and_carries_only_post_summary_verbatim_tail(monkeypatch, tmp_path):
    store = open_persistence(profile_scope(home=tmp_path), eager=True)
    try:
        _seed_turns(store, count=5)
        _patch_policy(monkeypatch)

        def fake_compress(self, head, **_kw):
            summary = {
                "role": "user",
                "content": f"{SUMMARY_PREFIX}\n## Goal\nwork\n\n{_SUMMARY_END_MARKER}",
                "_compressed_summary": True,
                "timestamp": head[5]["timestamp"],
            }
            restated = {
                "role": "user",
                "content": f"{_INFLIGHT_TASK_REPLAY_HEADER}\n{head[2]['content']}",
                "message_uid": head[2]["message_uid"],
            }
            tail = [{**m, _COMPACTION_TAIL_MARKER: True} for m in head[-4:]]
            return [dict(head[0]), dict(head[1]), summary, restated, *tail]

        monkeypatch.setattr(ContextCompressor, "compress", fake_compress)
        authority, live, snapshot = _authority(store)
        prepared = asyncio.run(compress.prepare_compress(authority, live, {}, {"snapshot": snapshot}))

        assert all(_COMPACTION_TAIL_MARKER not in m for m in prepared["messages"])
        assert prepared["tail_count"] == 4
        carried = prepared["carried_messages"]
        assert [m["content"] for m in carried] == [
            "user turn 3", "assistant turn 3", "user turn 4", "assistant turn 4",
        ]
        # Protected head rows stay out of carried_messages, and carried dicts carry durable _row_id + message_uid.
        assert all(isinstance(m.get("_row_id"), int) and m.get("message_uid") for m in carried)

        # Committing with the prepared tail metadata preserves head -> middle -> tail display order.
        from agent.compaction_display import project_compaction_message_for_display
        from agent.conversation_compression_archive import commit_compaction
        commit_compaction(
            store, store, "s1", prepared["messages"],
            tail_count=prepared["tail_count"], carried_messages=carried,
        )
        display = store.messages.read_transcript("s1", TranscriptRead(view=TranscriptView.DISPLAY))
        visible = [
            projected["content"]
            for r in display
            if (projected := project_compaction_message_for_display(r.as_wire_row())) is not None
        ]
        assert visible == [
            "user turn 0", "assistant turn 0",
            "user turn 1", "assistant turn 1",
            "user turn 2", "assistant turn 2",
            "user turn 3", "assistant turn 3",
            "user turn 4", "assistant turn 4",
        ]
    finally:
        store.close()


def test_prepare_compress_partial_includes_head_tail_and_verbatim_tail(monkeypatch, tmp_path):
    store = open_persistence(profile_scope(home=tmp_path), eager=True)
    try:
        _seed_turns(store, count=5)
        _patch_policy(monkeypatch)

        def fake_compress(self, head, **_kw):
            summary = {
                "role": "assistant",
                "content": f"{SUMMARY_PREFIX}\n## Goal\nwork\n\n{_SUMMARY_END_MARKER}",
                "_compressed_summary": True,
                "timestamp": head[3]["timestamp"],
            }
            head_tail = [{**m, _COMPACTION_TAIL_MARKER: True} for m in head[-2:]]
            return [dict(head[0]), dict(head[1]), summary, *head_tail]

        monkeypatch.setattr(ContextCompressor, "compress", fake_compress)
        authority, live, snapshot = _authority(store)
        prepared = asyncio.run(
            compress.prepare_compress(authority, live, {"partial": True, "keep_last": 2}, {"snapshot": snapshot})
        )

        assert all(_COMPACTION_TAIL_MARKER not in m for m in prepared["messages"])
        # 2 tagged rows from head compression + 4 verbatim rows from keep_last=2 exchanges.
        assert prepared["tail_count"] == 6
        assert [m["content"] for m in prepared["carried_messages"]] == [
            "user turn 2", "assistant turn 2",
            "user turn 3", "assistant turn 3",
            "user turn 4", "assistant turn 4",
        ]
        assert all(isinstance(m.get("_row_id"), int) for m in prepared["carried_messages"])
    finally:
        store.close()
