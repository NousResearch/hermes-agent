"""The task thought graph: FOLD, FLUSH, prune, rendering."""

from __future__ import annotations

from plugins.memagent.thoughts import (
    KIND_SUMMARY,
    STATUS_OPEN,
    STATUS_RESOLVED,
    Thought,
    apply_operations,
    coerce_thought,
    next_id,
    prune,
    render_lines,
)


def _thought(thought_id: str, **overrides) -> Thought:
    payload = {"subproblem": f"work {thought_id}", "outcome": "done", "status": STATUS_RESOLVED}
    payload.update(overrides)
    return Thought(id=thought_id, **payload)


def test_fold_collapses_resolved_chain_into_summary() -> None:
    thoughts = [_thought("t1", utility=0.5), _thought("t2", utility=0.6)]

    updated, stats = apply_operations(
        thoughts,
        {"fold": [{"ids": ["t1", "t2"], "subproblem": "Parser work", "summary": "Both fixed"}]},
        turn=4,
        now=1000.0,
        max_chars=320,
    )

    assert len(updated) == 1
    summary = updated[0]
    assert summary.kind == KIND_SUMMARY
    assert summary.status == STATUS_RESOLVED
    assert summary.subproblem == "Parser work"
    assert summary.outcome == "Both fixed"
    assert summary.covers == ("t1", "t2")
    assert summary.utility > 0.6
    assert stats["folded"] == 1


def test_fold_needs_at_least_two_existing_ids() -> None:
    thoughts = [_thought("t1"), _thought("t2")]

    updated, stats = apply_operations(
        thoughts, {"fold": [{"ids": ["t1", "missing"]}]}, turn=1, now=1000.0, max_chars=320,
    )

    assert [item.id for item in updated] == ["t1", "t2"]
    assert stats["folded"] == 0


def test_flush_keeps_outcome_and_drops_action() -> None:
    thoughts = [_thought("t1", action="ran the whole suite twice", outcome="green", utility=0.5)]

    updated, stats = apply_operations(thoughts, {"flush": ["t1"]}, turn=1, now=1000.0, max_chars=320)

    assert stats["flushed"] == 1
    assert updated[0].action == ""
    assert updated[0].outcome == "green"
    assert updated[0].utility < 0.5


def test_flush_never_touches_summaries() -> None:
    thoughts = [_thought("t1", kind=KIND_SUMMARY, covers=("t0",))]

    updated, stats = apply_operations(thoughts, {"flush": ["t1"]}, turn=1, now=1000.0, max_chars=320)

    assert stats["flushed"] == 0
    assert updated[0].kind == KIND_SUMMARY


def test_drop_and_add_in_one_round() -> None:
    thoughts = [_thought("t1")]

    updated, stats = apply_operations(
        thoughts,
        {
            "drop": ["t1"],
            "add": [{"subproblem": "new thread", "outcome": "open question", "status": STATUS_OPEN}],
        },
        turn=7,
        now=1000.0,
        max_chars=320,
    )

    assert [item.subproblem for item in updated] == ["new thread"]
    assert updated[0].status == STATUS_OPEN
    assert stats == {"added": 1, "folded": 0, "flushed": 0, "dropped": 1}


def test_prune_keeps_the_most_useful_within_the_cap() -> None:
    thoughts = [
        _thought("t1", utility=0.1),
        _thought("t2", utility=0.9),
        _thought("t3", utility=0.4),
        _thought("t4", utility=0.8, kind=KIND_SUMMARY, covers=("t0",)),
        _thought("t5", utility=0.2, status=STATUS_OPEN),
    ]

    kept = prune(thoughts, 3)

    assert {item.id for item in kept} == {"t2", "t4", "t5"}


def test_render_puts_open_work_first() -> None:
    thoughts = [
        _thought("t1", subproblem="finished thing"),
        _thought("t2", subproblem="unfinished thing", status=STATUS_OPEN),
    ]

    lines = render_lines(thoughts, limit=5)

    assert lines[0].startswith("- open:")
    assert "unfinished thing" in lines[0]
    assert "finished thing" in lines[1]


def test_coerce_thought_rejects_a_bare_subproblem() -> None:
    assert coerce_thought({"subproblem": "look into it"}, turn=1, now=1.0, max_chars=320) is None


def test_coerce_thought_infers_status_from_outcome() -> None:
    resolved = coerce_thought(
        {"subproblem": "x", "outcome": "y"}, turn=1, now=1.0, max_chars=320)
    pending = coerce_thought(
        {"subproblem": "x", "action": "trying"}, turn=1, now=1.0, max_chars=320)

    assert resolved is not None and resolved.status == STATUS_RESOLVED
    assert pending is not None and pending.status == STATUS_OPEN


def test_from_dict_survives_bad_types() -> None:
    thought = Thought.from_dict({
        "id": "t9",
        "subproblem": "kept",
        "utility": "not a number",
        "turn": None,
        "status": "weird",
    })

    assert thought is not None
    assert thought.utility == 0.5
    assert thought.turn == 0
    assert thought.status == STATUS_OPEN


def test_next_id_ignores_foreign_ids() -> None:
    assert next_id([_thought("t3"), _thought("p-abc"), _thought("summary")]) == "t4"


def test_coerce_thought_drops_placeholder_refs() -> None:
    thought = coerce_thought(
        {"subproblem": "Fix the parser", "outcome": "done",
         "refs": ["path:line", "plugins/memagent/store.py:12"]},
        turn=1,
        now=0.0,
        max_chars=320,
    )

    assert thought is not None
    assert thought.refs == ("plugins/memagent/store.py:12",)


def test_fold_leaves_open_work_untouched() -> None:
    thoughts = [
        _thought("t1", status=STATUS_RESOLVED),
        _thought("t2", status=STATUS_OPEN, outcome="", action="still trying"),
    ]

    updated, stats = apply_operations(
        thoughts,
        {"fold": [{"ids": ["t1", "t2"], "subproblem": "Parser work", "summary": "Done"}]},
        turn=4,
        now=1000.0,
        max_chars=320,
    )

    assert stats["folded"] == 0
    assert {thought.id for thought in updated} == {"t1", "t2"}
    assert next(thought for thought in updated if thought.id == "t2").status == STATUS_OPEN
