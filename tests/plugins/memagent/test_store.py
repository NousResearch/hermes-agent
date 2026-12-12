"""Project / shared books and per-session task files."""

from __future__ import annotations

from plugins.memagent import store
from plugins.memagent.thoughts import STATUS_OPEN, STATUS_RESOLVED

NOW = 1_000_000.0


def test_add_entries_dedupes_normalized_text() -> None:
    book = store.empty_book(root="/work/proj")

    store.add_entries(
        book, [{"kind": "fact", "text": "Run scripts/run_tests.sh."}],
        now=NOW, max_chars=320, limit=60,
    )
    added = store.add_entries(
        book, [{"kind": "fact", "text": "  run   SCRIPTS/run_tests.sh "}],
        now=NOW + 10, max_chars=320, limit=60,
    )

    assert added == 0
    assert len(book["entries"]) == 1
    assert book["entries"][0]["confidence"] > 0.6


def test_promote_entries_copies_reinforced_conventions() -> None:
    project = store.empty_book(root="/work/proj")
    shared = store.empty_book(kind="global")
    store.add_entries(
        project, [{"kind": "convention", "text": "Use pnpm, not npm."}],
        now=NOW, max_chars=320, limit=60,
    )
    project["entries"][0]["hits"] = 2

    promoted = store.promote_entries(
        project, shared, project_key="proj-1", now=NOW + 5,
        char_limit=3000, limit=40, max_promotions=3,
    )

    assert promoted == 1
    assert project["entries"][0]["promoted"] is True
    assert [entry["text"] for entry in shared["entries"]] == ["Use pnpm, not npm."]
    assert shared["entries"][0]["source_project"] == "proj-1"


def test_promote_entries_skips_unreinforced_observations() -> None:
    project = store.empty_book(root="/work/proj")
    shared = store.empty_book(kind="global")
    store.add_entries(
        project, [{"kind": "fact", "text": "The build takes 40 seconds."}],
        now=NOW, max_chars=320, limit=60,
    )

    promoted = store.promote_entries(
        project, shared, project_key="proj-1", now=NOW,
        char_limit=3000, limit=40, max_promotions=3,
    )

    assert promoted == 0
    assert shared["entries"] == []


def test_promote_entries_counts_votes_across_projects() -> None:
    shared = store.empty_book(kind="global")
    for project_key in ("proj-a", "proj-b"):
        project = store.empty_book(root=f"/work/{project_key}")
        store.add_entries(
            project, [{"kind": "convention", "text": "Commit messages are imperative."}],
            now=NOW, max_chars=320, limit=60,
        )
        project["entries"][0]["hits"] = 3
        store.promote_entries(
            project, shared, project_key=project_key, now=NOW,
            char_limit=3000, limit=40, max_promotions=3,
        )

    assert len(shared["entries"]) == 1
    assert shared["entries"][0]["votes"] == 2


def test_promote_explicit_records_both_books() -> None:
    project = store.empty_book(root="/work/proj")
    shared = store.empty_book(kind="global")

    store.promote_explicit(
        project, shared, [{"kind": "convention", "text": "Python 3.11 features only."}],
        project_key="proj-1", now=NOW, max_chars=320, source_session="s1",
        char_limit=3000, limit=40,
    )

    assert len(project["entries"]) == 1
    assert project["entries"][0]["promoted"] is True
    assert len(shared["entries"]) == 1


def test_trim_entries_respects_the_character_budget() -> None:
    entries = [
        {"id": "a", "text": "x" * 100, "confidence": 0.9, "hits": 0, "created_at": 1.0, "updated_at": 1.0},
        {"id": "b", "text": "y" * 100, "confidence": 0.5, "hits": 0, "created_at": 2.0, "updated_at": 2.0},
    ]

    kept = store.trim_entries(entries, char_limit=120)

    assert len(kept) == 1
    assert kept[0]["id"] == "a"


def test_carry_over_keeps_recent_work_and_decays_utility() -> None:
    task = store.empty_task("s2", now=NOW)
    previous = {
        "session_id": "s1",
        "thoughts": [
            {
                "id": "t1", "subproblem": "recent open", "action": "", "outcome": "",
                "status": STATUS_OPEN, "kind": "work", "utility": 0.8, "turn": 3,
                "created_at": NOW - 3600, "covers": [], "refs": [],
            },
            {
                "id": "t2", "subproblem": "ancient", "action": "", "outcome": "done",
                "status": STATUS_RESOLVED, "kind": "work", "utility": 0.2, "turn": 1,
                "created_at": NOW - 10 * 24 * 3600, "covers": [], "refs": [],
            },
        ],
    }

    carried = store.carry_over(task, previous, now=NOW, max_hours=72, limit=10)

    assert carried == 1
    assert task["carried_from"] == "s1"
    assert task["thoughts"][0]["subproblem"] == "recent open"
    assert task["thoughts"][0]["utility"] < 0.8


def test_task_round_trip(tmp_path) -> None:
    path = tmp_path / "sessions" / "s1.json"
    task = store.empty_task("s1", now=NOW, goal="finish the parser")
    task["turn"] = 4
    task["thoughts"] = [{
        "id": "t1", "subproblem": "outline", "action": "", "outcome": "approved",
        "status": STATUS_RESOLVED, "kind": "work", "utility": 0.7, "turn": 2,
        "created_at": NOW, "covers": [], "refs": [],
    }]

    store.save_task(path, task, max_thoughts=10)
    loaded = store.load_task(path, session_id="s1")

    assert loaded["goal"] == "finish the parser"
    assert loaded["turn"] == 4
    assert len(loaded["thoughts"]) == 1
    assert store.task_summary(loaded) == (1, 0)


def test_load_task_ignores_a_foreign_schema(tmp_path) -> None:
    path = tmp_path / "task.json"
    path.write_text('{"version": 99, "thoughts": [{"id": "t1"}]}', encoding="utf-8")

    task = store.load_task(path, session_id="s1")

    assert task["thoughts"] == []
    assert task["session_id"] == "s1"
