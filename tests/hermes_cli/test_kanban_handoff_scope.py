"""A direct parent's handoff is shown once, even for the same assignee."""
from hermes_cli import kanban_db as kb, kanban_db_connect as kbc


def test_parent_handoff_is_not_repeated_in_role_history(tmp_path):
    with kbc.connect_closing(tmp_path / "work.db") as db:
        ids = []
        for summary in ("Batch A output", "Unrelated recent work"):
            card = kb.create_task(db, title="Inspect stock", assignee="inventory", workspace_kind="scratch")
            claim = kb.claim_task(db, card)
            assert kb.complete_task(db, card, summary=summary, expected_run_id=claim.current_run_id)
            ids.append(card)
        child = kb.create_task(
            db, title="Count this batch", body="Count units in this batch only.",
            assignee="inventory", workspace_kind="scratch", parents=ids[:1],
        )
        context = kb.build_worker_context(db, child)
        assert context.count("Batch A output") == 1
        assert context.index("Batch A output") < context.index("## Recent work")
        assert "Unrelated recent work" in context
        assert "Count units in this batch only." in context
