"""Shared operator guidance for Kanban review verdicts."""


def review_run_refusal(status: str) -> str:
    """Explain why a verdict cannot land without changing the review gate."""
    prefix = "task is not in an active review run"
    if status == "review":
        return (
            f"{prefix}: submit this verdict from the dispatched reviewer run after "
            "the dispatcher claims the task from review. For an external review, "
            "ask an authorized board operator to record the findings in a task "
            "comment first, then run `hermes kanban --board <board> reopen-review <task-id>`"
        )
    return f"{prefix} (status is {status!r}); request changes from a dispatched reviewer run"
