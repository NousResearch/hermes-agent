"""IterationBudget: an exhausted budget stops the loop and a refund buys one more iteration."""


def test_iteration_budget_refund_restores_consume():
    """refund() after consume() must allow one more consume()."""
    from agent.iteration_budget import IterationBudget

    budget = IterationBudget(max_total=2)
    assert budget.consume() is True
    assert budget.consume() is True
    assert budget.consume() is False  # exhausted
    budget.refund()
    assert budget.consume() is True
