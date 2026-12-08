"""Regression test for `batch_runner.main(list_distributions=True)`."""

from __future__ import annotations

import batch_runner


def test_batch_runner_list_distributions_does_not_call_bool(capsys) -> None:
    """`--list_distributions` must call toolset_distributions.list_distributions, not the bool flag."""
    batch_runner.main(list_distributions=True)
    out = capsys.readouterr().out
    assert "Available Toolset Distributions" in out
