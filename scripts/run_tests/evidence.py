"""Bounded pytest output kept as evidence when a run collects nothing.

A file whose tests are all deselected exits rc=5, which the runner converts to
a per-file pass, so it never reaches the failure list; the same is true of a
pooled batch, whose clean rows carry no output at all. Both paths therefore
retain only the last ``TAIL_LINES`` lines of the subprocess output, enough to
show the "N deselected" line the zero-collected guard tells the developer to
look for.
"""

from __future__ import annotations

TAIL_LINES = 30


def tail(output: str, lines: int = TAIL_LINES) -> str:
    """The last ``lines`` lines of ``output``, without a trailing blank."""
    return "\n".join(output.rstrip().splitlines()[-lines:])


def collected_nothing(summary: dict[str, int]) -> bool:
    """True when no test outcome (pass, fail, skip, error, xfail, xpass) was reported."""
    return not any(
        summary.get(k, 0)
        for k in ("passed", "failed", "skipped", "errors", "xfailed", "xpassed")
    )
