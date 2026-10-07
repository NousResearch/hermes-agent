"""Row-wrapping helpers for the classic CLI's prompt_toolkit panels (moved from ``cli_tui_mixin``)."""

# Rows the approval panel's model context needs before it is worth showing: blank separator,
# heading, fence and one field row (``approval.model_context`` block).
_CONTEXT_MIN_ROWS = 4
# The context is its own panel section with its own cap, as the description's tail is capped at 10 rows
# (``cli_approval_panel.approval_panel_layout``): at most this many rows after its blank separator.
_CONTEXT_MAX_ROWS = 10


def _wrap_rows(wrap, items, width, indent) -> list[tuple[int, str]]:
    """``(index, wrapped_line)`` pairs so selected styling can be re-applied per row."""
    return [(i, w) for i, label in enumerate(items) for w in wrap(label, width, subsequent_indent=indent)]


def _prefix_wrapped_rows(wrap, label, width, first_prefix, indent) -> list[str]:
    """Wrap ``label``, then prefix the rows with ``first_prefix`` / ``indent``.

    The prefix is applied *after* wrapping on purpose. Folding it into the
    string handed to the wrapper charges those columns against the label's own
    width budget — so a selected row wraps one line early and strands the ``❯``
    cursor on a row of its own — and whitespace-trimming wrappers drop the
    leading indent entirely, leaving long unselected labels flush against the
    panel border, out of alignment with every other row.
    """
    rows = wrap(label, width)
    return [(first_prefix if i == 0 else indent) + row for i, row in enumerate(rows)]


def _num_prefix(i: int) -> str:
    """Quick-select key label: 1-9 for items 1-9, 0 for the 10th, blank beyond."""
    return str(i + 1) if i < 9 else ("0" if i == 9 else " ")


def _context_rows(wrap, context, width, left) -> list[str]:
    """The approval panel's unverified model context (``state["context"]``) as its own section after a
    description shown whole: a blank row, then at most ``_CONTEXT_MAX_ROWS`` rows, within the rows ``left``
    under everything else the panel shows. Whole when it fits, else cut with the marker the block itself uses
    (the description's notices say the scanner text was cut), or left out when not even ``_CONTEXT_MIN_ROWS``
    rows fit."""
    rows, room = ["", *wrap(context, width)] if context else [], min(left, _CONTEXT_MAX_ROWS + 1)
    if len(rows) <= room:
        return rows
    from approval.model_context import _ENHANCED_DESC_TRUNC  # health: allow PLC0415 -- keep CLI startup lean
    return rows[:room - 1] + [_ENHANCED_DESC_TRUNC] if room > _CONTEXT_MIN_ROWS else []
